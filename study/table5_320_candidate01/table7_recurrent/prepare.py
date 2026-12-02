"""Freeze a recurring station-interruption experiment before running any policy."""

from collections import defaultdict
from datetime import datetime
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from xml.etree import ElementTree


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "table7_components"))
from report import ARMS, csv_rows, fixed_trip_plan, load_json


def main():
    output = HERE / "protocol.json"
    if output.exists():
        raise FileExistsError("The experiment protocol has already been frozen")
    seed = 123
    entry, = (row for row in load_json(BASE / "table5_data.json")["seeds"] if row["seed"] == seed)
    configuration = Path(entry["manifest"])
    reference = load_json(configuration)
    nominal = Path(load_json(BASE / "table7_components/outcome_audit.json")["runs"]["system1_only"]["manifest"])
    nominal_run = load_json(nominal)
    if {key: row["sha256"] for key, row in reference["inputs"].items()} != {
            key: row["sha256"] for key, row in nominal_run["inputs"].items()}:
        raise ValueError("The nominal scenario and implementation reference must share physical inputs")

    fleet = load_json(Path(reference["inputs"]["agents_file"]["path"]))
    eligible = {vehicle["id"] for vehicle in fleet}
    intervals = defaultdict(list)
    for row in csv_rows(nominal, "charging_events", 1):
        if (row["Station_Type"] != "FCS" or not row["First_Positive_Power"] or not row["Disconnected_At"]):
            continue
        opened = datetime.fromisoformat(row["First_Positive_Power"])
        closed = datetime.fromisoformat(row["Disconnected_At"])
        start = opened.hour * 60 + opened.minute
        end = min(1440, start + ceil((closed - opened).total_seconds() / 60))
        if end > start:
            intervals[row["Station_ID"]].append((row["ID"], start, end))

    occupancy = [0] * 1440
    selected = set()
    outages = []
    priority = sorted(intervals, key=lambda site: (-sum(stop - start for _, start, stop in intervals[site]), site))
    for site in priority:
        sessions = intervals[site]
        exposure, reversed_start = max(
            (sum(max(0, min(time + 60, stop) - max(time, start)) for _, start, stop in sessions), -time)
            for time in range(0, 1381, 15) if max(occupancy[time:time + 60]) < 2)
        if exposure <= 0:
            continue
        start = -reversed_start
        stop = start + 60
        for minute in range(start, stop):
            occupancy[minute] += 1
        overlapping = {name for name, a, b in sessions if a < stop and b > start}
        selected.update(overlapping & eligible)
        outages.append(dict(station=site, start_minute=start, end_minute=stop,
                            nominal_occupied_connector_minutes=exposure, nominal_overlap_vehicle_ids=sorted(overlapping)))
    if not selected or len(outages) < 3:
        raise ValueError("The reference must supply a nonempty cohort and working stations under each outage")

    fast_sites = ElementTree.parse(reference["inputs"]["station_file"]["path"]).getroot().findall("fcs")
    closing_tariff = min(float(row.attrib["price"]) for node in fast_sites for row in node.findall("pbuy/item"))
    plan = fixed_trip_plan(reference, selected)
    evidence = [configuration, nominal, nominal.with_name("charging_events.csv")]
    data = dict(seed=seed, calibration_seed=nominal_run["runtime"]["seed"], reference=str(configuration),
                nominal_exposure_source=str(nominal), variants=ARMS,
                archive_sha256={str(path): sha256(path.read_bytes()).hexdigest() for path in evidence},
                policy_vehicles=sorted(selected), planned_trips=len(plan), interruptions=outages, power_fraction=0.0,
                durations=dict(history_days=1, evaluation_days=1, controller_steps_per_day=1440),
                closing_battery_cny_per_kwh=closing_tariff, critical_lateness_minutes=30,
                primary_scores={
                    "critical_miss_pct": "Trip is more than 30 minutes late on the original deadline or does not arrive by 24:00.",
                    "mean_lateness_min": "Positive arrival lateness over arrived original trips, with non-arrivals reported separately.",
                    "normalized_charging_cost_cny_per_driver": "Metered spending plus the opening minus terminal battery stock at the minimum public fast-charge base tariff, per vehicle.",
                })
    with output.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(f"Frozen {len(outages)} windows, {len(selected)} vehicles, and {len(plan)} planned trips. Evaluation seed {seed}.")


if __name__ == "__main__":
    main()
