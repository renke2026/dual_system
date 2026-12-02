"""Prepare, run with run_batch.py, and summarize short 37-node SUMO peak checks."""

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from calibrate_37nodes_fleet import digest, planned_departures, read_json
from nanjing_results import load_run


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def limit_demand(agents, npcs, start, end):
    for npc in npcs:
        prior = [leg for leg in npc["planned_trips"] if int(leg["depart_time"][:2]) < start]
        if prior:
            npc["initial_edge_id"] = prior[-1]["destination_edge"]
        npc["planned_trips"] = [leg for leg in npc["planned_trips"] if start <= int(leg["depart_time"][:2]) < end]
    for agent in agents:
        agent["schedule"]["trips"] = [
            leg for leg in agent["schedule"]["trips"]
            if start <= datetime.fromisoformat(leg["depart_time"]).hour < end
        ]
    return [row for row in agents if row["schedule"]["trips"]], [row for row in npcs if row["planned_trips"]]


def duplicate_demand(agents):
    for row in agents:
        copy = deepcopy(row)
        copy["id"] += "_stress"
        copy["profile"].update(agent_id=copy["id"], name=copy["id"])
        copy["schedule"]["agent_id"] = copy["id"]
        for index, leg in enumerate(copy["schedule"]["trips"]):
            leg["trip_id"] = f'{copy["id"]}_t_{index}'
        yield copy


def prepare(fleet, job_template, output):
    model = read_json(fleet)
    inputs = {name: data["path"] for name, data in model["input_files"].items()}
    if any(digest(Path(path)) != model["input_files"][name]["sha256"] for name, path in inputs.items()):
        raise ValueError("The calibrated fleet inputs have changed")
    peak = model["peak_hour"]
    # Preserve the pre-peak and following demand hours, then measure their recovery.
    start, end = max(0, peak - 1), min(24, peak + 3)
    agents, npcs = limit_demand(read_json(Path(inputs["agents_file"])), read_json(Path(inputs["npcs_file"])),
                               start, end)
    hours = planned_departures(agents, npcs)
    base = read_json(job_template)[0]
    base.pop("policy_vehicles", None)
    base.update(inputs, start_hour=start, end_hour=end, days=1, seed=model["seed"],
                traffic_engine="sumo", baseline_mode="pure_rule", memory=False, day_boundary="reset")
    output.mkdir(parents=True, exist_ok=False)
    jobs, designs = [], {}
    for factor in (1, 2):
        name = f"peak_{factor}x"
        agent_file = output / f"{name}_agents.json"
        npc_file = output / f"{name}_npcs.json"
        agent_rows = agents if factor == 1 else agents + list(duplicate_demand(agents))
        npc_rows = npcs if factor == 1 else npcs + [dict(row, id=f'{row["id"]}_stress') for row in npcs]
        write_json(agent_file, agent_rows)
        write_json(npc_file, npc_rows)
        jobs.append(base | {"name": name, "agents_file": str(agent_file.resolve()),
                            "npcs_file": str(npc_file.resolve())})
        designs[name] = {"represented_daily_fleet": model["vehicles"] * factor,
                         "window_vehicles": len(agent_rows) + len(npc_rows),
                         "planned_road_legs_by_hour": [value * factor for value in hours]}
    write_json(output / "jobs.json", jobs)
    write_json(output / "design.json", {
        "fleet_calibration": str(fleet.resolve()),
        "fleet_input_sha256": {name: data["sha256"] for name, data in model["input_files"].items()},
        "start_hour": start, "peak_hour": peak, "end_hour": end,
        "initialization": "Earlier planned activities are assumed complete. SUMO warms up for the preceding hour.",
        "traffic_engine": "SUMO", "cases": designs,
    })


def native_hourly(folder, start, end):
    rows = []
    for node in ET.parse(folder / "sumo" / "tripinfo_day_01.xml").getroot():
        if node.tag != "tripinfo":
            continue
        inserted = float(node.attrib["depart"])
        delay = float(node.attrib["departDelay"])
        arrival = float(node.attrib["arrival"])
        completed = arrival >= 0 and not node.attrib.get("vaporized")
        rows.append((inserted - delay, inserted, delay, arrival, completed))
    hourly, loss = [], []
    for hour in range(start, end):
        lo, hi = (hour - start) * 3600, (hour - start + 1) * 3600
        due = [row for row in rows if row[1] >= 0 and lo <= row[0] < hi]
        hourly.append({
            "hour": hour,
            "native_inserted": sum(lo <= row[1] < hi for row in rows),
            "native_completed": sum(row[4] and lo <= row[3] < hi for row in rows),
            "end_active": sum(0 <= row[1] < hi and (row[3] < 0 or row[3] >= hi) for row in rows),
            "end_waiting_among_eventually_inserted": sum(
                0 <= row[0] < hi <= row[1] for row in rows
            ),
            "submitted_in_hour_and_inserted": len(due),
            "inserted_cohort_unfinished_at_window_end": sum(not row[4] for row in due),
            "p95_insert_delay_s_for_inserted": float(np.quantile([row[2] for row in due], .95)) if due else None,
        })
    for interval in ET.parse(folder / "sumo" / "edge_data_day_01.xml").getroot():
        if interval.tag != "interval":
            continue
        sampled = sum(float(edge.get("sampledSeconds", "0")) for edge in interval)
        waiting = sum(float(edge.get("waitingTime", "0")) for edge in interval)
        loss.append({
            "clock_minute": start * 60 + int(float(interval.attrib["begin"])) // 60,
            "halting_vehicle_time_share": waiting / sampled if sampled else 0.0,
        })
    return hourly, loss


def summarize(probes, runs):
    design = read_json(probes / "design.json")
    batch = read_json(runs / "batch.json")
    for name, case in design["cases"].items():
        job = batch["jobs"][name]
        if job["status"] != "completed":
            raise ValueError(f"{name}: incomplete peak test")
        (manifest,) = Path(job["output"]).glob("results/*/run_manifest.json")
        run = read_json(manifest)
        if run.get("recorded_replies") or run["completed_steps"] != (design["end_hour"] - design["start_hour"]) * 60:
            raise ValueError(f"{name}: unexpected peak-test protocol")
        hourly, halt = native_hourly(manifest.parent, design["start_hour"], design["end_hour"])
        outcomes = load_run(manifest)["days"][0]
        case.update({
            "run_manifest": str(manifest.resolve()),
            "road": outcomes["traffic"],
            "native_road_hourly": hourly,
            "network_halting_fraction_15min": halt,
            "background_activity": run["background_traffic"]["days"][0],
            "controlled_activity": outcomes["trips"],
            "distribution_network": run["distribution_network"]["days"][0],
        })

    nominal = design["cases"]["peak_1x"]
    peak = next(hour for hour in nominal["native_road_hourly"] if hour["hour"] == design["peak_hour"])
    road = nominal["road"]
    design["nominal_peak_cleared"] = (
        road["loaded_legs"] == road["inserted_legs"]
        and not any(road[key] for key in ("waiting_legs", "teleports", "collisions"))
        and peak["submitted_in_hour_and_inserted"] > 0
        and peak["inserted_cohort_unfinished_at_window_end"] == 0
    )
    report = probes / "capacity_report.json"
    write_json(report, design)

    fleet_path = Path(design["fleet_calibration"])
    fleet = read_json(fleet_path)
    original = {name: data["sha256"] for name, data in fleet["input_files"].items()}
    if "fleet_input_sha256" in design and original != design["fleet_input_sha256"]:
        raise ValueError("The capacity tests refer to a different fleet")
    fleet["road_capacity_status"] = ("nominal peak cleared" if design["nominal_peak_cleared"]
                                     else "nominal peak requires review")
    fleet["capacity_report"] = str(report.resolve())
    write_json(fleet_path, fleet)
    if design["nominal_peak_cleared"]:
        full = read_json(probes / "jobs.json")[0]
        full.update({name: data["path"] for name, data in fleet["input_files"].items()})
        full.update(name="rule_fleet_2023_42", start_hour=0, end_hour=24)
        write_json(fleet_path.with_name("daily_job.json"), [full])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("prepare")
    for name in ("fleet", "job-template", "output"):
        build.add_argument(f"--{name}", type=Path, required=True)
    report = modes.add_parser("summarize")
    report.add_argument("--probes", type=Path, required=True)
    report.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.fleet, args.job_template, args.output)
    else:
        summarize(args.probes, args.runs)


if __name__ == "__main__":
    main()
