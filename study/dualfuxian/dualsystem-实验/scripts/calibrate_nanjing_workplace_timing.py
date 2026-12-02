"""Calibrate private charging times inside existing workplace parking windows."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from calibrate_nanjing_operating_tours import (
    digest, inputs_for_run, private_start_correction, read_json, smooth_daily_profile, write_agents,
)


def workplace_counts(events_path, station_zones, evaluation_ids):
    work, other = np.zeros(24), np.zeros(24)
    with events_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["Role"] != "COMMUTER" or row["ID"] in evaluation_ids
                    or not row["First_Positive_Power"] or row["Started_Before_Window"] == "1"):
                continue
            hour = datetime.fromisoformat(row["First_Positive_Power"]).hour
            series = work if row["Station_Type"] == "SCS" and station_zones.get(row["Station_ID"]) == "Work" else other
            series[hour] += 1
    if not work.sum():
        raise ValueError("The training vehicles must include metered workplace charging starts")
    return work, other


def fit(manifest, reference_file, output):
    run, inputs = inputs_for_run(manifest)
    original = inputs["agents_file"]
    if output.exists() or output.resolve() == original.resolve():
        raise ValueError("Write the adjusted fleet to a new file")
    evaluation_ids = set(run["decision_population"]["selected_vehicle_ids"])
    if not evaluation_ids:
        raise ValueError("The source run must record the policy evaluation cohort")
    reference = read_json(reference_file)
    hourly = np.asarray(reference["percent_by_hour"], dtype=float)
    if hourly.shape != (24,) or not np.isfinite(hourly).all() or np.any(hourly < 0) or not hourly.sum():
        raise ValueError("The private charging reference must contain 24 finite, nonnegative hourly shares")
    station_zones = {s.get("name"): s.get("zone_type")
                     for s in ET.parse(inputs["station_file"]).getroot().findall("scs")}
    work, other = workplace_counts(manifest.parent / "charging_events.csv", station_zones, evaluation_ids)
    target = (work.sum() + other.sum()) * hourly / hourly.sum()
    # Hold the other observed charging modes fixed while fitting the timing of workplace starts.
    need = np.maximum(0., target - other)
    smoothed_work = smooth_daily_profile(work)
    support = smoothed_work > 0
    supported_target = np.where(support, need, 0.)
    factor = private_start_correction(smoothed_work, {"percent_by_hour": smooth_daily_profile(supported_target)})
    factor = np.where(support, factor, 1.)

    fleet = read_json(original)
    updated = retained_home = 0
    for row in fleet:
        profile = row["profile"]
        if profile["role_type"] != "COMMUTER":
            continue
        itinerary = row["schedule"]["trips"]
        if not itinerary:
            continue
        if any(t["origin_loc"]["type"] not in ("Home", "Work") for t in itinerary):
            raise ValueError("A destination timing override requires a home/work itinerary")
        access = {station_zones.get(s) for s in profile.get("destination_charging", ())}
        previous = profile.get("destination_charge_start_weights")
        if "Work" not in access or not previous:
            continue
        if "Home" in access and not profile.get("overnight_charge_start_weights"):
            profile["overnight_charge_start_weights"] = previous
            retained_home += 1
        adjusted = np.asarray(previous) * factor
        profile["destination_charge_start_weights"] = (adjusted / adjusted.sum()).tolist()
        updated += 1
    if not updated:
        raise ValueError("No private vehicles have workplace timing weights and connector access")

    write_agents(fleet, original, output, {"observed_workplace_timing_update": {
        "scope": "Private timing calibration for the work SCS opportunity only. Exclude the policy evaluation IDs from "
                 "simulation training records. The external all-mode hourly profile is shared.",
        "source_manifest": str(manifest.resolve()), "source": reference, "reference_sha256": digest(reference_file),
        "source_agents_sha256": digest(original), "calibration_station_type": "Work SCS",
        "other_nonwork_starts_in_training": other.tolist(), "work_starts_in_training": work.tolist(),
        "target_before_redistribution": need.tolist(), "ratio_before_normalizing_by_hour": factor.tolist(),
        "commuters_with_updates": updated, "home_weights_copied": retained_home,
    }})
    print(f"Updated timings for {updated} workplace users using {int(work.sum())} training starts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Completed pure-rule SUMO workday with the held-out IDs")
    parser.add_argument("--reference", type=Path, required=True, help="Nanjing private-EV charging starts by hour")
    parser.add_argument("--output", type=Path, required=True, help="New fleet JSON with workplace timing weights")
    args = parser.parse_args()
    fit(args.manifest, args.reference, args.output)


if __name__ == "__main__":
    main()
