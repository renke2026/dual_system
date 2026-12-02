"""Compare the GPS exposure represented inside and outside the 37-node network."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import json
import math
from pathlib import Path
import random
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from calibrate_nanjing_operating_tours import digest, inputs_for_run, read_json
from nanjing_taxi_activity import SOURCE, local_coordinates, network_boundary, radius_km


GPS_COLUMNS = {"车辆ID": "vehicle", "经度": "lon", "纬度": "lat", "速度": "speed", "数据发送时间": "stamp"}
PERCENTILES = (.25, .5, .75)


def observed_points(path, day, boundary):
    data = pd.read_csv(path, encoding="gb18030", usecols=list(GPS_COLUMNS), dtype={"车辆ID": str},
                       on_bad_lines="skip").rename(columns=GPS_COLUMNS)
    stamp = pd.to_datetime(data.pop("stamp"), errors="coerce", format="%Y-%m-%d %H:%M:%S.%f")
    midnight = pd.Timestamp(day)
    seconds = (stamp - midnight).dt.total_seconds()
    left, bottom, right, top = boundary
    # Exclude gross position sentinels while retaining locations well beyond the case.
    valid = (seconds.between(0, 86400, inclusive="left") & data["vehicle"].notna()
             & data["lon"].between(left - 2, right + 2) & data["lat"].between(bottom - 2, top + 2)
             & data["speed"].ge(0))
    data = data.loc[valid].copy()
    data["second"] = seconds.loc[valid].astype(np.int32)
    data["inside"] = data["lon"].between(left, right) & data["lat"].between(bottom, top)
    return data, {"input_records": int(len(seconds)), "valid_records": len(data)}


def observed_templates(data, boundary, calibration, seed):
    samples = data.loc[data["inside"] & data["speed"].gt(0), ["vehicle", "lon", "lat", "second"]].copy()
    samples["minute"] = samples["second"] // 60
    samples = samples.drop_duplicates(["vehicle", "minute"])
    templates = [(vehicle, radius_km(local_coordinates(group[["lon", "lat"]].to_numpy(), boundary)))
                 for vehicle, group in samples.groupby("vehicle", sort=True) if len(group) >= 30]
    ranked = sorted(templates, key=lambda row: row[1])
    selected_n = calibration["vehicle_days_sampled"]
    if len(ranked) != calibration["available_vehicle_days_with_30_active_minutes"]:
        raise ValueError("The original GPS template sample could not be reconstructed")
    positions = [(2 * index + 1) * len(ranked) // (2 * selected_n) for index in range(selected_n)]
    random.Random(seed).shuffle(positions)
    selected = [ranked[index] for index in positions]
    quartiles = np.quantile([value for _, value in selected], PERCENTILES)
    if not np.allclose(quartiles, calibration["assigned_template_radius_quartiles_km"], rtol=0, atol=1e-9):
        raise ValueError("The ranked template radii differ from the original fit")
    return [vehicle for vehicle, _ in selected], [vehicle for vehicle, _ in ranked]


def exposure(data, gap_seconds):
    ordered = data.drop_duplicates(["vehicle", "second"]).sort_values(["vehicle", "second"])
    xy = np.radians(ordered[["lon", "lat"]].to_numpy())
    deltas = np.diff(xy, axis=0)
    lat_mean = (xy[1:, 1] + xy[:-1, 1]) / 2
    chords = 6371.0088 * np.hypot(deltas[:, 0] * np.cos(lat_mean), deltas[:, 1])
    elapsed = np.diff(ordered["second"].to_numpy())
    vehicle = ordered["vehicle"].to_numpy()
    same = vehicle[1:] == vehicle[:-1]
    stationary = ordered["speed"].to_numpy() == 0
    # The upper speed screen and 30 m tolerance exclude gross jumps between pings.
    plausible = (elapsed > 0) & (chords <= elapsed / 30 + .03)
    moving = (~(stationary[1:] & stationary[:-1])) | (chords >= .03)
    eligible = same & plausible & moving
    inside = ordered["inside"].to_numpy()
    inside_pair = inside[1:] & inside[:-1]
    outside_pair = ~inside[1:] & ~inside[:-1]
    summary = {}
    for limit in gap_seconds:
        take = eligible & (elapsed <= limit)
        km = chords[take]
        segments = pd.DataFrame({"vehicle": vehicle[1:][take], "total_km": km,
                                 "inside_km": km * inside_pair[take], "outside_km": km * outside_pair[take],
                                 "short_gap_hours": elapsed[take] / 3600})
        summary[limit] = segments.groupby("vehicle", sort=False).sum()
    screen = {"unique_vehicle_seconds": len(ordered), "gross_jump_segments": int(np.sum(same & ~plausible))}
    return summary, screen


def quartiles(values):
    return np.quantile(values, PERCENTILES, axis=0).tolist()


def operators(fleet):
    return sorted((row for row in fleet if row["profile"]["role_type"] == "GIG_WORKER"),
                  key=lambda row: row["id"])


def itinerary(row):
    return tuple((trip["origin_loc"]["edge_id"], trip["dest_loc"]["edge_id"], trip["distance_km"])
                 for trip in row["schedule"]["trips"])


def operating_energy_budget(run, folder, fleet):
    """Upper bound with fixed initial battery, metered mileage and a fully charged finish."""
    if not run["protocol"].get("sumo_odometer_energy"):
        raise ValueError("The energy bound requires an odometer-metered SUMO case")
    capacity = {row["id"]: row["profile"]["vehicle"]["capacity_kwh"] for row in fleet}
    route_km = Counter()
    for trip in ET.parse(folder / "sumo" / "tripinfo_day_01.xml").getroot().iterfind("tripinfo"):
        if trip.get("id") in capacity:
            route_km[trip.get("id")] += float(trip.get("routeLength")) / 1000
    delivered = Counter()
    completed_sessions = 0
    with (folder / "charging_events.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["ID"] in capacity:
                # The log rounds kWh to a hundredth. Bound the true amount from above.
                delivered[row["ID"]] += float(row["Energy_kWh"]) + .005
                completed_sessions += int(row["Station_Type"] == "FCS" and row["First_Positive_Power"] != ""
                                          and row["Session_End_Status"] == "completed")
    budget = {}
    with (folder / "agent_trajectories.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            owner = row["Agent_ID"]
            if owner in capacity and row["Time"] == "00:00":
                end_soc_lower = max(0.0, float(row["SoC"]) - .00005)
                budget[owner] = delivered[owner] + capacity[owner] * (1 - end_soc_lower)
    if budget.keys() != capacity.keys():
        raise ValueError("Need a terminal battery measurement for every operating vehicle")
    return capacity, route_km, budget, completed_sessions


def possible_sessions(capacity, budget, kwh):
    return sum(math.floor(total / kwh) for owner, total in budget.items() if capacity[owner] >= kwh)


def audit(manifest, gps, tour_preparation, output):
    run, paths = inputs_for_run(manifest, allow_live_full=True)
    fleet_path = paths["agents_file"]
    preparation = read_json(tour_preparation)
    calibration = preparation["operating_tour_calibration"]
    checksum = digest(gps)
    if checksum != calibration["gps_sha256"]:
        raise ValueError("Select the GPS day used to construct the original activity templates")
    boundary = network_boundary(paths["net_file"])
    dates = date.fromisoformat(calibration["calibration_day"])
    data, counts = observed_points(gps, dates, boundary)
    source = read_json(Path(calibration["source_manifest"]))
    assigned, eligible = observed_templates(data, boundary, calibration, source["runtime"]["seed"])
    archive_path = tour_preparation.with_name("agents.json")
    if digest(archive_path) != preparation["agents_sha256"]:
        raise ValueError("The archived tour fleet differs from its preparation record")
    archive = operators(read_json(archive_path))
    archive_lengths = [sum(leg[2] for leg in itinerary(row)) for row in archive]
    if len(archive) != len(assigned) or not np.allclose(quartiles(archive_lengths),
            calibration["planned_distance_quartiles_km"], rtol=0, atol=1e-9):
        raise ValueError("The archived route lengths differ from the original GPS pairing")
    by_route = defaultdict(list)
    for vehicle, row in zip(assigned, archive):
        by_route[itinerary(row)].append(vehicle)
    fleet = operators(read_json(fleet_path))
    matches = {}
    for row in fleet:
        route = itinerary(row)
        matches[row["id"]] = by_route.get(route, [])
    resolved = [(row, matches[row["id"]][0]) for row in fleet if len(matches[row["id"]]) == 1]
    if not resolved:
        raise ValueError("The current fleet has no unambiguous original route templates")
    paired_ids = [vehicle for _, vehicle in resolved]
    planned = [sum(leg[2] for leg in itinerary(row)) for row, _ in resolved]
    outcomes, screen = exposure(data, (30, 60, 120))
    capacity, driven, budget, completed = operating_energy_budget(run, manifest.parent, fleet)
    energy_per_km = run["scientific_settings"]["vehicle"]["driving_kwh_per_100km"] / 100
    report = {
        "source": SOURCE, "day": dates.isoformat(), "gps_sha256": checksum,
        "scope": "Plausible GPS chords between consecutively recorded samples. Gaps exceeding the specified length "
                 "are omitted. Inside/outside refer to the two endpoints, and mixed pairs are counted in total only. "
                 "Vehicle powertrains and charging events cannot be linked.",
        "simulation_manifest": str(manifest.resolve()), "case_boundary": boundary,
        "tour_preparation": str(tour_preparation.resolve()), "tour_preparation_sha256": digest(tour_preparation),
        "screen": counts | screen, "eligible_gps_vehicle_days": len(eligible), "calibration_vehicle_days": len(assigned),
        "current_operator_vehicles": len(fleet), "paired_gps_vehicle_days": len(resolved),
        "unmatched_current_itineraries": sum(not candidates for candidates in matches.values()),
        "ambiguous_current_itineraries": sum(len(candidates) > 1 for candidates in matches.values()),
        "planned_legs_quartiles": quartiles([len(row["schedule"]["trips"]) for row, _ in resolved]),
        "planned_km_quartiles": quartiles(planned),
        "energy_budget_scope": "Grant positive differences between citywide GPS chords and metered simulation route "
                               "lengths as additional driving. Keep initial battery energy fixed. Permit zero-duration "
                               "charging up to full battery and unconstrained time and site access. An upper bound on "
                               "this mileage correction only, with battery capacities fixed.",
        "completed_operating_fast_sessions": completed,
        "fixed_nominal_capacity_max_kwh": max(capacity.values()),
        "fixed_mileage_ge_60_kwh_session_bound": possible_sessions(capacity, budget, 60),
        "gps_exposure": {}
    }
    for gap, values in outcomes.items():
        paired = values.reindex(paired_ids, fill_value=0.0)
        population = values.reindex(eligible, fill_value=0.0)
        extra = {row["id"]: max(0., km - driven[row["id"]]) * energy_per_km
                 for (row, _), km in zip(resolved, paired["total_km"])}
        adjusted = {owner: total + extra.get(owner, 0.) for owner, total in budget.items()}
        report["gps_exposure"][gap] = {
            "paired_quartiles": dict(zip(paired.columns, np.asarray(quartiles(paired)).T.tolist())),
            "eligible_quartiles": dict(zip(population.columns, np.asarray(quartiles(population)).T.tolist())),
            "paired_citywide_gps_exceeds_planned_count": int(np.sum(paired["total_km"].to_numpy() > planned)),
            "paired_citywide_minus_planned_km_quartiles": quartiles(paired["total_km"].to_numpy() - planned),
            "additional_daily_kwh_quartiles": quartiles(list(extra.values())),
            "corrected_mileage_ge_60_kwh_session_bound": possible_sessions(capacity, adjusted, 60),
            "corrected_mileage_ge_90_kwh_session_bound": possible_sessions(capacity, adjusted, 90),
        }
    output.mkdir(parents=True, exist_ok=False)
    (output / "exposure.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gps", type=Path, required=True)
    parser.add_argument("--tour-preparation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.manifest, args.gps, args.tour_preparation, args.output)


if __name__ == "__main__":
    main()
