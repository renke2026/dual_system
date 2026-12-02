"""Prepare slow-charge access and a repeatable midnight connector snapshot."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from xml.etree import ElementTree as ET

import numpy as np
from scipy.optimize import nnls

from calibrate_nanjing_operating_tours import digest, inputs_for_run, read_json, write_agents
from config import CONFIG


DATASET = "https://doi.org/10.5281/zenodo.13852045"
ROLES = {"COMMUTER": "Private car", "GIG_WORKER": "Taxi"}
STEPS_PER_HOUR = 12
MINUTES_PER_STEP = 5
DAY_STEPS = 288
QUARTILE_KEYS = ("Lower Whisker", "Q1 (25%)", "Median (50%)", "Q3 (75%)", "Upper Whisker")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def slow_band(name, level, counts, loads, duration):
    column = f"{name}_P{level}_workday"
    active = np.array([float(row[column]) for row in counts])
    power = np.array([float(row[column]) for row in loads])
    length = np.interp((np.arange(256) + .5) / 256, np.linspace(0, 1, 5), duration) * STEPS_PER_HOUR
    length = np.maximum(length, 1.0)
    lag = np.arange(DAY_STEPS)
    survival = (length > lag[:, None]).mean(axis=1)
    source = np.repeat(np.eye(24), STEPS_PER_HOUR, axis=0) / STEPS_PER_HOUR
    exposure = sum(weight * np.roll(source, i, axis=0) for i, weight in enumerate(survival) if weight)
    starts, _ = nnls(exposure, active)

    # Samples present at midnight are conditioned on having outlasted their age.
    ages, remaining, weights = [], [], []
    for age in lag[1:]:
        residual = length[length > age] - age
        amount = starts[(-age % DAY_STEPS) // STEPS_PER_HOUR]
        if amount > 0 and residual.size:
            ages.extend([int(age) * MINUTES_PER_STEP] * residual.size)
            remaining.extend((MINUTES_PER_STEP * residual).tolist())
            weights.extend([float(amount) / STEPS_PER_HOUR / len(length)] * residual.size)
    return {
        "mean_kw": float(power.sum() / active.sum()), "midnight_count": int(active[0]),
        "daily_kwh": float(power.sum() / STEPS_PER_HOUR), "start_counts": starts,
        "residual_ages": np.array(ages), "residual_minutes": np.array(remaining), "residual_weights": np.array(weights),
    }


def minute_of_day(value):
    time = datetime.fromisoformat(value)
    return time.hour * 60 + time.minute + time.second / 60


def prepare(manifest, counts_file, load_file, duration_file, output, *, opening_scale, operator_access):
    run, inputs = inputs_for_run(manifest)
    agents = read_json(inputs["agents_file"])
    counts = [row for row in read_csv(counts_file) if row.get("")][:DAY_STEPS]
    loads = [row for row in read_csv(load_file) if row.get("")][:DAY_STEPS]
    if any([int(row[""]) for row in table] != list(range(DAY_STEPS)) for table in (counts, loads)):
        raise ValueError("Expected matching five-minute workday occupancy and meter profiles")
    durations = {row["vehicle type_charging duration_P"]: row for row in read_csv(duration_file)
                 if row["vehicle type_charging duration_P"]}
    stations = defaultdict(list)
    for station in ET.parse(inputs["station_file"]).getroot().findall("scs"):
        slots = int(station.get("slots", "0"))
        if slots > 0:
            stations[station.attrib["edge"]].append((station.attrib["name"], slots))
    delivered = Counter()
    for row in read_csv(manifest.parent / "charging_events.csv"):
        if row["First_Positive_Power"]:
            delivered[row["Role"]] += float(row["Energy_kWh"])

    rng = random.Random(f"overnight:{run['runtime']['seed']}")
    occupied = Counter()
    summaries = {}
    for role, name in ROLES.items():
        bands = []
        for level in (1, 2, 3):
            duration = durations[f"{name}_charging duration_P{level}"]
            bands.append(slow_band(name, level, counts, loads, [float(duration[k]) for k in QUARTILE_KEYS]))
        slow, fast = bands[:2], bands[2]
        all_kw = sum(float(row[f"{name}_P{level}_workday"]) for row in loads for level in (1, 2, 3)) / STEPS_PER_HOUR
        energy_fraction = sum(band["daily_kwh"] for band in slow) / all_kw
        slow_starts = sum(band["start_counts"].sum() for band in slow)
        slow_start_share = slow_starts / (slow_starts + fast["start_counts"].sum())
        relative_size = delivered[role] / all_kw
        usable = []
        for agent in sorted(agents, key=lambda x: x["id"]):
            profile, schedule = agent["profile"], agent["schedule"]
            if profile["role_type"] != role or not schedule["trips"]:
                continue
            first, last = schedule["trips"][0], schedule["trips"][-1]
            edge = first["origin_loc"]["edge_id"]
            if edge != last["dest_loc"]["edge_id"]:
                continue
            connector = next((s for s in stations[edge] if role == "GIG_WORKER"
                              or s[0] in profile.get("destination_charging", ())), None)
            if connector:
                usable.append((agent, connector, minute_of_day(first["depart_time"]),
                               1440 - minute_of_day(last["latest_arrival_time"])))
        rng.shuffle(usable)
        if role == "GIG_WORKER":
            share = slow_start_share if operator_access is None else operator_access
            usable = usable[:round(share * len(usable))]
        n_first = round(len(usable) * slow[0]["start_counts"].sum() / slow_starts)
        categories = []
        for band_index, cohort in enumerate((usable[:n_first], usable[n_first:])):
            band = slow[band_index]
            rate = min(run["runtime"]["scs_power_kw"], band["mean_kw"])
            weights = band["start_counts"] + 1.0  # One pooled event per hour keeps every feasible slot available.
            feasible = []
            for agent, connector, departure, last_dwell in cohort:
                profile, schedule = agent["profile"], agent["schedule"]
                profile["vehicle"]["max_slow_power_kw"] = rate
                if role == "GIG_WORKER":
                    profile["destination_charging"] = sorted(set(profile.get("destination_charging", ())) | {connector[0]})
                    profile["destination_charge_target_soc"] = schedule["recharge_cycle"]["top_soc"]
                if not profile.get("destination_charge_start_weights"):
                    profile["overnight_charge_start_weights"] = (weights / weights.sum()).tolist()
                target_soc = profile.get("destination_charge_target_soc") or schedule["recharge_cycle"]["top_soc"]
                capacity = profile["vehicle"]["capacity_kwh"]
                remaining = 60 * max(0.0, target_soc - schedule["initial_soc"]) * capacity / rate
                if 0 < remaining <= departure and last_dwell >= MINUTES_PER_STEP:
                    planned = sum(trip["distance_km"] for trip in schedule["trips"])
                    reserve = schedule["recharge_cycle"]["reserve_soc"]
                    need = (reserve - schedule["initial_soc"]) * capacity + planned * CONFIG.vehicle.driving_kwh_per_100km / 100
                    feasible.append((agent, connector, remaining, last_dwell, target_soc, need))
            count = round(band["midnight_count"] * relative_size * opening_scale)
            chosen = 0
            if count and band["residual_weights"].size:
                order = np.argsort(band["residual_minutes"])
                ordered_mass = np.cumsum(band["residual_weights"][order])
                for quantile in reversed((np.arange(count) + .5) / count):
                    slot = order[np.searchsorted(ordered_mass, quantile * ordered_mass[-1])]
                    minutes, age = band["residual_minutes"][slot], band["residual_ages"][slot]
                    candidates = [r for r in feasible if age <= r[3] and occupied[r[1][0]] < r[1][1]]
                    if not candidates:
                        continue
                    candidate = min(candidates, key=lambda r: (abs(r[2] - minutes) - min(1., max(r[5], 0.)) * MINUTES_PER_STEP))
                    agent, connector, _, _, target_soc, _ = candidate
                    feasible.remove(candidate)
                    agent["schedule"]["opening_slow_charge"] = {"station_id": connector[0], "target_soc": target_soc}
                    occupied[connector[0]] += 1
                    chosen += 1
            categories.append({"level": band_index + 1, "effective_kw": rate, "eligible_vehicles": len(cohort),
                               "scaled_opening_target": count, "initial_charging_vehicles": chosen})
        summaries[role] = {"low_and_medium_energy_share_in_reference": energy_fraction,
                           "fitted_low_and_medium_start_share": float(slow_start_share), "bands": categories}

    calibration = {
        "overnight_charging_calibration": {
            "reference": DATASET, "figures": ["3-1", "3-2", "SI4"], "source_manifest": str(manifest.resolve()),
            "opening_occupancy_scale": opening_scale, "operator_connector_access_share": operator_access,
            "csv_sha256": {path.name: digest(path) for path in (counts_file, load_file, duration_file)},
            "method": "Infer hourly starts and residual durations from five-minute occupancy and empirical duration bands. "
                      "Initialize matched slots from prescribed SoC and a feasible overnight dwell. "
                      "Count power from 00:00 and exclude continuing sessions from new-start counts.",
            "by_role": summaries,
        },
    }
    write_agents(agents, inputs["agents_file"], output, calibration)
    print(json.dumps(summaries, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "occupancy", "load", "durations", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--opening-scale", type=float, default=1.0)
    parser.add_argument("--operator-access", type=float)
    args = parser.parse_args()
    if not 0.0 <= args.opening_scale or (args.operator_access is not None and not 0 <= args.operator_access <= 1):
        parser.error("Opening occupancy scale must be nonnegative and access must be a share in [0, 1].")
    prepare(args.manifest, args.occupancy, args.load, args.durations, args.output,
            opening_scale=args.opening_scale, operator_access=args.operator_access)


if __name__ == "__main__":
    main()
