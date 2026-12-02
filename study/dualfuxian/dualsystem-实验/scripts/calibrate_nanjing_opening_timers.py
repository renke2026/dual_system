"""Estimate pending home charge timers for a prescribed repeated workday."""

import argparse
import csv
from datetime import datetime, timedelta
import math
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from calibrate_nanjing_destination_starts import charge_start_slots
from calibrate_nanjing_operating_tours import digest, inputs_for_run, read_json, write_agents


DAY_MINUTES = 1440
DAWN_HOURS = 6


def eligible_timers(windows, agents, inputs, midnight, power_kw):
    """Match yesterday's eligible home windows to today's starting SoC and dwell."""
    edges = {
        station.get("name"): station.get("edge")
        for station in ElementTree.parse(inputs["station_file"]).getroot()
        if station.tag == "scs" and int(station.get("slots", 0)) > 0
    }
    next_midnight = midnight + timedelta(days=1)
    morning_forecasts = {(window["vehicle_id"], window["station_id"], window["departure"])
                         for window in windows if datetime.fromisoformat(window["departure"]) < next_midnight}
    candidates = {}
    for window in windows:
        departure = datetime.fromisoformat(window["departure"])
        if departure < next_midnight or window["immediate"]:
            continue
        agent = agents[window["vehicle_id"]]
        schedule, profile = agent["schedule"], agent["profile"]
        first = schedule["trips"][0]
        station_id = window["station_id"]
        if (schedule.get("opening_slow_charge") or profile["role_type"] != "COMMUTER"
                or first["origin_loc"]["type"] != "Home" or first["origin_loc"]["edge_id"] != edges.get(station_id)
                or station_id not in profile["destination_charging"]
                or (agent["id"], station_id, first["depart_time"]) in morning_forecasts
                or departure != datetime.fromisoformat(first["depart_time"]) + timedelta(days=1)):
            continue
        target = profile.get("overnight_charge_target_soc") or profile["destination_charge_target_soc"]
        vehicle = profile["vehicle"]
        rate = min(power_kw, vehicle.get("max_slow_power_kw") or power_kw)
        gap = (target - schedule["initial_soc"]) * vehicle["capacity_kwh"]
        if gap <= 0:
            continue
        step = window["step_seconds"] / 60
        charge_minutes = math.ceil(gap * 60 / rate / step) * step
        latest = (departure - next_midnight).total_seconds() / 60 - charge_minutes
        times, probabilities = charge_start_slots(window, midnight)
        minutes = times / 60 - DAY_MINUTES
        eligible = (0 <= minutes) & (minutes < 60 * DAWN_HOURS) & (minutes <= latest)
        if not eligible.any() or not probabilities[eligible].sum():
            continue
        if agent["id"] in candidates:
            raise ValueError(f"Overlapping overnight charging windows for {agent['id']}")
        minutes = minutes[eligible]
        if not np.allclose(minutes, np.round(minutes), atol=1e-9):
            raise ValueError("Preset charge timers require starts aligned to whole minutes")
        candidates[agent["id"]] = (station_id, target, minutes.astype(int), probabilities[eligible])
    return candidates


def dawn_prior(candidates):
    return np.array([np.bincount(minutes // 60, weights, minlength=DAWN_HOURS)
                     for _, _, minutes, weights in candidates])


def observed_training_starts(events_path, excluded):
    counts = np.zeros(24, dtype=int)
    with events_path.open(encoding="utf-8-sig", newline="") as stream:
        for event in csv.DictReader(stream):
            start = event["First_Positive_Power"]
            if (start and event["Role"] == "COMMUTER" and event["ID"] not in excluded
                    and event["Started_Before_Window"] == "0"):
                counts[datetime.fromisoformat(start).hour] += 1
    return counts


def calibrated_probabilities(prior, multipliers):
    mass = prior * multipliers
    other_outcomes = np.maximum(0., 1. - prior.sum(axis=1, keepdims=True))
    return mass / (other_outcomes + mass.sum(axis=1, keepdims=True))


def fit_dawn_odds(training_prior, counts, observed):
    expected = observed[:DAWN_HOURS] / observed.sum()

    def residual(log_multiplier):
        additional = calibrated_probabilities(training_prior, np.exp(log_multiplier)).sum(axis=0)
        target = (counts.sum() + additional.sum()) * expected
        difference = (counts[:DAWN_HOURS] + additional - target) / np.sqrt(target + 1.)
        return np.concatenate((difference, log_multiplier))

    solution = least_squares(residual, np.zeros(DAWN_HOURS))
    if not solution.success:
        raise ValueError("Could not estimate opening timer weights")
    return np.exp(solution.x)


def place_timers(timers, multipliers, seed, in_evaluation):
    """Represent rare starts in each prespecified stratum with cumulative rounding."""
    entries = sorted(timers.items())
    if not entries:
        return [], np.zeros(DAWN_HOURS).tolist()
    probability = calibrated_probabilities(dawn_prior([value for _, value in entries]), multipliers)
    expected_hourly = probability.sum(axis=0)
    cumulative = np.rint(np.cumsum(expected_hourly)).astype(int)
    hours = np.repeat(np.arange(DAWN_HOURS), np.diff(cumulative, prepend=0))
    if not len(hours):
        return [], expected_hourly.tolist()

    # Resolve competition across hours without giving one vehicle multiple appointments.
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(in_evaluation)]))
    probabilities = probability[:, hours].T
    eligible = probabilities > 0
    costs = np.full(probabilities.shape, np.inf)
    costs[eligible] = -np.log(probabilities[eligible]) - rng.gumbel(size=eligible.sum())
    finite = costs[eligible]
    # Leave a quota unmatched if there are genuinely too few compatible vehicles.
    dummy_cost = finite.max() + (np.ptp(finite) + 1.) * len(hours)
    slots, chosen = linear_sum_assignment(np.column_stack((costs, np.full((len(hours), len(hours)), dummy_cost))))
    placed = []
    for slot, index in zip(slots, chosen):
        if index >= len(entries):
            continue
        agent_id, (station, target, minutes, weights) = entries[index]
        allowed = minutes // 60 == hours[slot]
        weights = weights[allowed]
        start = rng.choice(minutes[allowed], p=weights / weights.sum())
        placed.append(dict(vehicle_id=agent_id, station_id=station, target_soc=target, start_minute=int(start)))
    return placed, expected_hourly.tolist()


def prepare(windows_path, reference_path, output):
    archive = read_json(windows_path)
    manifest_path = Path(archive["manifest"])
    run, inputs = inputs_for_run(manifest_path)
    if output.exists() or output.resolve() == inputs["agents_file"].resolve():
        raise FileExistsError(output)
    midnight = datetime.fromisoformat(run["scientific_settings"]["simulation"]["base_date"])
    fleet = read_json(inputs["agents_file"])
    agents = {agent["id"]: agent for agent in fleet}
    excluded = set(run["decision_population"]["selected_vehicle_ids"])
    reference = read_json(reference_path)
    observed = np.array(reference["percent_by_hour"], dtype=float)
    if observed.shape != (24,) or not np.isfinite(observed).all() or (observed < 0).any() or not observed.sum():
        raise ValueError("Require an observed distribution over 24 hours")
    timers = eligible_timers(archive["windows"], agents, inputs, midnight, run["runtime"]["scs_power_kw"])
    training = dawn_prior([record for agent_id, record in timers.items() if agent_id not in excluded])
    if not excluded or not training.size:
        raise ValueError("Require distinct training and evaluation vehicles")
    counts = observed_training_starts(manifest_path.with_name("charging_events.csv"), excluded)
    multipliers = fit_dawn_odds(training, counts, observed)
    seed = run["runtime"]["seed"]

    assigned = []
    expected_starts = {}
    for in_evaluation, label in ((False, "training"), (True, "evaluation")):
        group = {agent_id: record for agent_id, record in timers.items() if (agent_id in excluded) == in_evaluation}
        placed, expected_starts[label] = place_timers(group, multipliers, seed, in_evaluation)
        assigned.extend(placed)
    for row in assigned:
        agents[row["vehicle_id"]]["schedule"]["opening_slow_charge"] = {
            field: row[field] for field in ("station_id", "target_soc", "start_minute")
        }

    record = {
        "method": "Recast feasible post-midnight options implied by the previous evening's home dwell "
                  "as preset timers for a representative repeated day. Fit hour-specific odds using only "
                  "simulator training vehicles and the WRI Nanjing hourly calibration reference. "
                  "Use cumulative rounding within the fixed training and evaluation strata so sparse "
                  "starts retain the fitted aggregate frequency, with assignments limited to eligible windows. "
                  "Preserve the prescribed starting SoC, prior ongoing-home sessions, and trip schedules.",
        "source_manifest": str(manifest_path.resolve()),
        "source_agents_sha256": digest(inputs["agents_file"]),
        "windows_sha256": digest(windows_path),
        "reference_sha256": digest(reference_path),
        "reference": reference,
        "excluded_evaluation_vehicles": len(excluded),
        "seed": seed,
        "training_vehicle_opening_options": len(training),
        "training_baseline_starts": counts.tolist(),
        "expected_additional_starts_by_stratum": expected_starts,
        "dawn_odds_multipliers": multipliers.tolist(),
        "appointments": assigned,
    }
    write_agents(fleet, inputs["agents_file"], output, {"private_opening_charge_timers": record})
    return len(assigned), sum(item["vehicle_id"] in excluded for item in assigned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assigned, selected = prepare(args.windows, args.reference, args.output)
    print(f"Prepared {assigned} opening timers, including {selected} of the fixed evaluation vehicles.")


if __name__ == "__main__":
    main()
