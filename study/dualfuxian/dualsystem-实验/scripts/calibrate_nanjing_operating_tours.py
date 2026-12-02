"""Calibrate 37-node service itineraries and the daily initial battery state."""

import argparse
from collections import defaultdict
import csv
from datetime import date, datetime, timedelta
from hashlib import file_digest
from itertools import accumulate
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from config import CONFIG
from distribution_metrics import grouped_share_errors, hourly_share_fit, matching_shares
from nanjing_foundation_evidence import compare_metered_power, load_pooled_profile
from nanjing_observed_charging import NANJING_PASSENGER_REFERENCE
from nanjing_taxi_activity import gps_tours, local_coordinates, moving_samples, network_boundary, radius_km
from prepare_nanjing_charge_inputs import ENERGY_EDGES, apply_private_target_prior, quantile_on_support, rank_scores
from retime_nanjing_taxi_demand import departure_times
from src.env.map import CityMap
from src.env.stations import FCS
from src.env.sumo_interface import SumoManager
from src.env.traci_backend import traci
from src.env.vehicle import refill_target_soc


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inputs_for_run(manifest_path, *, allow_live_full=False):
    run = read_json(manifest_path)
    policy = run["scientific_settings"]["ablation"]["baseline_mode"]
    valid_rule_run = policy == "pure_rule" and not run["recorded_replies"]
    valid_live_run = (allow_live_full and policy == "full" and run["kind"] == "live_llm"
                      and run["new_local_calls"] > 0 and not run["reused_replies"])
    if (run["status"] != "completed" or run["runtime"]["case"] != "nanjing"
            or run["runtime"]["traffic_engine"] != "sumo" or run["completed_steps"] != 1440
            or not (valid_rule_run or valid_live_run) or run["runtime"]["day_boundary"] != "reset"):
        raise ValueError("Calibration requires a complete one-day Nanjing SUMO run under the specified policy with daily reset")
    inputs = {key: Path(value["path"]) for key, value in run["inputs"].items()}
    if any(digest(path) != run["inputs"][key]["sha256"] for key, path in inputs.items()):
        raise ValueError("The source run inputs have changed")
    return run, inputs


def write_agents(agents, original, output, calibration, *, superseded=()):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(agents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checksum = digest(output)
    provenance = original.with_suffix(".preparation.json")
    metadata = read_json(provenance) if provenance.is_file() else {}
    for key in superseded:
        metadata.pop(key, None)
    metadata.update(calibration, agents_sha256=checksum)
    output.with_suffix(".preparation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    timing = original.with_name("home_start_preparation.json")
    if timing.is_file() and timing.resolve() != output.with_name(timing.name).resolve():
        prior = read_json(timing) | {"agents_sha256": checksum}
        output.with_name(timing.name).write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")


def rebuild_tour(agent, points, anchors, tree, cdf, sumo, seed):
    schedule = agent["schedule"]
    original = schedule["trips"]
    indices = np.linspace(0, len(points) - 1, len(original), dtype=int)
    candidates = tree.query(points[indices])[1]
    visits = [anchors[candidates[0]]]
    for index in candidates[1:]:
        destination = anchors[index]
        if destination.edge_id != visits[-1].edge_id:
            visits.append(destination)
    home = visits[0]
    unresolved = len(visits) == 1
    if unresolved:
        # The observed activity fits one model anchor. Use its shortest resolved round trip.
        distances = [(sumo.route_length_km(home.edge_id, place.edge_id)
                      + sumo.route_length_km(place.edge_id, home.edge_id), place.edge_id, place)
                     for place in anchors if place.edge_id != home.edge_id]
        distance, _, second = min(distances)
        if not math.isfinite(distance):
            raise ValueError(f"No local round trip for {agent['id']}")
        visits.append(second)
    if visits[-1].edge_id != home.edge_id:
        visits.append(home)
    days = [datetime.fromisoformat(trip["depart_time"]) for trip in original]
    slack = np.median([
        max(0, (datetime.fromisoformat(trip["latest_arrival_time"]) - start).total_seconds()
            - sumo.route_time_seconds(trip["origin_loc"]["edge_id"], trip["dest_loc"]["edge_id"]))
        for trip, start in zip(original, days)])
    return_seconds = sumo.route_time_seconds(visits[-2].edge_id, home.edge_id)
    starts = departure_times(home.edge_id, [v.edge_id for v in visits[1:]],
                             math.ceil((return_seconds + slack) / 60), cdf, sumo, seed, agent["id"])
    midnight = days[0].replace(hour=0, minute=0, second=0, microsecond=0)
    trips = []
    for number, (origin, destination, minute) in enumerate(zip(visits, visits[1:], starts)):
        travel = sumo.route_time_seconds(origin.edge_id, destination.edge_id)
        length = sumo.route_length_km(origin.edge_id, destination.edge_id)
        if not math.isfinite(travel + length) or length <= 0:
            raise ValueError(f"Unreachable empirical anchors for {agent['id']}")
        departure = midnight + timedelta(minutes=minute)
        arrival = departure + timedelta(seconds=math.ceil(travel + slack))
        trips.append({
            "trip_id": f"{agent['id']}_t_{number}",
            "origin_loc": origin.model_copy(update={"type": "Home" if number == 0 else "Work"}).model_dump(),
            "dest_loc": destination.model_copy(update={"type": "Home" if number == len(starts) - 1 else "Work"}).model_dump(),
            "depart_time": departure.isoformat(),
            "latest_arrival_time": arrival.isoformat(),
            "distance_km": length,
        })
    schedule["trips"] = trips
    return unresolved


def prepare_tours(manifest_path, gps, weekday, output):
    run, inputs = inputs_for_run(manifest_path)
    agents = read_json(inputs["agents_file"])
    operators = sorted((v for v in agents if v["profile"]["role_type"] == "GIG_WORKER"), key=lambda v: v["id"])
    if any(v["profile"].get("destination_charging") for v in operators):
        raise ValueError("Taxi anchor changes require reassigning destination charging access")
    boundary = network_boundary(inputs["net_file"])
    samples, _ = moving_samples(gps, boundary, weekday)
    hours = [0] * 24
    for _, minute in samples:
        hours[minute // 60] += 1
    templates = sorted(gps_tours(samples, boundary, 30), key=radius_km)
    if len(templates) < len(operators) or not min(hours):
        raise ValueError("The calibration sample needs full hourly coverage and enough taxi vehicle-days")
    positions = [(2 * index + 1) * len(templates) // (2 * len(operators)) for index in range(len(operators))]
    seed = run["runtime"]["seed"]
    random.Random(seed).shuffle(positions)
    cdf = list(accumulate(hours[minute // 60] for minute in range(1440)))
    city = CityMap(str(inputs["net_file"]), str(inputs["taz_file"]), str(inputs["type_file"]))
    anchors = list({place.edge_id: place for place in city.locations}.values())
    sumo = SumoManager(str(inputs["net_file"]), gui=False, track_distance=True)
    sumo.start()
    try:
        coordinates = [traci.simulation.convertGeo(place.x, place.y) for place in anchors]
        tree = cKDTree(local_coordinates(coordinates, boundary))
        unresolved = sum(rebuild_tour(agent, templates[index], anchors, tree, cdf, sumo, seed)
                         for agent, index in zip(operators, positions))
    finally:
        sumo.close()
    metadata = {
        "source": "https://doi.org/10.17632/v7pspdn6sh.1",
        "calibration_day": weekday.isoformat(),
        "gps_sha256": digest(gps),
        "source_manifest": str(manifest_path.resolve()),
        "vehicle_days_sampled": len(operators),
        "available_vehicle_days_with_30_active_minutes": len(templates),
        "one_anchor_templates": unresolved,
        "assigned_template_radius_quartiles_km": np.quantile([radius_km(templates[i]) for i in positions], [.25, .5, .75]).tolist(),
        "planned_distance_quartiles_km": np.quantile([sum(t["distance_km"] for t in agent["schedule"]["trips"])
                                                      for agent in operators], [.25, .5, .75]).tolist(),
        "planned_legs": sum(len(agent["schedule"]["trips"]) for agent in operators),
        "method": "Rank-stratified observed taxi working areas, mapped to reachable itinerary anchors. Departure weights come from the training-day taxi activity.",
    }
    write_agents(agents, inputs["agents_file"], output, {"operating_tour_calibration": metadata})
    print(json.dumps(metadata, indent=2))


def assign_operating_reserves(agents, reference_path, seed):
    reference = read_json(reference_path)
    percentages = reference["fast_charge_percent_by_bin"]
    if len(percentages) != 10 or any(not math.isfinite(p) or p < 0 for p in percentages) or not sum(percentages):
        raise ValueError("Expected ten nonnegative operating charge SoC weights")
    bins = [(i / 10, (i + 1) / 10, weight) for i, weight in enumerate(percentages)]
    operators = sorted((row for row in agents if row["profile"]["role_type"] == "GIG_WORKER"),
                       key=lambda row: row["id"])
    if not operators:
        raise ValueError("The fleet does not contain operating EVs")
    scores = rank_scores(len(operators), seed, "GIG_WORKER", "operating_reserve")
    assigned = []
    for row, score in zip(operators, scores):
        cycle = row["schedule"]["recharge_cycle"]
        span = cycle["top_soc"] - cycle["reserve_soc"]
        reserve = quantile_on_support(bins, score, 0, 1)
        cycle.update(reserve_soc=reserve, top_soc=min(1.0, reserve + span))
        assigned.append(reserve)
    return {
        "reference": reference,
        "reference_sha256": digest(reference_path),
        "method": "Use the published national vehicle-level fast-charge SoC distribution as a prior "
                  "for heterogeneous operating reserves. The controller forecasts depletion to the next "
                  "charging opportunity and must find a feasible itinerary window.",
        "vehicle_count": len(assigned),
        "reserve_soc_q25_q50_q75": np.quantile(assigned, [.25, .5, .75]).tolist(),
    }


def initial_commute_requirements(agents, network, stations):
    """Return SoC floors for an ordinary first trip and access to charging on arrival."""
    station_elements = list(ET.parse(stations).getroot())
    fast_edges = [station.attrib["edge"] for station in station_elements
                  if station.tag == "fcs" and int(station.get("slots", 0)) > 0]
    slow_edges = {station.attrib["name"]: station.attrib["edge"] for station in station_elements
                  if station.tag == "scs" and int(station.get("slots", 0)) > 0}
    road = SumoManager(str(network), gui=False, track_distance=True)
    road.start()
    try:
        requirements = {}
        for row in agents:
            profile = row["profile"]
            if profile["role_type"] != "COMMUTER":
                continue
            schedule = row["schedule"]
            trip = schedule["trips"][0]
            origin, destination = (trip[key]["edge_id"] for key in ("origin_loc", "dest_loc"))
            available = {slow_edges.get(station) for station in profile.get("destination_charging", ())}
            recovery = (0.0 if destination in available else
                        min((road.route_length_km(destination, fast) for fast in fast_edges), default=math.inf))
            distance = road.route_length_km(origin, destination) + recovery
            battery = profile["vehicle"]["capacity_kwh"]
            required = (schedule["recharge_cycle"]["reserve_soc"]
                        + distance * CONFIG.vehicle.driving_kwh_per_100km / (100 * battery))
            if not math.isfinite(required) or required > 1:
                raise ValueError(f"First commute and charging access exceed battery capacity for {row['id']}")
            requirements[row["id"]] = required
    finally:
        road.close()
    return requirements


def assign_daily_initial_soc(agents, seed, commute_requirements=None):
    """Preset each vehicle's phase in its calibrated recharge cycle."""
    cohorts = defaultdict(list)
    for row in sorted(agents, key=lambda agent: agent["id"]):
        profile = row["profile"]
        access = "destination" if profile.get("destination_charging") else "public"
        cohorts[profile["role_type"], access].append(row)

    details = {}
    for (role, access), rows in cohorts.items():
        ranks = rank_scores(len(rows), seed, role, f"start_soc_phase_{access}")
        values = []
        for row, phase in zip(rows, ranks):
            schedule = row["schedule"]
            cycle = schedule["recharge_cycle"]
            lower = max(cycle["reserve_soc"], (commute_requirements or {}).get(row["id"], 0.0))
            target = row["profile"].get("destination_charge_target_soc") if access == "destination" else None
            upper = max(lower, cycle["top_soc"] if target is None else target)
            schedule["initial_soc"] = lower + phase * (upper - lower)
            values.append(schedule["initial_soc"])
        details[f"{role}:{access}"] = {
            "vehicles": len(rows),
            "initial_soc_q25_q50_q75": np.quantile(values, [.25, .5, .75]).tolist(),
        }
    return {"method": "Preset stratified phases between each vehicle's calibrated reserve and recharge target, "
                      "fixed across repeated days and matched policies.",
            "seed": seed, "cohorts": details}


def read_completed_operating_charges(event_file, operating):
    with event_file.open(encoding="utf-8-sig", newline="") as stream:
        sessions = [row for row in csv.DictReader(stream)
                    if row["ID"] in operating and row["Station_Type"] == "FCS" and row["First_Positive_Power"]
                    and row["Session_End_Status"] == "completed" and float(row["Duration_Min"]) > 0]
    if not sessions:
        raise ValueError("Operating charging calibration requires completed fast-charge sessions")
    return sessions


def fit_operating_charge_rate(agents, event_file, *, refill_calibration=None, arrival_shift=None):
    operating = {a["id"]: a["profile"]["vehicle"] for a in agents if a["profile"]["role_type"] == "GIG_WORKER"}
    sessions = read_completed_operating_charges(event_file, operating)

    # Approximate the duration at a different charge rate while retaining each session's taper and energy span.
    prior_rates = {key: car["max_charge_power_kw"] / car["capacity_kwh"] for key, car in operating.items()}
    if refill_calibration is None:
        equivalent_minutes = np.array([float(row["Duration_Min"]) * prior_rates[row["ID"]] for row in sessions])
    else:
        station = FCS("reference", "reference", "reference", 1, [(0, 0.)])
        unit_rate = SimpleNamespace(capacity=1.0, max_charge_power_kw=1.0)
        equivalent_minutes = []
        for row in sessions:
            entry = max(0.0, float(row["Entry_SoC"]) + (arrival_shift or {}).get(row["ID"], 0.0))
            minimum = refill_calibration["minimum_refill_kwh"] / operating[row["ID"]]["capacity_kwh"]
            target = refill_target_soc(refill_calibration["top_soc"], entry, refill_calibration["reference_soc"],
                                       refill_calibration["drawdown_gain"], minimum)
            if entry < target:
                equivalent_minutes.append(station.estimate_charge_minutes(unit_rate, entry, target))
        equivalent_minutes = np.asarray(equivalent_minutes)
        if not equivalent_minutes.size:
            raise ValueError("No positive-energy operating charge can be projected")
    observed = np.array([*NANJING_PASSENGER_REFERENCE["duration_counts"], 0], dtype=float)
    observed /= observed.sum()
    breakpoints = np.unique(np.concatenate([equivalent_minutes / cutoff for cutoff in (20, 90, 120)]))
    central_rate = float(np.median(list(prior_rates.values())))
    candidates = np.r_[central_rate, (breakpoints[:-1] + breakpoints[1:]) / 2]

    def counts(rate):
        minutes = equivalent_minutes / rate
        return np.array([(minutes < 20).sum(), ((20 <= minutes) & (minutes <= 90)).sum(),
                         ((90 < minutes) & (minutes <= 120)).sum(), (minutes > 120).sum()])

    # Penalize mass beyond the published screen so slower charging cannot improve the objective by exclusion.
    rate = float(min(candidates, key=lambda value: (
        np.abs(counts(value) / len(equivalent_minutes) - observed).mean(), abs(value - central_rate))))
    for car in operating.values():
        car["max_charge_power_kw"] = round(rate * car["capacity_kwh"], 3)
    return {"reference": NANJING_PASSENGER_REFERENCE["source"], "reference_table": 8,
            "method": "Fit a common battery-normalized fast-charge acceptance rate to the published "
                      "duration bands, with a penalty for sessions beyond the reference screen.",
            "charge_rate_per_hour": rate, "calibration_sessions": len(equivalent_minutes),
            "predicted_counts_including_over_120_minutes": counts(rate).tolist()}


def private_start_correction(counts, reference):
    shares = matching_shares(counts, reference["percent_by_hour"])
    if shares is None or len(counts) != 24:
        raise ValueError("Private charging calibration requires complete daily profiles with sessions")
    observed_counts = counts.sum() * shares[1] / 100
    return np.sqrt((observed_counts + .5) / (counts + .5))


def smooth_daily_profile(values):
    values = np.asarray(values)
    return (np.roll(values, 1) + 2 * values + np.roll(values, -1)) / 4


def fit_nanjing_charging(agents, original, evidence_path):
    evidence = read_json(evidence_path)
    run, = evidence["runs"]
    manifest_path = Path(run["manifest"])
    _, inputs = inputs_for_run(manifest_path)
    if digest(original) != digest(inputs["agents_file"]):
        raise ValueError("The calibration workday must use the supplied base agents")
    reference = evidence["private_charge_start_reference"]
    counts = np.array(run["private_charge_start_time"]["simulated_counts_by_hour"])
    # One damped observed-to-simulated update accounts for hours with few eligible parking windows.
    correction = private_start_correction(counts, reference)
    adjusted = np.asarray(reference["percent_by_hour"]) * correction
    weights = (100 * adjusted / adjusted.sum()).tolist()
    for row in agents:
        profile = row["profile"]
        for field in ("destination_charge_start_weights", "public_charge_start_weights"):
            if profile["role_type"] == "COMMUTER" and profile.get(field):
                profile[field] = weights
    return {
        "source_calibration_manifest": str(manifest_path.resolve()),
        "private_start_calibration": {
            "reference": reference, "source_counts": counts.tolist(), "damped_ratio_by_hour": correction.tolist(),
            "method": "Adjust empirical start weights by the square root of the smoothed observed-to-simulated ratio. "
                      "Actual starts remain conditional on energy need, feasible parking and a compatible connector.",
        },
        "operating_charge_rate_calibration": fit_operating_charge_rate(agents, manifest_path.parent / "charging_events.csv"),
        "validation_reference": "The private start time, end SoC and operating fast-charge duration distributions "
                                "are calibration targets when their preparation fields are present.",
    }


def prepare_soc(agents_file, output, seed, reserve_reference=None, private_public_target_reference=None,
                *, network=None, stations=None, private_session_target_reference=None, charging_calibration=None):
    agents = read_json(agents_file)
    preparation = {}
    if reserve_reference:
        preparation["operating_reserve_calibration"] = assign_operating_reserves(agents, reserve_reference, seed)
    if private_public_target_reference:
        preparation["private_public_target_prior"] = apply_private_target_prior(
            agents, private_public_target_reference, seed, public=True)
    if private_session_target_reference:
        preparation["private_public_target_prior"] = apply_private_target_prior(
            agents, private_session_target_reference, seed, public=True, event_weighted=True)
        preparation["destination_target_prior"] = apply_private_target_prior(
            agents, private_session_target_reference, seed, event_weighted=True)
    if charging_calibration:
        preparation.update(fit_nanjing_charging(agents, agents_file, charging_calibration))
    if (network is None) != (stations is None):
        raise ValueError("The first-commute SoC floor requires both the network and stations")
    floors = initial_commute_requirements(agents, network, stations) if network is not None else None
    record = assign_daily_initial_soc(agents, seed, floors)
    if floors:
        record["first_commute_soc_floor"] = {
            "method": "From the normal starting location, cover the first scheduled trip, "
                      "access to the next compatible charger, and the cycling reserve.",
            "vehicles": len(floors),
            "network_sha256": digest(network),
            "stations_sha256": digest(stations),
            "min_median_max": np.quantile(list(floors.values()), [0, .5, 1]).tolist(),
        }
    preparation["initial_soc_calibration"] = record
    write_agents(agents, agents_file, output, preparation, superseded=("private_initial_charge_phases",))
    print(json.dumps(record, indent=2))


def fit_operating_refill(agents, event_file, arrival_reference, end_reference, *, preserve_interrupted=False):
    operating = {a["id"]: a for a in agents if a["profile"]["role_type"] == "GIG_WORKER"}
    sessions = read_completed_operating_charges(event_file, operating)
    soc = np.array([float(row["Entry_SoC"]) for row in sessions])
    capacity = np.array([operating[row["ID"]]["profile"]["vehicle"]["capacity_kwh"] for row in sessions])
    _, vehicle_index, sessions_per_vehicle = np.unique([row["ID"] for row in sessions], return_inverse=True,
                                                      return_counts=True)
    weights = 1.0 / sessions_per_vehicle[vehicle_index]
    end_mean = end_reference["mean_end_soc"]
    edges = np.array(arrival_reference["bin_edges_soc"])
    reference_soc = np.average((edges[:-1] + edges[1:]) / 2, weights=arrival_reference["fast_charge_percent_by_bin"])

    # The public tables publish whole bins. Retain the last bin intersecting the calibration fleet's headroom.
    maximum_kwh = float(np.max(capacity * (1.0 - soc)))
    support_index = min(len(ENERGY_EDGES) - 1, int(np.searchsorted(ENERGY_EDGES[1:], maximum_kwh)) + 1)
    energy_counts = NANJING_PASSENGER_REFERENCE["energy_counts"]
    reference_counts = np.array(energy_counts[:support_index])
    reference_shares = reference_counts / reference_counts.sum()
    min_refill = ENERGY_EDGES[1]
    # The smallest published band contains less than 0.4% of the orders. A routine stop
    # seeks at least the lower edge of the next band, capped by actual battery room.
    session_floor = np.minimum(1.0, soc + min_refill / capacity)
    minimum_top = max(row["schedule"]["recharge_cycle"]["reserve_soc"] for row in operating.values()) + 1e-9
    if preserve_interrupted:
        observed_exit = np.array([float(row["Exit_SoC"]) for row in sessions])
        reached = np.array([bool(row["Requested_Target_SoC"]) and end + .00005 >= float(row["Requested_Target_SoC"])
                            for row, end in zip(sessions, observed_exit)])
        fast = FCS("reference", "reference", "reference", 1, [(0, 0.)])
        charge_specs = [SimpleNamespace(capacity=cap, max_charge_power_kw=operating[row["ID"]]["profile"]["vehicle"]["max_charge_power_kw"])
                        for row, cap in zip(sessions, capacity)]
        measured_duration = np.array([float(row["Duration_Min"]) for row in sessions])
        reference_duration = np.array([*NANJING_PASSENGER_REFERENCE["duration_counts"], 0], dtype=float)
        reference_duration /= reference_duration.sum()
        original_minutes = np.array([fast.estimate_charge_minutes(car, entry, end)
                                     for car, entry, end in zip(charge_specs, soc, observed_exit)])

    def projected_exits(top, gain):
        preferred = np.clip(top + gain * (reference_soc - soc), session_floor, 1.0)
        return np.where(reached, preferred, observed_exit) if preserve_interrupted else preferred

    def fit_depth(gain):
        low, high = minimum_top, 1.0
        for _ in range(25):
            center = (high + low) / 2
            projected = projected_exits(center, gain)
            if np.average(projected, weights=weights) < end_mean:
                low = center
            else:
                high = center
        center = (high + low) / 2
        projected = projected_exits(center, gain)
        kwh = np.round((projected - soc) * capacity, 6)
        counts = np.histogram(kwh[kwh > 0], bins=ENERGY_EDGES)[0]
        supported = counts[:support_index]
        error = float(np.mean(np.abs(supported / supported.sum() - reference_shares))) if supported.any() else math.inf
        duration_error = 0.0
        duration_counts = None
        if preserve_interrupted:
            forecast_minutes = np.array([fast.estimate_charge_minutes(car, entry, end)
                                         for car, entry, end in zip(charge_specs, soc, projected)])
            duration = measured_duration + forecast_minutes - original_minutes
            duration_counts = np.array([(duration < 20).sum(), ((20 <= duration) & (duration <= 90)).sum(),
                                        ((90 < duration) & (duration <= 120)).sum(), (duration > 120).sum()])
            duration_error = float(np.abs(duration_counts / len(sessions) - reference_duration).mean())
        return (error + duration_error, error, gain, center, counts.tolist(),
                float(np.average(projected, weights=weights)),
                duration_counts.tolist() if duration_counts is not None else None)

    _, error, gain, top_soc, predicted_counts, mean, predicted_durations = min(
        fit_depth(gain) for gain in np.linspace(0., 1., 21))
    calibration = {
        "reference": end_reference, "energy_reference": NANJING_PASSENGER_REFERENCE["source"],
        "energy_reference_table": 9, "method": "Fit a common response to arriving battery discharge. "
        "Use the mean charge-end SoC as the level prior and fit the response on the intersecting energy bins only.",
        "top_soc": float(top_soc), "reference_soc": float(reference_soc), "drawdown_gain": float(gain),
        "minimum_refill_kwh": min_refill,
        "calibration_sessions": len(sessions), "maximum_session_headroom_kwh": maximum_kwh,
        "support_upper_kwh": ENERGY_EDGES[support_index], "predicted_counts": predicted_counts,
        "predicted_support_mae_pp": 100 * error,
    }
    if preserve_interrupted:
        calibration.update(
            projected_mean_exit_soc=mean, interrupted_sessions=int((~reached).sum()),
            predicted_duration_counts_including_over_120_minutes=predicted_durations,
            method="Project revised targets only for sessions that reached their previous target. "
                   "Retain measured departures for interrupted sessions. Set the target level using the published "
                   "mean and choose the response by the sum of energy and duration share errors on published bins.",
        )
    return calibration


def prepare_operating_refill(manifest, references_path, output):
    _, inputs = inputs_for_run(manifest, allow_live_full=True)
    original = inputs["agents_file"]
    agents = read_json(original)
    references = read_json(references_path)
    fitted = fit_operating_refill(
        agents, manifest.parent / "charging_events.csv", references["taxi_arrival_soc"],
        references["taxi_departure_soc"], preserve_interrupted=True,
    )
    for agent in agents:
        if agent["profile"]["role_type"] == "GIG_WORKER":
            cycle = agent["schedule"]["recharge_cycle"]
            cycle.update(top_soc=fitted["top_soc"], refill_drawdown_gain=fitted["drawdown_gain"],
                         refill_reference_soc=fitted["reference_soc"], minimum_refill_kwh=fitted["minimum_refill_kwh"])
            cycle.pop("preferred_refill_kwh", None)
    write_agents(agents, original, output, {
        "operating_recharge_target": fitted | {"source_manifest": str(manifest.resolve()),
                                              "source_agents_sha256": digest(original)},
    })
    print(json.dumps(fitted, indent=2))


def operating_fast_charge_timing(pooled_load_path):
    reference = load_pooled_profile(pooled_load_path, power_levels=(3,))
    recorded = np.array(reference["by_role_hourly_kw"]["GIG_WORKER"])
    return {"reference": reference, "charge_slot_weights": (recorded / recorded.sum()).tolist(),
            "method": "Weight feasible public recharge windows by the published taxi P3 workday energy "
                      "profile (>20 kW) and the applicable tariff."}


def prepare_fast_timing(agents_file, pooled_load_path, output):
    agents = read_json(agents_file)
    timing = operating_fast_charge_timing(pooled_load_path)
    for agent in agents:
        if agent["profile"]["role_type"] == "GIG_WORKER":
            agent["profile"]["public_charge_start_weights"] = timing["charge_slot_weights"]
    write_agents(agents, agents_file, output, {
        "operating_public_charge_timing": timing | {"source_agents_sha256": digest(agents_file)},
    })


def prepare_charging(evidence_path, pooled_load_path, observed_references, output, *, shared_residential=0.0,
                     private_start_fit=None):
    if not 0.0 <= shared_residential <= 1.0:
        raise ValueError("Shared residential participation must be between zero and one")
    """Use measured timing and charge depth within the existing fleet's physical limits."""
    run, = read_json(evidence_path)["runs"]
    manifest = Path(run["manifest"])
    _, inputs = inputs_for_run(manifest)
    agents = read_json(inputs["agents_file"])
    stations = ET.parse(inputs["station_file"]).getroot()
    home_by_edge = defaultdict(set)
    for station in stations.findall("scs"):
        if station.get("zone_type") == "Home" and int(station.get("slots", 0)) > 0:
            home_by_edge[station.attrib["edge"]].add(station.attrib["name"])
    home_connectors = set().union(*home_by_edge.values())

    references = read_json(observed_references)
    end_reference = references["taxi_departure_soc"]
    if not 0 < end_reference["mean_end_soc"] <= 1:
        raise ValueError("The operating charge-end target must be a valid SoC")
    timing_reference = load_pooled_profile(pooled_load_path)
    fast_timing = operating_fast_charge_timing(pooled_load_path)
    session_log = manifest.parent / "charging_events.csv"
    refill = fit_operating_refill(agents, session_log, references["taxi_arrival_soc"], end_reference)

    eligible = []
    for agent in agents:
        profile, trips = agent["profile"], agent["schedule"]["trips"]
        if (profile["role_type"] == "COMMUTER" and trips
                and not home_connectors.intersection(profile.get("destination_charging", ()))):
            home = trips[0]["origin_loc"]
            if home["type"] == "Home" and home["edge_id"] in home_by_edge:
                eligible.append(agent["id"])
    rng = random.Random(f"shared-residential:{run['seed']}")
    shared_ids = set(rng.sample(sorted(eligible), round(shared_residential * len(eligible))))
    timing_adjustment = None
    if private_start_fit is not None:
        fit_evidence = read_json(private_start_fit)
        fit_run, = fit_evidence["runs"]
        fit_manifest = Path(fit_run["manifest"])
        fit_metadata, _ = inputs_for_run(fit_manifest)
        counts = np.array(fit_run["private_charge_start_time"]["simulated_counts_by_hour"])
        start_reference = fit_evidence["private_charge_start_reference"]["percent_by_hour"]
        # One-day empty bins often reflect availability rather than a driver preference.
        # Update the feasible-window prior using adjacent hours and both charging observables.
        count_correction = private_start_correction(smooth_daily_profile(counts),
                                                   {"percent_by_hour": smooth_daily_profile(start_reference)})
        metered = compare_metered_power(fit_manifest.parent, fit_metadata, timing_reference,
                                        fit_run["metered_charging"]["energy_kwh"])
        simulated_kwh = smooth_daily_profile(metered["hourly_simulated_kwh_by_role"]["COMMUTER"])
        reference_kwh = smooth_daily_profile(timing_reference["by_role_hourly_kw"]["COMMUTER"])
        simulated_share, expected_share = matching_shares(simulated_kwh, reference_kwh)
        load_correction = np.sqrt((expected_share + .5) / (simulated_share + .5))
        timing_adjustment = np.sqrt(count_correction * load_correction)
    for agent in agents:
        profile = agent["profile"]
        if profile["role_type"] == "GIG_WORKER":
            recharge = agent["schedule"]["recharge_cycle"]
            recharge.update(top_soc=refill["top_soc"], refill_drawdown_gain=refill["drawdown_gain"],
                            refill_reference_soc=refill["reference_soc"], minimum_refill_kwh=refill["minimum_refill_kwh"])
            recharge.pop("preferred_refill_kwh", None)
            profile["public_charge_start_weights"] = fast_timing["charge_slot_weights"]
        else:
            allowed = set(profile.get("destination_charging", ()))
            if agent["id"] in shared_ids:
                home_edge = agent["schedule"]["trips"][0]["origin_loc"]["edge_id"]
                allowed.update(home_by_edge[home_edge])
                profile["destination_charging"] = sorted(allowed)
                profile["shared_home_charging"] = True
                # A new connector changes the feasible windows, while the driver's calibrated
                # private charging preferences come along when destination charging is enabled.
                if not profile.get("destination_charge_start_weights"):
                    profile["destination_charge_start_weights"] = profile.get("public_charge_start_weights")
                if profile.get("destination_charge_target_soc") is None:
                    profile["destination_charge_target_soc"] = agent["schedule"]["recharge_cycle"]["top_soc"]
            if home_connectors & allowed:
                profile["prefer_home_charging"] = True
            if timing_adjustment is not None:
                for field in ("destination_charge_start_weights", "public_charge_start_weights"):
                    if profile.get(field):
                        adjusted = np.array(profile[field]) * timing_adjustment
                        profile[field] = (100 * adjusted / adjusted.sum()).tolist()

    rate_fit = fit_operating_charge_rate(agents, session_log, refill_calibration=refill)
    calibration = {
        "charging_calibration_manifest": str(manifest.resolve()),
        "home_charge_forecast": "Forecast the next round trip for commuters with a connector at home. "
                                "Allow advance charging only for a projected deficit in an available parking window.",
        "operating_public_charge_timing": fast_timing,
        "operating_recharge_target": refill,
        "operating_charge_rate_calibration": rate_fit,
    }
    if shared_residential:
        calibration["shared_residential_access"] = {
            "additional_commuters_with_connector_access": len(shared_ids),
            "commuters_eligible_for_shared_access": len(eligible),
            "share_of_eligible_commuters": shared_residential,
            "method": "Allow use of existing shared residential connectors on the home edge, subject to actual slot capacity.",
            "comparison": {"source": "https://doi.org/10.46830/wrirpt.19.00061", "figure": 16,
                           "year": 2018, "nanjing_private_slow_session_share": 0.819},
        }
    if timing_adjustment is not None:
        calibration["private_start_calibration"] = {
            "reference": fit_evidence["private_charge_start_reference"], "source_manifest": fit_run["manifest"],
            "source_counts": counts.tolist(), "damped_ratio_by_hour": timing_adjustment.tolist(),
            "charging_energy_reference": timing_reference,
            "method": "Update the feasible-window timing prior with the geometric mean of the damped private start "
                      "and private electricity ratios, each smoothed over adjacent hours. Plot values remain unsmoothed.",
        }
    write_agents(agents, inputs["agents_file"], output, calibration,
                 superseded=("operating_recharge_source", "operating_recharge_scope"))
    print(json.dumps(rate_fit, indent=2))


def refine_charging(evidence_path, figure_data, output, *, minimum_load_r):
    evidence = read_json(evidence_path)
    run, = evidence["runs"]
    data = read_json(figure_data)
    manifest = Path(run["manifest"])
    if data["simulation_manifest"] != run["manifest"]:
        raise ValueError("Refinement requires metering and sessions from the same workday")
    manifest_data, inputs = inputs_for_run(manifest)
    agents = read_json(inputs["agents_file"])
    by_id = {agent["id"]: agent for agent in agents}
    event_file = manifest.parent / "charging_events.csv"
    with event_file.open(encoding="utf-8-sig", newline="") as stream:
        events = list(csv.DictReader(stream))
    home = {node.attrib["name"] for node in ET.parse(inputs["station_file"]).getroot().findall("scs")
            if node.get("zone_type") == "Home"}
    private = [row for row in events if row["Role"] == "COMMUTER" and row["First_Positive_Power"]
               and float(row["Energy_kWh"]) > 0 and (row["Session_End_Status"] == "completed"
                   or (row["Requested_Target_SoC"] and float(row["Exit_SoC"]) + .00005 >= float(row["Requested_Target_SoC"])))]
    end_reference = evidence["private_charge_end_reference"]["percent_by_bin"]
    energy_reference = data["hourly_charging_energy_reference"]["percent_by_hour"]

    def minute(time):
        stamp = datetime.fromisoformat(time)
        return stamp.hour * 60 + stamp.minute

    def project_home_target(factor):
        soc = []
        extra = np.zeros(1440)
        for row in private:
            end = float(row["Exit_SoC"])
            if row["Station_ID"] in home and row.get("Started_Before_Window", "0") == "0":
                vehicle = by_id[row["ID"]]["profile"]["vehicle"]
                capacity = vehicle["capacity_kwh"]
                power = min(manifest_data["runtime"]["scs_power_kw"], vehicle["max_slow_power_kw"])
                start = minute(row["First_Positive_Power"]) + int(row["Positive_Power_Min"])
                stop = minute(row["Disconnected_At"]) if row["Disconnected_At"] else 1440
                room = min((1 - factor) * (1 - end) * capacity, max(0, stop - start) * power / 60)
                end += room / capacity
                steps = int(room * 60 / power)
                extra[start:start + steps] += power / 60
                if start + steps < stop:
                    extra[start + steps] += room - steps * power / 60
            soc.append(end)
        predicted_energy = np.array(data["hourly_combined_charging_kwh"]) + extra.reshape(24, 60).sum(axis=1)
        fit = hourly_share_fit(predicted_energy, energy_reference)
        counts = np.histogram(soc, bins=np.arange(11) / 10)[0]
        return factor, fit["pearson_r"], grouped_share_errors(counts, end_reference)["mean_abs_share_error_pp"]

    possibilities = [project_home_target(float(factor)) for factor in np.linspace(.5, 1., 11)]
    feasible = [item for item in possibilities if item[1] > minimum_load_r]
    if not feasible:
        raise ValueError("No home target projection satisfies the charging-load correlation requested for refinement")
    factor, projected_r, projected_g = min(feasible, key=lambda item: (item[2], -item[1]))
    for agent in agents:
        profile = agent["profile"]
        if profile["role_type"] != "COMMUTER" or not home.intersection(profile.get("destination_charging", ())):
            continue
        current = profile["destination_charge_target_soc"]
        profile["overnight_charge_target_soc"] = 1. - factor * (1. - current)

    operating = {agent["id"]: agent for agent in agents if agent["profile"]["role_type"] == "GIG_WORKER"}
    samples = defaultdict(list)
    for row in read_completed_operating_charges(event_file, operating):
        samples[row["ID"]].append(float(row["Entry_SoC"]))
    arrivals = np.array([np.mean(values) for values in samples.values()])
    reserves = np.array([operating[key]["schedule"]["recharge_cycle"]["reserve_soc"] for key in samples])
    median, tail = np.quantile(arrivals, [.5, .9])
    anchor = float(np.median(reserves))
    observed = data["national_taxi_arrival_reference"]
    observed_mass = np.cumsum(observed["fast_charge_percent_by_bin"])
    reference_tail = float(np.interp(.9, np.r_[0., observed_mass / observed_mass[-1]], observed["bin_edges_soc"]))
    shrink = float(np.clip((reference_tail - median) / (tail - median), 0., 1.)) if tail > median else 1.
    slope = float(np.cov(reserves, arrivals, ddof=0)[0, 1] / np.var(reserves)) if np.var(reserves) else 0.
    shifts = {}
    for key, agent in operating.items():
        cycle = agent["schedule"]["recharge_cycle"]
        reserve = cycle["reserve_soc"]
        change = (shrink - 1.) * max(0., reserve - anchor)
        cycle["reserve_soc"] = reserve + change
        shifts[key] = max(0., slope) * change
    metadata = read_json(inputs["agents_file"].with_suffix(".preparation.json"))
    refill = metadata["operating_recharge_target"]
    rate = fit_operating_charge_rate(agents, event_file, refill_calibration=refill, arrival_shift=shifts)
    calibration = {
        "residential_charge_target_refinement": {
            "source_manifest": str(manifest.resolve()), "remaining_soc_gap_factor": factor,
            "predicted_load_r": projected_r, "predicted_end_soc_mae_pp": projected_g,
            "method": "Fit the long residential stop separately from short public top-ups. Preserve opening "
                      "occupancy and residual charge targets, station dwell, and metered power limits.",
        },
        "operating_reserve_refinement": {
            "source_manifest": str(manifest.resolve()), "reserve_anchor": anchor, "upper_tail_factor": shrink,
            "observed_q90": reference_tail, "source_simulated_q90": float(tail), "reserve_response_slope": slope,
        },
        "operating_charge_rate_calibration": rate,
    }
    write_agents(agents, inputs["agents_file"], output, calibration)
    print(json.dumps(calibration, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    tours = modes.add_parser("tours")
    tours.add_argument("--gps", type=Path, required=True)
    tours.add_argument("--date", type=date.fromisoformat, required=True)
    tours.add_argument("--manifest", type=Path, required=True)
    soc = modes.add_parser("soc")
    soc.add_argument("--agents", type=Path, required=True)
    soc.add_argument("--seed", type=int, default=42)
    soc.add_argument("--operating-reserve-reference", type=Path)
    soc.add_argument("--private-public-target-reference", type=Path)
    soc.add_argument("--private-session-target-reference", type=Path)
    soc.add_argument("--calibrate-charging-from", type=Path, help="Evidence from the base Nanjing workday for local charging calibration")
    soc.add_argument("--network", type=Path)
    soc.add_argument("--stations", type=Path)
    charging = modes.add_parser("charging")
    charging.add_argument("--evidence", type=Path, required=True)
    charging.add_argument("--pooled-load-reference", type=Path, required=True)
    charging.add_argument("--observed-references", type=Path, required=True)
    charging.add_argument("--shared-residential", type=float, nargs="?", const=1.0, default=0.0,
                          help="Share of eligible households without dedicated connectors using shared residential chargers")
    charging.add_argument("--private-start-fit", type=Path,
                          help="Workday evidence for a damped timing update after expanding charging access")
    revise = modes.add_parser("refine-charging")
    revise.add_argument("--evidence", type=Path, required=True)
    revise.add_argument("--figure-data", type=Path, required=True)
    revise.add_argument("--minimum-load-r", type=float, required=True)
    fast_timing = modes.add_parser("fast-charge-timing", help="Update only the operating public fast-charge prior")
    fast_timing.add_argument("--agents", type=Path, required=True)
    fast_timing.add_argument("--pooled-load-reference", type=Path, required=True)
    refill = modes.add_parser("refine-operating-refill", help="Refit only the operating fast-charge targets")
    refill.add_argument("--manifest", type=Path, required=True)
    refill.add_argument("--observed-references", type=Path, required=True)
    for mode in (tours, soc, charging, revise, fast_timing, refill):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "tours":
        prepare_tours(args.manifest, args.gps, args.date, args.output)
    elif args.mode == "charging":
        prepare_charging(args.evidence, args.pooled_load_reference, args.observed_references, args.output,
                         shared_residential=args.shared_residential, private_start_fit=args.private_start_fit)
    elif args.mode == "refine-charging":
        refine_charging(args.evidence, args.figure_data, args.output, minimum_load_r=args.minimum_load_r)
    elif args.mode == "fast-charge-timing":
        prepare_fast_timing(args.agents, args.pooled_load_reference, args.output)
    elif args.mode == "refine-operating-refill":
        prepare_operating_refill(args.manifest, args.observed_references, args.output)
    else:
        prepare_soc(args.agents, args.output, args.seed, args.operating_reserve_reference,
                    args.private_public_target_reference, network=args.network, stations=args.stations,
                    private_session_target_reference=args.private_session_target_reference,
                    charging_calibration=args.calibrate_charging_from)


if __name__ == "__main__":
    main()
