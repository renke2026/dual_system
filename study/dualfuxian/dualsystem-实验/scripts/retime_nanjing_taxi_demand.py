"""Apply a local taxi activity curve to existing, feasible 37-node itineraries."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from hashlib import file_digest
from itertools import accumulate
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nanjing_taxi_activity import SOURCE, activity, moving_samples, network_boundary
from prepare_sumo_traffic import fit_tour_times, hhmm
from src.env.sumo_interface import SumoManager


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def departure_times(home, stops, return_budget_min, cdf, sumo, seed, vehicle_id):
    latest_start = 24 * 60 - 1 - return_budget_min
    if latest_start < 0:
        raise ValueError(f"{vehicle_id}: the return journey exceeds a full day")
    rng = random.Random(f"nanjing-taxi-departures:{seed}:{vehicle_id}")
    mass = cdf[latest_start]
    times = [
        bisect_left(cdf, (i + rng.random()) * mass / len(stops), hi=latest_start + 1)
        for i in range(len(stops))
    ]
    return fit_tour_times(times, stops, home, latest_start, sumo)


def driver_activity_windows(npcs, agents, gps, weekday, net, sumo):
    samples, _ = moving_samples(gps, network_boundary(net), weekday)
    by_driver = defaultdict(list)
    for vehicle, minute in samples:
        by_driver[vehicle].append(minute)
    observed = sorted((sorted(minutes) for minutes in by_driver.values() if len(minutes) >= 30),
                      key=lambda minutes: (len(minutes), minutes))
    simulated = []
    for row in npcs:
        if row["role_type"] == "GIG_WORKER":
            stops = [row["initial_edge_id"], *(leg["destination_edge"] for leg in row["planned_trips"])]
            distance = math.fsum(sumo.route_length_km(a, b) for a, b in zip(stops, stops[1:]))
            simulated.append((distance, row["id"]))
    for row in agents:
        if row["profile"]["role_type"] == "GIG_WORKER":
            simulated.append((math.fsum(t["distance_km"] for t in row["schedule"]["trips"]), row["id"]))
    if not simulated or len(observed) < len(simulated):
        raise ValueError("Insufficient measured taxi days for the operating cohort")
    # Rank-match active minutes to mileage so long tours inherit longer activity windows.
    return {vehicle: observed[(2 * rank + 1) * len(observed) // (2 * len(simulated))]
            for rank, (_, vehicle) in enumerate(sorted(simulated))}


def sample_driver_departures(minutes, home, stops, return_budget_min, sumo, seed, vehicle_id):
    rng = random.Random(f"nanjing-driver-day:{seed}:{vehicle_id}")
    latest_last_start = 24 * 60 - 1 - return_budget_min
    travel_to_last_origin = sum(max(1, math.ceil(sumo.route_time_seconds(origin, destination) / 60))
                                for origin, destination in zip([home, *stops[:-1]], stops[:-1]))
    latest_first = latest_last_start - travel_to_last_origin
    if latest_first < 0:
        raise ValueError(f"{vehicle_id}: the observed tour exceeds the service day")
    sample = [minutes[int((i + rng.random()) * len(minutes) / len(stops))] for i in range(len(stops))]
    sample[0] = min(sample[0], latest_first)
    return fit_tour_times(sample, stops, home, latest_last_start, sumo)


def retime(npcs, agents, counts, sumo, seed, driver_windows=None):
    if len(counts) != 24 or not all(math.isfinite(n) and n > 0 for n in counts):
        raise ValueError("A local 24-hour taxi activity curve is required")
    cdf = list(accumulate(counts[minute // 60] for minute in range(24 * 60)))
    assigned = {"background": Counter(), "controlled": Counter()}

    def times_for(vehicle, home, stops, return_budget_min):
        if driver_windows is not None:
            return sample_driver_departures(driver_windows[vehicle], home, stops, return_budget_min,
                                            sumo, seed, vehicle)
        return departure_times(home, stops, return_budget_min, cdf, sumo, seed, vehicle)

    for vehicle in npcs:
        if vehicle["role_type"] != "GIG_WORKER":
            continue
        trips = vehicle["planned_trips"]
        stops = [trip["destination_edge"] for trip in trips]
        home = vehicle["initial_edge_id"]
        origin = stops[-2] if len(stops) >= 2 else home
        duration = max(1, math.ceil(sumo.route_time_seconds(origin, stops[-1]) / 60))
        times = times_for(vehicle["id"], home, stops, duration)
        for time, trip in zip(times, trips):
            trip["depart_time"] = hhmm(time)
        vehicle["first_trip_time"] = hhmm(times[0])
        vehicle["return_trip_time"] = hhmm(times[-1])
        assigned["background"].update(time // 60 for time in times)

    for agent in agents:
        if agent["profile"]["role_type"] != "GIG_WORKER":
            continue
        trips = agent["schedule"]["trips"]
        home = trips[0]["origin_loc"]["edge_id"]
        stops = [trip["dest_loc"]["edge_id"] for trip in trips]
        original_starts = [datetime.fromisoformat(trip["depart_time"]) for trip in trips]
        budgets = [
            datetime.fromisoformat(trip["latest_arrival_time"]) - start
            for trip, start in zip(trips, original_starts)
        ]
        times = times_for(agent["id"], home, stops, math.ceil(budgets[-1].total_seconds() / 60))
        midnight = original_starts[0].replace(hour=0, minute=0, second=0, microsecond=0)
        for time, budget, trip in zip(times, budgets, trips):
            departure = midnight + timedelta(minutes=time)
            trip["depart_time"] = departure.isoformat()
            trip["latest_arrival_time"] = (departure + budget).isoformat()
        assigned["controlled"].update(time // 60 for time in times)
    return {key: [value[hour] for hour in range(24)] for key, value in assigned.items()}


def exposure_corrected_weights(counts, manifest_path, args):
    """Correct departure weights for the observed road time per hour in a training run."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest["status"] != "completed" or manifest["completed_steps"] != 1440
            or manifest["runtime"]["seed"] != args.seed or manifest["runtime"]["traffic_engine"] != "sumo"
            or manifest["scientific_settings"]["ablation"]["baseline_mode"] != "pure_rule"):
        raise ValueError("Calibration needs a complete same-seed SUMO rule run")
    for attribute, field in (("net", "net_file"), ("agents", "agents_file"), ("npcs", "npcs_file")):
        if digest(getattr(args, attribute)) != manifest["inputs"][field]["sha256"]:
            raise ValueError(f"The feedback run used different {attribute} inputs")

    simulated = activity(manifest_path.parent / "agent_trajectories.csv")
    previous_plan = json.loads((args.agents.parent / "taxi_time_preparation.json").read_text(encoding="utf-8"))
    prior = previous_plan.get("departure_weights_by_hour", counts)

    def local_share(values, hour):
        # Neighbouring hours share traffic when a journey spans a bin boundary.
        return sum(values[(hour + offset) % 24] for offset in (-1, 0, 1)) / sum(values)

    weights = [prior[hour] * math.sqrt(local_share(counts, hour) / local_share(simulated, hour))
               for hour in range(24)]
    return weights, simulated


def prepare(args):
    npcs = json.loads(args.npcs.read_text(encoding="utf-8-sig"))
    agents = json.loads(args.agents.read_text(encoding="utf-8-sig"))
    reference = json.loads(args.observation.read_text(encoding="utf-8"))["reference"]
    weights = reference["moving_vehicle_minutes_by_hour"]
    simulated = None
    if args.feedback_manifest:
        weights, simulated = exposure_corrected_weights(weights, args.feedback_manifest, args)
    sumo = SumoManager(str(args.net), gui=False, track_distance=True)
    sumo.start()
    try:
        windows = (driver_activity_windows(npcs, agents, args.driver_day_gps, args.driver_day_date, args.net, sumo)
                   if args.driver_day_gps else None)
        profiles = retime(npcs, agents, weights, sumo, args.seed, driver_windows=windows)
    finally:
        sumo.close()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, payload in (("37nodes_npcs.json", npcs), ("37nodes_agents.json", agents)):
        (args.output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    source_preparation = args.agents.with_suffix(".preparation.json")
    if source_preparation.is_file():
        preparation = json.loads(source_preparation.read_text(encoding="utf-8-sig"))
        source_hash = preparation.get("agents_sha256")
        if source_hash and source_hash != digest(args.agents):
            raise ValueError("The vehicle input differs from its preparation metadata")
        preparation["agents_sha256"] = digest(args.output / "37nodes_agents.json")
        preparation["taxi_time_preparation"] = "taxi_time_preparation.json"
        (args.output / "37nodes_agents.preparation.json").write_text(json.dumps(preparation, indent=2) + "\n",
                                                                      encoding="utf-8")
    metadata = {
        "reference": reference,
        "method": "Sample planned taxi departure times from the local hourly activity mass; preserve origins, routes, destinations and arrival budgets",
        "seed": args.seed,
        "input_sha256": {key: digest(getattr(args, key)) for key in ("npcs", "agents", "net", "observation")},
        "planned_taxi_departures_by_hour": profiles,
        "departure_weights_by_hour": weights,
    }
    if args.feedback_manifest:
        metadata["exposure_feedback"] = {
            "manifest": str(args.feedback_manifest.resolve()),
            "manifest_sha256": digest(args.feedback_manifest),
            "simulated_road_minutes_by_hour": simulated,
            "method": "Multiply prior departure weights by the square root of observed/simulated road-minute share in each centred three-hour window",
        }
    if windows is not None:
        metadata["method"] = ("Sample from individual local taxi weekday activity windows ranked by active minutes. "
                              "Retain the existing stops, vehicle assignments and time budgets.")
        metadata["driver_day_reference"] = {
            "source": SOURCE, "date": args.driver_day_date.isoformat(), "gps_sha256": digest(args.driver_day_gps),
            "minimum_active_minutes": 30, "vehicle_windows": len(windows),
        }
    (args.output / "taxi_time_preparation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(profiles, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("npcs", "agents", "net", "observation", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--feedback-manifest", type=Path, help="Complete rule simulation of the input itinerary")
    parser.add_argument("--driver-day-gps", type=Path)
    parser.add_argument("--driver-day-date", type=date.fromisoformat)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if bool(args.driver_day_gps) != bool(args.driver_day_date) or (args.driver_day_gps and args.feedback_manifest):
        parser.error("Use the driver-day GPS file and date together, without aggregate exposure feedback")
    prepare(args)

