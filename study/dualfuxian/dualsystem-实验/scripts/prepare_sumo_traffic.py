"""Prepare reproducible SUMO traffic inputs with public EV mileage references."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, time, timedelta
from itertools import accumulate
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import random
import sys
from xml.etree import ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import CASE_REGISTRY, CONFIG
from src.env.map import CityMap
from src.env.sumo_interface import SumoManager


MILEAGE_SOURCE = "https://zenodo.org/records/13852045"
SPEED_SOURCE = "https://github.com/Ruyi-Feng/Ubiquitous-Traffic-Eye/tree/ff710444dd33e1f97b28a7dd8a8a3cb3dddb1e04#-data-collection-sites"


def initialize_recharge_cycles(agents, frequency_csv, seed):
    """Assign distinct charge-cycle phases using native itinerary energy and observed frequencies."""
    # Zhan et al. (2025), Fig. 2b, describes charging below 20% as uncommon.
    # This is an operating reference for the rule baseline, separate from the physical guard.
    reserve = 0.20
    vehicle_types = {"COMMUTER": "Private car", "GIG_WORKER": "Taxi"}
    with frequency_csv.open(encoding="utf-8-sig", newline="") as stream:
        median_frequency = {row["type_2"]: float(row["Median (50%)"]) for row in csv.DictReader(stream)}

    cohorts = defaultdict(list)
    for agent in sorted(agents, key=lambda row: row["id"]):
        if agent["schedule"]["trips"]:
            cohorts[agent["profile"]["role_type"]].append(agent)

    rng = random.Random(seed)
    by_role = {}
    for role, population in sorted(cohorts.items()):
        frequency = median_frequency[vehicle_types[role]]
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError(f"{role}: invalid observed charging frequency")
        rng.shuffle(population)
        initial_soc = []
        for rank, agent in enumerate(population):
            schedule = agent["schedule"]
            daily_km = math.fsum(trip["distance_km"] for trip in schedule["trips"])
            capacity = agent["profile"]["vehicle"]["capacity_kwh"]
            if not math.isfinite(daily_km) or not math.isfinite(capacity) or min(daily_km, capacity) <= 0:
                raise ValueError(f"{agent['id']}: recharge cycles need positive itinerary distance and capacity")
            daily_soc = daily_km * CONFIG.vehicle.driving_kwh_per_100km / (100.0 * capacity)
            span = min(1.0 - reserve, daily_soc / frequency)
            phase = (rank + 0.5) / len(population)
            schedule["initial_soc"] = reserve + phase * span
            schedule["recharge_cycle"] = {"reserve_soc": reserve, "top_soc": reserve + span}
            initial_soc.append(schedule["initial_soc"])
        by_role[role] = {
            "vehicles": len(population),
            "observed_median_sessions_per_vehicle_day": frequency,
            "initial_soc_q25_q50_q75": np.quantile(initial_soc, [.25, .50, .75]).tolist(),
        }

    return {
        "frequency_source": MILEAGE_SOURCE,
        "frequency_data": "Fig1f-2.The number of charging events per day.csv",
        "frequency_csv_sha256": hashlib.sha256(frequency_csv.read_bytes()).hexdigest(),
        "reserve_source": "https://doi.org/10.1038/s44333-024-00023-3",
        "operating_reserve_soc": reserve,
        "phase_assignment": "Shuffled equally spaced midpoints within each role, fixed across matched runs and resets",
        "seed": seed,
        "kwh_per_100km": CONFIG.vehicle.driving_kwh_per_100km,
        "roles": by_role,
    }


def mileage_boxplot(path, vehicle_type):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row = next(row for row in csv.DictReader(stream)
                   if row["city_vehicle type"] == f"Nanjing_{vehicle_type}")
    columns = ("Lower Whisker", "Q1 (25%)", "Median (50%)", "Q3 (75%)", "Upper Whisker")
    cutoffs = [float(row[name]) for name in columns]
    if any(not math.isfinite(x) or x <= 0 for x in cutoffs) or cutoffs != sorted(set(cutoffs)):
        raise ValueError("Invalid private EV mileage cutoffs")
    return cutoffs


def write_speed_capped_network(source, output, cap_kmh):
    tree = ET.parse(source)
    cap = cap_kmh / 3.6
    changed = Counter()
    for edge in tree.getroot().findall("edge"):
        for lane in edge.findall("lane"):
            if float(lane.attrib["speed"]) > cap:
                lane.set("speed", f"{cap:.8f}")
                changed["internal" if edge.attrib.get("function") == "internal" else "external"] += 1
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return dict(changed)


def calibrate_commuters(npcs, city, sumo, cutoffs, seed, *, balance_endpoints=False,
                        condition_on_network=False):
    commuters = [car for car in npcs if car["role_type"] == "COMMUTER"]
    if not commuters:
        return {}
    homes = sorted({p.edge_id for p in city.locations if p.type == "Home"})
    works = sorted({p.edge_id for p in city.locations if p.type == "Work"})
    pools = [[] for _ in range(4)]
    for home in homes:
        for work in works:
            if home == work:
                continue
            distance = sumo.route_length_km(home, work) + sumo.route_length_km(work, home)
            if math.isfinite(distance):
                pools[bisect_left(cutoffs, distance)].append((home, work, distance))
    eligible_pairs = [od for pool in pools for od in pool] if condition_on_network else None
    if condition_on_network and not eligible_pairs:
        raise ValueError("No reachable round-trip home and workplace pairs on the road network")
    if not condition_on_network and not all(pools):
        raise ValueError(f"The road network did not cover all observed mileage bands: {list(map(len, pools))}")

    original = [sumo.route_length_km(car["initial_edge_id"], car["work_edge_id"])
                + sumo.route_length_km(car["work_edge_id"], car["initial_edge_id"]) for car in commuters]
    rng = random.Random(seed)
    rng.shuffle(commuters)
    planned = []
    origin_counts, destination_counts, assigned_bands = Counter(), Counter(), Counter()
    for index, car in enumerate(commuters):
        # Citywide mileage bands are reference bins for a geographically bounded road graph.
        pool = eligible_pairs if condition_on_network else pools[index % len(pools)]
        if balance_endpoints:
            options = rng.sample(pool, min(12, len(pool)))
            home, work, distance = min(
                options, key=lambda od: origin_counts[od[0]] + destination_counts[od[1]],
            )
        else:
            home, work, distance = rng.choice(pool)
        origin_counts[home] += 1
        destination_counts[work] += 1
        car["initial_edge_id"], car["work_edge_id"] = home, work
        planned.append(distance)
        assigned_bands[bisect_left(cutoffs, distance)] += 1
    return {
        "commuters": len(commuters),
        "od_assignment": "reachable_pairs" if condition_on_network else "observed_mileage_quartiles",
        "reference_mileage_cutoffs_km": list(cutoffs),
        "feasible_od_pairs_by_mileage_band": list(map(len, pools)),
        "assigned_vehicles_by_mileage_band": [assigned_bands[band] for band in range(len(pools))],
        "planned_q25_q50_q75_before_km": np.quantile(original, [.25, .50, .75]).tolist(),
        "planned_q25_q50_q75_after_km": np.quantile(planned, [.25, .50, .75]).tolist(),
        "distinct_home_edges": len({car["initial_edge_id"] for car in commuters}),
        "distinct_work_edges": len({car["work_edge_id"] for car in commuters}),
        "maximum_home_edge_share": max(Counter(car["initial_edge_id"] for car in commuters).values()) / len(commuters),
        "maximum_work_edge_share": max(Counter(car["work_edge_id"] for car in commuters).values()) / len(commuters),
    }


def taxi_activity(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {int(row[""]): float(row["Taxi_workday_driving"])
                for row in csv.DictReader(stream) if row[""]}
    if 96 in rows and rows[96] == rows.get(0):
        rows.pop(96)
    if set(rows) != set(range(96)) or any(not math.isfinite(w) or w <= 0 for w in rows.values()):
        raise ValueError("Expected 96 positive, 15-minute taxi driving shares")
    return tuple(rows[i // 15] for i in range(24 * 60))


def time_in_minutes(hhmm):
    hour, minute = map(int, hhmm.split(":"))
    return hour * 60 + minute


def hhmm(minutes):
    hour, minute = divmod(minutes, 60)
    return f"{hour:02}:{minute:02}"


def taxi_tour(home, target_km, distances, rng):
    origin = home
    length = 0.0
    stops = []
    visited = {home}
    while True:
        options = [(end, km) for end, km in distances[origin].items()
                   if end not in visited and length + km + distances[end][home] <= target_km]
        if not options:
            break
        origin, km = rng.choice(options)
        stops.append(origin)
        visited.add(origin)
        length += km
    if not stops:
        # Some coarse links cannot realize the lower tail from the chosen home edge.
        origin, km = min(((end, km) for end, km in distances[home].items() if end != home),
                         key=lambda item: item[1] + distances[item[0]][home])
        stops.append(origin)
        length = km
    return [*stops, home], length + distances[origin][home]


def fit_tour_times(departures, stops, home, end, sumo):
    origins = [home, *stops[:-1]]
    durations = [max(1, math.ceil(sumo.route_time_seconds(origin, dest) / 60))
                 for origin, dest in zip(origins, stops)]
    latest_starts = [end] * len(departures)
    for index in range(len(departures) - 2, -1, -1):
        latest_starts[index] = latest_starts[index + 1] - durations[index]
    if departures[0] > latest_starts[0]:
        raise ValueError("A synthetic taxi tour cannot fit its service window even in free-flow traffic")
    result = [departures[0]]
    for index in range(1, len(departures)):
        earliest = result[-1] + durations[index - 1]
        result.append(max(earliest, min(departures[index], latest_starts[index])))
    return result


def calibrate_taxi_tours(npcs, city, sumo, boxes, activity, seed, *, fit_free_flow=False, all_day=False):
    taxis = [car for car in npcs if car["role_type"] == "GIG_WORKER"]
    if not taxis:
        return {}
    edges = sorted({loc.edge_id for loc in city.locations} | {car["initial_edge_id"] for car in taxis})
    distances = {start: {end: sumo.route_length_km(start, end) for end in edges} for start in edges}
    rng = random.Random(seed)
    rng.shuffle(taxis)
    mileage, legs = [], []
    day_cdf = list(accumulate(activity)) if all_day else None
    departures_by_hour = Counter()
    for index, car in enumerate(taxis):
        band = index % 4
        target = rng.uniform(boxes[band], boxes[band + 1])
        home = car["initial_edge_id"]
        stops, km = taxi_tour(home, target, distances, rng)
        if all_day:
            return_minutes = max(1, math.ceil(sumo.route_time_seconds(stops[-2], home) / 60))
            end = 24 * 60 - 1 - return_minutes
            if end < 0:
                raise ValueError(f"{car['id']}: the return leg exceeds the simulation day")
            departure_minutes = [bisect_left(day_cdf, (i + rng.random()) * day_cdf[end] / len(stops), hi=end + 1)
                                 for i in range(len(stops))]
        else:
            first = time_in_minutes(car["first_trip_time"])
            end = time_in_minutes(car.get("return_trip_time") or "22:00")
            if not first < end < 24 * 60:
                raise ValueError(f"{car['id']}: invalid service window")
            cdf = list(accumulate(activity[first + 1:end + 1]))
            later_legs = len(stops) - 1
            departure_minutes = [first] + [
                first + 1 + bisect_left(cdf, (i + rng.random()) * cdf[-1] / later_legs)
                for i in range(later_legs)
            ]
        if fit_free_flow or all_day:
            departure_minutes = fit_tour_times(departure_minutes, stops, home, end, sumo)
        if all_day:
            departures_by_hour.update(minute // 60 for minute in departure_minutes)
        car["planned_trips"] = [{"depart_time": hhmm(minutes), "destination_edge": stop}
                                for minutes, stop in zip(departure_minutes, stops)]
        mileage.append(km)
        legs.append(len(stops))
    summary = {
        "gig_workers": len(taxis),
        "planned_km_q25_q50_q75": np.quantile(mileage, [.25, .50, .75]).tolist(),
        "planned_road_legs_q25_q50_q75": np.quantile(legs, [.25, .50, .75]).tolist(),
    }
    if all_day:
        summary.update(departure_weights="Observed pooled weekday taxi driving fractions over 24 hours",
                       planned_departures_by_hour=[departures_by_hour[hour] for hour in range(24)])
    return summary


def prepare_controlled_schedules(agents, npcs, city, sumo, seed, *,
                                 deadline_slack_s=None, use_zone_types=False):
    places = {place.edge_id: place for place in city.locations}
    cohort_by_role = defaultdict(list)
    for car in npcs:
        cohort_by_role[car["role_type"]].append(car)

    # Leave the deadline slack as a documented scenario input. Share each role's
    # source median across its personas so it does not encode price or anxiety.
    if deadline_slack_s is None:
        slack_by_role = defaultdict(list)
        for agent in agents:
            for trip in agent["schedule"]["trips"]:
                origin, destination = trip["origin_loc"]["edge_id"], trip["dest_loc"]["edge_id"]
                travel_s = sumo._road_route(origin, destination).travelTime if origin != destination else 0.0
                source_budget = (
                    datetime.fromisoformat(trip["latest_arrival_time"]) - datetime.fromisoformat(trip["depart_time"])
                )
                slack_by_role[agent["profile"]["role_type"]].append(max(0.0, source_budget.total_seconds() - travel_s))
        deadline_slack_s = {role: round(median(values)) for role, values in slack_by_role.items()}

    rng = random.Random(seed)
    for cohort in cohort_by_role.values():
        rng.shuffle(cohort)
    demand_by_role = defaultdict(list)
    promoted_ids = set()
    for agent in agents:
        schedule = agent["schedule"]
        if not schedule["trips"]:
            continue
        role = agent["profile"]["role_type"]
        if not cohort_by_role[role]:
            raise ValueError(f"Insufficient mobility profiles for {role}")
        mobility = cohort_by_role[role].pop()
        promoted_ids.add(mobility["id"])
        agent["mobility_source_id"] = mobility["id"]
        origin_edge = mobility["initial_edge_id"]
        origin_type = "Home"
        if role == "COMMUTER":
            legs = [
                {"depart_time": mobility["first_trip_time"], "destination_edge": mobility["work_edge_id"]},
                {"depart_time": mobility["return_trip_time"], "destination_edge": origin_edge},
            ]
        else:
            legs = mobility["planned_trips"]
        base_day = datetime.fromisoformat(schedule["trips"][0]["depart_time"]).date()
        trips = []
        total_km = 0.0
        for index, leg in enumerate(legs):
            dest_edge = leg["destination_edge"]
            dest_type = "Home" if index == len(legs) - 1 else (
                places[dest_edge].type if use_zone_types else "Work"
            )
            depart = datetime.combine(base_day, time.fromisoformat(leg["depart_time"]))
            route = sumo._road_route(origin_edge, dest_edge)
            if not route.edges:
                raise ValueError(f"{agent['id']}: unreachable trip {origin_edge} -> {dest_edge}")
            latest_arrival = depart + timedelta(seconds=math.ceil(route.travelTime) + deadline_slack_s[role])
            trips.append({
                "trip_id": f"{agent['id']}_t_{index}",
                "origin_loc": places[origin_edge].model_copy(update={"type": origin_type}).model_dump(),
                "dest_loc": places[dest_edge].model_copy(update={"type": dest_type}).model_dump(),
                "depart_time": depart.isoformat(),
                "latest_arrival_time": latest_arrival.isoformat(),
                "distance_km": route.length / 1000.0,
            })
            total_km += route.length / 1000.0
            origin_edge, origin_type = dest_edge, dest_type
        schedule["trips"] = trips
        demand_by_role[role].append(total_km)
    npcs[:] = [car for car in npcs if car["id"] not in promoted_ids]
    return {
        "source": "Disjoint role-stratified assignment of a single prepared demand population",
        "promoted_background_profiles": len(promoted_ids),
        "vehicle_counts": dict(Counter(agent["profile"]["role_type"] for agent in agents)),
        "planned_km_q25_q50_q75_by_role":
            {role: np.quantile(values, [.25, .5, .75]).tolist() for role, values in demand_by_role.items()},
        "scenario_deadline_slack_seconds_by_role": deadline_slack_s,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mileage-csv", type=Path, required=True)
    parser.add_argument("--activity-csv", type=Path, required=True)
    parser.add_argument("--case", choices=CASE_REGISTRY, default="nanjing")
    parser.add_argument("--npcs-file", type=Path)
    parser.add_argument("--agents-file", type=Path,
                        help="Prepare controlled mobility schedules for these existing profiles")
    parser.add_argument("--charging-frequency-csv", type=Path,
                        help="Initialize controlled SoC using the published charging-cycle reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--travel-only", action="store_true",
                        help="Use the background fleet only as road demand for a traffic calibration run")
    parser.add_argument("--all-day-taxi-activity", action="store_true",
                        help="Use the full daily profile as the operating-vehicle departure weights")
    args = parser.parse_args()
    if args.charging_frequency_csv and not args.agents_file:
        parser.error("--charging-frequency-csv requires --agents-file")

    cutoffs = mileage_boxplot(args.mileage_csv, "Private car")[1:-1]
    taxi_box = mileage_boxplot(args.mileage_csv, "Taxi")
    activity = taxi_activity(args.activity_csv)
    case = CASE_REGISTRY[args.case]
    source_npcs = args.npcs_file or case["npcs_file"]
    source_network = case["net_file"]
    npcs = json.loads(source_npcs.read_text(encoding="utf-8"))
    agents = json.loads(args.agents_file.read_text(encoding="utf-8")) if args.agents_file else None
    args.output.mkdir(parents=True, exist_ok=False)
    network = source_network
    speed_edits = {}
    if args.case == "nanjing":
        network = args.output / source_network.name
        # Use the upper limit at the published Nanjing sites as a scenario ceiling.
        speed_edits = write_speed_capped_network(source_network, network, 80.0)
    city = CityMap(str(network), str(case["taz_file"]), str(case["type_file"]))
    sumo = SumoManager(str(network), gui=False, track_distance=True)
    sumo.start()
    try:
        distances = (calibrate_commuters(npcs, city, sumo, cutoffs, args.seed)
                     if any(car["role_type"] == "COMMUTER" for car in npcs) else {})
        taxi_distances = calibrate_taxi_tours(npcs, city, sumo, taxi_box, activity, args.seed,
                                             all_day=args.all_day_taxi_activity)
        controlled = (prepare_controlled_schedules(agents, npcs, city, sumo, args.seed)
                      if agents is not None else None)
    finally:
        sumo.close()

    if args.travel_only:
        for car in npcs:
            car["is_electric"] = False
    (args.output / case["npcs_file"].name).write_text(json.dumps(npcs, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "case": args.case,
        "preparation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_network_sha256": hashlib.sha256(source_network.read_bytes()).hexdigest(),
        "source_npcs_sha256": hashlib.sha256(source_npcs.read_bytes()).hexdigest(),
        "mileage_source": MILEAGE_SOURCE,
        "mileage_csv_sha256": hashlib.sha256(args.mileage_csv.read_bytes()).hexdigest(),
        "observed_private_ev_average_day_q25_q50_q75_km": cutoffs,
        "observed_taxi_ev_average_day_q25_q50_q75_km": taxi_box[1:-1],
        "activity_csv_sha256": hashlib.sha256(args.activity_csv.read_bytes()).hexdigest(),
        "taxi_activity_source_scope": "Workday driving shares pooled across seven cities",
        "taxi_tours": taxi_distances,
        "seed": args.seed,
        "background_powertrain_mode": "traffic_only" if args.travel_only else "source_scenario",
        "background_population_by_role": dict(Counter(car["role_type"] for car in npcs)),
        "commuter_demand": distances,
    }
    if controlled is not None:
        if args.charging_frequency_csv:
            metadata["recharge_initialization"] = initialize_recharge_cycles(
                agents, args.charging_frequency_csv, args.seed)
        agents_output = args.output / case["agents_file"].name
        agents_output.write_text(json.dumps(agents, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        metadata["controlled_demand"] = controlled
        metadata["source_agents_sha256"] = hashlib.sha256(args.agents_file.read_bytes()).hexdigest()
    if speed_edits:
        metadata.update(speed_source=SPEED_SOURCE, scenario_speed_ceiling_kmh=80.0, lane_speed_edits=speed_edits)
    (args.output / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
