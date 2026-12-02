"""Recover measured taxi mileage in undersampled 37-node route templates."""

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from functools import cache
import json
import math
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from calibrate_nanjing_operating_tours import digest, inputs_for_run, read_json, write_agents
from nanjing_taxi_activity import local_coordinates, moving_samples, network_boundary, radius_km
from src.env.map import CityMap
from src.env.sumo_interface import SumoManager
from src.env.traci_backend import traci


def select_templates(gps, network, calibration, seed):
    if digest(gps) != calibration["gps_sha256"]:
        raise ValueError("The GPS file differs from the original taxi template source")
    boundary = network_boundary(network)
    samples, _ = moving_samples(gps, boundary, date.fromisoformat(calibration["calibration_day"]))
    vehicle_minutes = defaultdict(list)
    for (vehicle, minute), point in samples.items():
        vehicle_minutes[vehicle].append((minute, point))
    templates = []
    for _, observations in sorted(vehicle_minutes.items()):
        if len(observations) >= 30:
            minutes, points = zip(*sorted(observations))
            templates.append((local_coordinates(points, boundary), np.asarray(minutes)))
    if len(templates) != calibration["available_vehicle_days_with_30_active_minutes"]:
        raise ValueError("The original GPS template population could not be reproduced")
    templates.sort(key=lambda template: radius_km(template[0]))
    count = calibration["vehicle_days_sampled"]
    indices = [(2 * i + 1) * len(templates) // (2 * count) for i in range(count)]
    random.Random(seed).shuffle(indices)
    selected = [templates[i] for i in indices]
    if not np.allclose(np.quantile([radius_km(points) for points, _ in selected], [.25, .5, .75]),
                       calibration["assigned_template_radius_quartiles_km"], rtol=0, atol=1e-9):
        raise ValueError("The rank-matched GPS templates changed")
    return boundary, selected


def closest_route_above_displacement(mapped, indices, minimum, resolve_route):
    """Improve a lower-bound shortfall using observed anchors at the same leg count."""
    selected = tuple(map(int, indices))
    distance, path = resolve_route(mapped, selected)
    leg_count = len(path) - 1
    if distance >= minimum or len(selected) < 3:
        return distance, path

    observed_anchors = set(mapped)
    while distance < minimum:
        best = None
        for position in range(1, len(selected) - 1):
            previous, current, following = selected[position - 1:position + 2]
            candidates = {}
            for index in range(previous + 1, following):
                anchor = mapped[index]
                if anchor not in candidates or abs(index - current) < abs(candidates[anchor] - current):
                    candidates[anchor] = index
            for index in candidates.values():
                if index == current:
                    continue
                trial = selected[:position] + (index,) + selected[position + 1:]
                km, stops = resolve_route(mapped, trial)
                if len(stops) - 1 != leg_count or km <= distance + 1e-9 or not set(stops) <= observed_anchors:
                    continue
                score = max(0., minimum - km), max(0., km - minimum), abs(index - current), trial
                if best is None or score < best[0]:
                    best = score, trial, km, stops
        if best is None:
            break
        _, selected, distance, path = best
    return distance, path


def projections(road, anchors, templates, boundary, source_operators, calibration):
    coordinates = [traci.simulation.convertGeo(place.x, place.y) for place in anchors]
    tree = cKDTree(local_coordinates(coordinates, boundary))

    @cache
    def distance(start, end):
        return road.route_length_km(anchors[start].edge_id, anchors[end].edge_id)

    def route(mapped, indices):
        stops = []
        for index in indices:
            stop = int(mapped[index])
            if not stops or stop != stops[-1]:
                stops.append(stop)
        home = stops[0]
        if len(stops) == 1:
            _, _, nearest = min((distance(home, j) + distance(j, home), anchors[j].edge_id, j)
                                for j in range(len(anchors)) if j != home)
            stops.append(nearest)
        if stops[-1] != home:
            stops.append(home)
        km = math.fsum(distance(i, j) for i, j in zip(stops, stops[1:]))
        if not math.isfinite(km):
            raise ValueError("A selected GPS anchor sequence is unreachable")
        return km, tuple(stops)

    before, after, measured = [], [], []
    revisions = defaultdict(list)
    if len(source_operators) != len(templates):
        raise ValueError("The number of vehicles differs from the original calibration cohort")
    for operator, (points, minutes) in zip(source_operators, templates):
        chords = np.linalg.norm(np.diff(points, axis=0), axis=1) / 1000
        # Consecutive in-domain observations give a lower bound. Discard gross GPS jumps.
        minimum = float(chords[(np.diff(minutes) == 1) & (chords <= 3)].sum())
        mapped = tree.query(points)[1]
        indices = np.linspace(0, len(points) - 1, len(operator["schedule"]["trips"]), dtype=int)
        prior_km, prior = route(mapped, indices)
        candidate_km, candidate = closest_route_above_displacement(mapped, indices, minimum, route)
        before.append(prior_km)
        after.append(candidate_km)
        measured.append(minimum)
        if prior != candidate:
            original_edges = tuple(anchors[i].edge_id for i in prior)
            new_edges = tuple(anchors[i].edge_id for i in candidate)
            if not (set(candidate) <= set(mapped) and new_edges[0] == original_edges[0] == new_edges[-1]):
                raise ValueError("A proposed revision moved the depot or introduced an unobserved anchor")
            revisions[original_edges].append((operator["id"], new_edges, prior_km, candidate_km))

    if not np.allclose(np.quantile(before, [.25, .5, .75]), calibration["planned_distance_quartiles_km"],
                       rtol=0, atol=1e-9):
        raise ValueError("The original route lengths could not be reproduced")
    before_shortfall = np.maximum(0., np.array(measured) - before)
    after_shortfall = np.maximum(0., np.array(measured) - after)
    evidence = {
        "templates": len(templates),
        "templates_below_measured_displacement_before": int(np.count_nonzero(before_shortfall)),
        "templates_below_measured_displacement_after": int(np.count_nonzero(after_shortfall)),
        "average_unrepresented_km_before": float(before_shortfall.mean()),
        "average_unrepresented_km_after": float(after_shortfall.mean()),
    }
    return revisions, evidence


def apply_projection(fleet, road, places, revisions):
    changes, excluded = [], Counter()
    for operator in fleet:
        if operator["profile"]["role_type"] != "GIG_WORKER":
            continue
        trips = operator["schedule"]["trips"]
        edges = (trips[0]["origin_loc"]["edge_id"], *(t["dest_loc"]["edge_id"] for t in trips))
        candidates = revisions.get(edges)
        if not candidates:
            continue
        if len(candidates) != 1:
            excluded["ambiguous_training_template"] += 1
            continue
        template, new_edges, original_km, proposed_km = candidates[0]
        original_legs = list(zip(edges, edges[1:]))
        proposed_legs = list(zip(new_edges, new_edges[1:]))
        lengths = [road.route_length_km(a, b) for a, b in proposed_legs]
        old_time = [road.route_time_seconds(a, b) for a, b in original_legs]
        new_time = [road.route_time_seconds(a, b) for a, b in proposed_legs]
        old_km = math.fsum(t["distance_km"] for t in trips)
        new_km = math.fsum(lengths)
        if (len(original_legs) != len(proposed_legs) or
                any(not math.isfinite(v) or v <= 0 for v in (*lengths, *new_time, *old_time)) or
                not math.isclose(old_km, original_km, rel_tol=0, abs_tol=1e-7) or
                not math.isclose(new_km, proposed_km, rel_tol=0, abs_tol=1e-7)):
            raise ValueError("The operating itinerary differs from its paired projection")
        starts = [datetime.fromisoformat(t["depart_time"]) for t in trips]
        midnight = starts[0].replace(hour=0, minute=0, second=0) + timedelta(days=1)
        if any((end - start).total_seconds() < time
               for start, end, time in zip(starts, starts[1:] + [midnight], new_time)):
            excluded["same_departures_infeasible"] += 1
            continue
        for i, (trip, (start, end)) in enumerate(zip(trips, proposed_legs)):
            origin = places[start].model_copy(update={"type": trip["origin_loc"]["type"]})
            destination = places[end].model_copy(update={"type": trip["dest_loc"]["type"]})
            delta = timedelta(seconds=math.ceil(new_time[i]) - math.ceil(old_time[i]))
            latest = datetime.fromisoformat(trip["latest_arrival_time"]) + delta
            trip.update(origin_loc=origin.model_dump(), dest_loc=destination.model_dump(),
                        distance_km=lengths[i], latest_arrival_time=latest.isoformat())
        changes.append({"fleet_vehicle_id": operator["id"], "source_template": template,
                        "before_km": old_km, "after_km": new_km, "retained_leg_count": len(trips)})
    return changes, dict(excluded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Sealed target fleet run")
    parser.add_argument("--gps", type=Path, required=True, help="Original Nanjing taxi GPS weekday")
    parser.add_argument("--tour-preparation", type=Path, required=True, help="Archived taxi tour calibration metadata")
    parser.add_argument("--output", type=Path, required=True, help="New fleet JSON")
    args = parser.parse_args()
    _, inputs = inputs_for_run(args.manifest, allow_live_full=True)
    if args.output.resolve() == inputs["agents_file"].resolve():
        raise ValueError("Write revised routes to a new fleet file so the sealed run remains reproducible")
    calibration = read_json(args.tour_preparation)["operating_tour_calibration"]
    source, original_inputs = inputs_for_run(Path(calibration["source_manifest"]))
    if any(digest(inputs[key]) != digest(original_inputs[key]) for key in ("net_file", "taz_file", "type_file")):
        raise ValueError("The source and target fleets must share the GPS calibration road network and zones")
    boundary, templates = select_templates(args.gps, inputs["net_file"], calibration, source["runtime"]["seed"])
    original_operators = sorted(
        (v for v in read_json(original_inputs["agents_file"]) if v["profile"]["role_type"] == "GIG_WORKER"),
        key=lambda v: v["id"],
    )
    fleet = read_json(inputs["agents_file"])
    city = CityMap(*(str(inputs[key]) for key in ("net_file", "taz_file", "type_file")))
    places = {location.edge_id: location for location in city.locations}
    road = SumoManager(str(inputs["net_file"]), gui=False, track_distance=True,
                       observation_dir=args.output.parent / "projection_sumo")
    road.start()
    try:
        routes, source_evidence = projections(road, list(places.values()), templates, boundary,
                                              original_operators, calibration)
        changes, excluded = apply_projection(fleet, road, places, routes)
    finally:
        road.close()

    if not changes:
        raise ValueError("No unambiguous projected routes fit the target fleet's original departure times")
    evidence = {
        "source_agents_sha256": digest(inputs["agents_file"]),
        "gps_source": calibration["source"],
        "gps_sha256": calibration["gps_sha256"],
        "same_departures_and_leg_counts": True,
        "applied_operating_vehicles": len(changes),
        "excluded": excluded,
        "total_restored_road_km": math.fsum(r["after_km"] - r["before_km"] for r in changes),
        "template_projection": source_evidence,
        "vehicle_changes": changes,
    }
    write_agents(fleet, inputs["agents_file"], args.output, {"operating_distance_projection": evidence})
    print(json.dumps({key: value for key, value in evidence.items() if key != "vehicle_changes"}, indent=2))


if __name__ == "__main__":
    main()
