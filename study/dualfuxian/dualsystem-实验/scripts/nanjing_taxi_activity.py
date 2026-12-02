"""Compare 37-node SUMO taxi activity with an independent Nanjing weekday GPS sample."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from nanjing_results import distribution_comparison


SOURCE = "https://doi.org/10.17632/v7pspdn6sh.1"
MOVING_STATES = {"DRIVING", "DRIVING_TO_CHARGE"}


def network_boundary(net_path):
    boundary = ET.parse(net_path).getroot().find("location").get("origBoundary")
    return tuple(float(x) for x in boundary.split(","))


def moving_samples(csv_path, boundary, weekday):
    """Return one GPS sample per moving vehicle-minute within the model domain."""
    left, bottom, right, top = boundary
    if weekday.weekday() >= 5:
        raise ValueError("The reference must be a weekday")
    counts = Counter()
    samples = {}
    with csv_path.open(encoding="gb18030", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        vehicle_col, lon_col, lat_col, speed_col, time_col = (
            header.index(name) for name in ("车辆ID", "经度", "纬度", "速度", "数据发送时间")
        )
        for row in rows:
            counts["records"] += 1
            if len(row) != len(header):
                counts["malformed_rows"] += 1
                continue
            stamp = row[time_col]
            if not stamp.startswith(weekday.isoformat()):
                counts["outside_day"] += 1
                continue
            try:
                lon, lat, speed = map(float, (row[lon_col], row[lat_col], row[speed_col]))
                hour, minute = int(stamp[11:13]), int(stamp[14:16])
            except (TypeError, ValueError):
                counts["malformed_rows"] += 1
                continue
            if not (left <= lon <= right and bottom <= lat <= top):
                continue
            counts["in_extent_records"] += 1
            if speed > 0 and 0 <= hour < 24 and 0 <= minute < 60:
                samples.setdefault((row[vehicle_col], hour * 60 + minute), (lon, lat))
    return samples, counts


def observation(csv_path, net_path, weekday, *, extracted=None):
    """Count distinct, in-area moving vehicle-minutes by local hour."""
    boundary = network_boundary(net_path)
    samples, counts = moving_samples(csv_path, boundary, weekday) if extracted is None else extracted
    hours = [0] * 24
    for _, minute in samples:
        hours[minute // 60] += 1
    if min(hours) == 0:
        raise ValueError("The local GPS observations do not span all 24 hours")
    vehicles = len({vehicle for vehicle, _ in samples})
    with csv_path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    return {
        "source": SOURCE,
        "date": weekday.isoformat(),
        "gps_sha256": checksum,
        "case_bounding_box": list(boundary),
        "unique_local_moving_taxis": vehicles,
        "moving_vehicle_minutes_by_hour": hours,
        "screen": counts,
    }


def local_coordinates(lon_lat, boundary):
    """Express longitude and latitude in metres over this small urban domain."""
    left, bottom, _, top = boundary
    longitude_scale = np.cos(np.radians((bottom + top) / 2))
    return (np.asarray(lon_lat) - [left, bottom]) * [111195 * longitude_scale, 111195]


def radius_km(points):
    centered = np.asarray(points) - np.mean(points, axis=0)
    return float(np.sqrt(np.mean(np.sum(centered**2, axis=1))) / 1000)


def gps_tours(samples, boundary, minimum_minutes):
    grouped = defaultdict(list)
    for (vehicle, minute), point in samples.items():
        grouped[vehicle].append((minute, point))
    return [local_coordinates([point for _, point in sorted(rows)], boundary)
            for _, rows in sorted(grouped.items()) if len(rows) >= minimum_minutes]


def simulated_road_samples(trajectory_path):
    samples = {}
    missing_positions = 0
    with trajectory_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Day"] != "1" or row["Role"] != "GIG_WORKER" or row["Status"] not in MOVING_STATES:
                continue
            x, y = float(row["X"]), float(row["Y"])
            if (x, y) == (0, 0) or not np.isfinite([x, y]).all():
                missing_positions += 1
                continue
            hh, mm = map(int, row["Time"].split(":"))
            minute = 60 * hh + mm or 1440
            samples[row["Agent_ID"], minute] = x, y
    return samples, missing_positions


def compare_radii(csv_path, boundary, weekday, trajectory_path, minimum_minutes=30, *, gps_samples=None, simulation=None):
    """Compare activity radii on one common in-area, road-active minute basis."""
    samples = moving_samples(csv_path, boundary, weekday)[0] if gps_samples is None else gps_samples
    observed = [radius_km(points) for points in gps_tours(samples, boundary, minimum_minutes)]
    observed_vehicles = len({vehicle for vehicle, _ in samples})
    simulated, missing_positions = simulated_road_samples(trajectory_path) if simulation is None else simulation
    simulated_points = defaultdict(list)
    for (vehicle, _), point in simulated.items():
        simulated_points[vehicle].append(point)
    simulated = [radius_km(points) for points in simulated_points.values() if len(points) >= minimum_minutes]
    if not observed or not simulated:
        raise ValueError("Too few vehicle-days for comparing activity radii")
    bins = np.append(np.arange(0, 25, 3), np.inf)
    observed_counts = np.histogram(observed, bins)[0].tolist()
    simulated_counts = np.histogram(simulated, bins)[0].tolist()
    return {
        "reference_date": weekday.isoformat(),
        "minimum_road_active_minutes": minimum_minutes,
        "bin_lower_bounds_km": bins[:-1].tolist(),
        "observed_vehicle_days": len(observed),
        "observed_vehicles_with_motion": observed_vehicles,
        "observed_quartiles_km": np.quantile(observed, [.25, .5, .75]).tolist(),
        "simulated_vehicle_days": len(simulated),
        "simulated_vehicles_with_motion": len(simulated_points),
        "simulated_quartiles_km": np.quantile(simulated, [.25, .5, .75]).tolist(),
        "observed_counts": observed_counts,
        "simulated_counts": simulated_counts,
        "removed_simulated_minutes_without_position": missing_positions,
        "distribution": distribution_comparison(simulated_counts, observed_counts),
    }


def _zone_transitions(samples, coordinates, bounds, cells_per_axis, minutes):
    lower, upper = np.asarray(bounds[:2]), np.asarray(bounds[2:])
    normalized = (coordinates - lower) / (upper - lower)
    inside = np.isfinite(normalized).all(axis=1) & ((0 <= normalized) & (normalized <= 1)).all(axis=1)
    idx = np.minimum((normalized[inside] * cells_per_axis).astype(int), cells_per_axis - 1)
    ids = idx[:, 0] + cells_per_axis * idx[:, 1]
    zones = {key: int(zone) for key, zone in zip((key for key, good in zip(samples, inside) if good), ids)}
    flows = np.zeros((cells_per_axis**2, cells_per_axis**2), dtype=int)
    for (vehicle, minute), origin in zones.items():
        destination = zones.get((vehicle, minute + minutes))
        if destination is not None:
            flows[origin, destination] += 1
    stay = int(flows.trace())
    np.fill_diagonal(flows, 0)
    return flows, stay, len(zones)


def compare_zone_flows(gps_samples, simulated_samples, net_path, *, cells_per_axis=4, minutes=15):
    """Compare road-active interzone transfers using a common grid and time lag."""
    from pyproj import Proj

    location = ET.parse(net_path).getroot().find("location")
    bounds = tuple(float(x) for x in location.attrib["convBoundary"].split(","))
    offset = np.asarray([float(x) for x in location.attrib["netOffset"].split(",")])
    project = Proj(location.attrib["projParameter"])
    xy = np.column_stack(project(*np.asarray(list(gps_samples.values())).T)) + offset
    obs, obs_stay, obs_points = _zone_transitions(gps_samples, xy, bounds, cells_per_axis, minutes)
    sim, sim_stay, sim_points = _zone_transitions(simulated_samples, np.asarray(list(simulated_samples.values())),
                                                  bounds, cells_per_axis, minutes)
    if not obs.sum() or not sim.sum():
        raise ValueError("Both populations require observed interzone movement")
    return {
        "scope": "Fixed-lag road-active same-vehicle movement between zones. Passenger trip endpoints are unavailable.",
        "cells_per_axis": cells_per_axis, "lag_minutes": minutes, "common_projected_bounds_m": bounds,
        "observed_in_grid_samples": obs_points, "simulated_in_grid_samples": sim_points,
        "observed_pairs": int(obs.sum()), "simulated_pairs": int(sim.sum()),
        "observed_same_zone_pairs_excluded": obs_stay, "simulated_same_zone_pairs_excluded": sim_stay,
        "observed_matrix": obs.tolist(), "simulated_matrix": sim.tolist(),
        "distance": distribution_comparison(sim, obs),
    }


def activity(trajectory_path):
    """Count road-active simulated operating-EV minutes by interval-start hour."""
    counts = [0] * 24
    with trajectory_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Day"] != "1" or row["Role"] != "GIG_WORKER" or row["Status"] not in MOVING_STATES:
                continue
            hours, minutes = (int(x) for x in row["Time"].split(":"))
            counts[((hours * 60 + minutes - 1) % 1440) // 60] += 1
    if not any(counts):
        raise ValueError("Simulation did not record road-active operating EVs")
    return counts


def compare(reference, trajectory_path):
    empirical = reference["moving_vehicle_minutes_by_hour"]
    simulated = activity(trajectory_path)
    distances = distribution_comparison(simulated, empirical)
    return {
        "reference": reference,
        "simulated_operating_road_minutes_by_hour": simulated,
        "reference_peak_hour": max(range(24), key=empirical.__getitem__),
        "simulated_peak_hour": max(range(24), key=simulated.__getitem__),
        "distance": distances,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gps", type=Path, required=True)
    parser.add_argument("--net", type=Path, required=True)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--include-radius", action="store_true")
    parser.add_argument("--include-zone-flows", action="store_true")
    args = parser.parse_args()
    if (args.include_radius or args.include_zone_flows) and args.trajectory is None:
        parser.error("Radius and zone flows require --trajectory")
    boundary = network_boundary(args.net)
    extracted = moving_samples(args.gps, boundary, args.date) if args.include_radius or args.include_zone_flows else None
    result = observation(args.gps, args.net, args.date, extracted=extracted)
    if args.trajectory:
        result = compare(result, args.trajectory)
    if extracted is not None:
        simulation = simulated_road_samples(args.trajectory)
    if args.include_radius:
        result["activity_radius"] = compare_radii(
            args.gps, boundary, args.date, args.trajectory, gps_samples=extracted[0], simulation=simulation)
    if args.include_zone_flows:
        result["zone_flows"] = compare_zone_flows(extracted[0], simulation[0], args.net)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

