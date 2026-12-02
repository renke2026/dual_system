"""Build reproducible weekday demand on the high-resolution Nanjing road graph."""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from xml.etree import ElementTree as ET

from prepare_nanjing_workload import npc_departures, stratified_sample
from prepare_sumo_traffic import (
    MILEAGE_SOURCE,
    calibrate_commuters,
    calibrate_taxi_tours,
    initialize_recharge_cycles,
    mileage_boxplot,
    prepare_controlled_schedules,
    taxi_activity,
)
from src.env.map import CityMap
from src.env.sumo_interface import SumoManager
from src.env.traci_backend import traci


LAND_USE = {
    "Home": {"building.apartments", "building.house", "building.residential",
             "building.dormitory", "landuse.residential"},
    "Work": {"building.commercial", "building.industrial", "building.office", "building.retail",
             "building.school", "building.university", "amenity.school", "amenity.university",
             "landuse.commercial", "landuse.industrial", "office"},
    "Relax": {"leisure.park", "leisure.pitch", "leisure.sports_centre",
              "amenity.restaurant", "amenity.cafe", "amenity.cinema"},
}


def locate_activities(sumo, polygons):
    place_types = {name: role for role, names in LAND_USE.items() for name in names}
    anchors = defaultdict(Counter)
    with gzip.open(polygons, "rb") as stream:
        for _, place in ET.iterparse(stream, events=("end",)):
            role = place_types.get(place.get("type"))
            if role and place.tag in ("poly", "poi"):
                if place.tag == "poi":
                    x, y = float(place.attrib["x"]), float(place.attrib["y"])
                else:
                    points = [tuple(map(float, p.split(","))) for p in place.attrib["shape"].split()]
                    x = sum(p[0] for p in points) / len(points)
                    y = sum(p[1] for p in points) / len(points)
                edge, _, lane = traci.simulation.convertRoad(x, y, vClass="passenger")
                if edge and not edge.startswith(":") and traci.lane.getLength(f"{edge}_{lane}") > 5:
                    anchors[role][edge] += 1
            place.clear()
    return anchors


def sample_connected_activity_edges(sumo, anchors, seed, per_type):
    if not anchors["Home"]:
        raise ValueError("The OSM extract provides no residential passenger-road anchors")
    key_edge = anchors["Home"].most_common(1)[0][0]
    rng = random.Random(seed)
    chosen = {}
    for role in LAND_USE:
        # Weighted sampling without replacement preserves the concentration of mapped land uses.
        weighted = sorted((-math.log(1.0 - rng.random()) / count, edge)
                          for edge, count in sorted(anchors[role].items()))
        connected = []
        for _, edge in weighted:
            if math.isfinite(sumo.route_length_km(key_edge, edge) + sumo.route_length_km(edge, key_edge)):
                connected.append(edge)
                if len(connected) == per_type:
                    break
        if len(connected) < 2:
            raise ValueError(f"Few connected passenger-road anchors for {role}")
        chosen[role] = connected
    return chosen


def write_activity_zones(output, selected):
    root = ET.Element("additional")
    for role, edges in selected.items():
        zone = ET.SubElement(root, "taz", id=role)
        for edge in sorted(edges):
            ET.SubElement(zone, "tazSource", id=edge, weight="1")
            ET.SubElement(zone, "tazSink", id=edge, weight="1")
    ET.indent(root)
    taz = output / "nanjing.taz.xml"
    ET.ElementTree(root).write(taz, encoding="utf-8", xml_declaration=True)
    types = output / "nanjing_taz_type.txt"
    types.write_text("".join(f"{role}: {role}\n" for role in selected), encoding="utf-8")
    return taz, types


def assign_destination_charging(agents, station_file):
    stations_by_edge = defaultdict(list)
    for station in ET.parse(station_file).getroot().findall("scs"):
        stations_by_edge[station.attrib["edge"]].append(station.attrib["name"])
    counts = Counter()
    station_ids = set()
    for agent in agents:
        trips = agent["schedule"]["trips"]
        # An origin is an activity location with a scheduled departure. The
        # shared controller checks the actual dwell, energy need, and capacity.
        edges = {trip["origin_loc"]["edge_id"] for trip in trips}
        access = sorted({station for edge in edges for station in stations_by_edge.get(edge, ())})
        profile = agent["profile"]
        profile["destination_charging"] = access
        if access:
            counts[profile["role_type"]] += 1
            station_ids.update(access)
    return {"rule": "Slow-charger access at a scheduled activity origin on the same directed edge",
            "eligible_vehicles_by_role": dict(counts), "eligible_stations": len(station_ids)}


def prepare(args):
    read = lambda path: json.loads(path.read_text(encoding="utf-8-sig"))
    npcs = read(args.mobility)
    agents = read(args.agents)
    reference = read(args.reference)
    network = args.network / "nanjing.net.xml"
    polygons = args.network / "osm.poly.xml.gz"
    observations = args.observations
    mileage = observations / "daily_distance.csv"
    activity = observations / "traffic_activity.csv"
    frequency = observations / "charging_frequency.csv"
    commuter = mileage_boxplot(mileage, "Private car")[1:-1]
    taxi = mileage_boxplot(mileage, "Taxi")
    args.output.mkdir(parents=True, exist_ok=False)

    sumo = SumoManager(str(network), gui=False, track_distance=True)
    sumo.start()
    try:
        anchors = locate_activities(sumo, polygons)
        selected = sample_connected_activity_edges(sumo, anchors, args.seed, args.anchors_per_type)
        taz, types = write_activity_zones(args.output, selected)
        city = CityMap(str(network), str(taz), str(types))
        rng = random.Random(args.seed)
        for car in npcs:
            car["initial_edge_id"] = rng.choice(selected["Home"])
            car["is_electric"] = False
            if car["role_type"] == "COMMUTER":
                work = [edge for edge in selected["Work"] if edge != car["initial_edge_id"]]
                car["work_edge_id"] = rng.choice(work)
        calibrate_commuters(npcs, city, sumo, commuter, args.seed, balance_endpoints=True,
                            condition_on_network=True)
        taxis = calibrate_taxi_tours(npcs, city, sumo, taxi, taxi_activity(activity), args.seed,
                                   all_day=True)
        controlled = prepare_controlled_schedules(
            agents, npcs, city, sumo, args.seed,
            deadline_slack_s=reference["controlled_demand"]["scenario_deadline_slack_seconds_by_role"],
            use_zone_types=True,
        )
        available = len(npcs)
        npcs = stratified_sample(npcs, args.background_vehicles, args.seed)
        commuters = calibrate_commuters(npcs, city, sumo, commuter, args.seed, balance_endpoints=True,
                                         condition_on_network=True)
    finally:
        sumo.close()

    initialization = initialize_recharge_cycles(agents, frequency, args.seed)
    station_file = args.network / "nanjing.cs.price.xml"
    destination_charging = assign_destination_charging(agents, station_file)
    departures = Counter(int(time[:2]) for vehicle in npcs for time in npc_departures(vehicle))
    data = {
        "nanjing_agents.json": agents,
        "nanjing_npcs.json": npcs,
        "demand_preparation.json": {
            "seed": args.seed,
            "background": len(npcs),
            "available_background_templates": available,
            "background_vehicles_requested": args.background_vehicles,
            "controlled": len(agents),
            "background_by_role": dict(Counter(car["role_type"] for car in npcs)),
            "background_departures_by_hour": [departures[hour] for hour in range(24)],
            "mapped_activity_edges": {role: len(edges) for role, edges in anchors.items()},
            "sampled_activity_edges": {role: len(edges) for role, edges in selected.items()},
            "commuter": commuters,
            "taxi": taxis,
            "controlled_demand": controlled,
            "battery_initialization": initialization,
            "destination_charging": destination_charging,
            "observed_mileage_source": MILEAGE_SOURCE,
            "demand_scope": "Synthetic weekday tours with OSM activity locations and EV mileage references",
            "input_sha256": {
                f.name: sha256(f.read_bytes()).hexdigest()
                for f in (args.mobility, args.agents, args.reference, mileage, activity, frequency,
                          polygons, network, station_file)
            },
        },
    }
    for filename, payload in data.items():
        (args.output / filename).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(agents)} controlled EVs and {len(npcs)} traffic NPCs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("network", "mobility", "agents", "reference", "observations", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--background-vehicles", type=int, required=True,
                   help="Explicit scenario size drawn from the available background templates")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--anchors-per-type", type=int, default=120)
    prepare(p.parse_args())


if __name__ == "__main__":
    main()
