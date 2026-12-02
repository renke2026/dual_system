"""Select and document the background workload for the full Nanjing road network."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET


def npc_departures(vehicle):
    if "planned_trips" in vehicle:
        return [trip["depart_time"] for trip in vehicle["planned_trips"]]
    return [vehicle["first_trip_time"], vehicle["return_trip_time"]]


def peak_hour_inputs(npcs, agents, hour):
    for vehicle in npcs:
        trips = vehicle.get("planned_trips")
        if trips is None:
            trips = [{"depart_time": vehicle["first_trip_time"], "destination_edge": vehicle["work_edge_id"]},
                     {"depart_time": vehicle["return_trip_time"], "destination_edge": vehicle["initial_edge_id"]}]
        for trip in trips:
            if int(trip["depart_time"][:2]) < hour:
                vehicle["initial_edge_id"] = trip["destination_edge"]
        vehicle["planned_trips"] = [trip for trip in trips if int(trip["depart_time"][:2]) == hour]
    peak_agents = []
    for vehicle in agents:
        trips = [trip for trip in vehicle["schedule"]["trips"]
                 if datetime.fromisoformat(trip["depart_time"]).hour == hour]
        if trips:
            vehicle["schedule"]["trips"] = trips
            peak_agents.append(vehicle)
    return peak_agents


def reference_flow(path, commuter_start):
    for _, interval in ET.iterparse(path, events=("end",)):
        if interval.tag != "interval":
            continue
        start, end = (float(interval.attrib[key]) for key in ("begin", "end"))
        if start <= commuter_start < end:
            departures = sum(int(edge.get("arrived", "0")) for edge in interval)
            sampled = sum(float(edge.get("sampledSeconds", "0")) for edge in interval)
            waiting = sum(float(edge.get("waitingTime", "0")) for edge in interval)
            return dict(start_s=start, end_s=end, completed_road_legs=departures,
                        waiting_share=waiting / sampled, equivalent_hourly_clearance=departures * 3600 / (end - start))
        interval.clear()
    raise ValueError("The SUMO output does not cover the first commuter departures")


def stratified_sample(npcs, keep, seed):
    if not 0 <= keep <= len(npcs):
        raise ValueError(f"Requested {keep} background vehicles from {len(npcs)} available templates")
    if keep == len(npcs):
        return npcs.copy()
    strata = defaultdict(list)
    for vehicle in npcs:
        strata[vehicle["role_type"], npc_departures(vehicle)[0][:2]].append(vehicle)
    sizes = {key: len(vehicles) * keep / len(npcs) for key, vehicles in strata.items()}
    quotas = {key: int(size) for key, size in sizes.items()}
    remainders = sorted(strata, key=lambda key: (-(sizes[key] - quotas[key]), key))
    for key in remainders[:keep - sum(quotas.values())]:
        quotas[key] += 1
    selected = set()
    for key, cohort in strata.items():
        ranked = sorted(cohort, key=lambda v: sha256(f'{seed}/{v["id"]}'.encode()).digest())
        selected.update(vehicle["id"] for vehicle in ranked[:quotas[key]])
    return [vehicle for vehicle in npcs if vehicle["id"] in selected]


def condition_commuter_locations(npcs, network, taz, types, mileage, seed):
    from prepare_sumo_traffic import CityMap, SumoManager, calibrate_commuters, mileage_boxplot

    cutoffs = mileage_boxplot(mileage, "Private car")[1:-1]
    city = CityMap(str(network), str(taz), str(types))
    sumo = SumoManager(str(network), gui=False, track_distance=True)
    sumo.start()
    try:
        return calibrate_commuters(npcs, city, sumo, cutoffs, seed, balance_endpoints=True,
                                   condition_on_network=True)
    finally:
        sumo.close()


def prepare(npc_file, agent_file, edge_file, output, seed, *, count=None, network=None, mileage=None,
            peak_hour_only=False):
    npcs = json.loads(npc_file.read_text(encoding="utf-8-sig"))
    agents = json.loads(agent_file.read_text(encoding="utf-8-sig"))
    controlled = Counter(datetime.fromisoformat(trip["depart_time"]).hour
                         for vehicle in agents for trip in vehicle["schedule"]["trips"])
    offered = Counter(int(time[:2]) for vehicle in npcs for time in npc_departures(vehicle))
    metadata = dict(scope="Synthetic traffic workload with an explicitly selected fleet size")
    if edge_file is not None:
        earliest_commute = min(vehicle["first_trip_time"] for vehicle in npcs if vehicle["role_type"] == "COMMUTER")
        hour, minute = map(int, earliest_commute.split(":"))
        clearance = reference_flow(edge_file, 3600 * hour + 60 * minute)
        rate = min(1.0, min((clearance["equivalent_hourly_clearance"] - controlled[h]) / legs
                            for h, legs in offered.items()))
        if rate <= 0:
            raise ValueError("The sample interval yielded no positive workload estimate")
        count = math.floor(rate * len(npcs))
        metadata.update(scope="Synthetic pilot workload estimated from one pre-gridlock interval",
                        reference_edge_output=str(edge_file.resolve()), reference_clearance=clearance)
    selected = stratified_sample(npcs, count, seed)
    if network is not None:
        taz = npc_file.with_name("nanjing.taz.xml")
        types = npc_file.with_name("nanjing_taz_type.txt")
        metadata["commuter"] = condition_commuter_locations(selected, network, taz, types, mileage, seed)
    selected_hours = Counter(int(time[:2]) for vehicle in selected for time in npc_departures(vehicle))
    metadata.update(offered_background_vehicles=len(npcs), selected_background_vehicles=count,
                    controlled_vehicles=len(agents), seed=seed,
                    sampling_fraction=count / len(npcs) if npcs else 0.0,
                    selected_background_by_role=dict(Counter(vehicle["role_type"] for vehicle in selected)),
                    controlled_departures_by_hour=[controlled[h] for h in range(24)],
                    offered_npc_departures_by_hour=[offered[h] for h in range(24)],
                    selected_npc_departures_by_hour=[selected_hours[h] for h in range(24)])
    output.mkdir(parents=True, exist_ok=False)
    if peak_hour_only:
        start = max(range(24), key=lambda hour: selected_hours[hour] + controlled[hour])
        peak_agents = peak_hour_inputs(selected, agents, start)
        metadata["peak_test"] = dict(start_hour=start, end_hour=start + 1,
                                     background_legs=selected_hours[start], controlled_legs=controlled[start],
                                     departing_background_vehicles=sum(bool(vehicle["planned_trips"]) for vehicle in selected),
                                     departing_controlled_vehicles=len(peak_agents),
                                     initial_positions="Earlier planned arrivals are complete; the road starts empty")
        (output / "nanjing_agents.json").write_text(
            json.dumps(peak_agents, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "nanjing_npcs.json").write_text(json.dumps(selected, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "workload_calibration.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("npcs", "agents", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--background-vehicles", type=int)
    size.add_argument("--edge-output", type=Path, help="Legacy pilot sizing from one SUMO output interval")
    parser.add_argument("--network", type=Path, help="SUMO net.xml for assigning feasible commuter activity locations")
    parser.add_argument("--mileage", type=Path, help="Observed daily mileage CSV used to report commuter mileage bands")
    parser.add_argument("--peak-hour-only", action="store_true",
                        help="Keep only the busiest hour's departures and initialize at scheduled activity locations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.network is None) != (args.mileage is None):
        parser.error("--network and --mileage must be given together")
    prepare(args.npcs, args.agents, args.edge_output, args.output, args.seed,
            count=args.background_vehicles, network=args.network, mileage=args.mileage,
            peak_hour_only=args.peak_hour_only)


if __name__ == "__main__":
    main()
