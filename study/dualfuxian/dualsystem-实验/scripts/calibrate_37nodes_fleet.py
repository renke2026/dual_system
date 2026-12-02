"""Build a 37-node fleet with separate road demand and vehicle composition inputs."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import random
from xml.etree import ElementTree as ET

from prepare_sumo_traffic import CityMap, SumoManager, initialize_recharge_cycles, prepare_controlled_schedules
from calibrate_nanjing_operating_tours import assign_operating_reserves, digest, inputs_for_run, read_json, write_agents
from prepare_nanjing_charge_inputs import RESIDENTIAL_STOCK, apply_private_target_prior, prepare as prepare_charging


INVENTORY = {
    "civil_automobiles": 3222043,
    "civil_automobiles_source": "https://tjj.nanjing.gov.cn/material/njnj_2024/jiaotongyunshu/8-6.html",
    "nevs_promoted": 280000,
    "reported_station_sites": 3300,
    "public_charge_points": 30168,
    "private_charge_points": 95395,
    "source": "https://www.nanjing.gov.cn/xxgkn/jytabljggk/2024njytabl/shizxta/202411/t20241120_5013533.html",
    "scope": "Nanjing year-end 2023 municipal infrastructure and NEV stock reference",
    "taxi_and_ride_hailing": 55000,
    "taxi_stock_source": "https://xxgk.mot.gov.cn/jigou/zcyjs/202401/P020241119556427511542.pdf",
    "taxi_nev_share_prior": 0.8836,
    "taxi_nev_share_source": "https://jtj.nanjing.gov.cn/njsjtysj/202409/P020241218596763990827.pdf",
    "national_bev_nev_ratio": 1552 / 2041,
    "national_bev_nev_ratio_source": "https://www.ndrc.gov.cn/fggz/fgzy/shgqhy/202407/t20240730_1392076.html",
}


def fleet_counts(station_file):
    sites = [s for s in ET.parse(station_file).getroot().findall("fcs")
             if int(s.attrib["slots"]) > 0]
    if not sites:
        raise ValueError("The reference case needs active public charging sites")
    scale = len(sites) / INVENTORY["reported_station_sites"]
    size = round(scale * INVENTORY["civil_automobiles"])
    operators = round(scale * INVENTORY["taxi_and_ride_hailing"])
    bev_share_of_nev = INVENTORY["national_bev_nev_ratio"]
    # Apply the registration-based priors consistently to the same representative scale.
    nev = round(scale * INVENTORY["nevs_promoted"])
    operator_nev = round(scale * INVENTORY["taxi_and_ride_hailing"] * INVENTORY["taxi_nev_share_prior"])
    bev = round(scale * INVENTORY["nevs_promoted"] * bev_share_of_nev)
    operator_bev = round(scale * INVENTORY["taxi_and_ride_hailing"] * INVENTORY["taxi_nev_share_prior"]
                         * bev_share_of_nev)
    counts = {
        "COMMUTER": {"BEV": bev - operator_bev,
                     "OTHER_NEV": nev - operator_nev - bev + operator_bev,
                     "CONVENTIONAL": size - operators - nev + operator_nev},
        "GIG_WORKER": {"BEV": operator_bev, "OTHER_NEV": operator_nev - operator_bev,
                       "CONVENTIONAL": operators - operator_nev},
    }
    if any(count < 0 for role_counts in counts.values() for count in role_counts.values()):
        raise ValueError("The city reference implies an inconsistent fleet mix")
    return counts, {
        "reference": INVENTORY,
        "model_fcs_sites": len(sites),
        "model_fcs_slots": sum(int(s.attrib["slots"]) for s in sites),
        "nominal_scale_by_site": scale,
        "interpretation": (
            "Citywide registered automobiles per reported charging-station site provide a normalization "
            "for the stylized network. The model sites represent typical service areas. Daily vehicle "
            "activation and the mapping of ordinary vehicles to commuter itineraries are scenario assumptions. "
            "The national BEV fraction supplies a powertrain prior because a matching local breakdown is unavailable. "
            "Other NEVs contribute road demand without metered charging."
        ),
    }


def stock_based_counts(reference, size):
    """Allocate a fixed road cohort from a citywide passenger-fleet estimate."""
    city = reference["city_inventory"]
    yearbook = reference["previous_year_vehicle_types"]
    if min(city["motor_vehicles"], yearbook["motor_vehicles"], size) <= 0:
        raise ValueError("Motor-vehicle stocks and the selected cohort size must be positive")
    multiplier = city["motor_vehicles"] / yearbook["motor_vehicles"]
    civil = yearbook["civil_autos"] * multiplier
    passengers = (yearbook["passenger_autos"] - yearbook["large_passenger_autos"]) * multiplier
    bev = city["new_energy_vehicles"] * reference["national_bev_share_of_nevs"]
    ride_hail, taxi = (reference[role] for role in ("ride_hailing", "patrol_taxis"))
    operating_stock = sum(item["vehicles"] for item in (ride_hail, taxi))
    operating_nev = sum(item["vehicles"] * item["nev_share"] for item in (ride_hail, taxi))
    operating_bev = sum(item["vehicles"] * item["bev_share"] for item in (ride_hail, taxi))
    if not 0 <= operating_stock < passengers <= civil:
        raise ValueError("Operating, passenger, and automotive stocks must be nested")
    # Apply residual automotive shares to the ordinary passenger segment after removing hired rides.
    ordinary_share = (passengers - operating_stock) / (civil - operating_stock)
    ordinary_nev = (city["new_energy_vehicles"] - operating_nev) * ordinary_share
    ordinary_bev = (bev - operating_bev) * ordinary_share
    stocks = {
        "COMMUTER": {"BEV": ordinary_bev, "OTHER_NEV": ordinary_nev - ordinary_bev,
                     "CONVENTIONAL": passengers - operating_stock - ordinary_nev},
        "GIG_WORKER": {"BEV": operating_bev, "OTHER_NEV": operating_nev - operating_bev,
                       "CONVENTIONAL": operating_stock - operating_nev},
    }
    weights = {(role, powertrain): stock for role, row in stocks.items() for powertrain, stock in row.items()}
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("The stock reference must imply nonnegative fleet counts")
    quotas = {cell: size * weight / passengers for cell, weight in weights.items()}
    allocation = {cell: math.floor(quota) for cell, quota in quotas.items()}
    remainder_order = sorted(quotas, key=lambda cell: (allocation[cell] - quotas[cell], cell))
    for cell in remainder_order[:size - sum(allocation.values())]:
        allocation[cell] += 1
    counts = {role: {powertrain: allocation[role, powertrain] for powertrain in row}
              for role, row in stocks.items()}
    return counts, {
        "reference": reference,
        "estimated_civil_autos": civil,
        "estimated_nonlarge_passenger_autos": passengers,
        "estimated_stock_by_role_and_powertrain": stocks,
        "interpretation": (
            "Prior-year vehicle-type shares estimate the passenger denominator. After excluding registered "
            "hired rides, ordinary passenger powertrain shares are proxied by the remaining automotive stock. "
            "Registered stocks give composition priors; daily activation and road capacity are scenario inputs. "
            "Other NEVs contribute road demand without metered charging."
        ),
    }


def represented_npc(agent):
    trips = agent["schedule"]["trips"]
    role = agent["profile"]["role_type"]
    return {
        "id": agent.get("mobility_source_id", agent["id"]),
        "role_type": role,
        "strategy": "NONE",
        "initial_edge_id": trips[0]["origin_loc"]["edge_id"],
        "work_edge_id": trips[0]["dest_loc"]["edge_id"] if role == "COMMUTER" else None,
        "first_trip_time": datetime.fromisoformat(trips[0]["depart_time"]).strftime("%H:%M"),
        "return_trip_time": datetime.fromisoformat(trips[-1]["depart_time"]).strftime("%H:%M"),
        "planned_trips": [
            {"depart_time": datetime.fromisoformat(trip["depart_time"]).strftime("%H:%M"),
             "destination_edge": trip["dest_loc"]["edge_id"]}
            for trip in trips
        ],
    }


def sample_templates(pool, count, rng):
    result = []
    if count and not pool:
        raise ValueError("No observed mobility templates for a represented role")
    while len(result) < count:
        result.extend(rng.sample(pool, min(len(pool), count - len(result))))
    return result


def expand_fleet(source_agents, source_npcs, counts, seed):
    mobility = defaultdict(list)
    personas = defaultdict(list)
    for agent in source_agents:
        role = agent["profile"]["role_type"]
        mobility[role].append(represented_npc(agent))
        personas[role].append(agent)
    for npc in source_npcs:
        if npc["role_type"] != "COMMUTER":
            continue
        template = dict(npc)
        template["planned_trips"] = [
            {"depart_time": npc["first_trip_time"], "destination_edge": npc["work_edge_id"]},
            {"depart_time": npc["return_trip_time"], "destination_edge": npc["initial_edge_id"]},
        ]
        mobility["COMMUTER"].append(template)

    agents, promoted, background = [], [], []
    for role, powertrains in counts.items():
        rng = random.Random(f"fleet-mobility:{seed}:{role}")
        templates = sample_templates(mobility[role], sum(powertrains.values()), rng)
        rng.shuffle(templates)
        profile_rng = random.Random(f"fleet-persona:{seed}:{role}")
        profiles = sample_templates(personas[role], powertrains["BEV"], profile_rng)
        for index, template in enumerate(templates):
            if index < len(profiles):
                vehicle_id = f"agent_fleet_{role}_{index + 1:05d}"
                row = deepcopy(profiles[index])
                row["id"] = vehicle_id
                profile = row["profile"]
                profile.update(agent_id=vehicle_id, name=vehicle_id)
                for field in ("destination_charging", "destination_charge_start_weights",
                              "destination_charge_target_soc"):
                    profile.pop(field, None)
                row["schedule"]["agent_id"] = vehicle_id
                agents.append(row)
                promoted.append(dict(template, id=f"mobility_{role}_{index + 1:05d}"))
            else:
                powertrain = ("OTHER_NEV" if index < len(profiles) + powertrains["OTHER_NEV"]
                              else "CONVENTIONAL")
                background.append(dict(template, id=f"NPC_{role}_{index + 1:05d}",
                                       strategy="NONE", initial_soc=0.0, is_electric=False,
                                       powertrain=powertrain, template_id=template["id"]))
    return agents, promoted, background


def planned_departures(agents, background):
    hours = Counter(int(leg["depart_time"][:2]) for row in background for leg in row["planned_trips"])
    hours.update(datetime.fromisoformat(leg["depart_time"]).hour
                 for row in agents for leg in row["schedule"]["trips"])
    return [hours[hour] for hour in range(24)]


def prepare(args):
    run, files = inputs_for_run(args.source_manifest)
    seed = run["runtime"]["seed"]
    if args.fleet_reference:
        counts, scale = stock_based_counts(read_json(args.fleet_reference), args.total_vehicles)
        scale["reference_sha256"] = digest(args.fleet_reference)
    else:
        counts, scale = fleet_counts(files["station_file"])
    source_agents = read_json(files["agents_file"])
    agents, promoted, background = expand_fleet(source_agents, read_json(files["npcs_file"]), counts, seed)
    city = CityMap(str(files["net_file"]), str(files["taz_file"]), str(files["type_file"]),
                   deterministic_locations=True)
    sumo = SumoManager(str(files["net_file"]), gui=False, track_distance=True)
    sumo.start()
    try:
        schedules = prepare_controlled_schedules(agents, promoted, city, sumo, seed)
    finally:
        sumo.close()
    if promoted or schedules["promoted_background_profiles"] != len(agents):
        raise RuntimeError("Fleet mobility legs were not assigned exactly once")
    recharge = initialize_recharge_cycles(agents, args.frequency, seed)

    args.output.mkdir(parents=True, exist_ok=False)
    basic_agents = args.output / "agents_mobility.json"
    agent_file = args.output / "37nodes_agents.json"
    npc_file = args.output / "37nodes_npcs.json"
    basic_agents.write_text(json.dumps(agents, indent=2) + "\n", encoding="utf-8")
    npc_file.write_text(json.dumps(background, indent=2) + "\n", encoding="utf-8")
    prepare_charging(basic_agents, args.battery, args.power, agent_file, args.rated_fast_kw, seed,
                     files["station_file"], args.private_start, workplace_access_share=args.workplace_access_share,
                     private_target_reference=args.private_target,
                     residential_inventory=RESIDENTIAL_STOCK if args.fleet_reference else INVENTORY)
    charge_inputs = {}
    if args.operating_reserve or args.private_public_target:
        population = read_json(agent_file)
        if args.operating_reserve:
            charge_inputs["operating_reserve_calibration"] = assign_operating_reserves(
                population, args.operating_reserve, seed)
        if args.private_public_target:
            charge_inputs["private_public_target_prior"] = apply_private_target_prior(
                population, args.private_target, seed, public=True)
        write_agents(population, agent_file, agent_file, charge_inputs)
    hours = planned_departures(agents, background)
    report = scale | {
        "source_manifest": str(args.source_manifest.resolve()),
        "seed": seed,
        "vehicles": len(agents) + len(background),
        "rule_controlled_bevs": len(agents),
        "background_vehicles": len(background),
        "llm_vehicles": 0,
        "counts_by_role_and_powertrain": counts,
        "operating_mobility_templates": sum(row["profile"]["role_type"] == "GIG_WORKER" for row in source_agents),
        "mobility_templates": "Prepared commuter schedules and operating tours in the source SUMO run",
        "recharge_cycle": recharge,
        "input_files": {name: {"path": str(path.resolve()), "sha256": digest(path)}
                        for name, path in (files | {"agents_file": agent_file, "npcs_file": npc_file}).items()},
        "planned_road_legs_by_hour": hours,
        "peak_hour": max(range(24), key=hours.__getitem__),
        "road_capacity_status": "pending peak-window SUMO validation",
    }
    (args.output / "fleet_calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("vehicles", "counts_by_role_and_powertrain",
                                                  "planned_road_legs_by_hour", "peak_hour")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-manifest", "frequency", "battery", "power", "private-start", "private-target", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rated-fast-kw", type=float, required=True)
    parser.add_argument("--workplace-access-share", type=float)
    parser.add_argument("--fleet-reference", type=Path)
    parser.add_argument("--total-vehicles", type=int)
    parser.add_argument("--operating-reserve", type=Path)
    parser.add_argument("--private-public-target", action="store_true")
    args = parser.parse_args()
    if (args.fleet_reference is None) != (args.total_vehicles is None):
        parser.error("--fleet-reference and --total-vehicles are required together")
    prepare(args)


if __name__ == "__main__":
    main()
