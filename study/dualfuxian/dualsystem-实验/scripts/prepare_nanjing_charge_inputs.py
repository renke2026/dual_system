"""Prepare local battery and operating-EV recharge inputs for the 37-node case."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
import json
import math
from pathlib import Path
import random
import re
from xml.etree import ElementTree as ET

from nanjing_observed_charging import NANJING_PASSENGER_REFERENCE
from prepare_public_charge_rates import assign_recharge_size


TELEMETRY = "https://doi.org/10.5281/zenodo.13852045"
VEHICLE_TYPES = {"COMMUTER": "Private car", "GIG_WORKER": "Taxi"}
BATTERY_COLUMNS = ("Lower Whisker", "Q1 (25%)", "Median (50%)", "Q3 (75%)", "Upper Whisker")
ENERGY_EDGES = (0, 10, 20, 40, 60, 90, 200)
# Zhan et al., Fig. 4, defines the passenger-car high-power charging band.
FAST_POWER_MIN_KW = 20.0
RESIDENTIAL_STOCK = {
    "source": "https://www.nanjing.gov.cn/xxgkn/jytabljggk/2025njytabl/shizxta/202512/t20251203_5704812.html",
    "scope": "Nanjing citywide inventory through 2024; used as a scenario prior, not household access measurements",
    "private_charge_points": 173700,
    "nevs_promoted": 439980,
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def quantile_on_support(intervals, score, low, high, *, energy_weighted=False):
    """Interpolate within histogram bins, conditional on physical support."""
    pieces = []
    for left, right, mass in intervals:
        a, b = max(left, low), min(right, high)
        if b > a and mass > 0:
            support_mass = mass * (b - a) / (right - left)
            if energy_weighted:
                support_mass *= (a + b) / 2
            pieces.append((a, b, support_mass))
    if not pieces:
        raise ValueError(f"Observed histogram has no mass between {low} and {high}")
    target = score * math.fsum(mass for _, _, mass in pieces)
    for a, b, mass in pieces:
        if target <= mass:
            fraction = target / mass
            if energy_weighted:
                return math.sqrt(a * a + (b * b - a * a) * fraction)
            return a + (b - a) * fraction
        target -= mass
    return pieces[-1][1]


def operating_recharge_energy(score, headroom):
    # For similar daily energy demand, a car with half the recharge span contributes twice as many orders.
    bins = zip(ENERGY_EDGES[:-1], ENERGY_EDGES[1:], NANJING_PASSENGER_REFERENCE["energy_counts"])
    return quantile_on_support(bins, score, 0.0, headroom, energy_weighted=True)


def read_histogram(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    bins = []
    for row in rows:
        interval = re.fullmatch(r"[\[(]\s*([\d.]+)\s*,\s*([\d.]+)\s*[\])]", row["Interval"])
        if interval is None:
            raise ValueError(f"Unexpected charging power bin {row['Interval']}")
        low, high = (float(x) for x in interval.groups())
        if high <= low:
            raise ValueError(f"Nonincreasing charging power bin {row['Interval']}")
        bins.append((low, high, float(row["Height"]) * (high - low)))
    return bins


def rank_scores(size, seed, role, field):
    ranks = [(i + .5) / size for i in range(size)]
    random.Random(f"nanjing-charging:{seed}:{role}:{field}").shuffle(ranks)
    return ranks


def assign_residential_access(population, station_file, seed, inventory=RESIDENTIAL_STOCK):
    home_connectors = defaultdict(list)
    for station in ET.parse(station_file).getroot().findall("scs"):
        if station.get("zone_type") == "Home" and int(station.get("slots", 0)) > 0:
            home_connectors[station.attrib["edge"]].append(station.attrib["name"])

    commuters = [agent for agent in population if agent["profile"]["role_type"] == "COMMUTER"]
    eligible = []
    for agent in sorted(commuters, key=lambda item: item["id"]):
        trips = agent["schedule"]["trips"]
        if not trips:
            continue
        home = trips[0]["origin_loc"]
        if home["type"] == "Home" and home["edge_id"] in home_connectors:
            eligible.append((agent, sorted(home_connectors[home["edge_id"]])))

    prior = inventory["private_charge_points"] / inventory["nevs_promoted"]
    capacity = min(len(eligible), round(prior * len(commuters)))
    rng = random.Random(f"nanjing-residential-access:{seed}")
    for agent, stations in rng.sample(eligible, capacity):
        agent["profile"]["destination_charging"] = stations

    return inventory | {
        "private_points_per_nev": prior,
        "station_file_sha256": digest(station_file),
        "commuters": len(commuters),
        "commuters_with_a_mapped_home_connector": len(eligible),
        "commuters_assigned_home_access": capacity,
        "assignment": "Fixed sample of commuters with an SCS on their residential directed edge; access permits charging when energy is needed",
    }


def assign_workplace_access(population, station_file, *, seed=42, access_share=1.0):
    if not 0.0 <= access_share <= 1.0:
        raise ValueError("Workplace access share must be between zero and one")

    connectors = defaultdict(set)
    for station in ET.parse(station_file).getroot().findall("scs"):
        if station.get("zone_type") == "Work" and int(station.get("slots", 0)) > 0:
            connectors[station.attrib["edge"]].add(station.attrib["name"])

    workplace_stations = set().union(*connectors.values())
    cohorts = defaultdict(list)
    for agent in sorted(population, key=lambda item: item["id"]):
        profile = agent["profile"]
        if profile["role_type"] != "COMMUTER":
            continue
        if access_share < 1.0 and "destination_charging" in profile:
            profile["destination_charging"] = [
                station_id for station_id in profile["destination_charging"]
                if station_id not in workplace_stations
            ]
        work_stations = {
            station_id
            for trip in agent["schedule"]["trips"]
            if trip["dest_loc"]["type"] == "Work"
            for station_id in connectors.get(trip["dest_loc"]["edge_id"], ())
        }
        if work_stations:
            traits = profile.get("price_trait") or "", profile.get("anxiety_trait") or ""
            cohorts[traits].append((profile, work_stations))

    eligible = sum(len(cohort) for cohort in cohorts.values())
    targets = {traits: len(cohort) * access_share for traits, cohort in cohorts.items()}
    quotas = {traits: math.floor(target) for traits, target in targets.items()}
    remaining = round(eligible * access_share) - sum(quotas.values())
    by_fraction = sorted(cohorts, key=lambda traits: (quotas[traits] - targets[traits], traits))
    for traits in by_fraction[:remaining]:
        quotas[traits] += 1

    rng = random.Random(f"nanjing-workplace-access:{seed}")
    configured_stations = set()
    for traits, cohort in sorted(cohorts.items()):
        for profile, work_stations in rng.sample(cohort, quotas[traits]):
            existing = set(profile.get("destination_charging", ()))
            profile["destination_charging"] = sorted(existing | work_stations)
            configured_stations.update(work_stations)
    return {
        "station_file_sha256": digest(station_file),
        "requested_share_of_eligible_commuters": access_share,
        "commuters_with_matching_workplace_destinations": eligible,
        "commuters_with_workplace_access": sum(quotas.values()),
        "workplace_stations_with_matching_destinations": len(configured_stations),
        "assignment": "Seeded selection across commuter trait groups with a mapped workplace connector",
    }


def apply_private_start_prior(population, reference_file, *, public=False):
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    weights = reference["percent_by_hour"]
    if len(weights) != 24 or not all(math.isfinite(value) and value >= 0 for value in weights) or sum(weights) <= 0:
        raise ValueError("A nonempty 24-hour private charging-start distribution is required")
    eligible = [agent for agent in population if agent["profile"]["role_type"] == "COMMUTER"
                and (public or agent["profile"].get("destination_charging"))]
    field = "public_charge_start_weights" if public else "destination_charge_start_weights"
    for agent in eligible:
        agent["profile"][field] = weights
    if not eligible:
        raise ValueError("The charging-start prior needs eligible private vehicles")
    return {"reference": reference, "sha256": digest(reference_file), "vehicles": len(eligible),
            "scope": ("Local all-mode start-time prior applied to feasible optional public recharge windows. "
                      "Physical need and parking access determine eligibility."
                      if public else "Historical private-EV start-time weights among feasible windows, adjusted by relative "
                                     "cost for price-sensitive agents. Charging requires sufficient dwell, need and connector access.")}


def apply_private_target_prior(population, reference_file, seed, *, public=False, event_weighted=False):
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    bins = reference["bins_soc"]
    weights = reference["percent_by_bin"]
    expected = [[index / 10, (index + 1) / 10] for index in range(10)]
    if bins != expected or len(weights) != len(bins) or not all(
            math.isfinite(weight) and weight >= 0 for weight in weights) or not any(weights):
        raise ValueError("A nonempty distribution in ten consecutive SoC bins is required")
    intervals = [(low, high, weight) for (low, high), weight in zip(bins, weights)]
    eligible = sorted(
        (agent for agent in population if agent["profile"]["role_type"] == "COMMUTER"
         and (public or agent["profile"].get("destination_charging"))), key=lambda agent: agent["id"])
    if not eligible:
        raise ValueError("Assign destination charging access before attaching the target-SoC prior")
    stream = "public_target" if public else "destination_target"
    ranks = rank_scores(len(eligible), seed, "COMMUTER", stream)
    for agent, rank in zip(eligible, ranks):
        cycle = agent["schedule"]["recharge_cycle"]
        if event_weighted:
            reserve = cycle["reserve_soc"]
            # An owner with a smaller replenishment span contributes more sessions.
            shifted = [(low - reserve, high - reserve, weight) for low, high, weight in intervals]
            target = reserve + quantile_on_support(shifted, rank, 0.0, 1 - reserve, energy_weighted=True)
        else:
            target = quantile_on_support(intervals, rank, 0.0, 1.0)
        if public:
            cycle["top_soc"] = target if event_weighted else max(cycle["top_soc"], target)
        else:
            agent["profile"]["destination_charge_target_soc"] = target
    return {"reference": reference, "sha256": digest(reference_file), "vehicles": len(eligible),
            "seed": seed,
            "event_to_vehicle_weighting": ("Charge span above the cycling reserve"
                                            if event_weighted else None),
            "scope": ("Use the local all-mode private charging end-SoC distribution as a prior for public "
                      "recharge goals. The route and deadline still determine feasible routine stops."
                      if public else "Historical end-SoC prior for the desired target of eligible destination sessions")}


def prepare(agents_file, battery_file, power_file, output, rated_fast_kw, seed, station_file=None,
            private_start_reference=None, *, workplace_access=False, workplace_access_share=None,
            private_target_reference=None, residential_inventory=RESIDENTIAL_STOCK):
    import numpy as np

    population = json.loads(agents_file.read_text(encoding="utf-8-sig"))
    with battery_file.open(encoding="utf-8-sig", newline="") as stream:
        city_rows = {row["city_vehicle type"]: row for row in csv.DictReader(stream)}
    power = read_histogram(power_file)
    cohorts = defaultdict(list)
    for row in sorted(population, key=lambda agent: agent["id"]):
        cohorts[row["profile"]["role_type"]].append(row)

    summary = {}
    for role, agents in sorted(cohorts.items()):
        battery = city_rows[f"Nanjing_{VEHICLE_TYPES[role]}"]
        battery_quantiles = [float(battery[col]) for col in BATTERY_COLUMNS]
        if min(battery_quantiles) <= 0 or battery_quantiles != sorted(battery_quantiles):
            raise ValueError(f"Invalid Nanjing battery quantiles for {role}")
        capacity_ranks, power_ranks, energy_ranks = (
            rank_scores(len(agents), seed, role, field) for field in ("capacity", "power", "energy")
        )
        values = []
        for agent, capacity_rank, power_rank, energy_rank in zip(agents, capacity_ranks, power_ranks, energy_ranks):
            vehicle = agent["profile"]["vehicle"]
            schedule = agent["schedule"]
            cycle = schedule["recharge_cycle"]
            default_kwh = (cycle["top_soc"] - cycle["reserve_soc"]) * vehicle["capacity_kwh"]
            capacity = float(np.interp(capacity_rank, [0., .25, .50, .75, 1.], battery_quantiles))
            effective_rate = quantile_on_support(power, power_rank, FAST_POWER_MIN_KW, rated_fast_kw)
            if role == "GIG_WORKER":
                headroom = capacity * (1. - cycle["reserve_soc"])
                default_kwh = operating_recharge_energy(energy_rank, headroom)
            vehicle["capacity_kwh"] = capacity
            vehicle["max_charge_power_kw"] = round(effective_rate, 3)
            assigned_kwh = assign_recharge_size(agent, default_kwh)
            if role == "GIG_WORKER":
                cycle["preferred_refill_kwh"] = assigned_kwh
            values.append((capacity, effective_rate, assigned_kwh, schedule["initial_soc"]))
        stats = np.quantile(values, [.25, .5, .75], axis=0).T.tolist()
        summary[role] = dict(zip(("battery_kwh", "dc_kw", "recharge_span_kwh", "initial_soc"), stats))

    residential_access = (assign_residential_access(population, station_file, seed, residential_inventory)
                          if station_file else None)
    workplace = None
    if workplace_access or workplace_access_share is not None:
        if station_file is None:
            raise ValueError("Workplace access requires a station file")
        share = 1.0 if workplace_access_share is None else workplace_access_share
        workplace = assign_workplace_access(population, station_file, seed=seed, access_share=share)
    private_timing = apply_private_start_prior(population, private_start_reference) if private_start_reference else None
    private_target = apply_private_target_prior(population, private_target_reference, seed) if private_target_reference else None
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(population, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "seed": seed,
        "base_agents_sha256": digest(agents_file),
        "agents_sha256": digest(output),
        "battery_source": TELEMETRY,
        "battery_scope": ("Interpolation of the Nanjing vehicle-type boxplot. The published whiskers bound the "
                          "simulated capacities. The source does not identify them as fleet minima or maxima."),
        "battery_csv_sha256": digest(battery_file),
        "effective_rate_source": TELEMETRY,
        "effective_rate_scope": "Seven-city passenger-car histogram conditional on high-power service and connector rating",
        "effective_rate_power_range_kw": [FAST_POWER_MIN_KW, rated_fast_kw],
        "power_csv_sha256": digest(power_file),
        "operating_recharge_source": NANJING_PASSENGER_REFERENCE["source"],
        "operating_recharge_scope": "Local fast-charge energy marginal, weighted by energy for per-vehicle assignment. The refill preference applies to charge measured from station arrival, within battery headroom.",
        "commuter_recharge_scope": "Original planned-mileage and role charging-frequency estimate in kWh",
        "residential_access": residential_access,
        "residential_start_prior": private_timing if workplace is None else None,
        "workplace_access": workplace,
        "destination_start_prior": private_timing if workplace is not None else None,
        "destination_target_prior": private_target,
        "validation_reference": "Local charging-duration counts were not used to construct these inputs",
        "quartiles_by_role": summary,
    }
    output.with_suffix(".preparation.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata["quartiles_by_role"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", type=Path, required=True)
    parser.add_argument("--battery-boxplots", type=Path, required=True)
    parser.add_argument("--power-histogram", type=Path, required=True)
    parser.add_argument("--station-file", type=Path, help="Use eligible residential SCSs and the Nanjing city inventory to assign access")
    parser.add_argument("--private-start-reference", type=Path, help="Local private-EV charging start profile used as a historical timing prior")
    parser.add_argument("--private-target-reference", type=Path, help="Local private-EV end-SoC distribution used as a historical target prior")
    parser.add_argument("--workplace-access", action="store_true",
                        help="Open existing shared slow connectors at the planned work destinations")
    parser.add_argument("--workplace-access-share", type=float,
                        help="Offer workplace access to a share of commuters with a matching slow connector")
    parser.add_argument("--rated-fast-kw", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.workplace_access or args.workplace_access_share is not None) and args.station_file is None:
        parser.error("Workplace access requires --station-file")
    prepare(args.agents, args.battery_boxplots, args.power_histogram, args.output, args.rated_fast_kw, args.seed,
            args.station_file, args.private_start_reference, workplace_access=args.workplace_access,
            workplace_access_share=args.workplace_access_share,
            private_target_reference=args.private_target_reference)

