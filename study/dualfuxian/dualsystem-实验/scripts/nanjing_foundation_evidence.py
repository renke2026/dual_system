"""Assemble city-matched traffic and charging evidence for a 37-node SUMO day."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta
from hashlib import file_digest
import json
from math import fsum
from pathlib import Path

import numpy as np

from distribution_metrics import grouped_share_errors, hourly_share_fit
from nanjing_observed_charging import NANJING_PASSENGER_REFERENCE, simulated_sessions
from nanjing_results import load_run
from nanjing_taxi_activity import compare
from paper_tables import read_rows
from verify_foundation_power import evaluate as verify_power


MULTISITE_ARRIVAL_SOC = {
    "source": "https://doi.org/10.1016/j.eng.2025.01.015",
    "scope": "Light-duty EVs at five Beijing public fast-charging stations in different functional zones",
    "figure": "Figure 3(d)",
    "observed_station_median_range": [.34, .44],
}

NANJING_CHARGE_VOLUME_2023 = {
    "source": "https://www.nanjing.gov.cn/xxgkn/jytabljggk/2024njytabl/shizxta/202411/t20241120_5014126.html",
    "annual_metered_kwh": 727_000_000,
    "year_end_nevs": 280_000,
    "calendar_days": 365,
    "scope": "Citywide reported charging volume per year-end NEV and calendar day. "
             "A scale reference across vehicle classes and days.",
}

NANJING_CHARGE_VOLUME_2024 = {
    "source": "https://www.nanjing.gov.cn/xxgkn/jytabljggk/2025njytabl/shirddbjy/202512/t20251205_5706074.html",
    "inventory_source": "https://www.nanjing.gov.cn/xxgkn/jytabljggk/2025njytabl/shizxta/202512/t20251203_5704812.html",
    "annual_metered_kwh": 937_000_000,
    "year_end_nevs_promoted": 439_980,
    "calendar_days": 366,
    "scope": "Citywide reported charging volume per cumulatively promoted NEV and calendar day. "
             "This is a scale reference with different vehicle and observation coverage.",
}

POOLED_LOAD_ROLES = {"COMMUTER": "Private car", "GIG_WORKER": "Taxi"}


def load_pooled_profile(path, *, power_levels=(1, 2, 3)):
    if not power_levels or len(set(power_levels)) != len(power_levels) or set(power_levels) - {1, 2, 3}:
        raise ValueError("Select unique published charging power levels from P1, P2 and P3")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {int(row[""]): row for row in csv.DictReader(stream)}
    columns = {role: [f"{label}_P{level}_workday" for level in power_levels]
               for role, label in POOLED_LOAD_ROLES.items()}
    if 288 in rows and all(rows[0][key] == rows[288][key] for names in columns.values() for key in names):
        rows.pop(288)
    if set(rows) != set(range(288)):
        raise ValueError("The workday reference must contain one day in five-minute intervals")
    loads = {role: np.asarray([fsum(float(rows[i][key]) for key in names) for i in range(288)])
             for role, names in columns.items()}
    if any(not np.isfinite(values).all() or (values < 0).any() or not values.sum() for values in loads.values()):
        raise ValueError("Invalid observed workday charging load")
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    reference = {
        "source": "https://doi.org/10.1038/s44333-024-00023-3",
        "dataset": "https://doi.org/10.5281/zenodo.13852045",
        "reference_sha256": checksum,
        "scope": "Published 2020–2021 workday charging power by EV type, pooled seven-city sample (Fig. 3). "
                 "The temporal profile is a transfer benchmark; no Nanjing feeder observations are implied.",
        "by_role_hourly_kw": {role: values.reshape(24, 12).mean(axis=1).tolist() for role, values in loads.items()},
    }
    if power_levels != (1, 2, 3):
        reference["power_levels"] = [f"P{level}" for level in power_levels]
    return reference


def compare_metered_power(folder, metadata, reference, total_energy_kwh):
    profiles = json.loads(Path(metadata["inputs"]["agents_file"]["path"]).read_text(encoding="utf-8-sig"))
    roles = {agent["id"]: agent["profile"]["role_type"] for agent in profiles}
    sim = {role: np.zeros(24) for role in POOLED_LOAD_ROLES}
    rows_verified = 0
    with (folder / "agent_loads.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Day"] != "1":
                continue
            value = float(row["Load_kW"])
            if not np.isfinite(value) or value < 0:
                raise ValueError("Invalid per-vehicle interval power")
            hh, mm = (int(x) for x in row["Time"].split(":"))
            hour = ((60 * hh + mm - 1) % 1440) // 60
            sim[roles[row["Agent_ID"]]][hour] += value / 60
            rows_verified += 1
    sum_by_role = {role: float(values.sum()) for role, values in sim.items()}
    energy = fsum(sum_by_role.values())
    error = energy - total_energy_kwh
    if rows_verified != len(roles) * 1440 or abs(error) > rows_verified * .005 / 60 + 1e-6:
        raise ValueError("Hourly vehicle charging does not reconcile with the interval feeder meter")
    observed = {role: np.asarray(hourly) for role, hourly in reference["by_role_hourly_kw"].items()}
    combined_reference = sum(observed[role] / observed[role].sum() * sum_by_role[role] for role in observed)
    combined_sim = sum(sim.values())
    return {
        "comparison_scope": "Each hourly shape is normalized by its own day total. "
                            "The combined reference uses simulated role energy weights; it excludes a vehicle-mix effect.",
        "meter_rounding_error_kwh": error,
        "hourly_simulated_kwh_by_role": {role: values.tolist() for role, values in sim.items()},
        "daily_simulated_kwh_by_role": sum_by_role,
        "fit_by_role": {role: hourly_share_fit(values, observed[role]) for role, values in sim.items()},
        "combined_simulated_hourly_percent": (100 * combined_sim / combined_sim.sum()).tolist(),
        "combined_reference_hourly_percent": (100 * combined_reference / combined_reference.sum()).tolist(),
        "combined_fit": hourly_share_fit(combined_sim, combined_reference),
    }


def charging_starts(events):
    counts = Counter()
    for row in events:
        if row["First_Positive_Power"] and row.get("Started_Before_Window") != "1":
            hour = datetime.fromisoformat(row["First_Positive_Power"]).hour
            counts[row["Role"], row["Station_Type"], hour] += 1
    return {
        role: {kind: [counts[role, kind, hour] for hour in range(24)] for kind in ("FCS", "SCS")}
        for role in ("COMMUTER", "GIG_WORKER")
    }


def hourly_metered_energy(folder, daily_kwh):
    hourly = np.zeros(24)
    for row in read_rows(folder, "grid_intervals", 1):
        start = datetime.fromisoformat(row["Start"])
        end = datetime.fromisoformat(row["End"])
        if end - start != timedelta(minutes=1) or start.second or start.microsecond:
            raise ValueError("Hourly metering expects the one-minute foundation workday")
        power_mw = float(row["Agent_Charging_MW"]) + float(row["Background_Charging_MW"])
        hourly[start.hour] += power_mw * 1000 / 60
    if not np.isclose(hourly.sum(), daily_kwh, rtol=0, atol=1e-6):
        raise ValueError("Hourly charging energy must reconcile with the daily meter")
    return hourly.tolist()


def private_charge_end(events, reference):
    sessions = [row for row in events if row["Role"] == "COMMUTER" and row["First_Positive_Power"]
                and float(row["Energy_kWh"]) > 0]
    completed = [row for row in sessions if row["Session_End_Status"] == "completed"
                 or (row["Requested_Target_SoC"] and
                     float(row["Exit_SoC"]) + .00005 >= float(row["Requested_Target_SoC"]))]
    counts = [0] * 10
    for row in completed:
        soc = float(row["Exit_SoC"])
        if not 0.0 <= soc <= 1.0:
            raise ValueError(f"Invalid exit SoC for {row['ID']}: {soc}")
        counts[min(int(10 * soc), 9)] += 1
    unfinished = len(sessions) - len(completed)
    return {
        "completion_scope": "Positive-energy private sessions that disconnected within the day "
                            "or reached their logged charge target while still plugged in at cutoff.",
        "completed_by_station_type": dict(Counter(row["Station_Type"] for row in completed)),
        "completed_sessions": len(completed),
        "open_sessions": unfinished,
        "end_soc_counts": counts,
        "near_full_share": counts[-1] / len(completed) if completed else None,
        "near_full_share_bounds_including_open": [counts[-1] / len(sessions), (counts[-1] + unfinished) / len(sessions)]
        if sessions else None,
        "distribution_error": grouped_share_errors(counts, reference["percent_by_bin"]),
    }


def station_visits(events, selected=None):
    visits = [row for row in events if row["Role"] == "GIG_WORKER" and row["Station_Type"] == "FCS"
              and (selected is None or row["ID"] in selected)]
    no_delivery = [row for row in visits if row["Connected_At"] and not row["First_Positive_Power"]]
    return {
        "visits": len(visits),
        "connected_without_energy": len(no_delivery),
        "disconnected_without_energy": sum(bool(row["Disconnected_At"]) for row in no_delivery),
        "delivery_started": sum(bool(row["First_Positive_Power"]) for row in visits),
        "outcomes": dict(Counter(row["Session_End_Status"] for row in visits)),
    }


def operating_fast_charge_exposure(events, trips):
    vehicle_days = trips["daily_mileage_km_by_role"].get("GIG_WORKER", {}).get("vehicle_days", 0)
    if not vehicle_days:
        return None
    completed = [
        float(row["Energy_kWh"]) for row in events
        if row["Role"] == "GIG_WORKER" and row["Station_Type"] == "FCS"
        and row["Session_End_Status"] == "completed" and row["First_Positive_Power"]
    ]
    return {
        "vehicle_days": vehicle_days,
        "completed_sessions_per_vehicle_day": len(completed) / vehicle_days,
        "completed_kwh_per_vehicle_day": fsum(completed) / vehicle_days,
        "maximum_completed_session_kwh": max(completed, default=0),
    }


def operating_fast_arrival_soc(events, *, include_cross_city_reference=True):
    sessions = [row for row in events if row["Role"] == "GIG_WORKER" and row["Station_Type"] == "FCS"
                and row["First_Positive_Power"]]
    soc = np.array([float(row["Entry_SoC"]) for row in sessions])
    if not np.isfinite(soc).all() or ((soc < 0) | (soc > 1)).any():
        raise ValueError("Invalid SoC on arrival at a fast-charging station")
    bins = [index / 10 for index in range(11)]
    summary = {
        "sessions_started": len(sessions),
        "vehicle_count": len({row["ID"] for row in sessions}),
        "sites": len({row["Station_ID"] for row in sessions}),
        "arrival_soc_q25_q50_q75": np.quantile(soc, [.25, .5, .75]).tolist() if len(soc) else None,
        "arrival_below_20_percent": float(np.mean(soc < .2)) if len(soc) else None,
        "bin_edges_soc": bins,
        "arrival_soc_counts": np.histogram(soc, bins=bins)[0].tolist(),
    }
    if include_cross_city_reference:
        summary["external_reference"] = MULTISITE_ARRIVAL_SOC
    return summary


def operating_mean_soc_histogram(events, bins, field):
    by_vehicle = defaultdict(list)
    for row in events:
        if row["Role"] == "GIG_WORKER" and row["Station_Type"] == "FCS" and row["First_Positive_Power"]:
            soc = float(row[field])
            if not 0.0 <= soc <= 1.0:
                raise ValueError(f"Invalid {field} for {row['ID']}")
            by_vehicle[row["ID"]].append(soc)
    means = [fsum(samples) / len(samples) for samples in by_vehicle.values()]
    counts, _ = np.histogram(means, bins)
    return {
        "simulated_vehicle_days": len(means),
        "simulated_sessions": sum(map(len, by_vehicle.values())),
        "simulated_counts": counts.tolist(),
        "simulated_mean_soc": fsum(means) / len(means) if means else None,
        "simulated_q25_q50_q75": np.quantile(means, [.25, .5, .75]).tolist() if means else None,
    }


def operating_mean_soc_distribution(events, reference):
    bins = reference["bin_edges_soc"]
    weights = reference["fast_charge_percent_by_bin"]
    if bins != [i / 10 for i in range(11)] or len(weights) != 10:
        raise ValueError("Expected national taxi SoC proportions in ten 10-point bins")
    arrival = operating_mean_soc_histogram(events, bins, "Entry_SoC")
    return arrival | {
        "sample_unit": "Mean fast-charge entry SoC per operating BEV with at least one powered session",
        "distribution_error": grouped_share_errors(arrival["simulated_counts"], weights),
    }


def energy_ledger(meter, driving_kwh, vehicle_count):
    stored = meter["controlled_final_battery_kwh"] - meter["controlled_initial_battery_kwh"]
    delivered = meter["energy_kwh"]
    reference = NANJING_CHARGE_VOLUME_2023
    return {
        "metered_charge_kwh": delivered,
        "traction_battery_kwh": driving_kwh,
        "change_in_stored_battery_kwh": stored,
        "stored_energy_fraction_of_charge": stored / delivered if delivered else None,
        "balance_residual_kwh": delivered - driving_kwh - stored,
        "simulation_kwh_per_bev_day": delivered / vehicle_count,
        "municipal_kwh_per_nev_calendar_day": (
            reference["annual_metered_kwh"] / (reference["year_end_nevs"] * reference["calendar_days"])
        ),
        "municipal_reference": reference,
        "municipal_reference_2024": NANJING_CHARGE_VOLUME_2024 | {
            "kwh_per_promoted_nev_calendar_day": NANJING_CHARGE_VOLUME_2024["annual_metered_kwh"] / (
                NANJING_CHARGE_VOLUME_2024["year_end_nevs_promoted"] * NANJING_CHARGE_VOLUME_2024["calendar_days"]
            ),
        },
    }


def summarize(manifest_path, reference, private_reference=None, private_end_reference=None, pooled_load=None,
              operating_soc_reference=None, *, nanjing_only=False):
    run = load_run(manifest_path)
    if run["traffic_engine"] != "sumo" or run["case"] != "nanjing" or len(run["days"]) != 1:
        raise ValueError("Expected one complete SUMO day in the Nanjing scenario")
    power = verify_power(manifest_path)
    folder = manifest_path.parent
    day = run["days"][0]
    if not day["charging"]["meter_balanced"]:
        raise ValueError("Session energy does not match metered charging load")
    sessions_path = folder / "charging_events.csv"
    events = read_rows(folder, "charging_events", 1)
    selected = (run["decision_population"] or {}).get("selected_vehicle_ids")
    operating = {
        "all_operating_evs": simulated_sessions(sessions_path)["nanjing_operating_vehicle_benchmark"],
    }
    visits = {"all_operating_evs": station_visits(events)}
    if selected:
        operating["policy_operating_evs"] = simulated_sessions(
            sessions_path, set(selected))["nanjing_operating_vehicle_benchmark"]
        visits["policy_operating_evs"] = station_visits(events, set(selected))

    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if nanjing_only and (metadata["runtime"]["day_boundary"] != "reset" or metadata["completed_steps"] != 1440):
        raise ValueError("The Nanjing-only report requires one complete preset-SoC workday")
    inputs = metadata["inputs"]["agents_file"]
    preparation_file = Path(inputs["path"]).with_suffix(".preparation.json")
    preparation = json.loads(preparation_file.read_text(encoding="utf-8")) if preparation_file.is_file() else {}
    if preparation.get("agents_sha256") and preparation["agents_sha256"] != inputs["sha256"]:
        raise ValueError("Charging preparation metadata does not match the run inputs")
    operating_fit = preparation.get("operating_charge_rate_calibration")
    operating["all_operating_evs"]["duration_reference_used_for_calibration"] = bool(operating_fit)
    refill_fit = preparation.get("operating_recharge_target") or {}
    upper = refill_fit.get("support_upper_kwh")
    if upper in (10, 20, 40, 60, 90):
        stop = (10, 20, 40, 60, 90).index(upper) + 1
        stats = operating["all_operating_evs"]
        simulated = stats["energy_counts"]
        observed = NANJING_PASSENGER_REFERENCE["energy_counts"]
        stats["energy_within_calibration_support"] = {
            "upper_kwh": upper, "simulated_sessions": sum(simulated[:stop]), "observed_sessions": sum(observed[:stop]),
            "simulated_excluded_fraction": sum(simulated[stop:]) / max(1, sum(simulated)),
            "observed_excluded_fraction": sum(observed[stop:]) / sum(observed),
            "distribution_error": grouped_share_errors(simulated[:stop], observed[:stop]),
        }
    controlled = metadata["sumo_road_use"]["days"][0]["controlled"]
    starts = charging_starts(events)
    continuing = [event for event in events if event.get("Started_Before_Window") == "1"]
    result = {
        "manifest": run["manifest"],
        "seed": run["seed"],
        "policy": run["policy"],
        "controlled_vehicles": run["controlled_vehicles"],
        "traffic_only_vehicles": run["traffic_npcs"],
        "policy_vehicle_counts": (run["decision_population"] or {}).get("policies"),
        "activity_outcomes": day["trips"],
        "background_activity_outcomes": metadata["background_traffic"]["days"][0],
        "sumo_road": day["traffic"],
        "traffic": compare(reference, folder / "agent_trajectories.csv"),
        "operating_ev_public_fast_charge": operating,
        "operating_ev_fast_charge_station_visits": visits,
        "operating_fast_charge_exposure": operating_fast_charge_exposure(events, day["trips"]),
        "operating_fast_arrival_soc": operating_fast_arrival_soc(
            events, include_cross_city_reference=not nanjing_only),
        "positive_power_starts_by_hour": starts,
        "metered_charging": day["charging"],
        "engineering_feeder_verification": power,
    }
    if continuing:
        result["opening_slow_charging"] = {
            "sessions": len(continuing), "sessions_by_role": dict(Counter(row["Role"] for row in continuing)),
            "metered_kwh": fsum(float(row["Energy_kWh"]) for row in continuing),
        }
    if not metadata["background_traffic"].get("electric_vehicles", 0):
        result["battery_energy_ledger"] = energy_ledger(
            day["charging"], controlled["battery_kwh"], run["controlled_vehicles"])
    if nanjing_only:
        result["metered_charging"]["energy_kwh_by_hour"] = hourly_metered_energy(folder, day["charging"]["energy_kwh"])
    if pooled_load:
        result["pooled_workday_charging_load"] = compare_metered_power(folder, metadata, pooled_load,
                                                                      day["charging"]["energy_kwh"])
    if operating_soc_reference:
        soc_metrics = operating_mean_soc_distribution(events, operating_soc_reference)
        calibration = preparation.get("operating_reserve_calibration", {})
        soc_metrics["reference_used_in_operating_reserve_calibration"] = calibration.get("reference") == operating_soc_reference
        result["operating_mean_soc_distribution"] = soc_metrics
    station_input = metadata["inputs"]["station_file"]
    tariff_path = Path(station_input["path"]).with_suffix(".json")
    if tariff_path.is_file():
        tariff = json.loads(tariff_path.read_text(encoding="utf-8"))
        tariff_hash = tariff.get("station_output_sha256")
        if tariff_hash and tariff_hash != station_input["sha256"]:
            raise ValueError("Public tariff metadata does not match the run inputs")
        if tariff_hash:
            result["public_tariff_preparation"] = tariff
    if private_reference is not None:
        vehicles = json.loads(Path(inputs["path"]).read_text(encoding="utf-8-sig"))
        target = tuple(private_reference["percent_by_hour"])
        private = starts["COMMUTER"]
        hourly = [fast + slow for fast, slow in zip(private["FCS"], private["SCS"])]
        fitted_start_reference = preparation.get("private_start_calibration", {}).get("reference")
        result["private_charge_start_time"] = {
            "simulated_counts_by_hour": hourly,
            "simulated_peak_hour": max(range(24), key=hourly.__getitem__) if sum(hourly) else None,
            "hourly_fit": hourly_share_fit(hourly, private_reference["percent_by_hour"]),
            "timing_prior_used": (fitted_start_reference == private_reference or
                                  any(tuple(v["profile"].get(field) or ()) == target for v in vehicles
                                      for field in ("destination_charge_start_weights", "public_charge_start_weights"))),
        }
    if private_end_reference is not None:
        prior = preparation.get("destination_target_prior")
        result["private_charge_end_soc"] = private_charge_end(events, private_end_reference)
        result["private_charge_end_soc"]["target_prior_used"] = bool(prior and prior["reference"] == private_end_reference)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traffic-reference", type=Path, required=True)
    parser.add_argument("--private-start-reference", type=Path)
    parser.add_argument("--private-end-reference", type=Path)
    parser.add_argument("--pooled-load-reference", type=Path)
    parser.add_argument("--operating-soc-reference", type=Path)
    parser.add_argument("--nanjing-only", action="store_true",
                        help="Use one representative workday and Nanjing observation series")
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.nanjing_only and (len(args.manifest) != 1 or args.pooled_load_reference or args.operating_soc_reference):
        parser.error("The Nanjing-only report uses one workday with city-specific observations")
    raw_reference = json.loads(args.traffic_reference.read_text(encoding="utf-8"))
    reference = raw_reference.get("reference", raw_reference)
    private_reference = (json.loads(args.private_start_reference.read_text(encoding="utf-8"))
                         if args.private_start_reference else None)
    private_end_reference = (json.loads(args.private_end_reference.read_text(encoding="utf-8"))
                             if args.private_end_reference else None)
    pooled_load = load_pooled_profile(args.pooled_load_reference) if args.pooled_load_reference else None
    operating_soc = (json.loads(args.operating_soc_reference.read_text(encoding="utf-8"))
                     if args.operating_soc_reference else None)
    result = {
        "traffic_scope": "In-area road-active operating-EV minutes vs moving taxi GPS minutes, both normalized by day",
        "charging_reference": NANJING_PASSENGER_REFERENCE,
        "feeder_reference": "V2Sim B0 engineering feeder; independent balanced AC sweep at the metered nodal loads",
        "private_charge_start_reference": private_reference,
        "private_charge_end_reference": private_end_reference,
        "runs": [summarize(path, reference, private_reference, private_end_reference, pooled_load, operating_soc,
                           nanjing_only=args.nanjing_only)
                 for path in args.manifest],
    }
    if not args.nanjing_only:
        result.update(pooled_workday_charging_load_reference=pooled_load, operating_mean_soc_reference=operating_soc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
