"""Compare metered charging of a recorded decision cohort to the Figure 5 references."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path

import numpy as np

from distribution_metrics import grouped_share_errors, hourly_share_fit
from nanjing_foundation_evidence import (
    charging_starts,
    operating_fast_arrival_soc,
    operating_mean_soc_distribution,
    operating_mean_soc_histogram,
    private_charge_end,
    station_visits,
)
from nanjing_observed_charging import fixed_arrival_energy_bound, operating_energy_censoring, operating_vehicle_benchmark
from nanjing_results import charging_outcomes, load_inputs
from paper_tables import read_rows


def read_json(path):
    return path.resolve(), json.loads(path.read_text(encoding="utf-8-sig"))


def cohort_meter(folder, role_by_id, selected, grid_kwh, expansion_weights, *, followup=False):
    minutes_by_vehicle = {vehicle: set() for vehicle in selected}
    by_role = {role: np.zeros(24) for role in set(role_by_id.values())}
    expanded = np.zeros(24)
    samples, total_kw = 0, 0.0
    with (folder / "agent_loads.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if followup and row["Day"] == "2":
                continue
            vehicle = row["Agent_ID"]
            power = float(row["Load_kW"])
            if row["Day"] != "1" or vehicle not in role_by_id or not np.isfinite(power) or power < 0:
                raise ValueError("Invalid vehicle power sample for the single-day analysis")
            samples += 1
            total_kw += power
            if vehicle in selected:
                hour, minute = map(int, row["Time"].split(":"))
                if not (0 <= hour < 24 and 0 <= minute < 60):
                    raise ValueError(f"Invalid interval end for {vehicle}")
                # The load logger stamps the end of the physical interval, including midnight.
                slot = (60 * hour + minute - 1) % 1440
                if slot in minutes_by_vehicle[vehicle]:
                    raise ValueError(f"Duplicate interval for {vehicle}")
                minutes_by_vehicle[vehicle].add(slot)
                by_role[role_by_id[vehicle]][slot // 60] += power / 60
                if expansion_weights is not None:
                    expanded[slot // 60] += power / 60 * expansion_weights[vehicle]
    if samples != 1440 * len(role_by_id) or any(len(slots) != 1440 for slots in minutes_by_vehicle.values()):
        raise ValueError("Incomplete vehicle-level metering")
    if abs(total_kw / 60 - grid_kwh) > samples * .005 / 60 + 1e-6:
        raise ValueError("Vehicle power does not reconcile with the grid within CSV rounding")
    return by_role, expanded if expansion_weights is not None else None


def metered_followup(folder, run):
    """Read complete first-day charging cohorts with a metered next-morning follow-up."""
    sim = run["scientific_settings"]["simulation"]
    if (sim["days"] != 2 or sim["day_boundary"] != "continuous" or sim["start_hour"] != 0
            or sim["step_minutes"] != 1 or not 0 < sim["end_hour"] < 24):
        raise ValueError("Follow-up requires one complete workday and a continuous morning window")
    first = datetime.fromisoformat(sim["base_date"])
    midnight = first + timedelta(days=1)
    horizon = midnight + timedelta(hours=sim["end_hour"])
    step_count = 1440 + 60 * sim["end_hour"]
    intervals = read_rows(folder, "grid_intervals")
    if run["completed_steps"] != step_count or len(intervals) != step_count:
        raise ValueError("The follow-up metering window is incomplete")
    energy_by_day = Counter()
    interval = timedelta(minutes=1)
    for index, row in enumerate(intervals):
        start = first + index * interval
        day = 1 if start < midnight else 2
        if (int(row["Day"]) != day or datetime.fromisoformat(row["Start"]) != start
                or datetime.fromisoformat(row["End"]) != start + interval):
            raise ValueError("Misaligned follow-up grid interval")
        energy_by_day[day] += (float(row["Agent_Charging_MW"]) + float(row["Background_Charging_MW"])) * 1000 / 60
    sessions = read_rows(folder, "charging_events")
    session_energy = sum(float(row["Energy_kWh"] or 0.0) for row in sessions)
    meter_error = session_energy - sum(energy_by_day.values())
    if abs(meter_error) > len(sessions) * .005 + step_count * 1e-6 / 60 + 1e-9:
        raise ValueError("The continuous session and grid energy ledgers do not reconcile")
    grid_days = run["distribution_network"]["days"]
    physical_days = run["physical_days"]
    if len(grid_days) != 2 or len(physical_days) != 2:
        raise ValueError("The follow-up requires two physical ledgers")
    for grid, physical, steps in zip(grid_days, physical_days, (1440, step_count - 1440), strict=True):
        statuses = grid["solver_steps"]
        if (sum(statuses.values()) != steps or set(statuses) - {"optimal", "optimal_inaccurate"}
                or any(abs(residual) > 1e-6 for residual in physical["balance_error_kwh"].values())):
            raise ValueError("The follow-up power flow or battery balance failed validation")

    first_day = []
    for row in sessions:
        timestamp = row["First_Positive_Power"] or row["Station_Arrival"] or row["Connected_At"]
        if timestamp and first <= datetime.fromisoformat(timestamp) < midnight:
            first_day.append(row)
    return energy_by_day[1], meter_error, first_day, midnight, horizon


def summarize(manifest_path, references, foundation, cohort_from=None, *, followup=False):
    manifest_path, run = read_json(manifest_path)
    vehicle_input = load_inputs(run)
    roles = {vehicle["id"]: vehicle["profile"]["role_type"] for vehicle in vehicle_input}
    if run["status"] != "completed" or run["background_traffic"]["electric_vehicles"]:
        raise ValueError("Expected a complete preset-SoC workday with traffic-only background vehicles")
    cohort_manifest = manifest_path
    cohort_run = run
    if cohort_from is not None:
        cohort_manifest, cohort_run = read_json(cohort_from)
        if any(run["inputs"][name]["sha256"] != cohort_run["inputs"][name]["sha256"] for name in run["inputs"]):
            raise ValueError("A matched historical run requires the same scenario inputs")
    selected = set(cohort_run["decision_population"]["selected_vehicle_ids"])
    if not selected or not selected <= roles.keys():
        raise ValueError("Run manifest lacks the recorded decision cohort")
    role_counts = Counter(roles[vehicle] for vehicle in selected)
    strata = {vehicle["id"]: tuple(vehicle["profile"][key]
                                  for key in ("role_type", "price_trait", "anxiety_trait"))
              for vehicle in vehicle_input}
    fleet_strata = Counter(strata.values())
    cohort_strata = Counter(strata[vehicle] for vehicle in selected)
    # The cohort chooser samples within the eight role/persona strata, often taking
    # all operating vehicles. Estimate the fleet shape without reading rule-only loads.
    expansion_weights = None
    if fleet_strata.keys() == cohort_strata.keys():
        expansion_weights = {vehicle: fleet_strata[strata[vehicle]] / cohort_strata[strata[vehicle]]
                             for vehicle in selected}
    folder = manifest_path.parent
    if followup:
        metered_kwh, meter_error, sessions, midnight, horizon = metered_followup(folder, run)
    else:
        if run["completed_steps"] != 1440 or run["runtime"]["day_boundary"] != "reset":
            raise ValueError("Expected a complete preset-SoC workday")
        charging = charging_outcomes(folder, run, 1, selected)
        if not charging["meter_balanced"]:
            raise ValueError("Session energy and interval energy do not balance")
        metered_kwh, meter_error = charging["energy_kwh"], charging["meter_difference_kwh"]
        sessions = read_rows(folder, "charging_events", 1)
    by_role, expanded = cohort_meter(folder, roles, selected, metered_kwh, expansion_weights, followup=followup)

    reference = references["hourly_charging_energy"]
    observed = reference["percent_by_hour"]
    weights = reference["original_role_day_kwh_weights"]
    if set(weights) != by_role.keys() or min(weights.values()) <= 0:
        raise ValueError("Fixed weights must cover the measured charging roles")
    raw = sum(by_role.values())
    role_totals = {role: float(profile.sum()) for role, profile in by_role.items()}
    can_standardize = all(role_totals.values())
    standardized = (sum(profile / role_totals[role] * weights[role] for role, profile in by_role.items())
                    if can_standardize else np.zeros(24))

    events = [row for row in sessions if row["ID"] in selected]
    completed = [row for row in events if row["Station_Type"] == "FCS" and row["First_Positive_Power"]
                 and row["Session_End_Status"] == "completed" and row["Disconnected_At"]]
    operating_completed = [row for row in completed if row["Role"] == "GIG_WORKER"]
    orders = foundation["charging_reference"]
    operating = operating_vehicle_benchmark(completed)
    default_capacity = run["scientific_settings"]["vehicle"]["capacity_kwh"]
    capacity_kwh = {
        vehicle["id"]: vehicle["profile"].get("vehicle", {}).get("capacity_kwh", default_capacity)
        for vehicle in vehicle_input
    }
    operating["energy_censoring"] = operating_energy_censoring(events, capacity_kwh, operating["energy_counts"])
    operating["fixed_arrival_energy_bound"] = fixed_arrival_energy_bound(operating_completed, capacity_kwh)
    inputs = run["inputs"]["agents_file"]
    preparation = Path(inputs["path"]).with_suffix(".preparation.json")
    if preparation.is_file():
        _, provenance = read_json(preparation)
        if provenance.get("agents_sha256") == inputs["sha256"]:
            upper = provenance.get("operating_recharge_target", {}).get("support_upper_kwh")
            limits = (10, 20, 40, 60, 90)
            if upper in limits:
                cutoff = limits.index(upper) + 1
                sim_within = operating["energy_counts"][:cutoff]
                obs_within = orders["energy_counts"][:cutoff]
                operating["energy_within_calibration_support"] = {
                    "upper_kwh": upper,
                    "simulated_sessions": sum(sim_within),
                    "observed_sessions": sum(obs_within),
                    "distribution_error": grouped_share_errors(sim_within, obs_within),
                }
    private_start_reference = foundation["private_charge_start_reference"]
    private_end_reference = foundation["private_charge_end_reference"]
    starts = charging_starts(events)["COMMUTER"]
    private_hourly = [a + b for a, b in zip(starts["FCS"], starts["SCS"])]
    taxi_arrival = references["taxi_arrival_soc"]
    taxi_departure = references["taxi_departure_soc"]
    arrival = operating_mean_soc_distribution(completed, taxi_arrival)
    departure = operating_mean_soc_histogram(completed, taxi_arrival["bin_edges_soc"], "Exit_SoC")
    mean_departure = departure["simulated_mean_soc"]
    calls = read_rows(folder, "llm_usage", 1)
    decisions = [row for row in calls if row["Agent_ID"] in selected and row["Call_Type"] == "decision"]

    evidence = {
        "charging_reference": orders,
        "private_charge_start_reference": private_start_reference,
        "private_charge_end_reference": private_end_reference,
        "runs": [{
            "manifest": str(manifest_path),
            "private_charge_start_time": {
                "simulated_counts_by_hour": private_hourly,
                "hourly_fit": hourly_share_fit(private_hourly, private_start_reference["percent_by_hour"]),
            },
            "private_charge_end_soc": private_charge_end(events, private_end_reference),
            "operating_fast_arrival_soc": operating_fast_arrival_soc(events, include_cross_city_reference=False),
        }],
    }
    formal = {
        "simulation_manifest": str(manifest_path),
        "cohort_manifest": str(cohort_manifest),
        "policy_vehicle_counts": dict(run["decision_population"]["policies"]),
        "policy_cohort_size": len(selected),
        "policy_cohort_roles": dict(role_counts),
        "policy_cohort_strategy": run["scientific_settings"]["ablation"]["baseline_mode"],
        "wall_s": run["wall_s"],
        "local_calls": run["new_local_calls"],
        "policy_decisions": dict(Counter(row["Validated_Decision"] for row in decisions)),
        "vehicles_with_policy_decisions": len({row["Agent_ID"] for row in decisions}),
        "policy_decisions_intercepted": sum(int(row["FSM_Intercepted"]) for row in decisions),
        "grid_session_energy_error_kwh": meter_error,
        "grid_solver_steps": run["distribution_network"]["days"][0]["solver_steps"],
        "hourly_combined_charging_kwh": raw.tolist(),
        "hourly_simulated_kwh_by_role": {role: profile.tolist() for role, profile in by_role.items()},
        "daily_simulated_kwh_by_role": role_totals,
        "charging_vehicles_by_role": dict(Counter(roles[vehicle] for vehicle in {
            row["ID"] for row in events if row["First_Positive_Power"] and float(row["Energy_kWh"]) > 0
        })),
        "hourly_standardized_charging_weight": standardized.tolist(),
        "hourly_charging_energy_reference": reference,
        "hourly_charging_energy_fit": hourly_share_fit(standardized, observed),
        "hourly_raw_charging_energy_fit": hourly_share_fit(raw, observed),
        "sample_expansion_strata": [
            {"role": key[0], "price_trait": key[1], "anxiety_trait": key[2],
             "fleet_vehicles": count, "sampled_vehicles": cohort_strata[key]}
            for key, count in sorted(fleet_strata.items())
        ],
        "hourly_stratified_energy_estimate_kwh": expanded.tolist() if expanded is not None else None,
        "hourly_stratified_energy_fit": hourly_share_fit(expanded, observed) if expanded is not None else None,
        "operating_fast_visits": station_visits(events),
        "operating_max_completed_fast_kwh": max((float(row["Energy_kWh"]) for row in operating_completed), default=None),
        "operating_completed_fast_charge_vehicles": len({row["ID"] for row in operating_completed}),
        "operating_fast_charge_duration": operating,
        "duration_reference": orders,
        "national_taxi_arrival_reference": taxi_arrival,
        "national_taxi_departure_reference": taxi_departure,
        "paired_completed_fast_charge_arrival_soc": arrival,
        "paired_completed_fast_charge_departure_soc": departure,
        "departure_mean_difference_pp": (100 * (mean_departure - taxi_departure["mean_end_soc"])
                                         if mean_departure is not None else None),
    }
    if followup:
        formal["session_followup"] = {
            "workday_cutoff": midnight.isoformat(),
            "observation_end": horizon.isoformat(),
            "private_disconnects_after_midnight": sum(
                bool(row["Role"] == "COMMUTER" and row["First_Positive_Power"] and row["Disconnected_At"]
                     and datetime.fromisoformat(row["Disconnected_At"]) > midnight)
                for row in events
            ),
        }
    return {"evidence": evidence, "figure_data": formal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--foundation-evidence", type=Path, required=True)
    parser.add_argument("--cohort-from", type=Path, help="Use another run's recorded IDs on the same scenario inputs")
    parser.add_argument("--followup", action="store_true", help="Follow first-day sessions into the metered second-day window")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, help="Render the eight panels at this path stem")
    args = parser.parse_args()
    _, references = read_json(args.references)
    _, foundation = read_json(args.foundation_evidence)
    result = summarize(args.manifest, references, foundation, args.cohort_from, followup=args.followup)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.figure is not None:
        from plot_nanjing_charging_candidates import plot

        plot(result["evidence"], result["figure_data"], args.figure)


if __name__ == "__main__":
    main()
