"""Compare charging policies on the same 37-node decision cohort."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path

from distribution_metrics import grouped_share_errors
from nanjing_policy_charging import read_json, summarize
from nanjing_results import activity_counts, inference_outcomes, load_inputs, load_run, verify_matched_day
from paper_tables import read_rows, validate_reply_trace


POLICIES = ("full", "rule", "event", "mnl")
SHARED_GUARDS = ("paper_event_gate", "event_physical_protocol", "enforce_station_occupancy",
                 "enforce_action_constraints", "case_incremental_charge_delay")
ENERGY_BINS_KWH = ["<10", "[10,20)", "[20,40)", "[40,60)", "[60,90]", ">90"]


def verify_shared_settings(paths, *, followup=False):
    if not {"full", "rule", "mnl"} <= paths.keys() <= set(POLICIES):
        raise ValueError("Supply full, rule and MNL results, with an optional event baseline")
    records = {policy: read_json(path)[1] for policy, path in paths.items()}
    reference = records["full"]
    shared_science = reference["scientific_settings"]
    if reference["protocol"]["compact_replies"]:
        raise ValueError("Use the ordinary reply protocol for the live policy comparison")
    if any(not shared_science["ablation"].get(flag) for flag in SHARED_GUARDS):
        raise ValueError("The comparison needs the shared physical event and safety controls")
    if any(shared_science["ablation"][flag] for flag in ("disable_pydantic_validation", "disable_fsm_intercept")):
        raise ValueError("Keep both action validation and the finite-state executor enabled")
    sim = shared_science["simulation"]
    steps = 1440 + 60 * sim["end_hour"] if followup else 1440
    if sim["policy_vehicles"] != 320 or reference["expected_steps"] != steps:
        raise ValueError("Use the complete weekday and the recorded 320-vehicle cohort")
    for name, record in records.items():
        science = record["scientific_settings"]
        if science["ablation"]["baseline_no_cognitive_state"] != (name != "full"):
            raise ValueError(f"{name} has an unexpected cognitive gate setting")
        for key, settings in shared_science.items():
            observed = science[key]
            if key == "ablation":
                observed = observed | {flag: settings[flag] for flag in ("baseline_mode", "baseline_no_cognitive_state")}
            if observed != settings:
                raise ValueError(f"{name} changes the shared scientific settings in {key}")
        if record["protocol"] != reference["protocol"]:
            raise ValueError(f"{name} changes the execution protocol")
        if (record["runtime"]["sumo_backend"], record["runtime"]["sumo_threads"]) != (
                reference["runtime"]["sumo_backend"], reference["runtime"]["sumo_threads"]):
            raise ValueError(f"{name} changes the SUMO backend or thread count")
    return records


def load_followup_days(paths, records):
    """Verify the matched workload for the first workday of a follow-up run."""
    reference = records["full"]
    selected = set(reference["decision_population"]["selected_vehicle_ids"])
    modes = {"full": "full", "rule": "pure_rule", "mnl": "mnl", "event": "event_llm"}
    agents = load_inputs(reference)
    deadlines = {(agent["id"], trip["trip_id"]): datetime.fromisoformat(trip["latest_arrival_time"])
                 for agent in agents if agent["id"] in selected for trip in agent["schedule"]["trips"]}
    days = {}
    for name, record in records.items():
        if (record["inputs"] != reference["inputs"] or record["source_sha256"] != reference["source_sha256"]
                or record["decision_population"]["selected_vehicle_ids"]
                != reference["decision_population"]["selected_vehicle_ids"]
                or record["scientific_settings"]["ablation"]["baseline_mode"] != modes[name]):
            raise ValueError(f"{name} has different inputs, source, cohort or policy")
        folder = paths[name].parent
        validate_reply_trace(folder, record)
        if record["reused_replies"] or bool(record["new_local_calls"]) != (name in ("full", "event")):
            raise ValueError(f"{name} has an invalid follow-up inference workload")
        rows = [row for row in read_rows(folder, "activity_outcomes", 1) if row["Agent_ID"] in selected]
        if len(rows) != len(deadlines) or {(row["Agent_ID"], row["Trip_ID"]) for row in rows} != deadlines.keys():
            raise ValueError(f"{name} has an incomplete workday activity ledger")
        days[name] = dict(inference=inference_outcomes(folder, record, 1),
                          trips={"assigned_policy": activity_counts(rows, deadlines)})
    return days


def figure_metrics(bundle):
    figure = bundle["figure_data"]
    run, = bundle["evidence"]["runs"]
    starts = run["private_charge_start_time"]
    operation = figure["operating_fast_charge_duration"]
    private_exit = run["private_charge_end_soc"]
    per_vehicle_arrival = figure["paired_completed_fast_charge_arrival_soc"]
    return {
        "A_hourly_energy_stratified": figure["hourly_stratified_energy_fit"],
        "A_hourly_energy_unweighted": figure["hourly_raw_charging_energy_fit"],
        "B_private_start": starts["hourly_fit"],
        "B_private_start_n": sum(starts["simulated_counts_by_hour"]),
        "C_operating_duration_mae_pp": operation["duration_distribution_error"]["mean_abs_share_error_pp"],
        "C_operating_duration_n": operation["duration_sample_n"],
        "D_operating_energy_mae_pp": operation["energy_distribution_error"]["mean_abs_share_error_pp"],
        "D_operating_energy_common_support": operation.get("energy_within_calibration_support"),
        "D_operating_energy_censoring": operation.get("energy_censoring"),
        "D_operating_energy_n": operation["energy_sample_n"],
        "E_per_vehicle_arrival_soc_mae_pp": per_vehicle_arrival["distribution_error"]["mean_abs_share_error_pp"],
        "E_per_vehicle_arrival_soc_n": per_vehicle_arrival["simulated_vehicle_days"],
        "F_per_vehicle_departure_soc_mean_bias_pp": figure["departure_mean_difference_pp"],
        "G_private_departure_soc_mae_pp": private_exit["distribution_error"]["mean_abs_share_error_pp"],
        "G_private_departure_soc_complete_n": private_exit["completed_sessions"],
        "G_private_departure_soc_right_censored_n": private_exit["open_sessions"],
    }


def load_taxi_station_reference(path):
    source_path, source = read_json(path)
    if source["energy_bins_kwh"] != ENERGY_BINS_KWH:
        raise ValueError("The external taxi-station counts must use the same six energy bins")
    statistics = source["statistics"]
    counts = statistics["pooled_orders"]["counts"]
    sites = {key: statistics[key]["counts"] for key in ("A1", "A2")}
    for series in (counts, *sites.values()):
        if (len(series) != len(ENERGY_BINS_KWH) or not sum(series)
                or any(type(value) is not int or value < 0 for value in series)):
            raise ValueError("The external reference needs nonnegative measured order counts")
    if counts != [a + b for a, b in zip(sites["A1"], sites["A2"], strict=True)]:
        raise ValueError("The pooled measurements do not add up to the two stations")
    return {
        "artifact": str(source_path),
        "source": source["source"],
        "source_paper": source["paper"],
        "workbook_sha256": source["file_sha256"],
        "order_screen": source["screening"],
        "scope": "External measurements from two taxi demonstration stations in an unnamed Chinese city.",
        "energy_bins_kwh": ENERGY_BINS_KWH,
        "station_sessions": {name: sum(series) for name, series in sites.items()},
        "energy_counts": counts,
    }


def compare(paths, references, foundation, output, taxi_stations=None, *, followup=False):
    records = verify_shared_settings(paths, followup=followup)
    if followup:
        days = load_followup_days(paths, records)
    else:
        physical = {name: load_run(path) for name, path in paths.items()}
        verify_matched_day(physical)
        days = {name: run["days"][0] for name, run in physical.items()}
    cohort = records["full"]["decision_population"]["selected_vehicle_ids"]
    bundles = {name: summarize(path, references, foundation, followup=followup) for name, path in paths.items()}
    results = {}
    for name in (policy for policy in POLICIES if policy in paths):
        record = records[name]
        day = days[name]
        result = bundles[name]
        metrics = figure_metrics(result)
        if taxi_stations is not None:
            simulated = result["figure_data"]["operating_fast_charge_duration"]["energy_counts"]
            error = grouped_share_errors(simulated, taxi_stations["energy_counts"])
            metrics["D_operating_energy_taxi_stations_mae_pp"] = error["mean_abs_share_error_pp"]
            metrics["D_operating_energy_taxi_stations_max_cumulative_error_pp"] = error[
                "max_abs_cumulative_error_pp"]
        results[name] = {
            "manifest": str(paths[name].resolve()),
            "decision_mode": record["scientific_settings"]["ablation"]["baseline_mode"],
            "compact_replies": record["protocol"]["compact_replies"],
            "wall_s": record["wall_s"],
            "inference": day["inference"],
            "assigned_trip_outcomes": day["trips"]["assigned_policy"],
            "metrics": metrics,
            "figure_data": result,
        }
    summary = {
        "scope": "One calibrated workday. All paired vehicles and background traffic share the same initial conditions. "
                 "The local and pooled observed distributions assess consistency with the calibration references.",
        "policy_cohort_size": len(cohort),
        "cohort_sha256": sha256("\n".join(sorted(cohort)).encode("utf-8")).hexdigest(),
        "safety_controls": {key: records["full"]["scientific_settings"]["ablation"][key] for key in SHARED_GUARDS},
        "policies": results,
    }
    if followup:
        summary["scope"] = ("One calibrated workday with a common next-morning session follow-up. Energy and starts "
                            "use the first workday. Session distributions track first-day starts until the common "
                            "observation cutoff. All policies share inputs and initial conditions.")
        summary["session_followup_hours"] = records["full"]["scientific_settings"]["simulation"]["end_hour"]
    if taxi_stations is not None:
        summary["external_taxi_station_reference"] = taxi_stations
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: result["metrics"] for name, result in results.items()}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in POLICIES:
        parser.add_argument(f"--{name}", type=Path, required=name != "event")
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--foundation-evidence", type=Path, required=True)
    parser.add_argument("--taxi-station-reference", type=Path, help="Also compare energy with measured taxi orders from A1 and A2")
    parser.add_argument("--followup", action="store_true", help="Include measured next-morning outcomes for first-day sessions")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    taxi_stations = load_taxi_station_reference(args.taxi_station_reference) if args.taxi_station_reference else None
    paths = {name: getattr(args, name) for name in POLICIES if getattr(args, name) is not None}
    compare(paths, read_json(args.references)[1],
            read_json(args.foundation_evidence)[1], args.output, taxi_stations=taxi_stations, followup=args.followup)


if __name__ == "__main__":
    main()
