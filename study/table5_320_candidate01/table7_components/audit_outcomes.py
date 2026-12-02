"""Audit Table 7 and measure the effect of the timetable control."""

from collections import Counter
from datetime import datetime, timedelta
import json
from math import isclose
from pathlib import Path

from report import BASE, HERE, csv_rows, episode_groups, fixed_trip_plan, load_json, measured, on_time_keys, scheduled_starts, verify_run


def audit_day_two(path, run, plan, selected, values):
    activity = [row for row in csv_rows(path, "activity_outcomes", 2) if row["Agent_ID"] in selected]
    arrivals = [row for row in csv_rows(path, "trips", 2) if row["Agent_ID"] in selected]
    logged = Counter((row["Agent_ID"], row["Trip_ID"]) for row in activity)
    confirmed = Counter((row["Agent_ID"], row["Trip_ID"]) for row in arrivals)
    terminal = Counter((row["Agent_ID"], row["Trip_ID"]) for row in activity if row["Status"] == "arrived")
    if logged != Counter(plan.keys()) or terminal != confirmed or len(terminal) != values["completed_trips"]:
        raise ValueError(f"Mismatched trip coverage or arrival records in {path}")

    precise_arrival = {(row["Agent_ID"], row["Trip_ID"]): datetime.fromisoformat(row["Actual_Arrival"])
                       for row in activity if row["Status"] == "arrived"}
    late_minutes = []
    for row in arrivals:
        key = (row["Agent_ID"], row["Trip_ID"])
        deadline = plan[key][1] + timedelta(days=1)
        occurred = precise_arrival[key]
        if occurred.strftime("%H:%M") != row["Actual_Arr_Time"]:
            raise ValueError(f"Arrival timestamps disagree for {key} in {path}")
        late_minutes.append(max(0, (occurred - deadline).total_seconds() / 60))
    total_late = sum(late_minutes)
    if not isclose(total_late, len(confirmed) * values["mean_lateness_min"], abs_tol=1e-6):
        raise ValueError(f"Arrival-based lateness changed in {path}")

    stations = {}
    for row in csv_rows(path, "charging_events", 2):
        energy = float(row["Energy_kWh"] or 0)
        if row["ID"] in selected and energy > 0:
            volume = stations.setdefault(row["Station_Type"], dict(kwh=0., cny=0., sessions=0))
            volume["kwh"] += energy
            volume["cny"] += float(row["Cost"])
            volume["sessions"] += 1
    for volume in stations.values():
        volume["cny_per_kwh"] = volume["cny"] / volume["kwh"]
    if (not isclose(sum(volume["kwh"] for volume in stations.values()), values["metered_kwh"], abs_tol=1e-6)
            or not isclose(sum(volume["cny"] for volume in stations.values()), values["metered_charge_spending_cny"], abs_tol=1e-6)):
        raise ValueError(f"Charging-event totals changed in {path}")

    decisions = [row for row in csv_rows(path, "llm_usage", 2)
                 if row["Agent_ID"] in selected and row["Call_Type"] == "decision"]
    return dict(completed=values["completed_trips"], planned=len(plan), on_time=values["on_time_trips"],
                lateness_total_min=total_late, mean_lateness_min=values["mean_lateness_min"],
                price_cny_per_kwh=values["price_cny_per_kwh"], cost_cny=values["metered_charge_spending_cny"],
                metered_kwh=values["metered_kwh"], charging_by_type=stations,
                repeat_late_or_incomplete=values["repeat_late_or_incomplete"],
                sum_planned_departure_shifts_min=sum(float(shift) * n for shift, n in values["departure_shift_histogram_minutes"].items()),
                planned_departures_shifted=values["adjusted_departures"],
                system2_replies=len(decisions), system2_vehicle_count=len({row["Agent_ID"] for row in decisions}),
                survival_overrides=run["operations_by_day"].get("2", {}).get("survival_overrides", 0),
                grid=run["distribution_network"]["days"][-1], manifest=str(path))


def main():
    prior = load_json(HERE / "table7_data.json")["whole_fleet"]
    paths = {arm: Path(row["manifest"]) for arm, row in prior.items()}
    full = paths["full_day2"]
    rule = paths["system1_only"]
    anchor = Path(load_json(BASE / "table7_behavioral/table7_data.json")["results"]["full_day1"]["manifest"])
    reference = load_json(full)
    selected = set(reference["decision_population"]["selected_vehicle_ids"])
    plan = fixed_trip_plan(reference, selected)
    repeats = plan.keys() - on_time_keys(anchor, 1, plan)
    comparison = {arm: audit_day_two(path, load_json(path), plan, selected, prior[arm]) for arm, path in paths.items()}

    path, = (HERE / "schedule_control/results").glob("*/run_manifest.json")
    run = verify_run(reference, path, "system1_only", 2)
    if scheduled_starts(path, plan) != scheduled_starts(full, plan) or run["recorded_replies"] != 0:
        raise ValueError("Schedule control must use the Full timetable without any model replies")
    for ledger in ("grid_stats", "network_traffic", "activity_outcomes", "trips", "charging_events"):
        initial, altered = (Counter(tuple(row.items()) for row in csv_rows(case, ledger, 1)) for case in (rule, path))
        if initial != altered:
            raise ValueError(f"Schedule control changed the first-day {ledger}")
    comparison["system1_matched_timetable"] = audit_day_two(path, run, plan, selected, measured(path, run, plan, selected, repeats))

    full_stats, no_retrieval, original_rule, matched_rule = (comparison[key] for key in (
        "full_day2", "no_retrieval", "system1_only", "system1_matched_timetable"))
    time = "lateness_total_min"
    cost = "cost_cny"
    compared_costs = dict(
        min_hourly_time_value_for_full_vs_rule=60 * (full_stats[cost] - original_rule[cost]) / (original_rule[time] - full_stats[time]),
        min_hourly_time_value_for_full_vs_matched_rule=60 * (full_stats[cost] - matched_rule[cost]) / (matched_rule[time] - full_stats[time]),
        max_hourly_time_value_for_full_vs_no_retrieval=60 * (no_retrieval[cost] - full_stats[cost]) / (full_stats[time] - no_retrieval[time]),
    )
    exposed = episode_groups(anchor, selected)
    invoked = {r["Agent_ID"] for r in csv_rows(full, "llm_usage", 2) if r["Call_Type"] == "decision"}
    coverage = {arm: dict(eligible=len(vehicles), with_decision=len(vehicles & invoked)) for arm, vehicles in exposed.items()}
    data = dict(seed=42, first_day_missed_trips=len(repeats), runs=comparison,
                full_exposure_coverage=coverage, descriptive_same_time_value_bounds_cny_per_hour=compared_costs)
    (HERE / "outcome_audit.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for arm, row in comparison.items():
        print(f"{arm} | {row['completed']}/{row['planned']} | {row['on_time']} | "
              f"{row['mean_lateness_min']:.4f} min | {row[cost]:.2f} CNY | {row['price_cny_per_kwh']:.4f} CNY/kWh | "
              f"{row['repeat_late_or_incomplete']}/{len(repeats)}")
    print(compared_costs)


if __name__ == "__main__":
    main()
