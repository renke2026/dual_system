"""Verify metered co-simulation runs and summarize the paper's main outcomes."""

import argparse
from collections import Counter
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from distribution_metrics import distribution_comparison
from paper_tables import read_rows, validate_reply_trace


def load_inputs(manifest):
    for reference in manifest["inputs"].values():
        path = Path(reference["path"])
        if sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
            raise ValueError(f"Run input has changed: {path}")
    agents_file = Path(manifest["inputs"]["agents_file"]["path"])
    return json.loads(agents_file.read_text(encoding="utf-8-sig"))


def activity_counts(outcomes, deadlines):
    counts = Counter(row["Status"] for row in outcomes)
    reasons = Counter(row["Reason"] or f"day_close_{row['Status'].lower()}"
                      for row in outcomes if row["Status"] != "arrived")
    offsets = [
        (datetime.fromisoformat(row["Actual_Arrival"]) - deadlines[row["Agent_ID"], row["Trip_ID"]])
        .total_seconds() / 60
        for row in outcomes if row["Status"] == "arrived"
    ]
    return dict(planned=len(outcomes), arrived=counts["arrived"], on_time=sum(value <= 0 for value in offsets),
                late_minutes=sum(max(0.0, value) for value in offsets), late_by_at_least_hour=sum(
                    value >= 60 for value in offsets),
                outcome_counts=dict(counts), unfinished_reasons=dict(reasons))


def realized_mileage(folder, day, agents, *, mileage_m=None):
    role_by_vehicle = {agent["id"]: agent["profile"]["role_type"] for agent in agents}
    distance_by_vehicle = Counter({vehicle: 0 for vehicle in role_by_vehicle})
    if mileage_m is None:
        trip_file = folder / "sumo" / f"tripinfo_day_{day:02d}.xml"
        for trip in ET.parse(trip_file).getroot().iter("tripinfo"):
            vehicle = trip.attrib["id"]
            if vehicle in role_by_vehicle and float(trip.attrib["depart"]) >= 0:
                distance_by_vehicle[vehicle] += float(trip.attrib["routeLength"]) / 1000
    else:
        distance_by_vehicle.update({vehicle: mileage_m.get(vehicle, 0) / 1000 for vehicle in role_by_vehicle})
    distances_by_role = {}
    for vehicle, role in role_by_vehicle.items():
        distances_by_role.setdefault(role, []).append(distance_by_vehicle[vehicle])
    return {role: {"vehicle_days": len(distances), "q25_q50_q75": np.quantile(distances, (0.25, 0.50, 0.75)).tolist()}
            for role, distances in distances_by_role.items()}


def trip_outcomes(folder, agents, day, selected, *, mileage_m=None):
    offset = timedelta(days=day - 1)
    deadlines = {
        (agent["id"], trip["trip_id"]): datetime.fromisoformat(trip["latest_arrival_time"]) + offset
        for agent in agents for trip in agent["schedule"]["trips"]
    }
    outcomes = read_rows(folder, "activity_outcomes", day)
    keys = [(row["Agent_ID"], row["Trip_ID"]) for row in outcomes]
    if len(keys) != len(deadlines) or set(keys) != set(deadlines):
        raise ValueError(f"Planned activities do not match the output on day {day}: {folder}")
    targeted = [row for row in outcomes if row["Agent_ID"] in selected]
    return activity_counts(outcomes, deadlines) | {"assigned_policy": activity_counts(targeted, deadlines),
            "daily_mileage_km_by_role": realized_mileage(folder, day, agents, mileage_m=mileage_m)}


def charging_outcomes(folder, manifest, day, selected):
    intervals = read_rows(folder, "grid_intervals", day)
    settings = manifest["scientific_settings"]["simulation"]
    start = datetime.combine(datetime.fromisoformat(settings["base_date"]).date(), datetime.min.time())
    start += timedelta(days=day - 1, hours=settings["start_hour"])
    duration = timedelta(minutes=settings["step_minutes"])
    steps = (settings["end_hour"] - settings["start_hour"]) * 60 // settings["step_minutes"]
    if len(intervals) != steps or any(
        datetime.fromisoformat(row["Start"]) != start + index * duration
        or datetime.fromisoformat(row["End"]) != start + (index + 1) * duration
        for index, row in enumerate(intervals)
    ):
        raise ValueError(f"Incomplete or misaligned grid intervals on day {day}: {folder}")

    fields = ("Agent_Charging_MW", "Background_Charging_MW")
    interval_hours = duration.total_seconds() / 3600
    grid_energy = sum(float(row[field]) * 1000 * interval_hours
                      for row in intervals for field in fields)
    sessions = read_rows(folder, "charging_events", day)
    session_energy = sum(float(row["Energy_kWh"] or 0) for row in sessions)
    energy_error = session_energy - grid_energy
    # Session CSVs round individual energies to 0.01 kWh.
    energy_tolerance = len(sessions) * 0.005 + steps * interval_hours * 1e-6 + 1e-9
    completed = [row for row in sessions if row["Session_End_Status"] == "completed"
                 and row["First_Positive_Power"]]
    targeted = [row for row in sessions if row["ID"] in selected]
    session_starts = Counter(datetime.fromisoformat(row["First_Positive_Power"]).hour for row in completed
                             if row.get("Started_Before_Window") != "1")
    solver = manifest["distribution_network"]["days"][day - 1]
    if sum(solver["solver_steps"].values()) != steps:
        raise ValueError(f"Incomplete power-flow ledger on day {day}: {folder}")
    physical = manifest.get("physical_days", [])
    balance = physical[day - 1] if physical else {}
    residual = balance.get("balance_error_kwh", {})
    initial_kwh = balance.get("start", {}).get("battery_kwh", {}).get("controlled")
    final_kwh = balance.get("end", {}).get("battery_kwh", {}).get("controlled")
    return dict(energy_kwh=grid_energy, session_energy_kwh=session_energy,
                meter_difference_kwh=energy_error, meter_rounding_kwh=energy_tolerance,
                meter_balanced=abs(energy_error) <= energy_tolerance,
                battery_balance_kwh=residual,
                controlled_initial_battery_kwh=initial_kwh,
                controlled_final_battery_kwh=final_kwh,
                controlled_battery_reset_kwh=balance.get("battery_reset_kwh_at_start", {}).get("controlled"),
                curtailed_energy_kwh=sum(float(row.get("Curtailed_Charging_kWh", 0)) for row in intervals),
                sessions_with_power=sum(bool(row["First_Positive_Power"]) for row in sessions),
                completed_sessions=len(completed),
                connections_ended_without_power=sum(row["Session_End_Status"] == "completed"
                    and bool(row["Connected_At"]) and not row["First_Positive_Power"] for row in sessions),
                completed_by_role=dict(Counter(row["Role"] for row in completed)),
                completed_by_type=dict(Counter(row["Station_Type"] for row in completed)),
                completed_starts_by_hour=[session_starts[hour] for hour in range(24)],
                completed_early_energy_kwh=sum(float(row["Energy_kWh"]) for row in completed
                    if datetime.fromisoformat(row["First_Positive_Power"]).hour < 6),
                assigned_policy_session_kwh=sum(float(row["Energy_kWh"] or 0) for row in targeted),
                assigned_policy_session_cost=sum(float(row["Cost"] or 0) for row in targeted),
                cost=sum(float(row["Cost"] or 0) for row in sessions),
                minimum_voltage_pu=solver["min_voltage_pu"],
                solver_steps=solver["solver_steps"],
                steps_above_branch_current_limit=solver["steps_above_branch_current_limit"],
                steps_below_curtailment_threshold=solver["steps_below_curtailment_threshold"])


def inference_outcomes(folder, manifest, day):
    calls = read_rows(folder, "llm_usage", day)
    operations = manifest.get("operations_by_day", {}).get(str(day), {})
    return dict(
        decision_edges=operations.get("decision_edges", 0),
        suppressed_edges=operations.get("edge_suppressed_by_filter", 0),
        preempted_by_rule=operations.get("edge_preempted_by_rule", 0),
        attempts=operations.get("api_attempts", 0),
        replies=len(calls),
        decision_replies=sum(row["Call_Type"] == "decision" for row in calls),
        reflection_replies=sum(row["Call_Type"].startswith("reflection_") for row in calls),
        tokens=sum(int(row["Total_Tokens"] or 0) for row in calls)
        + operations.get("discarded_prompt_tokens", 0) + operations.get("discarded_completion_tokens", 0),
        survival_overrides=operations.get("survival_overrides", 0),
    )


def traffic_outcomes(folder, day):
    root = ET.parse(folder / "sumo" / f"statistics_day_{day:02d}.xml").getroot()
    vehicles = root.find("vehicles")
    trips = root.find("vehicleTripStatistics")
    return dict(loaded_legs=int(vehicles.attrib["loaded"]), inserted_legs=int(vehicles.attrib["inserted"]),
                running_legs=int(vehicles.attrib["running"]), waiting_legs=int(vehicles.attrib["waiting"]),
                teleports=int(root.find("teleports").attrib["total"]),
                collisions=int(root.find("safety").attrib["collisions"]),
                mean_waiting_s=float(trips.attrib["waitingTime"]),
                mean_insertion_delay_s=float(trips.attrib["departDelay"]))


def load_run(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["status"] != "completed" or manifest["completed_steps"] != manifest["expected_steps"]:
        raise ValueError(f"Incomplete execution: {path}")
    if not manifest["protocol"]["metered_physical_intervals"]:
        raise ValueError(f"Missing physical metering: {path}")
    agents = load_inputs(manifest)
    population = manifest.get("decision_population")
    selected = set(population["selected_vehicle_ids"] if population is not None else (row["id"] for row in agents))
    if not selected.issubset({row["id"] for row in agents}):
        raise ValueError(f"Assigned policy IDs are outside the controlled fleet: {path}")
    validate_reply_trace(path.parent, manifest)
    simulation = manifest["scientific_settings"]["simulation"]
    engine = manifest["runtime"].get("traffic_engine", "sumo")
    uxsim_days = {entry["day"]: entry for entry in manifest.get("uxsim_traffic_days", ())}
    days = []
    for day in range(1, simulation["days"] + 1):
        road_day = uxsim_days[day] if engine == "uxsim" else None
        outcome = dict(day=day, trips=trip_outcomes(
                           path.parent, agents, day, selected,
                           mileage_m=road_day["controlled_mileage_m"] if road_day is not None else None),
                       charging=charging_outcomes(path.parent, manifest, day, selected),
                       traffic=road_day["traffic"] if road_day is not None else traffic_outcomes(path.parent, day),
                       inference=inference_outcomes(path.parent, manifest, day))
        days.append(outcome)
    return dict(
        manifest=str(path.resolve()), policy=manifest["scientific_settings"]["ablation"]["baseline_mode"],
        case=manifest["runtime"]["case"], seed=manifest["runtime"]["seed"], traffic_engine=engine,
        sumo_background_routing=(manifest["runtime"].get("sumo_background_routing", "static")
                                 if engine == "sumo" else None),
        controlled_vehicles=len(agents), traffic_npcs=manifest["background_traffic"]["vehicles"],
        model_profile=manifest.get("effective_local_server"),
        decision_population=population,
        reused_replies=manifest["reused_replies"], controller_wall_s=manifest["controller_wall_s"],
        world_init_s=manifest.get("world_init_s"),
        sumo_road_use=manifest.get("sumo_road_use"),
        uxsim_road_use=manifest.get("uxsim_road_use"),
        execution_stats=manifest["execution_stats"],
        inputs={name: info["sha256"] for name, info in manifest["inputs"].items()},
        source=manifest["source_sha256"], days=days,
    )


def verify_matched_day(runs):
    names = {"full": "full", "event": "event_llm", "rule": "pure_rule", "mnl": "mnl"}
    if not {"full", "rule", "mnl"} <= runs.keys() <= names.keys():
        raise ValueError("A matched weekday requires full, rule and MNL, with an optional event baseline")
    reference = runs["full"]
    shared = ("case", "seed", "inputs", "source", "controlled_vehicles", "traffic_npcs", "traffic_engine")
    for name, run in runs.items():
        policy = names[name]
        if any(run[key] != reference[key] for key in shared) or run["policy"] != policy or len(run["days"]) != 1:
            raise ValueError(f"{name}: the matched weekday differs in source, inputs or workload")
        if (run["traffic_engine"] == "sumo"
                and run.get("sumo_background_routing", "static") != reference.get("sumo_background_routing", "static")):
            raise ValueError(f"{name}: the matched weekday uses a different SUMO background routing policy")
        chosen = (run.get("decision_population") or {}).get("selected_vehicle_ids")
        reference_chosen = (reference.get("decision_population") or {}).get("selected_vehicle_ids")
        if chosen != reference_chosen:
            raise ValueError(f"{name}: the comparison has different policy-assigned vehicle IDs")
        day = run["days"][0]
        charge = day["charging"]
        if (day["trips"]["planned"] != reference["days"][0]["trips"]["planned"]
                or not charge["meter_balanced"]
                or set(charge["solver_steps"]) - {"optimal", "optimal_inaccurate"}
                or any(abs(error) > 1e-6 for error in charge["battery_balance_kwh"].values())):
            raise ValueError(f"{name}: the activity or energy ledgers do not reconcile")
        live = policy in {"full", "event_llm"}
        if live != bool(day["inference"]["replies"]) or run["reused_replies"]:
            raise ValueError(f"{name}: invalid inference workload for the recorded policy")
    if not reference["model_profile"] or (
            "event" in runs and runs["event"]["model_profile"] != reference["model_profile"]):
        raise ValueError("The live runs need a verified, common local model and server profile")


def vehicle_charging_behavior(run, selected):
    folder = Path(run["manifest"]).parent
    station_types = {vehicle: set() for vehicle in selected}
    first_start = {}
    counts_by_vehicle = Counter()
    for row in read_rows(folder, "charging_events", 1):
        vehicle = row["ID"]
        if vehicle not in station_types or not row["First_Positive_Power"]:
            continue
        station_types[vehicle].add(row["Station_Type"])
        counts_by_vehicle[vehicle] += 1
        start = datetime.fromisoformat(row["First_Positive_Power"])
        first_start[vehicle] = min(first_start.get(vehicle, start), start)

    choices = {vehicle: "+".join(sorted(types)) if types else "none"
               for vehicle, types in station_types.items()}
    first_window = Counter(start.hour // 4 for start in first_start.values())
    session_bands = Counter(min(3, counts_by_vehicle[vehicle]) for vehicle in selected)
    return choices, [first_window[window] for window in range(6)], [session_bands[k] for k in range(4)], counts_by_vehicle.total()


def matched_behavior(full, event):
    selected = (full.get("decision_population") or {}).get("selected_vehicle_ids")
    if selected is None:
        selected = [row["id"] for row in load_inputs(json.loads(Path(full["manifest"]).read_text(encoding="utf-8")))]
    full_choice, full_windows, full_frequency, full_total = vehicle_charging_behavior(full, selected)
    event_choice, event_windows, event_frequency, event_total = vehicle_charging_behavior(event, selected)
    categories = sorted(set(full_choice.values()) | set(event_choice.values()))
    full_counts, event_counts = Counter(full_choice.values()), Counter(event_choice.values())
    return dict(paired_vehicle_days=len(selected), reference_policy="event_llm",
                full_charge_categories=dict(full_counts), event_charge_categories=dict(event_counts),
                full_first_charge_windows=full_windows, event_first_charge_windows=event_windows,
                first_charge_window_hours=4,
                session_count_bands=["0", "1", "2", "3+"],
                full_session_frequency=full_frequency, event_session_frequency=event_frequency,
                full_metered_sessions=full_total, event_metered_sessions=event_total,
                exact_vehicle_category_matches=sum(full_choice[v] == event_choice[v] for v in selected),
                charging_category_jsd_bits=distribution_comparison([full_counts[c] for c in categories],
                    [event_counts[c] for c in categories])["jsd_bits"],
                session_frequency_jsd_bits=distribution_comparison(full_frequency, event_frequency)["jsd_bits"],
                first_charge_window_jsd_bits=distribution_comparison(full_windows, event_windows)["jsd_bits"])


def verify_adaptation_pairs(runs):
    pairs = ((name, "freeze" + name[len("learn"):]) for name in runs
             if name == "learn" or name.startswith("learn_"))
    for learn_name, freeze_name in pairs:
        learned, frozen = runs[learn_name], runs[freeze_name]
        shared = ("case", "seed", "inputs", "source", "decision_population", "model_profile")
        if (any(learned[key] != frozen[key] for key in shared) or
                learned["policy"] != "full" or frozen["policy"] != "full" or
                len(learned["days"]) != len(frozen["days"])):
            raise ValueError(f"Adaptation inputs differ for {learn_name} and {freeze_name}")
        learned_path, frozen_path = (Path(run["manifest"]) for run in (learned, frozen))
        learner, control = (json.loads(path.read_text(encoding="utf-8")) for path in (learned_path, frozen_path))
        shared_day = control.get("shared_day_one")
        if (learner["scientific_settings"]["ablation"]["freeze_nightly_learning"] or
                not control["scientific_settings"]["ablation"]["freeze_nightly_learning"] or
                not shared_day or Path(shared_day["source"]).resolve() != learned_path.parent.resolve()):
            raise ValueError(f"Missing matched first-day policy control for {freeze_name}")
        for ledger in ("activity_outcomes", "charging_events", "grid_intervals"):
            if read_rows(learned_path.parent, ledger, 1) != read_rows(frozen_path.parent, ledger, 1):
                raise ValueError(f"Physical first-day outcomes differ in {ledger} for {freeze_name}")
        frozen["matched_first_day_with"] = learn_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Directory containing batch.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--matched-day", action="store_true", help="Verify the supplied policies share the exact weekday inputs")
    parser.add_argument("--verify-adaptation", action="store_true", help="Check paired learn/freeze input and first-day records")
    args = parser.parse_args()
    batch = json.loads((args.batch / "batch.json").read_text(encoding="utf-8"))
    runs = {}
    for name, item in batch["jobs"].items():
        if item["status"] != "completed":
            if not args.allow_partial:
                raise ValueError(f"{name}: {item['status']}")
            continue
        manifest, = Path(item["output"]).glob("results/*/run_manifest.json")
        runs[name] = load_run(manifest)
    if not runs:
        raise ValueError("No completed runs")
    if args.matched_day:
        verify_matched_day(runs)
        if "event" in runs:
            runs["full"]["behavioral_agreement_with_event_llm"] = matched_behavior(runs["full"], runs["event"])
    if args.verify_adaptation:
        verify_adaptation_pairs(runs)
    args.output.write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, run in runs.items():
        for day in run["days"]:
            trips, charging, inference = day["trips"], day["charging"], day["inference"]
            print(f"{name} day {day['day']}: {trips['arrived']}/{trips['planned']} arrived, "
                  f"{trips['on_time']} on time, {charging['completed_sessions']} charge sessions, "
                  f"{charging['energy_kwh']:.2f} kWh, meter balanced={charging['meter_balanced']}, "
                  f"{inference['decision_replies']} model decisions, {inference['tokens']} tokens")


if __name__ == "__main__":
    main()
