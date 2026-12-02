"""Build a paired fast-charge choice benchmark from the four matched workdays."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import timedelta
from itertools import groupby
import math
import os
from pathlib import Path
from types import SimpleNamespace

from branch_replay import (
    HERE, INPUTS, ROOT, SOURCE, csv_rows, digest, load_runtime, read_json,
    recorded_station_state, seconds_since_midnight, write_json,
)
from compare_station_choices import (
    MIDNIGHT, SEED, WINDOWS, WORKDAY_SECONDS, cdf_probabilities,
    minute_timestamp, reference_events, replay_branch, timestamp,
)
from timed_routes import TimedRouteReplay, mean_speeds


OUTPUT = HERE / "workday_station_benchmark_final"
GRID_INPUT = ROOT / "inputs/grid_file/37nodes.grid.xml"
SEEDS = (42, 123, 456, 789)
REFERENCES = ("full", "sc_mnl")
SOURCE_FILES = ("src/agent/core.py", "src/agent/baselines.py", "src/agent/planner.py",
                "src/env/stations.py", "src/env/grid_manager.py", "config.py")
REFERENCE_LOGS = ("agent_trajectories.csv", "charging_events.csv", "activity_outcomes.csv",
                  "station_stats.csv", "sumo/edge_data_day_01.xml", "grid_bus_intervals.csv", "grid_stats.csv")


def check_manifest(path, seed, label, reference, input_hashes):
    from config import CONFIG

    run = read_json(path)
    expected_policy = "mnl" if label == "sc_mnl" else "full"
    if (run["status"] != "completed" or run["runtime"]["traffic_engine"] != "sumo"
            or run["runtime"]["seed"] != seed or run["completed_steps"] != 1440
            or run["distribution_network"]["days"][0]["solver_steps"] != {"optimal": 1440}
            or run["decision_population"]["policies"] != {"pure_rule": 791, expected_policy: 320}):
        raise ValueError(f"Reference is not a complete paired workday: {path}")
    for name, item in reference["inputs"].items():
        if item["sha256"] != run["inputs"][name]["sha256"]:
            raise ValueError(f"Figure 4 and workday reference input differ: {name}")
    for name, value in input_hashes.items():
        if run["inputs"][name]["sha256"] != value:
            raise ValueError(f"Local replay input differs: {name}")
    for name in SOURCE_FILES:
        key = name.replace("/", os.sep)
        if digest(SOURCE / name) != run["source_sha256"][key] or (
                run["source_sha256"][key] != reference["source_sha256"][key]):
            raise ValueError(f"Frozen source differs: {name}")
    if (run["scientific_settings"]["mnl"] != asdict(CONFIG.mnl)
            or not CONFIG.ablation.enforce_action_constraints
            or CONFIG.ablation.uniform_numeric_params):
        raise ValueError("The selector must match the frozen Section 4 baseline")
    return set(run["decision_population"]["selected_vehicle_ids"])


def price_multipliers(source, manager):
    from src.env.grid_manager import GridManager

    grid = GridManager(str(GRID_INPUT), manager, strict=True)
    whole_grid = {minute_timestamp(row["Time"]) or WORKDAY_SECONDS: float(row["Price_Multiplier"])
                  for row in csv_rows(source / "grid_stats.csv") if row["Day"] == "1"}
    per_bus = {}
    voltage_rows = (row for row in csv_rows(source / "grid_bus_intervals.csv") if row["Day"] == "1")
    for stamp, rows in groupby(voltage_rows, key=lambda row: row["End"]):
        now = seconds_since_midnight(stamp)
        grid.last_voltages = {row["Bus_ID"]: float(row["Voltage_pu"]) for row in rows}
        prices = grid.calculate_price_multiplier()
        if max(prices.values()) != whole_grid[now]:
            raise ValueError(f"Grid multiplier does not reproduce reference log: {source} at {stamp}")
        per_bus[now] = prices
    if per_bus.keys() != whole_grid.keys() or len(per_bus) != 1440:
        raise ValueError(f"Incomplete voltage and tariff trace: {source}")
    return per_bus


def common_options(stations, route, state, tariffs, vehicle, origin, dest, now, depart, terminal, initial):
    from src.env.vehicle import can_reach_station

    options = []
    for station in stations.values():
        if station.id not in state:
            continue
        occupied, queued, limit = state[station.id]
        if occupied >= station.capacity or queued or limit <= 0:
            continue
        station.set_price_multiplier(tariffs[station.bus_id])
        before = route.forecast_leg(origin, station.edge_id, now)
        after = route.forecast_leg(station.edge_id, dest, now)
        if not can_reach_station(initial, before[0], vehicle.driving_soc_per_km, 0.0):
            continue
        arrive = initial - before[0] * vehicle.driving_soc_per_km
        target = terminal + after[0] * vehicle.driving_soc_per_km
        if not arrive < target <= 1.0:
            continue
        prediction = (replay_branch(station, vehicle, initial, terminal, before, after, limit, now, depart)
                      if math.isfinite(before[1] + after[1]) else None)
        realized_before = route.replay_leg(origin, station.edge_id, now)
        replay = replay_branch(station, vehicle, initial, terminal,
                               realized_before, (after[0], 0.0), limit, now, depart)
        actual_after = route.replay_leg(station.edge_id, dest, replay["leave_station_s"])
        replay["arrival_activity_s"] = replay["leave_station_s"] + actual_after[1]
        if not math.isclose(replay["terminal_soc"], terminal, abs_tol=1e-8):
            raise ValueError("Alternatives must provide the same terminal energy")
        options.append({"station": station.id, "km_to_charger": before[0],
                        "price_per_kwh": station.get_price(now), "wait_min": 0,
                        "tariff_multiplier": station.tariff_multiplier, "grid_limit": limit,
                        "forecast": prediction, "replay": replay})
    if len(options) < 2:
        return options
    options.sort(key=lambda option: option["km_to_charger"])
    cheapest = min(options, key=lambda option: option["price_per_kwh"])
    visible = options[:2]
    if cheapest not in visible:
        visible.append(cheapest)
    return sorted(visible, key=lambda option: option["km_to_charger"])


def station_probabilities(vehicle, profile, options, origin, now, depart, deadlines, dest_type, initial):
    from src.agent.baselines import MNLStationSelector
    from src.agent.core import SimulationAgent
    from src.agent.planner import Planner
    from src.common import ChargingStationInfo, EnvironmentObservation

    obs = EnvironmentObservation(
        current_time=MIDNIGHT + timedelta(seconds=now), soc=initial, location=origin,
        driving_soc_per_km=vehicle.driving_soc_per_km, charger_arrival_reserve_soc=0.0,
        charging_tariff_unit="CNY/kWh",
        upcoming_schedule_text=f"Depart at {timestamp(depart)}; reach {dest_type} by {timestamp(deadlines['original'])}.",
        nearby_stations=[ChargingStationInfo(
            station_id=option["station"], distance_km=option["km_to_charger"],
            price_per_kwh=option["price_per_kwh"], queue_length=0, estimated_wait_time_min=0,
        ) for option in options],
    )
    for option in options:
        action = {"decision": "FIND_CHARGER", "target_station_id": option["station"]}
        if Planner.action_feasibility_errors(action, ["FIND_CHARGER"], obs):
            raise ValueError(f"Invalid common option: {action}")
    agent = SimulationAgent.__new__(SimulationAgent)
    agent.avatar = vehicle
    agent.profile = SimpleNamespace(**profile)
    agent.metered_driving = True
    agent._mnl_selector = MNLStationSelector(seed=SEED)
    native = cdf_probabilities(agent, obs)
    screens = {}
    for name, due in deadlines.items():
        timely = {option["station"] for option in options
                  if math.ceil(option["forecast"]["arrival_activity_s"]) <= due}
        if timely:
            screen = obs.model_copy(update={"nearby_stations": [station for station in obs.nearby_stations
                                                               if station.station_id in timely]})
            screens[name] = cdf_probabilities(agent, screen)
        else:
            screens[name] = native
    return native, screens


def extract(source, selected, fleet, manager, stations, traci, vehicle_length):
    from config import CONFIG
    from src.env.vehicle import ChargeableVehicle

    events, first, anchors = reference_events(source)
    events = [row for row in events if row["ID"] in selected]
    first = {key: row for key, row in first.items() if key in selected}
    counts = Counter({"repeat_visit": len(events) - len(first)})
    arrivals = {row["Trip_ID"]: seconds_since_midnight(row["Actual_Arrival"])
                for row in csv_rows(source / "activity_outcomes.csv")
                if row["Day"] == "1" and row["Actual_Arrival"]}
    stop_states = recorded_station_state(source / "station_stats.csv", stations)
    tariffs = price_multipliers(source, manager)
    route = TimedRouteReplay(traci, vehicle_length, mean_speeds(source / "sumo/edge_data_day_01.xml"))
    cases = []
    for vehicle_id, event in first.items():
        anchor = anchors.get(vehicle_id)
        if not anchor or anchor["Status"] != "IDLE":
            counts["no_parked_decision_anchor"] += 1
            continue
        now = minute_timestamp(anchor["Time"])
        vehicle_spec = fleet[vehicle_id]
        trip = next((row for row in vehicle_spec["schedule"]["trips"]
                     if arrivals.get(row["trip_id"], math.inf) > now), None)
        if trip is None:
            counts["no_remaining_activity"] += 1
            continue
        if not event["Requested_Target_SoC"] or now not in stop_states:
            counts["missing_target_or_station_state"] += 1
            continue
        profile = vehicle_spec["profile"]
        spec = profile["vehicle"]
        initial = float(anchor["SoC"])
        vehicle = ChargeableVehicle(vehicle_id, initial, spec["capacity_kwh"], profile["role_type"],
                                    spec["max_charge_power_kw"],
                                    destination_charging=profile.get("destination_charging"))
        origin, dest = anchor["Current_Edge"], trip["dest_loc"]["edge_id"]
        depart = seconds_since_midnight(trip["depart_time"])
        due = seconds_since_midnight(trip["latest_arrival_time"])
        deadlines = {name: due + 60 * shift for name, shift in WINDOWS.items()}
        if min(deadlines.values()) < depart or max(deadlines.values()) >= WORKDAY_SECONDS:
            counts["shift_outside_same_day_schedule"] += 1
            continue
        recorded_station = stations[event["Station_ID"]]
        remaining = route.route(recorded_station.edge_id, dest)[0]
        terminal = float(event["Requested_Target_SoC"]) - remaining * vehicle.driving_soc_per_km
        reserve_distance = manager.recharge_distance_km(dest, vehicle, lambda a, b: route.route(a, b)[0])
        min_soc = CONFIG.agent.survival_buffer + reserve_distance * vehicle.driving_soc_per_km
        if not min_soc <= terminal <= 1.0:
            counts["recorded_target_cannot_cover_reserve"] += 1
            continue
        options = common_options(stations, route, stop_states[now], tariffs[now], vehicle,
                                 origin, dest, now, depart, terminal, initial)
        if len(options) < 2:
            counts["fewer_than_two_feasible_fast_chargers"] += 1
            continue
        if any(option["forecast"] is None for option in options):
            counts["no_finite_arrival_forecast"] += 1
            continue
        if any(math.ceil(option["forecast"]["arrival_activity_s"]) >= WORKDAY_SECONDS for option in options):
            counts["forecast_spans_midnight"] += 1
            continue
        native, masked = station_probabilities(vehicle, profile, options, origin, now, depart,
                                               deadlines, trip["dest_loc"]["type"], initial)
        cases.append({"vehicle_id": vehicle_id, "role": profile["role_type"],
                      "activity": trip["dest_loc"]["type"], "trip_id": trip["trip_id"],
                      "origin_edge": origin, "destination_edge": dest, "now_s": now,
                      "departure_s": depart, "deadlines_s": deadlines, "terminal_soc": terminal,
                      "initial_soc": initial, "capacity_kwh": vehicle.capacity,
                      "common_options": options, "sc_mnl": native, "forecast_screened_sc_mnl": masked})
        counts["qualified"] += 1
    if sum(counts.values()) != len(events):
        raise ValueError(f"Inconsistent screening counts: {source}")
    return cases, dict(counts)


def prepare(output):
    model = read_json(HERE / "common_station_decisions_verified/protocol.json")["model"]
    load_runtime(model)
    from config import CONFIG
    from runtime_support import native_path, sumo_binary
    from src.env.stations import CSManager
    from src.env.traci_backend import traci

    if output.exists():
        raise FileExistsError(output)
    reported = read_json(HERE / "shared_baseline/results.json")["runs"]
    archived = read_json(ROOT / "figure5/comparison.json")
    figure_path = Path(archived["policies"]["mnl"]["manifest"])
    figure_baseline = read_json(figure_path)
    input_hashes = {name: digest(path) for name, path in INPUTS.items()}
    input_hashes["grid_file"] = digest(GRID_INPUT)
    fleet = {row["id"]: row for row in read_json(INPUTS["agents_file"])}
    manager = CSManager(str(INPUTS["station_file"]), physical_protocol=True)
    stations = {station.id: station for station in manager.fast_stations}
    selected = set(figure_baseline["decision_population"]["selected_vehicle_ids"])
    cases, provenance = [], []
    traci.start([sumo_binary(False), "-n", native_path(str(INPUTS["net_file"])),
                 "--no-step-log", "true", "--no-warnings", "true", "--duration-log.disable", "true"])
    traci.vehicletype.copy("DEFAULT_VEHTYPE", "type_EV")
    traci.vehicletype.setLength("type_EV", CONFIG.vehicle.length_m)
    try:
        for seed in SEEDS:
            for label in REFERENCES:
                path = Path(reported[str(seed)][label]["manifest"])
                cohort = check_manifest(path, seed, label, figure_baseline, input_hashes)
                if cohort != selected or len(cohort) != 320:
                    raise ValueError(f"Figure 4 cohort and reference cohort differ: {path}")
                snapshots, counts = extract(path.parent, selected, fleet, manager, stations,
                                           traci, CONFIG.vehicle.length_m)
                for case in snapshots:
                    cases.append(case | {"case_id": len(cases) + 1, "reference": label,
                                         "reference_seed": seed})
                provenance.append({"seed": seed, "reference": label, "flow": counts,
                                   "manifest": str(path), "manifest_sha256": digest(path),
                                   "log_sha256": {name: digest(path.parent / name) for name in REFERENCE_LOGS}})
                print(f"Reference {label}/{seed}: {counts}", flush=True)
    finally:
        traci.close()
    if len(cases) != len({(case["reference"], case["reference_seed"], case["vehicle_id"]) for case in cases}):
        raise ValueError("Repeated vehicle within the same reference run")
    output.mkdir(exist_ok=False)
    path = output / "contexts.json"
    write_json(path, cases)
    write_json(output / "protocol.json", {
        "cohort": 320, "reference_window": "00:00–24:00", "reference_runs": provenance,
        "model": model, "sc_mnl": asdict(CONFIG.mnl), "input_sha256": input_hashes,
        "figure4_sc_mnl_manifest": str(figure_path), "figure4_sc_mnl_sha256": digest(figure_path),
        "sample_flow": dict(sum((Counter(row["flow"]) for row in provenance), Counter())),
        "deadline_shifts_min": WINDOWS, "contexts_sha256": digest(path),
        "driver_sha256": digest(HERE / "compare_station_choices.py"),
        "preparation_sha256": digest(Path(__file__)),
        "timed_routes_sha256": digest(HERE / "timed_routes.py"),
        "travel_estimates": "Forecast using last completed 15-min edge mean speeds; replay advances each edge across the recorded 15-min speed intervals; use lane speed limit where absent",
        "tariffs": "Published tariff schedule with the reconstructed bus price multiplier at the snapshot. Hold that multiplier, station availability and charging limit fixed in the branch.",
        "unit": "First logged public fast-charge visit per selected vehicle and reference run; parked anchor",
        "primary": "On-time arrival at common terminal SoC. Baseline is probability-weighted; Qwen one response.",
        "controls": ["Frozen original Qwen choice on changed deadlines", "Maximum-probability SC-MNL choice",
                     "Deadline filtering on shared predicted trip outcomes, without changing SC-MNL utility"],
        "uncertainty": "Vehicle-level paired bootstrap over all of that vehicle's reference runs and shifts",
    })
    print(f"Frozen {len(cases)} contexts from {len({case['vehicle_id'] for case in cases})} unique vehicles", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    prepare(parser.parse_args().output.resolve())
