"""Compare the frozen SC-MNL station selector with a local Qwen decision probe."""

import argparse
import asyncio
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from time import perf_counter
from types import SimpleNamespace

from branch_replay import (
    HERE,
    INPUTS,
    ROOT,
    SOURCE,
    RouteForecast,
    csv_rows,
    digest,
    fixed_charge,
    load_runtime,
    read_json,
    recorded_station_state,
    recorded_traffic,
    seconds_since_midnight,
    write_json,
)


MIDNIGHT = datetime(2025, 5, 20)
WORKDAY_SECONDS = 24 * 3600
TRAFFIC_INTERVAL = 15 * 60
WINDOWS = {
    "original": 0,
    "advance_5min": -5,
    "advance_10min": -10,
    "advance_15min": -15,
    "delay_5min": 5,
    "delay_10min": 10,
    "delay_15min": 15,
}
OUTPUT = HERE / "common_station_decisions_verified"
SEED = 42
SYSTEM_PROMPT = (
    "Choose one fast charger for a driver who needs to replenish the battery before "
    "the next scheduled activity. Every listed station is physically reachable and "
    "provides the same required battery level at the activity. Prefer a plan predicted "
    "to reach the activity by the stated deadline. Among such plans, prefer lower "
    "predicted charging cost, using earlier arrival to break a tie. If every plan is "
    "predicted to be late, minimize predicted lateness. Use only the provided "
    "information and return one station ID using the JSON schema."
)


def minute_timestamp(value):
    hour, minute = map(int, value.split(":"))
    return (hour * 60 + minute) * 60


def timestamp(seconds):
    return (MIDNIGHT + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def cdf_probabilities(agent, obs):
    """Recover the native selector's CDF by varying only its uniform draw."""
    ids = [station.station_id for station in obs.nearby_stations]
    if not ids:
        raise ValueError("Empty shared action set")
    indices = {station: index for index, station in enumerate(ids)}
    quantile = SimpleNamespace(value=0.5)
    quantile.random = lambda: quantile.value
    original_rng = agent._mnl_selector.rng
    agent._mnl_selector.rng = quantile
    try:
        cdf = [0.0]
        for index in range(len(ids) - 1):
            lo, hi = cdf[-1], 1.0
            for _ in range(48):
                quantile.value = (lo + hi) / 2
                choice = agent._mnl_select_station(obs)
                if indices[choice] <= index:
                    lo = quantile.value
                else:
                    hi = quantile.value
            cdf.append((lo + hi) / 2)
        cdf.append(1.0)
        return {station: cdf[index + 1] - cdf[index] for index, station in enumerate(ids)}
    finally:
        agent._mnl_selector.rng = original_rng


def reference_events(source):
    events = sorted(
        (row for row in csv_rows(source / "charging_events.csv")
         if row["Day"] == "1" and row["Station_Type"] == "FCS"
         and row["Station_Arrival"] and row["Started_Before_Window"] == "0"
         and 0 <= seconds_since_midnight(row["Station_Arrival"]) < WORKDAY_SECONDS),
        key=lambda row: (row["Station_Arrival"], row["ID"]),
    )
    by_vehicle = {}
    for row in events:
        by_vehicle.setdefault(row["ID"], row)

    previous = {}
    diversion = {}
    anchors = {}
    for row in csv_rows(source / "agent_trajectories.csv"):
        agent = row["Agent_ID"]
        if agent not in by_vehicle or row["Day"] != "1":
            continue
        clock = minute_timestamp(row["Time"])
        arrival = seconds_since_midnight(by_vehicle[agent]["Station_Arrival"])
        if clock > math.ceil(arrival / 60) * 60:
            continue
        prior = previous.get(agent)
        previous[agent] = row
        if prior and row["Status"] == "DRIVING_TO_CHARGE" and prior["Status"] != "DRIVING_TO_CHARGE":
            diversion[agent] = prior
        if row["Status"] == "CHARGING" and clock == math.ceil(arrival / 60) * 60:
            if prior and prior["Status"] != "DRIVING_TO_CHARGE":
                diversion.pop(agent, None)
            if agent in diversion:
                anchors[agent] = diversion[agent]
    return events, by_vehicle, anchors


def replay_branch(station, vehicle, initial_soc, terminal_soc, before, after,
                  limit, now, departure):
    arrival_soc = initial_soc - before[0] * vehicle.driving_soc_per_km
    target_soc = terminal_soc + after[0] * vehicle.driving_soc_per_km
    vehicle.soc = arrival_soc
    vehicle.incurred_cost = 0.0
    vehicle.added_energy_kwh = 0.0
    start = now + before[1]
    released, cost, energy = fixed_charge(station, vehicle, start, target_soc, limit, 0)
    leave_station = max(released, departure)
    if not math.isclose(energy, vehicle.capacity * (target_soc - arrival_soc), abs_tol=1e-7):
        raise ValueError("Battery energy accounting failed")
    return {
        "arrival_at_station_soc": arrival_soc,
        "charge_target_soc": target_soc,
        "terminal_soc": vehicle.soc - after[0] * vehicle.driving_soc_per_km,
        "charge_min": (released - math.ceil(start / 60) * 60) / 60,
        "fee_cny": cost,
        "charged_kwh": energy,
        "leave_station_s": leave_station,
        "arrival_activity_s": leave_station + after[1],
    }


def prepare(output, model):
    from config import CONFIG
    from runtime_support import native_path, sumo_binary
    from src.agent.baselines import MNLStationSelector
    from src.agent.core import SimulationAgent
    from src.agent.planner import Planner
    from src.common import ChargingStationInfo, EnvironmentObservation
    from src.env.stations import CSManager
    from src.env.traci_backend import traci
    from src.env.vehicle import ChargeableVehicle, can_reach_station

    comparison = read_json(ROOT / "figure5/comparison.json")
    references = {key: Path(comparison["policies"][key]["manifest"])
                  for key in ("rule", "mnl")}
    rule, mnl = [read_json(references[key]) for key in ("rule", "mnl")]
    if any(ref["status"] != "completed" or ref["runtime"]["traffic_engine"] != "sumo"
           for ref in (rule, mnl)):
        raise ValueError("A completed SUMO day and its frozen SC-MNL comparator are required")
    hashes = {name: digest(path) for name, path in INPUTS.items()}
    for ref in (rule, mnl):
        for name, value in hashes.items():
            if value != ref["inputs"][name]["sha256"]:
                raise ValueError(f"Input hash differs for {name}")
    for item in ("src/agent/core.py", "src/agent/baselines.py", "src/env/stations.py", "config.py"):
        if digest(SOURCE / item) != mnl["source_sha256"][item.replace("/", os.sep)]:
            raise ValueError(f"Frozen SC-MNL source differs for {item}")
    if (asdict(CONFIG.mnl) != mnl["scientific_settings"]["mnl"]
            or not CONFIG.ablation.enforce_action_constraints
            or CONFIG.ablation.uniform_numeric_params):
        raise ValueError("This run must use the Chapter 4 SC-MNL configuration")

    source = references["rule"].parent
    events, event_by_id, anchors = reference_events(source)
    fleet = {row["id"]: row for row in read_json(INPUTS["agents_file"])}
    completed = {row["Trip_ID"]: seconds_since_midnight(row["Actual_Arrival"])
                 for row in csv_rows(source / "activity_outcomes.csv")
                 if row["Day"] == "1" and row["Actual_Arrival"]}
    stations = CSManager(str(INPUTS["station_file"]), physical_protocol=True)
    fast_stations = {station.id: station for station in stations.fast_stations}
    states = recorded_station_state(source / "station_stats.csv", fast_stations)
    traffic = recorded_traffic(source / "sumo/edge_data_day_01.xml")
    traffic.update({end + WORKDAY_SECONDS: data for end, data in list(traffic.items())})
    screen = Counter({"repeated_session": len(events) - len(event_by_id)})
    cases = []

    traci.start([sumo_binary(False), "-n", native_path(str(INPUTS["net_file"])),
                 "--no-step-log", "true", "--no-warnings", "true", "--duration-log.disable", "true"])
    traci.vehicletype.copy("DEFAULT_VEHTYPE", "type_EV")
    traci.vehicletype.setLength("type_EV", CONFIG.vehicle.length_m)
    route = RouteForecast(traci, CONFIG.vehicle.length_m, traffic)
    try:
        for agent_id, event in event_by_id.items():
            anchor = anchors.get(agent_id)
            if not anchor or anchor["Status"] != "IDLE":
                screen["no_unique_parked_prediversion_snapshot"] += 1
                continue
            now = minute_timestamp(anchor["Time"])
            schedule = fleet[agent_id]["schedule"]
            trip = next((row for row in schedule["trips"]
                         if completed.get(row["trip_id"], math.inf) > now), None)
            if trip is None:
                screen["no_remaining_activity"] += 1
                continue
            if not event["Requested_Target_SoC"] or now not in states:
                screen["missing_charge_goal_or_station_state"] += 1
                continue
            profile = fleet[agent_id]["profile"]
            spec = profile["vehicle"]
            initial_soc = float(anchor["SoC"])
            vehicle = ChargeableVehicle(agent_id, initial_soc, spec["capacity_kwh"], profile["role_type"],
                                        spec["max_charge_power_kw"],
                                        destination_charging=profile.get("destination_charging"))
            origin = anchor["Current_Edge"]
            dest = trip["dest_loc"]["edge_id"]
            departure = seconds_since_midnight(trip["depart_time"])
            deadline = seconds_since_midnight(trip["latest_arrival_time"])
            original_station = fast_stations[event["Station_ID"]]
            reference_dist, _, _ = route.route(original_station.edge_id, dest)
            terminal_soc = float(event["Requested_Target_SoC"]) - reference_dist * vehicle.driving_soc_per_km
            recharge_distance = stations.recharge_distance_km(
                dest, vehicle, lambda a, b: route.route(a, b)[0],
            )
            minimum_terminal_soc = CONFIG.agent.survival_buffer + recharge_distance * vehicle.driving_soc_per_km
            if not minimum_terminal_soc <= terminal_soc <= 1.0:
                screen["recorded_charge_goal_cannot_cover_next_leg_and_reserve"] += 1
                continue

            options = []
            for station in fast_stations.values():
                if station.id not in states[now]:
                    continue
                occupied, queued, limit = states[now][station.id]
                if occupied >= station.capacity or queued or limit <= 0:
                    continue
                before = route.leg(origin, station.edge_id, now)
                after = route.leg(station.edge_id, dest, now)
                if not can_reach_station(initial_soc, before[0], vehicle.driving_soc_per_km, 0.0):
                    continue
                target = terminal_soc + after[0] * vehicle.driving_soc_per_km
                arrival = initial_soc - before[0] * vehicle.driving_soc_per_km
                if not (math.isfinite(after[1]) and arrival < target <= 1.0):
                    continue

                # The replay holds socket availability and the grid limit constant.
                # The ex-post travel times are reconstructed from the reference
                # interval containing the corresponding counterfactual departure.
                forecast = replay_branch(station, vehicle, initial_soc, terminal_soc, before, after,
                                         limit, now, departure)
                actual_before = route.leg(origin, station.edge_id, now + TRAFFIC_INTERVAL)
                replay = replay_branch(station, vehicle, initial_soc, terminal_soc,
                                       actual_before, after, limit, now, departure)
                actual_after = route.leg(station.edge_id, dest, replay["leave_station_s"] + TRAFFIC_INTERVAL)
                replay["arrival_activity_s"] = replay["leave_station_s"] + actual_after[1]
                if not math.isclose(replay["terminal_soc"], terminal_soc, abs_tol=1e-8):
                    raise ValueError("Equal terminal-energy service is required")
                options.append({
                    "station": station.id, "km_to_charger": before[0], "km_onward": after[0],
                    "drive_to_min": before[1] / 60, "drive_onward_min": after[1] / 60,
                    "price_per_kwh": station.get_price(now), "wait_min": 0, "limit": limit,
                    "forecast": forecast, "replay": replay,
                })
            if len(options) < 2:
                screen["fewer_than_two_feasible_fast_chargers"] += 1
                continue
            options.sort(key=lambda option: option["km_to_charger"])
            cheapest = min(options, key=lambda option: option["price_per_kwh"])
            visible = options[:2]
            if cheapest not in visible:
                visible.append(cheapest)
            visible.sort(key=lambda option: option["km_to_charger"])
            obs = EnvironmentObservation(
                current_time=MIDNIGHT + timedelta(seconds=now), soc=initial_soc, location=origin,
                driving_soc_per_km=vehicle.driving_soc_per_km, charger_arrival_reserve_soc=0.0,
                charging_tariff_unit="CNY/kWh",
                upcoming_schedule_text=(
                    f"Depart no earlier than {timestamp(departure)} and reach "
                    f"{trip['dest_loc']['type']} by {timestamp(deadline)}."
                ),
                nearby_stations=[
                    ChargingStationInfo(
                        station_id=option["station"], distance_km=option["km_to_charger"],
                        price_per_kwh=option["price_per_kwh"], queue_length=0,
                        estimated_wait_time_min=option["wait_min"],
                    )
                    for option in visible
                ],
            )
            allowed = ["FIND_CHARGER"]
            for option in visible:
                action = {"decision": "FIND_CHARGER", "target_station_id": option["station"]}
                if Planner.action_feasibility_errors(action, allowed, obs):
                    raise ValueError(f"Shared action is unavailable: {action}")
            agent = SimulationAgent.__new__(SimulationAgent)
            agent.avatar = vehicle
            agent.profile = SimpleNamespace(**profile)
            agent.metered_driving = True
            agent._mnl_selector = MNLStationSelector(seed=SEED)
            probabilities = cdf_probabilities(agent, obs)
            deadlines = {key: deadline + shift * 60 for key, shift in WINDOWS.items()}
            if min(deadlines.values()) < departure:
                raise ValueError("The sensitivity window leaves no time to travel after departure")
            screens = {}
            for key, due in deadlines.items():
                passing = [option["station"] for option in visible
                           if math.ceil(option["forecast"]["arrival_activity_s"]) <= due]
                # Attribute any gap to the supplied forecast and deadline, without
                # refitting SC-MNL. If the forecast has no timely branch, retain all.
                timely = set(passing or probabilities)
                screened_obs = obs.model_copy(update={
                    "upcoming_schedule_text": f"Reach the next activity by {timestamp(due)}.",
                    "nearby_stations": [row for row in obs.nearby_stations if row.station_id in timely],
                })
                screens[key] = cdf_probabilities(agent, screened_obs)
            cases.append({
                "case_id": len(cases) + 1, "vehicle_id": agent_id, "role": profile["role_type"],
                "price_sensitivity": profile["price_sensitivity"],
                "range_anxiety": profile["range_anxiety_level"],
                "activity": trip["dest_loc"]["type"], "trip_id": trip["trip_id"],
                "origin_edge": origin, "destination_edge": dest, "now_s": now,
                "recorded_station": original_station.id,
                "departure_s": departure, "deadlines_s": deadlines, "terminal_soc": terminal_soc,
                "initial_soc": initial_soc, "capacity_kwh": vehicle.capacity,
                "sc_mnl": probabilities, "forecast_screened_sc_mnl": screens,
                "physically_safe_station_count": len(options), "common_options": visible,
            })
            screen["qualified"] += 1
    finally:
        traci.close()

    if sum(screen.values()) != len(events) or len(cases) < 25:
        raise ValueError(f"Invalid sample accounting or insufficient sample: {dict(screen)}")
    protocol = {
        "reference_manifests": {key: str(value) for key, value in references.items()},
        "manifest_sha256": {key: digest(value) for key, value in references.items()},
        "input_sha256": hashes,
        "raw_log_sha256": {name: digest(source / name) for name in (
            "agent_trajectories.csv", "charging_events.csv", "trips.csv", "activity_outcomes.csv",
            "station_stats.csv", "sumo/edge_data_day_01.xml",
        )},
        "model": model, "sc_mnl": asdict(CONFIG.mnl), "sample_flow": dict(screen),
        "window_shift_min": WINDOWS, "local_inference_seed": SEED,
        "unit": "first recorded fast-charge visit per vehicle with a verifiable parked prediversion state",
        "shared_options": "two closest and lowest posted tariff, deduplicated, after common physical screen",
        "primary_metric": "on-time arrival with fixed terminal energy, conditional on at least one replay branch meeting both",
        "sensitivity": "native SC-MNL after a common forecast deadline mask, with unchanged utility and safety",
        "cost_metric": "expected gap to the cheapest on-time branch, conditional on an on-time choice",
        "forecast": "last completed 15-min traffic interval, fixed observed plug availability and limit",
        "replay": "same route and physical charging, traffic for reference interval containing leg departure",
    }
    write_json(output / "contexts.json", cases)
    write_json(output / "protocol.json", protocol | {
        "contexts_sha256": digest(output / "contexts.json"),
        "driver_sha256": digest(Path(__file__)),
    })
    design = Counter()
    for case in cases:
        for window, due in case["deadlines_s"].items():
            hits = sum(option["replay"]["arrival_activity_s"] <= due for option in case["common_options"])
            label = "none" if hits == 0 else "all" if hits == len(case["common_options"]) else "some"
            design[(window, label)] += 1
    print(f"Sample flow: {dict(screen)}; deadline shifts: {WINDOWS}", flush=True)
    print(f"Pre-inference design: {dict(design)}", flush=True)


def prompts(case, window):
    options = list(case["common_options"])
    random.Random(SEED * 1009 + case["case_id"]).shuffle(options)
    facts = [
        f"Driver: {'commuter' if case['role'] == 'COMMUTER' else 'professional driver'}. "
        f"Current time {timestamp(case['now_s'])[11:]}; battery {case['initial_soc']:.1%}.",
        f"Next activity: {case['activity']}. Scheduled departure {timestamp(case['departure_s'])[11:]}; "
        f"latest arrival {timestamp(case['deadlines_s'][window])[11:]}.",
        f"After charging and driving to the activity, all plans leave the battery at "
        f"{case['terminal_soc']:.1%}. There is no queue at the listed stations.",
    ]
    for option in options:
        fc = option["forecast"]
        facts.append(
            f"{option['station']}: {option['km_to_charger']:.2f} km to charger; posted price "
            f"{option['price_per_kwh']:.2f} CNY/kWh; predicted charging {fc['charge_min']:.0f} min; "
            f"predicted fee {fc['fee_cny']:.2f} CNY; predicted arrival at activity "
            f"{timestamp(math.ceil(fc['arrival_activity_s']))[11:]}.",
        )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(facts)}]


async def infer(output):
    from config import CONFIG
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server

    protocol = read_json(output / "protocol.json")
    if (protocol["contexts_sha256"] != digest(output / "contexts.json")
            or protocol["driver_sha256"] != digest(Path(__file__))):
        raise ValueError("Case bank or comparison driver changed")
    cases = read_json(output / "contexts.json")
    model = ensure_local_server()
    if model != protocol["model"]:
        raise ValueError("Unexpected local model/profile")
    jobs = [(case, window) for case in cases for window in WINDOWS]
    hashes = {
        f"{case['case_id']}/{window}": sha256(json.dumps(prompts(case, window)).encode()).hexdigest()
        for case, window in jobs
    }
    settings = sampling_parameters(max_tokens=32)
    spec = {"model": model, "sampling": settings, "temperature": CONFIG.llm.deepseek_temperature,
            "prompt_sha256": hashes, "contexts_sha256": protocol["contexts_sha256"]}
    spec_path = output / "inference_spec.json"
    if spec_path.exists() and read_json(spec_path) != spec:
        raise ValueError("Refusing to mix inference settings")
    write_json(spec_path, spec)
    ledger_path = output / "replies.jsonl"
    old = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()
           ] if ledger_path.exists() else []
    done = {f"{row['case_id']}/{row['window']}" for row in old}
    if len(done) != len(old) or not done <= hashes.keys():
        raise ValueError("Invalid inference resume ledger")

    gate = asyncio.Semaphore(model["server_slots"])
    started = perf_counter()
    print(f"Local Qwen: {len(jobs) - len(done)} new calls across {len(cases)} vehicles", flush=True)
    with ledger_path.open("a", encoding="utf-8", buffering=1) as ledger:
        async with make_async_client() as client:
            async def run(case, window):
                case_id = case["case_id"]
                key = f"{case_id}/{window}"
                if key in done:
                    return
                ids = [option["station"] for option in case["common_options"]]
                schema = {
                    "type": "object", "properties": {"station": {"type": "string", "enum": ids}},
                    "required": ["station"], "additionalProperties": False,
                }
                async with gate:
                    before = perf_counter()
                    result = await client.chat.completions.create(
                        model=model["model"], messages=prompts(case, window),
                        temperature=spec["temperature"], seed=SEED * 65537 + case_id, **settings,
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "station_choice", "strict": True, "schema": schema,
                        }},
                    )
                    elapsed = perf_counter() - before
                    reply, = result.choices
                    choice = None
                    if reply.finish_reason == "stop":
                        try:
                            choice = json.loads(reply.message.content)["station"]
                        except (ValueError, TypeError, KeyError):
                            pass
                    ledger.write(json.dumps({
                        "case_id": case_id, "window": window, "choice": choice if choice in ids else None,
                        "finish_reason": reply.finish_reason, "raw": reply.message.content,
                        "latency_s": elapsed, "tokens": result.usage.model_dump(),
                        "prompt_sha256": hashes[key],
                    }, ensure_ascii=False) + "\n")
                    done.add(key)
                    if len(done) % 30 == 0 or len(done) == len(jobs):
                        print(f"Collected {len(done)}/{len(jobs)} choices", flush=True)

            await asyncio.gather(*(run(case, window) for case, window in jobs))
    if len(done) != len(jobs):
        raise ValueError("Incomplete inference ledger")
    write_json(output / "run_status.json", {
        "calls": len(jobs), "new_calls_this_launch": len(jobs) - len(old),
        "wall_s_this_launch": perf_counter() - started, "model": model,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "infer"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    model = read_json(HERE / "matched_stations/protocol.json")["model"]
    load_runtime(model)
    if args.phase == "prepare":
        if (output / "contexts.json").exists():
            raise ValueError("The frozen case bank already exists")
        prepare(output, model)
    else:
        asyncio.run(infer(output))


if __name__ == "__main__":
    main()
