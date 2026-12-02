"""Paired charging-station decisions under shared physical constraints."""

import argparse
import asyncio
import csv
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "source"
REGIMES = {
    "routine": (0,),
    "known_limit": (40,),
    "uncertain_limit": (20, 40, 60),
}
LIMIT_FACTOR = 0.5
MAX_STATIONS = 3
SEED = 42
INPUTS = {name: next((ROOT / "inputs" / name).glob("*.*")) for name in (
    "agents_file", "net_file", "station_file",
)}
METRICS = ("late", "delay_min", "cost_cny", "elapsed_min")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def load_runtime(profile):
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    for name in ("DUALSYS_REPLAY_FROM", "DUALSYS_LLM_USE_MOCK"):
        os.environ.pop(name, None)
    os.environ.update(
        SUMO_HOME=str(SOURCE / ".venv/Lib/site-packages/sumo"),
        DUALSYS_CASE="nanjing", DUALSYS_INPUT_SET="foundation",
        DUALSYS_SUMO_BACKEND="libsumo", DUALSYS_SCS_POWER_KW="7",
        DUALSYS_STEP_MINUTES="1", DUALSYS_SEED=str(SEED),
        DUALSYS_LLM_BASE_URL="http://127.0.0.1:18080/v1",
        DUALSYS_QWEN_PRECISION=profile["precision"],
        DUALSYS_QWEN_GGUF=profile["model_file"],
        DUALSYS_SPECULATIVE=profile["speculative"],
        DUALSYS_SERVER_SLOTS=str(profile["server_slots"]),
        DUALSYS_CONTEXT_PER_SLOT=str(profile["context_per_slot"]),
        DUALSYS_SDK_RETRIES="0",
    )


def seconds_since_midnight(value):
    return (datetime.fromisoformat(value) - datetime(2025, 5, 20)).total_seconds()


def recorded_traffic(path):
    """Use only intervals whose aggregation has finished before the decision."""
    traffic = {}
    for event, node in ET.iterparse(path, events=("end",)):
        if node.tag == "interval":
            end = float(node.get("end"))
            if end <= 86400:
                traffic[end] = {
                    edge.get("id"): float(edge.get("traveltime"))
                    for edge in node.findall("edge")
                    if edge.get("traveltime") is not None and float(edge.get("sampledSeconds", "0")) > 0
                }
            node.clear()
    return traffic


def recorded_station_state(path, fast_stations):
    states = defaultdict(dict)
    for row in csv_rows(path):
        station_id = row["Station_ID"]
        if row["Day"] != "1" or station_id not in fast_stations:
            continue
        hour, minute = map(int, row["Time"].split(":"))
        states[hour * 3600 + minute * 60][station_id] = (
            int(row["Occupied_Slots"]), int(row["Queue_Len"]), float(row["Limit_Factor"]),
        )
    return states


class RouteForecast:
    def __init__(self, traci, vehicle_length, traffic):
        self.traci = traci
        self.vehicle_length = vehicle_length
        self.traffic = traffic

    @lru_cache(maxsize=None)
    def freeflow_edge_seconds(self, edge):
        lane = f"{edge}_0"
        return self.traci.lane.getLength(lane) / self.traci.lane.getMaxSpeed(lane)

    @lru_cache(maxsize=None)
    def route(self, origin, destination):
        if origin == destination:
            return (0.0, 0.0, ())
        stage = self.traci.simulation.findRoute(
            origin, destination, vType="type_EV",
            departPos=self.vehicle_length, arrivalPos=self.vehicle_length,
        )
        if not stage.edges:
            return (math.inf, math.inf, ())
        return (stage.length / 1000, stage.travelTime, tuple(stage.edges))

    def leg(self, origin, destination, at):
        distance, base_seconds, edges = self.route(origin, destination)
        before = self.traffic.get(math.floor(at / 900) * 900, {})
        # The route-query estimate includes junctions and the lane anchors.
        # Apply observed/free-flow ratios from the last complete interval.
        observed_edges = [edge for edge in edges if before.get(edge, 0.0) > 0.0]
        if not observed_edges:
            return distance, base_seconds
        nominal = sum(self.freeflow_edge_seconds(edge) for edge in observed_edges)
        observed = sum(before[edge] for edge in observed_edges)
        return distance, base_seconds * max(1.0, observed / nominal)


def fixed_charge(station, vehicle, start, end_soc, base_limit, outage_end):
    """Execute the simulator's one-minute taper and metered billing."""
    vehicle.requested_charge_soc = end_soc
    vehicle.status = "Charging"
    station.charging_vehicles = [vehicle]
    step = int(math.ceil(start / 60)) * 60
    first = step
    try:
        while vehicle.soc < end_soc - 1e-10:
            if step - first >= 8 * 3600:
                raise ValueError("Charging target exceeds the 8-h replay envelope")
            station.set_grid_limit(min(base_limit, LIMIT_FACTOR) if step < outage_end else base_limit)
            station.update(1, step, metered=True)
            step += 60
        return step, vehicle.incurred_cost, vehicle.added_energy_kwh
    finally:
        station.charging_vehicles = []
        station.set_grid_limit(1.0)


def make_plan(station, vehicle, start_soc, target_soc_at_activity, before, after,
              prior_limit, event_seconds, planned_seconds, due_seconds, duration_minutes,
              affected_station):
    arrival_soc = start_soc - before[0] * vehicle.driving_soc_per_km
    target_soc = target_soc_at_activity + after[0] * vehicle.driving_soc_per_km
    vehicle.soc = arrival_soc
    vehicle.incurred_cost = 0.0
    vehicle.added_energy_kwh = 0.0
    availability = (event_seconds + duration_minutes * 60
                    if station.id == affected_station and duration_minutes else 0)
    release, cost, energy = fixed_charge(
        station, vehicle, event_seconds + before[1], target_soc, prior_limit, availability,
    )
    arrival = max(release, planned_seconds) + after[1]
    if abs(vehicle.soc - after[0] * vehicle.driving_soc_per_km - target_soc_at_activity) > 1e-8:
        raise ValueError("The terminal-energy condition changed across stations")
    if not math.isclose(energy, vehicle.capacity * (target_soc - arrival_soc), abs_tol=1e-7):
        raise ValueError("Branch energy balance does not close")
    return {
        "restoration_min": duration_minutes,
        "elapsed_min": (arrival - event_seconds) / 60,
        "arrival_clock_min": arrival / 60,
        "delay_min": max(0, (arrival - due_seconds) / 60),
        "late": float(arrival > due_seconds + 1e-6),
        "cost_cny": cost,
        "charge_kwh": energy,
        "arrival_soc": arrival_soc,
        "charge_target_soc": target_soc,
        "destination_soc": target_soc_at_activity,
        "charge_minutes": (release - math.ceil((event_seconds + before[1]) / 60) * 60) / 60,
    }


def probability_forecast(branches):
    return {name: mean(row[name] for row in branches) for name in METRICS}


def prepare(output, comparison, simulation):
    from config import CONFIG
    from runtime_support import native_path, sumo_binary
    from src.env.stations import CSManager
    from src.env.traci_backend import traci
    from src.env.vehicle import ChargeableVehicle, can_reach_station

    source_manifest = Path(comparison["policies"]["rule"]["manifest"])
    source_dir = source_manifest.parent
    manifest = read_json(source_manifest)
    if manifest["status"] != "completed" or manifest["runtime"]["traffic_engine"] != "sumo":
        raise ValueError("A completed rule-based SUMO reference is required")
    for name, path in INPUTS.items():
        if digest(path) != manifest["inputs"][name]["sha256"]:
            raise ValueError(f"Input mismatch: {name}")

    selected_ids = set(manifest["decision_population"]["selected_vehicle_ids"])
    if len(selected_ids) != 320:
        raise ValueError("The Candidate 01 cohort should contain 320 EVs")
    fleet = {agent["id"]: agent for agent in read_json(INPUTS["agents_file"]) if agent["id"] in selected_ids}
    log_paths = {
        "trips": source_dir / "activity_outcomes.csv",
        "charging": source_dir / "charging_events.csv",
        "stations": source_dir / "station_stats.csv",
        "traffic": source_dir / "sumo/edge_data_day_01.xml",
    }
    completed = {row["Trip_ID"]: seconds_since_midnight(row["Actual_Arrival"])
                 for row in csv_rows(log_paths["trips"]) if row["Day"] == "1" and row["Actual_Arrival"]}
    sessions = [row for row in csv_rows(log_paths["charging"])
                if row["ID"] in selected_ids and row["Day"] == "1" and row["Station_Type"] == "FCS"]
    stations = {station.id: station for station in
                CSManager(str(INPUTS["station_file"]), physical_protocol=True).fast_stations}
    state = recorded_station_state(log_paths["stations"], stations)
    traffic = recorded_traffic(log_paths["traffic"])
    count = Counter()
    contexts = []
    seen = set()
    traci.start([sumo_binary(False), "-n", native_path(str(INPUTS["net_file"])), "--no-step-log", "true",
                 "--no-warnings", "true", "--duration-log.disable", "true"])
    traci.vehicletype.copy("DEFAULT_VEHTYPE", "type_EV")
    traci.vehicletype.setLength("type_EV", CONFIG.vehicle.length_m)
    route = RouteForecast(traci, CONFIG.vehicle.length_m, traffic)
    try:
        for row in sorted(sessions, key=lambda item: (item["Station_Arrival"], item["ID"])):
            agent_id = row["ID"]
            if row["Started_Before_Window"] != "0" or not row["Station_Arrival"]:
                count["no_observed_arrival_in_window"] += 1
                continue
            if agent_id in seen:
                count["later_session_same_vehicle"] += 1
                continue
            event = seconds_since_midnight(row["Station_Arrival"])
            if not 0 <= event < 86400:
                count["no_observed_arrival_in_window"] += 1
                continue
            seen.add(agent_id)
            profile, schedule = fleet[agent_id]["profile"], fleet[agent_id]["schedule"]
            trip = next((trip for trip in schedule["trips"]
                         if completed.get(trip["trip_id"], math.inf) > event), None)
            if trip is None:
                count["no_remaining_planned_activity"] += 1
                continue
            if not row["Requested_Target_SoC"] or not row["Entry_SoC"]:
                count["missing_battery_or_target"] += 1
                continue
            origin = stations[row["Station_ID"]]
            dest = trip["dest_loc"]["edge_id"]
            start_soc = float(row["Entry_SoC"])
            target = float(row["Requested_Target_SoC"])
            spec = profile["vehicle"]
            vehicle = ChargeableVehicle(agent_id, start_soc, spec["capacity_kwh"],
                                        profile["role_type"], spec["max_charge_power_kw"])
            required_charge = vehicle.capacity * (target - start_soc)
            reserve = CONFIG.agent.survival_buffer
            dest_distance, arrive_time = route.leg(origin.edge_id, dest, event)
            terminal_soc = target - dest_distance * vehicle.driving_soc_per_km
            if (required_charge <= 0 or not math.isfinite(arrive_time)
                    or terminal_soc < reserve - 1e-12):
                count["invalid_reference_energy_task"] += 1
                continue
            planned = seconds_since_midnight(trip["depart_time"])
            due = seconds_since_midnight(trip["latest_arrival_time"])
            previous_minute = math.ceil(event / 60) * 60 - 60
            openings = state.get(previous_minute, {})
            ranked = []
            screened = Counter()
            for station in stations.values():
                before = route.leg(origin.edge_id, station.edge_id, event)
                after = route.leg(station.edge_id, dest, event)
                arrival = start_soc - before[0] * vehicle.driving_soc_per_km
                planned_target = terminal_soc + after[0] * vehicle.driving_soc_per_km
                # Fixed plug availability during replay. The selected vehicle
                # has not entered its original charger at this snapshot.
                if station.id not in openings:
                    screened["missing_opening_state"] += 1
                    continue
                occupied, queued, limit = openings[station.id]
                if occupied >= station.capacity or queued or limit <= 0:
                    screened["unavailable_station"] += 1
                    continue
                if not can_reach_station(start_soc, before[0], vehicle.driving_soc_per_km, 0.0):
                    screened["unreachable_station"] += 1
                    continue
                if (not math.isfinite(after[1]) or planned_target > 1.0
                        or planned_target <= arrival + 1e-10):
                    screened["infeasible_energy_service"] += 1
                    continue
                ranked.append((before[0], station.id, before, after, limit))
            ranked.sort()
            screened["outside_visible_station_set"] += max(0, len(ranked) - MAX_STATIONS)
            if len(ranked) < 2:
                count[f"feasible_stations_{len(ranked)}"] += 1
                continue
            plans = {}
            for regime, durations in REGIMES.items():
                plans[regime] = []
                for _, station_id, before, after, limit in ranked[:MAX_STATIONS]:
                    branches = [make_plan(
                        stations[station_id], vehicle, start_soc, terminal_soc, before, after, limit,
                        event, planned, due, duration, origin.id,
                    ) for duration in durations]
                    plans[regime].append({
                        "station": station_id, "before_km": before[0], "after_km": after[0],
                        "drive_to_min": before[1] / 60, "drive_onward_min": after[1] / 60,
                        "original_limit": limit, "forecast": probability_forecast(branches),
                        "branches": branches,
                    })
            if len({option["station"] for option in plans["routine"]}) != len(plans["routine"]):
                raise ValueError("A station appears twice in the alternative set")
            contexts.append({
                "case_id": len(contexts) + 1, "vehicle": agent_id, "role": profile["role_type"],
                "price_trait": profile["price_trait"], "anxiety_trait": profile["anxiety_trait"],
                "price_sensitivity": profile["price_sensitivity"],
                "range_anxiety": profile["range_anxiety_level"],
                "operating_reserve_soc": schedule["recharge_cycle"]["reserve_soc"],
                "hard_destination_soc": reserve, "snapshot": row["Station_Arrival"], "origin_station": origin.id,
                "initial_soc": start_soc, "capacity_kwh": vehicle.capacity, "terminal_soc": terminal_soc,
                "request_kwh": required_charge, "trip_id": trip["trip_id"], "scheduled_departure": trip["depart_time"],
                "deadline": trip["latest_arrival_time"], "screened": dict(screened), "plans": plans,
            })
            count["qualified_cases"] += 1
    finally:
        traci.close()

    if len(contexts) < 20 or len({case["vehicle"] for case in contexts}) != len(contexts):
        raise ValueError(f"An inadequate paired sample: {dict(count)}")
    if sum(count.values()) != len(sessions):
        raise ValueError("The sample flow does not account for every original session")
    protocol = {
        "design": "paired single-decision branch replay with fixed traffic and plug availability forecasts",
        "reference_manifest": str(source_manifest), "reference_manifest_sha256": digest(source_manifest),
        "inputs_sha256": {name: digest(path) for name, path in INPUTS.items()},
        "rule_logs_sha256": {name: digest(path) for name, path in log_paths.items()},
        "implementation_sha256": digest(Path(__file__)),
        "sample": dict(count), "fixed_power_fraction": LIMIT_FACTOR, "restoration_min": REGIMES,
        "restoration_probabilities": "equal within regime",
        "model": simulation["effective_local_server"],
        "seed": SEED,
        "metrics": {"late": "miss the original next-activity deadline", "delay_min": "positive lateness",
                    "cost_cny": "metered fee at a common terminal SoC",
                    "elapsed_min": "elapsed time to the activity"},
        "mnl": {
            "time": CONFIG.mnl.beta_time, "price": CONFIG.mnl.beta_price,
            "anxiety_scale": CONFIG.mnl.anxiety_time_scale, "price_scale": CONFIG.mnl.price_sensitivity_scale,
            "late_commuter": CONFIG.agent.w_time_commuter, "late_gig": CONFIG.agent.w_time_gig,
            "reserve_penalty": CONFIG.mnl.low_energy_penalty, "temperature": CONFIG.mnl.temperature,
        },
        "dispatch": "call System 2 if the cheapest expected-cost option has higher late probability "
                    "than another feasible option; ties resolved by lower late probability",
        "sample_unit": "first fast-charge arrival within the workday per vehicle, subject to physical screening",
    }
    write_json(output / "contexts.json", contexts)
    write_json(output / "protocol.json", protocol | {"contexts_sha256": digest(output / "contexts.json")})
    print(json.dumps({"candidate_sessions": len(sessions), "sample": dict(count)}, ensure_ascii=False), flush=True)


def utility(case, option, weights):
    forecast = option["forecast"]
    time = weights["time"] * (1 + weights["anxiety_scale"] * case["range_anxiety"])
    cost = weights["price"] * (1 + weights["price_scale"] * case["price_sensitivity"]) / case["request_kwh"]
    late = weights["late_commuter"] if case["role"] == "COMMUTER" else weights["late_gig"]
    depletion = max(0, case["operating_reserve_soc"] - option["branches"][0]["arrival_soc"])
    return -(time * forecast["elapsed_min"] + cost * forecast["cost_cny"] + late * forecast["delay_min"]
             + weights["reserve_penalty"] * depletion ** 2)


def score_mnl(case, options, weights):
    scores = [utility(case, option, weights) for option in options]
    mode = max(range(len(scores)), key=scores.__getitem__)
    raw = [math.exp((score - scores[mode]) / weights["temperature"]) for score in scores]
    return [weight / sum(raw) for weight in raw], mode


def messages(case, regime, options):
    role = "a commuter" if case["role"] == "COMMUTER" else "an operating-vehicle driver"
    description = (
        "You are the System 2 driver decision module for an EV. "
        "Select one of the physically feasible station plans. All plans reach the same next activity "
        "with the same required battery energy. Consider keeping the scheduled arrival deadline, "
        "charging expenditure, time, and battery reserve. Use the supplied forecasts and your driver's "
        "preferences. In uncertain cases, the restoration outcomes are equally likely."
    )
    user = (
        f"The driver is {role}, {case['price_trait'].lower()} to price, "
        f"with {case['anxiety_trait'].lower()} range preference, currently at {case['origin_station']}. "
        f"Price sensitivity is {case['price_sensitivity']:.2f}, and range anxiety is "
        f"{case['range_anxiety']:.2f}, on a scale from zero to one. "
        f"Battery is {100 * case['initial_soc']:.1f}%. Preferred reserve is "
        f"{100 * case['operating_reserve_soc']:.1f}%. "
        f"It is {case['snapshot'][11:19]}, and the activity arrival deadline is {case['deadline'][11:19]}. "
        f"Energy upon reaching the activity will be {100 * case['terminal_soc']:.1f}% for every plan."
    )
    if regime != "routine":
        durations = ", ".join(str(value) for value in REGIMES[regime])
        user += (f" The originally approached station {case['origin_station']} is limited to half power. "
                 f"Its reference power limit resumes after {durations} minutes from now.")
    order = list(range(len(options)))
    random.Random(SEED * 100000 + case["case_id"]).shuffle(order)
    lines = []
    for index in order:
        option = options[index]
        forecast = option["forecast"]
        individual = ", ".join(f"{branch['delay_min']:.2f}" for branch in option["branches"])
        lines.append(
            f"{option['station']}: drive to charger {option['drive_to_min']:.2f} min; battery on reaching "
            f"charger {option['branches'][0]['arrival_soc'] * 100:.1f}%; expected time until activity "
            f"{forecast['elapsed_min']:.2f} min; expected fee {forecast['cost_cny']:.2f} CNY; "
            f"probability of late arrival {forecast['late']:.3f}; lateness by restoration outcome "
            f"[{individual}] min."
        )
    user += "\n" + "\n".join(lines) + "\nReturn one station ID using the JSON schema."
    return [{"role": "system", "content": description}, {"role": "user", "content": user}]


async def infer(output, contexts, protocol):
    from config import CONFIG
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server

    effective = ensure_local_server()
    if effective != protocol["model"]:
        raise ValueError("The request server differs from the frozen Candidate 01 profile")
    settings = sampling_parameters(max_tokens=32)
    temperature = CONFIG.llm.deepseek_temperature
    jobs = [(case, regime) for case in contexts for regime in REGIMES]
    prompts = {(case["case_id"], regime): messages(case, regime, case["plans"][regime])
               for case, regime in jobs}
    stamp = output / "inference_spec.json"
    spec = {
        "contexts_sha256": protocol["contexts_sha256"], "model": effective, "temperature": temperature,
        "sampling": settings, "calls": len(jobs), "implementation_sha256": digest(Path(__file__)),
        "prompt_sha256": {f"{key[0]}/{key[1]}": sha256(json.dumps(value).encode()).hexdigest()
                          for key, value in prompts.items()},
    }
    if stamp.exists() and read_json(stamp) != spec:
        raise ValueError("Model settings or prompts changed after the start")
    write_json(stamp, spec)
    path = output / "replies.jsonl"
    cached = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(row["case_id"], row["regime"]) for row in cached}
    if len(done) != len(cached) or not done <= set(prompts):
        raise ValueError("Reply history does not match the frozen case bank")
    gate = asyncio.Semaphore(effective["server_slots"])
    started = perf_counter()
    print(f"Local Qwen: {len(jobs) - len(done)} new calls for {len(contexts)} paired cases", flush=True)
    with path.open("a", encoding="utf-8", buffering=1) as ledger:
        async with make_async_client() as client:
            async def run(case, regime):
                key = (case["case_id"], regime)
                if key in done:
                    return
                options = case["plans"][regime]
                legal = [option["station"] for option in options]
                schema = {"type": "object", "properties": {"station": {"type": "string", "enum": legal}},
                          "required": ["station"], "additionalProperties": False}
                async with gate:
                    before = perf_counter()
                    result = await client.chat.completions.create(
                        model=effective["model"], messages=prompts[key],
                        temperature=temperature, seed=SEED * 65537 + case["case_id"], **settings,
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "station_choice", "strict": True, "schema": schema,
                        }},
                    )
                    elapsed = perf_counter() - before
                    reply, = result.choices
                    if result.usage is None:
                        raise ValueError("Missing local token accounting")
                    try:
                        station_id = json.loads(reply.message.content)["station"] if reply.finish_reason == "stop" else None
                    except (ValueError, TypeError, KeyError):
                        station_id = None
                    chosen = station_id if station_id in legal else options[score_mnl(case, options, protocol["mnl"])[1]]["station"]
                    row = {
                        "case_id": key[0], "regime": regime, "station": chosen, "fallback": chosen != station_id,
                        "reply": reply.message.content, "finish_reason": reply.finish_reason,
                        "model": result.model, "latency_s": elapsed, "usage": result.usage.model_dump(),
                        "prompt_sha256": spec["prompt_sha256"][f"{key[0]}/{key[1]}"],
                    }
                    ledger.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done.add(key)
                    if len(done) % 30 == 0 or len(done) == len(jobs):
                        print(f"Collected {len(done)}/{len(jobs)} choices", flush=True)

            await asyncio.gather(*(run(case, regime) for case, regime in jobs))
    if len(done) != len(jobs):
        raise ValueError("The paired trial is incomplete")
    write_json(output / "run_status.json", {
        "calls": len(jobs), "new_calls_in_last_launch": len(jobs) - len(cached),
        "wall_s_last_launch": perf_counter() - started,
        "model": effective,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "infer"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    simulation = read_json(Path(read_json(ROOT / "table5_data.json")["reference_manifest"]))
    load_runtime(simulation["effective_local_server"])
    if args.phase == "prepare":
        output.mkdir(parents=True, exist_ok=False)
        prepare(output, read_json(ROOT / "figure5/comparison.json"), simulation)
    else:
        protocol = read_json(output / "protocol.json")
        data = output / "contexts.json"
        if digest(data) != protocol["contexts_sha256"] or digest(Path(__file__)) != protocol["implementation_sha256"]:
            raise ValueError("The case bank or its implementation has changed")
        asyncio.run(infer(output, read_json(data), protocol))


if __name__ == "__main__":
    main()
