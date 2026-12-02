"""Apply the departure-energy and arrival-time checks before a charging detour."""

from contextvars import ContextVar
from importlib.util import module_from_spec, spec_from_file_location
from math import ceil, isfinite
from pathlib import Path
import re


def load_grounded_observations():
    source = Path(__file__).resolve().parent.parent / "table7_grounded/observations.py"
    spec = spec_from_file_location("grounded_deadline_parent", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quote_detour(agent, option, trip, clock, road, stations, step_seconds):
    station = stations.get_station(option.station_id)
    destination = trip.dest_loc.edge_id
    if station is None and option.station_id == f"DEST_{trip.dest_loc.type}":
        station = stations.destination_station(destination, agent.avatar)
    if station is None or not station.allows(agent.avatar) or option.estimated_wait_time_min is None:
        return None

    origin = agent.current_location
    at_station = agent.avatar.soc - road.route_length_km(origin, station.edge_id) * agent.driving_soc_per_km
    if at_station < 0:
        return None
    target = (agent._fast_charge_target(station.edge_id, stations, road.route_length_km, arrival_soc=at_station)
              if station.station_type == "FCS"
              else agent._slow_detour_target(station.edge_id, trip, stations, road.route_length_km))
    if target is None or target <= at_station:
        return None
    minimum_soc = stations.trip_required_soc(agent.avatar, station.edge_id, destination, road.route_length_km)
    to_station = road.route_time_seconds(origin, station.edge_id)
    onward = road.route_time_seconds(station.edge_id, destination)
    needed_charge = station.estimate_charge_minutes(agent.avatar, at_station, target) * 60
    if not all(map(isfinite, (minimum_soc, to_station, onward, needed_charge))):
        return None

    departure_seconds = (trip.depart_time - clock).total_seconds()
    deadline_seconds = (trip.latest_arrival_time - clock).total_seconds()
    to_power = to_station + 60 * option.estimated_wait_time_min + step_seconds
    timed_target = ceil(needed_charge / step_seconds) * step_seconds
    if max(departure_seconds, to_power + timed_target) + onward <= deadline_seconds:
        fits = target + 1e-12 >= minimum_soc
    else:
        fits = False
    window = deadline_seconds - onward - to_power
    usable_minutes = max(0, int(window // step_seconds)) * step_seconds / 60
    feasible_soc = station.estimate_reachable_soc(agent.avatar, target, usable_minutes, from_soc=at_station)
    return dict(station=option.station_id, full_target_on_time=fits,
                safe_top_up_on_time=(departure_seconds + onward <= deadline_seconds
                                     and feasible_soc > at_station and feasible_soc + 1e-12 >= minimum_soc),
                full_charge_arrival_minutes=(max(departure_seconds, to_power + timed_target) + onward) / 60)


def recall_overruns(memories, offered, minutes_left):
    overruns = {}
    for entry in memories or ():
        match = re.search(r"Fast-charge visit at (\S+) ended (\d+(?:\.\d+)?) min after dispatch\. No metered energy delivered\.",
                          entry) if entry.startswith("Epi: ") else None
        if match is not None:
            station, minutes = match[1], float(match[2])
            if station in offered and minutes > minutes_left:
                overruns[station] = max(minutes, overruns.get(station, 0.0))
    return overruns


def install(agent_type, planner_type, config):
    load_grounded_observations().install(agent_type, planner_type, config)
    original_idle = agent_type._handle_state_idle
    original_observation = agent_type.get_observation
    original_execute = planner_type._execute_llm_call
    idle_context = ContextVar("idle_deadline_check", default=None)

    async def idle(agent, ctx):
        trip = (ctx.get("triggers") or {}).get("trip")
        if (planner_type._current_day < 2 or agent.baseline_mode != "full" or trip is None
                or not ctx["cs"].physical_protocol or getattr(agent, "public_recharge_return", None) is not None):
            return await original_idle(agent, ctx)
        token = idle_context.set({"agent": agent, "trip": trip, "ctx": ctx, "check": None})
        try:
            return await original_idle(agent, ctx)
        finally:
            idle_context.reset(token)

    def observe(agent, now, stations, grid, city_map, focus_type="ALL", processing_level="FULL"):
        obs = original_observation(agent, now, stations, grid, city_map, focus_type, processing_level)
        case = idle_context.get()
        if case is None or processing_level != "FULL" or case["agent"] is not agent:
            return obs

        trip, ctx = case["trip"], case["ctx"]
        road, origin, destination = ctx["sumo"], agent.current_location, trip.dest_loc.edge_id
        minutes_left = (trip.latest_arrival_time - now).total_seconds() / 60
        minimum_soc = stations.trip_required_soc(agent.avatar, origin, destination, road.route_length_km)
        direct_minutes = ((max(now, trip.depart_time) - now).total_seconds()
                          + road.route_time_seconds(origin, destination)) / 60
        direct_safe = agent.avatar.soc + 1e-12 >= minimum_soc
        quotes = [quote for option in obs.nearby_stations
                  if (quote := quote_detour(agent, option, trip, now, road, stations, ctx["dt"] * 60)) is not None]
        full = {quote["station"] for quote in quotes if quote["full_target_on_time"]}
        safe = {quote["station"] for quote in quotes if quote["safe_top_up_on_time"]}
        # Use the existing full-target timing check for optional charging. If energy is
        # required, keep safe partial refills and preserve rescue options when none fit.
        eligible = full if direct_safe else (full | safe)
        if direct_safe or eligible:
            candidates = [option for option in obs.nearby_stations if option.station_id in eligible]
        else:
            candidates = list(obs.nearby_stations)
        case["check"] = dict(time=now.isoformat(), vehicle=agent.id, soc=agent.avatar.soc,
                             required_soc=minimum_soc if isfinite(minimum_soc) else None,
                             direct_on_time=direct_minutes <= minutes_left, direct_energy_feasible=direct_safe,
                             remaining_minutes=minutes_left,
                             latest_arrival=trip.latest_arrival_time.isoformat(),
                             offered=[item.station_id for item in candidates],
                             withheld=[item.station_id for item in obs.nearby_stations if item not in candidates],
                             rule_option=ctx["triggers"].get("scheduled_recharge_station"), forecasts=quotes)
        return obs.model_copy(update={"nearby_stations": candidates,
                                      "trip_departure_allowed": bool(obs.trip_departure_allowed and direct_safe)})

    async def execute(planner, context, instruction, allowed_decisions=None, obs=None, retrieved_memories=None):
        case = idle_context.get()
        check = case["check"] if case is not None else None
        if check is None or "[Task] Decision in IDLE state (Parked)." not in instruction:
            return await original_execute(planner, context, instruction, allowed_decisions, obs, retrieved_memories)

        valid = list(allowed_decisions)
        instruction = instruction.replace(
            "- IF LATE -> START_TRIP (Risk) or FIND_CHARGER (Safe).",
            "- Use the computed energy requirement and the latest arrival time for this trip.",
        ).replace(
            "- IF LOW BAT -> FIND_CHARGER.",
            "- A preferred battery reserve can motivate a refill. The computed minimum below determines trip safety.",
        ).replace(
            "Logic: Use this if SoC is too low for the next trip or prices are currently acceptable.",
            "Logic: Use only an offered station and compare the alternatives on completion time, energy and cost.",
        )
        minimum = check["required_soc"]
        facts = (f"Current SoC {obs.soc:.1%}; the minimum for the trip and a subsequent recharge is {minimum:.1%}."
                 if minimum is not None else "No reachable recovery option is forecast beyond the trip.")
        if check["direct_energy_feasible"] and check["direct_on_time"]:
            facts += " The original scheduled trip is energy-feasible and expected to arrive in time."
        elif check["direct_energy_feasible"]:
            facts += " The original scheduled trip is energy-feasible. Current traffic puts its deadline at risk."
        else:
            facts += " The direct trip needs additional energy. Use a reachable charging option."
        if check["rule_option"] in check["offered"]:
            facts += f" System 1 found a feasible refill at {check['rule_option']}."
        if not check["offered"]:
            valid = [decision for decision in valid if decision != "FIND_CHARGER"]
            instruction = instruction.replace("2. FIND_CHARGER:", "2. FIND_CHARGER is unavailable:")
            instruction = instruction.replace('"FIND_CHARGER" | ', '')
            facts += " No offered station can supply an optional refill before the latest arrival."
        overruns = recall_overruns(retrieved_memories, check["offered"], check["remaining_minutes"])
        if overruns:
            cases = ", ".join(f"{station}: {minutes:.1f} min" for station, minutes in overruns.items())
            facts += (f" Your retrieved zero-delivery visits took {cases} from dispatch, longer than the "
                      f"{check['remaining_minutes']:.1f} min left to this trip deadline. Compare those actual "
                      "outcomes with the current snapshot. If an alternative avoids that observed risk, choose it "
                      "unless you can identify changed conditions that support retrying the earlier station.")
        instruction += "\n[Scheduled trip feasibility] " + facts
        selected = await original_execute(planner, context, instruction, valid, obs, retrieved_memories)
        recorder = planner_type._run_recorder
        recorder.manifest.setdefault("scheduled_trip_feasibility", []).append(dict(
            check, recalled_overruns=overruns, decision=selected.get("decision"),
            selected_station=selected.get("target_station_id")))
        recorder.count_operation(planner_type._current_day, "scheduled_trip_feasibility_checks")
        return selected

    agent_type._handle_state_idle = idle
    agent_type.get_observation = observe
    planner_type._execute_llm_call = execute
