"""Measure the inputs to reflection and quote congestion along the actual SUMO path."""

from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from math import isfinite
from pathlib import Path
import re


@dataclass
class Billing:
    energy_kwh: float = 0.0
    paid_cny: float = 0.0
    reference_cny: float = 0.0


def install_billing(agent_type, planner_type, station_type, manager_type):
    original_update = manager_type.update_all
    original_meter = station_type._charge_vehicle
    original_reflect = agent_type.perform_daily_reflection_async
    bills = {}
    active_interval = None

    def update(manager, dt_minutes, current_time, *, metered=False):
        nonlocal active_interval
        if not metered or not manager.physical_protocol:
            return original_update(manager, dt_minutes, current_time, metered=metered)
        second = current_time.hour * 3600 + current_time.minute * 60 + current_time.second
        active_interval = (manager, second)
        try:
            return original_update(manager, dt_minutes, current_time, metered=metered)
        finally:
            active_interval = None

    def charge(station, vehicle, requested_kw, dt_hours, price, metered):
        if active_interval is None or vehicle.background:
            return original_meter(station, vehicle, requested_kw, dt_hours, price, metered)
        energy_before, cost_before = vehicle.added_energy_kwh, vehicle.incurred_cost
        original_meter(station, vehicle, requested_kw, dt_hours, price, metered)
        delivered = vehicle.added_energy_kwh - energy_before
        if delivered <= 0:
            return
        manager, second = active_interval
        peers = (manager.fast_stations if station.station_type == "FCS"
                 else (manager.stations[key] for key in sorted(vehicle.destination_charging)))
        prices = [candidate.get_price(second) for candidate in peers
                  if candidate.station_type == station.station_type and candidate.allows(vehicle)
                  and candidate.available_power_kw(vehicle) > 0]
        if not prices:
            raise ValueError(f"Metred charging at {station.id} without an available same-class tariff")
        bill = bills.setdefault(vehicle.id, Billing())
        bill.energy_kwh += delivered
        bill.paid_cny += vehicle.incurred_cost - cost_before
        bill.reference_cny += delivered * (sum(prices) / len(prices))

    async def reflect(agent, current_time, cs_manager, city_map, day_index, logger=None, avg_price=1.0):
        if not cs_manager.physical_protocol:
            return await original_reflect(agent, current_time, cs_manager, city_map, day_index, logger, avg_price)
        bill = bills.pop(agent.id, Billing())
        agent.daily_expense, agent.daily_energy = bill.paid_cny, bill.energy_kwh
        market = bill.reference_cny / bill.energy_kwh if bill.energy_kwh else 0.0
        recorder = planner_type._run_recorder
        billing = recorder.manifest.setdefault("reflection_billing", {}).setdefault(str(day_index), {})
        billing[agent.id] = {"paid_cny": bill.paid_cny, "energy_kwh": bill.energy_kwh,
                             "reference_cny_per_kwh": market}
        return await original_reflect(agent, current_time, cs_manager, city_map, day_index, logger, market)

    manager_type.update_all = update
    station_type._charge_vehicle = charge
    agent_type.perform_daily_reflection_async = reflect


def install_travel_quotes(sumo_type, traci, config, planner_type):
    original_quote = sumo_type.route_time_seconds
    original_approach = sumo_type.route_from_vehicle

    def delay_on_route(sumo, edges, enter_m):
        now = traci.simulation.getTime()
        # The last-step speed is observed at query time. The cache is limited to a SUMO frame.
        frame = (sumo.day, now)
        if getattr(sumo, "_quote_frame", None) != frame:
            sumo._quote_frame = frame
            sumo._quote_delays = {}
        geometry = getattr(sumo, "_quote_edge_geometry", None)
        if geometry is None:
            geometry = sumo._quote_edge_geometry = {}
        last = len(edges) - 1
        delay = 0.0
        for index, edge in enumerate(edges):
            if edge not in geometry:
                lane = f"{edge}_0"
                length = traci.lane.getLength(lane)
                free_flow = length / traci.lane.getMaxSpeed(lane)
                geometry[edge] = (length, free_flow)
            length, free_flow = geometry[edge]
            if edge not in sumo._quote_delays:
                observed = traci.edge.getTraveltime(edge)
                sumo._quote_delays[edge] = max(0.0, observed - free_flow) if isfinite(observed) else 0.0
            start = enter_m if index == 0 else 0.0
            end = config.vehicle.length_m if index == last else length
            delay += sumo._quote_delays[edge] * min(1.0, max(0.0, end - start) / length)
        return delay

    def add_delay(base, delay):
        recorder = planner_type._run_recorder
        if delay > 0 and recorder is not None:
            recorder.count_operation(planner_type._current_day, "congestion_adjusted_travel_quotes")
        return base + delay

    def quote(sumo, origin, destination):
        base = original_quote(sumo, origin, destination)
        if not sumo.started or origin == destination or not isfinite(base):
            return base
        stage = sumo._road_route(origin, destination)
        return add_delay(base, delay_on_route(sumo, stage.edges, config.vehicle.length_m))

    def approach(sumo, vehicle_id, destination):
        stage = original_approach(sumo, vehicle_id, destination)
        if stage is not None and sumo.started:
            delay = delay_on_route(sumo, stage.edges, traci.vehicle.getLanePosition(vehicle_id))
            stage.travelTime = add_delay(stage.travelTime, delay)
        return stage

    sumo_type.route_time_seconds = quote
    sumo_type.route_from_vehicle = approach


def install_grounded_reflection(planner_type):
    original_analyze = planner_type._analyze_evolution_async
    original_api = planner_type._safe_api_call
    original_context = planner_type._build_context

    async def analyze(planner, stats, profile, news, negative_episodes=(), current_time=None):
        episodes = [f"[E{index}] {episode}" for index, episode in enumerate(negative_episodes, 1)]
        report = await original_analyze(planner, stats, profile, news, episodes, current_time=current_time)
        evidence = set()
        rules = []
        for rule in report["learned_rules"]:
            prefix = re.match(r"^\[E([1-9]\d*)\]\s+\S", rule.strip())
            if prefix is None:
                continue
            index = int(prefix[1])
            if index > len(episodes) or index in evidence:
                continue
            evidence.add(index)
            rules.append(f"{rule.strip()} Observed case: {negative_episodes[index - 1]}")
        report["learned_rules"] = rules
        return report

    async def call(planner, system_prompt, user_prompt, *args, **kwargs):
        if "[Reflection Step 1: Psychological & Strategic Analysis]" in user_prompt:
            user_prompt = user_prompt.replace(
                "If `total_delay_min` > 20: FAILED schedule -> Increase Anxiety.",
                "Increase range anxiety only after evidence of insufficient battery reserve. A travel delay alone "
                "does not establish an energy problem.",
            ).replace(
                'Generate `learned_rules` to prevent recurrence. (e.g., "If battery < 20%, ignore price.")',
                "Write at most one transferable rule per observed adverse episode. Start each rule with its exact "
                "episode identifier (for example [E1]), then give a condition and a feasible response. Use only facts "
                "supported by the episode. Do not invent a different station, outage, or SoC threshold.",
            ).replace(
                'If LATE: Intent = "PRIORITIZE_TIME: Aggressively shift departure times earlier."',
                'If LATE: prioritize protecting the next scheduled commitment against the observed source of delay.',
            )
        return await original_api(planner, system_prompt, user_prompt, *args, **kwargs)

    def context(planner, obs, news, memories, *args, **kwargs):
        text = original_context(planner, obs, news, memories, *args, **kwargs)
        return text.replace(
            "Lessons learned from previous days. FOLLOW THESE RULES to avoid repeating mistakes.",
            "Conditional lessons from earlier episodes. Apply a rule when its condition recurs and the current "
            "route, battery, available charger power, and trip deadline support it.",
        )

    planner_type._analyze_evolution_async = analyze
    planner_type._safe_api_call = call
    planner_type._build_context = context


def install(agent_type, planner_type, config):
    from src.env.stations import BaseStation, CSManager
    from src.env.sumo_interface import SumoManager, traci

    path = Path(__file__).resolve().parent.parent / "table7_recurrent/observations.py"
    spec = spec_from_file_location("recurrent_observations", path)
    original = module_from_spec(spec)
    spec.loader.exec_module(original)
    original.install(agent_type, planner_type, config)
    install_billing(agent_type, planner_type, BaseStation, CSManager)
    install_travel_quotes(SumoManager, traci, config, planner_type)
    install_grounded_reflection(planner_type)
