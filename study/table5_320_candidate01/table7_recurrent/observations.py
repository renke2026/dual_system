"""Keep live charger facts and recalled experience available to all Qwen arms."""

from contextvars import ContextVar


def install(agent_type, planner_type, config):
    from runtime_support import NON_LLM_MODES
    from src.common import ChargingStationInfo
    from src.env.vehicle import can_reach_station

    class AvailableFastCharger(ChargingStationInfo):
        available_power_kw: float

    original_observe = agent_type.get_observation
    original_station_text = planner_type._get_station_str
    original_context = planner_type._build_context
    original_hunting = planner_type.plan_hunting_action
    hunting_recall = ContextVar("hunting_recall", default=None)

    def observe(agent, current_time, cs_manager, grid_manager, city_map, focus_type="ALL", processing_level="FULL"):
        state = original_observe(agent, current_time, cs_manager, grid_manager, city_map, focus_type, processing_level)
        if (agent.baseline_mode in NON_LLM_MODES or processing_level != "FULL"
                or not getattr(cs_manager, "physical_protocol", False)):
            return state

        options = [row for row in state.nearby_stations if row.station_type != "FCS"]
        second = current_time.hour * 3600 + current_time.minute * 60 + current_time.second
        for station in cs_manager.fast_stations:
            distance = agent._charger_distance_km(city_map, state.location, station.edge_id)
            power = station.available_power_kw(agent.avatar)
            if power <= 0 or not can_reach_station(state.soc, distance, agent.driving_soc_per_km, 0.0):
                continue
            options.append(AvailableFastCharger(station_id=station.id, station_type="FCS", distance_km=distance,
                                               price_per_kwh=station.get_price(second), queue_length=station.get_wait_count(),
                                               estimated_wait_time_min=station.estimated_wait_minutes(current_time),
                                               available_power_kw=power))
        recorder = planner_type._run_recorder
        if recorder is not None:
            recorder.count_operation(planner_type._current_day, "live_fast_charge_observations")
        return state.model_copy(update={"nearby_stations": sorted(options, key=lambda option: option.distance_km)})

    def describe(planner, obs, focus_type):
        text = original_station_text(planner, obs, focus_type)
        if obs is None:
            return text
        values = [f"{station.station_id} {station.available_power_kw:.1f} kW"
                  for station in obs.nearby_stations if isinstance(station, AvailableFastCharger)]
        if values:
            text = text.replace("Smart Mix: Nearest & Cheapest", "Reachable fast chargers and accessible slow chargers")
            text += "\nCurrent available fast-charging power for this vehicle: " + ", ".join(values) + ".\n"
        return text

    def retrieve(planner, query, current_time):
        settings = config.llm
        store = planner.memory_stream
        neutral = config.ablation.no_negative_bias
        quota = settings.retrieve_similar_top_k + (settings.retrieve_trauma_top_k if neutral else 0)
        similar = store.retrieve(query=query, current_time=current_time, top_k=quota, metadata_filter={"type": "EPISODE"})
        adverse = [] if neutral else store.retrieve(
            query=query + " failure regret mistake late expensive", current_time=current_time,
            top_k=settings.retrieve_trauma_top_k, metadata_filter={"evaluation": {"$in": ["FAILURE", "REGRET"]}})
        critical = store.retrieve(query=query, current_time=current_time, top_k=settings.retrieve_critical_top_k,
                                  metadata_filter={"$and": [{"type": "SNAPSHOT"},
                                                            {"importance": {"$gte": settings.critical_snapshot_importance}}]})
        memories = list(dict.fromkeys(adverse + similar + critical))
        received = hunting_recall.get()
        if received is not None:
            received.extend(memories)
        return memories

    async def hunting(planner, obs, news, perception):
        token = hunting_recall.set([])
        try:
            return await original_hunting(planner, obs, news, perception)
        finally:
            hunting_recall.reset(token)

    def context(planner, obs, news, memories, *args, **kwargs):
        received = hunting_recall.get()
        return original_context(planner, obs, news, received if received is not None else memories, *args, **kwargs)

    agent_type.get_observation = observe
    planner_type._get_station_str = describe
    planner_type._retrieve_relevant_memories = retrieve
    planner_type.plan_hunting_action = hunting
    planner_type._build_context = context
