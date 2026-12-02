"""Run scoped behavioral ablations against the Candidate 01 simulator snapshot."""

import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time

from filelock import FileLock


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "source"
VARIANTS = ("no_auto_departure", "no_committed_shield", "full_day2", "no_night_learning")


def load_json(path):
    return json.loads(path.read_bytes())


def configure_shared_first_day(arm, config, simulation_agent, recorder_type, source_type, trace):
    original_validate = source_type.validate
    original_checkpoint = recorder_type.mark_first_day_warmup
    original_reflection = simulation_agent.perform_daily_reflection_async

    def validate_extension(source, active_config, root):
        original_days = source.manifest["scientific_settings"]["simulation"]["days"]
        if source.directory != trace or original_days != 1 or active_config.simulation.days != 2:
            raise ValueError("Expected an exact archived one-day prefix for a two-day run")
        active_config.simulation.days = original_days
        try:
            return original_validate(source, active_config, root)
        finally:
            active_config.simulation.days = 2

    def mark_shared_boundary(recorder, steps):
        original_checkpoint(recorder, steps)
        replay = recorder.source
        if steps != 1440 or recorder.count != recorder.reused or replay.cursor != recorder.count:
            raise ValueError("The shared daytime run did not consume the expected replay prefix")
        if replay.memory_cursor != recorder.memory_count:
            raise ValueError("The shared daytime memory prefix did not match")
        if arm == "no_night_learning":
            # Daytime has ended and all decision/memory tasks at the boundary have drained.
            replay.records = replay.records[:replay.cursor]
            replay.memories = replay.memories[:replay.memory_cursor]
            replay.by_key.clear()
            config.ablation.freeze_nightly_learning = True

    async def reflect(agent, current_time, cs_manager, city_map, day_index, logger=None, avg_price=1.0):
        if day_index == 2:
            # The last midnight only exports logs. Its updates have no evaluation day.
            config.ablation.freeze_nightly_learning = True
        return await original_reflection(agent, current_time, cs_manager, city_map, day_index, logger, avg_price)

    source_type.validate = validate_extension
    recorder_type.mark_first_day_warmup = mark_shared_boundary
    simulation_agent.perform_daily_reflection_async = reflect


def disable_committed_shield(simulation_agent, planner):
    original_filter = simulation_agent._check_filter_logic

    def check(agent, triggers):
        if agent.baseline_mode != "full" or agent.current_mental_state != "COMMITTED":
            return original_filter(agent, triggers)
        due_with_shield = original_filter(agent, triggers)
        agent.current_mental_state = "ALERT"
        try:
            due_without_shield = original_filter(agent, triggers)
        finally:
            agent.current_mental_state = "COMMITTED"
        if due_without_shield and not due_with_shield and planner._run_recorder is not None:
            planner._run_recorder.count_operation(planner._current_day, "table7_commitment_filter_bypassed")
        return due_without_shield

    simulation_agent._check_filter_logic = check


def disable_automatic_departure(simulation_agent, planner):
    original = simulation_agent._use_destination_charging

    async def use_destination_charging(agent, now, step_minutes, stations, road, city_map, logger):
        if (agent.baseline_mode == "full" and agent.state == "CHARGING" and agent.avatar.destination_charging
                and agent.avatar.expected_disconnect_at is not None
                and agent.current_trip_idx < len(agent.schedule.trips) and not agent.get_unread_high_priority_news()):
            trip = agent.schedule.trips[agent.current_trip_idx]
            station = stations.destination_station(agent.current_location, agent.avatar)
            if station and now >= trip.depart_time and agent._has_survival_energy(trip, station.edge_id, city_map):
                # Leave control to the existing charging-state decision path at this step.
                recorder = planner._run_recorder
                if recorder is not None:
                    key = (planner._current_day, trip.trip_id)
                    if getattr(agent, "table7_last_departure_opportunity", None) != key:
                        recorder.count_operation(planner._current_day, "table7_scheduled_departures_withheld")
                        agent.table7_last_departure_opportunity = key
                return False
        return await original(agent, now, step_minutes, stations, road, city_map, logger)

    simulation_agent._use_destination_charging = use_destination_charging


def run(arm, seed, attempt):
    output = HERE / "variants" / f"{arm}_seed{seed}" / f"attempt_{attempt}"
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=3600):
        if output.exists():
            manifests = list(output.glob("results/*/run_manifest.json"))
            if len(manifests) == 1:
                saved = load_json(manifests[0])
                if (saved["status"] == "completed" and saved["runtime"]["seed"] == seed
                        and saved.get("table7_ablation", {}).get("variant") == arm):
                    print(f"Completed run manifest: {manifests[0]}", flush=True)
                    return
            raise ValueError("Use a new attempt directory for an incomplete run")
        simulate(arm, seed, output)


def simulate(arm, seed, output):
    table5 = load_json(BASE / "table5_data.json")
    entry, = (item for item in table5["seeds"] if item["seed"] == seed)
    manifest_path = Path(entry["manifest"])
    anchor = load_json(manifest_path)
    trace = manifest_path.parent.resolve()
    if (anchor["kind"] != "live_llm" or anchor["status"] != "completed" or anchor["completed_steps"] != 1440
            or anchor["runtime"]["local_endpoint"] != "http://127.0.0.1:18080/v1"):
        raise ValueError("A completed, compatible Candidate 01 local run is required")
    sys.path.insert(0, str(SOURCE))
    from scripts.paper_action_validity import configure_capture_replay

    configure_capture_replay(trace, output)
    os.environ.pop("DUALSYS_REPLAY_FROM")
    os.environ.update(
        DUALSYS_LLM_BASE_URL=anchor["runtime"]["local_endpoint"], PYTHONIOENCODING="utf-8",
        DUALSYS_BATCH_SLOT_DIR=str(HERE / "day1_runs" / ".llm_slots"),
        DUALSYS_BATCH_API_BUDGET=str(anchor["runtime"]["server_slots"]),
    )
    two_days = arm in ("full_day2", "no_night_learning")
    if two_days:
        os.environ.update(DUALSYS_DAYS="2", DUALSYS_RESUME_FROM=str(trace))
    else:
        os.environ["DUALSYS_FREEZE_NIGHTLY_LEARNING"] = "1"

    from config import CONFIG
    from src.utils.local_server import ensure_local_server
    from src.utils.run_record import ReplySource, RunRecorder, source_fingerprints

    if (CONFIG.ablation.baseline_mode != "full" or CONFIG.ablation.baseline_no_cognitive_state
            or CONFIG.ablation.disable_fsm_intercept or CONFIG.ablation.disable_pydantic_validation
            or source_fingerprints(SOURCE) != anchor["source_sha256"]
            or ensure_local_server() != anchor["effective_local_server"]):
        raise ValueError("The experiment requires the same fully guarded dual-system snapshot and model")
    import numpy as np
    import torch

    torch.set_num_threads(int(os.environ["DUALSYS_TORCH_THREADS"]))
    random.seed(seed)
    np.random.seed(seed)
    from scripts.main import MultiAgentSimulation
    from src.agent.core import SimulationAgent
    from src.agent.planner import Planner

    if two_days:
        configure_shared_first_day(arm, CONFIG, SimulationAgent, RunRecorder, ReplySource, trace)
    elif arm == "no_committed_shield":
        disable_committed_shield(SimulationAgent, Planner)
    elif arm == "no_auto_departure":
        disable_automatic_departure(SimulationAgent, Planner)

    started = time.perf_counter()
    simulation = MultiAgentSimulation()
    simulation.recorder.manifest["world_init_s"] = time.perf_counter() - started
    simulation.recorder.manifest["table7_ablation"] = {
        "variant": arm, "reference": str(manifest_path),
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "frozen_nights": [1, 2] if arm == "no_night_learning" else [2] if two_days else [1],
        "replayed_days": [1] if two_days else [],
        "night_one_reused": arm == "full_day2",
    }
    simulation.recorder.save()
    started = time.perf_counter()
    asyncio.run(simulation.run())
    simulation.recorder.manifest["controller_wall_s"] = time.perf_counter() - started
    simulation.recorder.save()
    print(f"Run manifest: {simulation.recorder.manifest_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    run(args.arm, args.seed, args.attempt)
