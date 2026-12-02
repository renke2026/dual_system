"""Measure actual continuous-LLM requests at sampled times in the Candidate 01 scenario."""

import argparse
import asyncio
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
PROBE_MINUTES = ("00:01", "00:02", "08:30", "08:31", "13:00", "13:01", "18:00", "18:01")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    job, *_ = json.loads((ROOT / "jobs.json").read_text(encoding="utf-8"))

    sys.path.insert(0, str(SOURCE))
    os.chdir(SOURCE)
    from runtime_support import ABLATION_OVERRIDES, CASE_INPUT_OVERRIDES

    os.environ.update({name: job[key] for key, name in CASE_INPUT_OVERRIDES.items()})
    os.environ.update({name: str(int(job[key])) for key, name in ABLATION_OVERRIDES.items() if key in job})
    os.environ.update(
        SUMO_HOME=str(SOURCE / ".venv/Lib/site-packages/sumo"),
        DUALSYS_OUTPUT_ROOT=str(output), DUALSYS_BASELINE="continuous_llm",
        DUALSYS_NO_MEMORY="1", DUALSYS_CASE="nanjing", DUALSYS_INPUT_SET="foundation",
        DUALSYS_DAYS="1", DUALSYS_START_HOUR="0", DUALSYS_END_HOUR="24", DUALSYS_DAY_BOUNDARY="reset",
        DUALSYS_POLICY_VEHICLES="320", DUALSYS_POLICY_COHORT_SEED="42", DUALSYS_SEED="42",
        DUALSYS_TRAFFIC_ENGINE="sumo", DUALSYS_SUMO_BACKGROUND_ROUTING="adaptive",
        DUALSYS_SUMO_THREADS="1", DUALSYS_SUMO_STEP_LENGTH="1", DUALSYS_STEP_MINUTES="1",
        DUALSYS_SCS_POWER_KW="7", DUALSYS_COMPACT_REPLIES="0", DUALSYS_TORCH_THREADS="4",
        DUALSYS_QWEN_PRECISION="Q4_K_M", DUALSYS_CONCURRENCY="4", DUALSYS_SERVER_SLOTS="4",
        DUALSYS_CONTEXT_PER_SLOT="8192", DUALSYS_BATCH_API_BUDGET="4", DUALSYS_SPECULATIVE="none",
        DUALSYS_BATCH_SLOT_DIR=str(output / ".llm_slots"), DUALSYS_FREEZE_NIGHTLY_LEARNING="1",
    )

    import numpy as np
    import torch
    from scripts.main import MultiAgentSimulation, SimulationAgent
    from scripts.paper_tables import read_rows, validate_reply_trace
    from src.utils.local_server import ensure_local_server

    torch.set_num_threads(4)
    random.seed(42)
    np.random.seed(42)
    ensure_local_server()
    simulation = MultiAgentSimulation()
    membership = set(simulation.recorder.manifest["decision_population"]["selected_vehicle_ids"])
    if len(membership) != 320:
        raise ValueError("Unexpected Candidate 01 cohort size")
    rng = random.Random(42)
    sampled_ids = set()
    for role in ("GIG_WORKER", "COMMUTER"):
        role_ids = sorted(a.id for a in simulation.agents if a.id in membership and a.profile.role_type == role)
        sampled_ids.update(rng.sample(role_ids, 12))
    for agent in simulation.agents:
        agent._baseline_mode_override = "pure_rule"

    timing = {minute: [] for minute in PROBE_MINUTES}
    original_update = SimulationAgent.update_state_machine

    async def update(agent, current_time, **kwargs):
        minute = current_time.strftime("%H:%M") if agent.id in sampled_ids else None
        if minute not in timing:
            return await original_update(agent, current_time, **kwargs)
        state = agent.state
        started = perf_counter()
        agent._baseline_mode_override = "continuous_llm"
        try:
            return await original_update(agent, current_time, **kwargs)
        finally:
            agent._baseline_mode_override = "pure_rule"
            timing[minute].append((agent.id, state, started, perf_counter()))

    manifest = simulation.recorder.manifest
    manifest["trace_scope"] = "Short continuous-LLM calls at specified times on a mostly rule-driven workday."
    manifest["pure_llm_probe"] = {"agent_ids": sorted(sampled_ids), "minutes": list(PROBE_MINUTES)}
    SimulationAgent.update_state_machine = update
    try:
        started = perf_counter()
        asyncio.run(simulation.run())
        controller_wall_s = perf_counter() - started
    finally:
        SimulationAgent.update_state_machine = original_update

    manifest["controller_wall_s"] = controller_wall_s
    simulation.recorder.save()
    folder = simulation.recorder.manifest_path.parent
    (output / "probe_clock_measurements.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    manifest = json.loads(simulation.recorder.manifest_path.read_text(encoding="utf-8"))
    validate_reply_trace(folder, manifest)
    if (manifest["status"] != "completed" or manifest["completed_steps"] != 1440
            or manifest["reused_replies"] or manifest["new_remote_calls"]):
        raise ValueError("The probe did not complete using live local inference")
    calls = read_rows(folder, "llm_usage", 1)
    expected = Counter((minute, agent) for minute in PROBE_MINUTES for agent in sampled_ids)
    if Counter((row["Time"], row["Agent_ID"]) for row in calls) != expected:
        raise ValueError("Expected one actual model response per sampled agent-minute")

    by_minute = []
    for minute, measurements in timing.items():
        responses = [row for row in calls if row["Time"] == minute]
        elapsed = max(item[3] for item in measurements) - min(item[2] for item in measurements)
        by_minute.append(dict(
            time=minute, calls=len(responses), batch_wall_s=elapsed,
            state_counts=dict(Counter(item[1] for item in measurements)),
            prompt_tokens=sum(int(row["Prompt_Tokens"]) for row in responses),
            completion_tokens=sum(int(row["Completion_Tokens"]) for row in responses),
        ))

    daily_calls = 320 * 1440
    factor = daily_calls / len(calls)
    batch_time = sum(line["batch_wall_s"] for line in by_minute)
    physical_overhead = controller_wall_s - batch_time
    input_tokens = round(sum(item["prompt_tokens"] for item in by_minute) * factor)
    output_tokens = round(sum(item["completion_tokens"] for item in by_minute) * factor)
    result = dict(
        mode="extrapolation", estimated_daily_api_calls=daily_calls,
        estimated_input_tokens=input_tokens, estimated_output_tokens=output_tokens,
        estimated_total_tokens=input_tokens + output_tokens,
        estimated_wall_s=physical_overhead + batch_time * factor,
        remote_api_cost_usd=0.0, source_manifest=str(simulation.recorder.manifest_path),
        probe_requests=len(calls), probe_batches=by_minute, extrapolation_factor=factor,
        sampled_model_batch_wall_s=batch_time, physical_overhead_wall_s=physical_overhead,
        actual_request_attempts=manifest["operations_by_day"]["1"]["api_attempts"],
    )
    (ROOT / "pure_llm_estimate.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
