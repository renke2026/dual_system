"""Measure each model's Pure-LLM tokens with the Table 5 short-run design."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import random

from run_day import MODELS, configure


MINUTES = ("00:01", "00:02", "08:30", "08:31", "13:00", "13:01", "18:00", "18:01")


def run(model, port, output):
    seed = 42
    output.mkdir(parents=True, exist_ok=False)
    configure(seed, model, port, output, baseline="continuous_llm")
    import numpy as np
    import torch
    from scripts.main import MultiAgentSimulation, SimulationAgent
    from scripts.paper_tables import read_rows, validate_reply_trace
    from src.utils.local_server import ensure_local_server

    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)
    ensure_local_server()
    sim = MultiAgentSimulation()
    manifest = sim.recorder.manifest
    members = set(manifest["decision_population"]["selected_vehicle_ids"])
    if len(members) != 320:
        raise ValueError("Unexpected cohort in the Pure-LLM probe")
    sampler = random.Random(seed)
    probes = set()
    for role in ("GIG_WORKER", "COMMUTER"):
        choices = sorted(a.id for a in sim.agents if a.id in members and a.profile.role_type == role)
        probes.update(sampler.sample(choices, 12))
    for agent in sim.agents:
        agent._baseline_mode_override = "pure_rule"
    original = SimulationAgent.update_state_machine

    async def update(agent, current_time, **kwargs):
        if agent.id not in probes or current_time.strftime("%H:%M") not in MINUTES:
            return await original(agent, current_time, **kwargs)
        agent._baseline_mode_override = "continuous_llm"
        try:
            return await original(agent, current_time, **kwargs)
        finally:
            agent._baseline_mode_override = "pure_rule"

    manifest["trace_scope"] = "Table 5-style short Pure-LLM probe embedded in a mostly rule-driven day"
    manifest["pure_llm_probe"] = {"agent_ids": sorted(probes), "minutes": list(MINUTES)}
    SimulationAgent.update_state_machine = update
    try:
        asyncio.run(sim.run())
    finally:
        SimulationAgent.update_state_machine = original
    path = sim.recorder.manifest_path
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_reply_trace(path.parent, manifest)
    calls = read_rows(path.parent, "llm_usage")
    expected = Counter((t, a) for t in MINUTES for a in probes)
    observed = Counter((r["Time"], r["Agent_ID"]) for r in calls if r["Call_Type"] == "decision")
    if (manifest["status"] != "completed" or manifest["completed_steps"] != 1440
            or manifest["reused_replies"] or observed != expected or len(calls) != len(expected)
            or any(r["Model"] != model for r in calls)):
        raise ValueError(f"Incomplete or mismatched Pure-LLM probe: {path}")
    discarded = sum(day.get("discarded_prompt_tokens", 0) + day.get("discarded_completion_tokens", 0)
                    for day in manifest["operations_by_day"].values())
    tokens = sum(int(r["Total_Tokens"]) for r in calls) + discarded
    batches = {t: sum(int(r["Total_Tokens"]) for r in calls if r["Time"] == t) for t in MINUTES}
    estimate = {"model": model, "source_manifest": str(path), "seed": seed, "probe_requests": len(calls),
                "estimated_daily_api_calls": 320*1440, "measured_tokens": tokens, "tokens_by_batch": batches,
                "discarded_tokens": discarded,
                "estimated_total_tokens": tokens * (320*1440) // len(calls)}
    (output / "estimate.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(estimate), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    run(args.model, args.port, args.output.resolve())
