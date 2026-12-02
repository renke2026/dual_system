"""Run an Appendix C or D experiment on the frozen Candidate 01 simulator."""
import argparse
from contextlib import nullcontext
from contextvars import ContextVar
import json
import os
from pathlib import Path
import random
import sys

from filelock import FileLock


HERE = Path(__file__).resolve().parent
CASE_ROOT = HERE.parent
SOURCE = CASE_ROOT / "source"
LEASE = HERE / "simulation_resources.lock"
MODELS = ("Qwen2.5-7B-Instruct", "Qwen2.5-3B-Instruct", "Llama-3.1-8B-Instruct")
SEEDS = (42, 123, 456, 789, 1024)

# The nominal feeder's station voltages are above every tested critical voltage.
# Retain the pricing tiers from Table C.1 and evaluate the limiter separately.
TIERS = {
    "reference": {},
    "pricing_mild": {"grid": dict(v_safe=.96, v_critical=.90, price_linear_high=2, price_max=5, price_surge_exp=5)},
    "pricing_extreme": {"grid": dict(v_safe=.99, v_critical=.94, price_linear_high=4, price_max=15, price_surge_exp=15)},
    "energy_mild": {"agent": dict(survival_buffer=.01, comfort_base=.03, comfort_anxiety_scale=.10,
                                  comfort_anxiety_scale_alt=.05, panic_base=.20, panic_anxiety_scale=.35)},
    "energy_tight": {"agent": dict(survival_buffer=.04, comfort_base=.08, comfort_anxiety_scale=.20,
                                   comfort_anxiety_scale_alt=.15, panic_base=.40, panic_anxiety_scale=.60)},
}


def configure(seed, model, port, output, *, tier="reference", baseline="full", resume_from=None):
    """Start from the same cohort and physical inputs as the main experiment."""
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        raise ValueError(f"Start the runner with PYTHONHASHSEED={seed}")
    job = json.loads((CASE_ROOT / "jobs.json").read_text(encoding="utf-8-sig"))[0]
    for name in tuple(os.environ):
        if name.startswith("DUALSYS_"):
            del os.environ[name]
    sys.path.insert(0, str(SOURCE))
    os.chdir(SOURCE)
    from runtime_support import ABLATION_OVERRIDES, CASE_INPUT_OVERRIDES

    os.environ.update({env: job[key] for key, env in CASE_INPUT_OVERRIDES.items()})
    os.environ.update({env: str(int(job[key])) for key, env in ABLATION_OVERRIDES.items() if key in job})
    model_path = SOURCE / ".cache/local_models" / f"{model}.Q4_K_M.gguf"
    slots = os.environ.get("APPENDIX_CD_MODEL_SLOTS", "4")
    if slots not in ("1", "2", "4"):
        raise ValueError("The scheduler must allocate 1, 2, or 4 inference slots")
    os.environ.update(
        SUMO_HOME=str(SOURCE / ".venv/Lib/site-packages/sumo"), DUALSYS_OUTPUT_ROOT=str(output),
        DUALSYS_BASELINE=baseline, DUALSYS_NO_MEMORY="1" if baseline == "continuous_llm" else "0",
        DUALSYS_CASE="nanjing", DUALSYS_INPUT_SET="foundation", DUALSYS_DAYS="1",
        DUALSYS_START_HOUR="0", DUALSYS_END_HOUR="24", DUALSYS_DAY_BOUNDARY="reset",
        DUALSYS_POLICY_VEHICLES="320", DUALSYS_POLICY_COHORT_SEED="42", DUALSYS_SEED=str(seed),
        DUALSYS_TRAFFIC_ENGINE="sumo", DUALSYS_SUMO_BACKEND="libsumo", DUALSYS_SUMO_BACKGROUND_ROUTING="adaptive",
        DUALSYS_SUMO_THREADS="1", DUALSYS_SUMO_STEP_LENGTH="1", DUALSYS_STEP_MINUTES="1",
        DUALSYS_SCS_POWER_KW="7", DUALSYS_COMPACT_REPLIES="0", DUALSYS_TORCH_THREADS="4",
        DUALSYS_QWEN_PRECISION="Q4_K_M", DUALSYS_CONCURRENCY=slots, DUALSYS_SERVER_SLOTS=slots,
        DUALSYS_CONTEXT_PER_SLOT="8192", DUALSYS_BATCH_API_BUDGET=slots, DUALSYS_SPECULATIVE="none",
        DUALSYS_BATCH_SLOT_DIR=str(output / ".llm_slots"),
        DUALSYS_LLM_BASE_URL=f"http://127.0.0.1:{port}/v1", DUALSYS_QWEN_GGUF=str(model_path),
        DUALSYS_API_TIMEOUT="900" if model == MODELS[2] else "180",
    )
    if resume_from is not None:
        os.environ["DUALSYS_RESUME_FROM"] = str(resume_from)
    from config import CONFIG

    for group, fields in TIERS[tier].items():
        values = getattr(CONFIG, group)
        for field, value in fields.items():
            setattr(values, field, value)
    CONFIG.local_llm.model_name = model
    CONFIG.local_llm.auto_start = False
    CONFIG.llm.deepseek_model = model
    CONFIG.llm.gemini_model = model
    CONFIG.memory.reflect_model = model
    if baseline == "continuous_llm":
        CONFIG.ablation.freeze_nightly_learning = True
    return CONFIG


def audit_live_actions(path):
    """Log what the original planner received and returned, without changing either."""
    from src.agent.planner import Planner, parse_action_object
    from src.utils.run_record import prompt_digest

    decision = ContextVar("decision", default=None)
    original_decision, original_reply = Planner._execute_llm_call, Planner._safe_api_call

    async def get_reply(planner, system, prompt, *args, **kwargs):
        reply = await original_reply(planner, system, prompt, *args, **kwargs)
        current = decision.get()
        if current is not None:
            current["prompt_sha256"] = prompt_digest(system, prompt)
            current["raw"] = parse_action_object(reply[0])
        return reply

    async def get_action(planner, context, instruction, allowed_decisions=None, obs=None, retrieved_memories=None):
        point = {} if obs is not None else None
        token = decision.set(point)
        try:
            result = await original_decision(planner, context, instruction, allowed_decisions, obs, retrieved_memories)
        finally:
            decision.reset(token)
        if point and "prompt_sha256" in point:
            raw = point["raw"]
            invalid_station = raw is not None and "invalid_station" in Planner.action_feasibility_errors(
                raw, allowed_decisions, obs)
            issued = result.get("decision") not in (None, "ERROR")
            item = dict(agent=planner.profile.agent_id, time=obs.current_time.isoformat(),
                        prompt_sha256=point["prompt_sha256"], malformed=raw is None,
                        invalid_station=invalid_station, issued=issued,
                        final_errors=sorted(Planner.action_feasibility_errors(result, allowed_decisions, obs)) if issued else [],
                        final_decision=result.get("decision"))
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        return result

    Planner._safe_api_call = get_reply
    Planner._execute_llm_call = get_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--tier", choices=TIERS, default="reference")
    parser.add_argument("--model", choices=MODELS, default=MODELS[0])
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume-from", type=Path, help="Resume an interrupted capture under the same settings")
    args = parser.parse_args()
    output = args.output.resolve()
    resume = args.resume_from.resolve(strict=True) if args.resume_from else None
    output.mkdir(parents=True, exist_ok=True)
    lease = nullcontext() if os.environ.get("APPENDIX_CD_PARENT_LEASE") == "1" else FileLock(str(LEASE))
    print(f"Waiting for simulation resources for {args.model}, {args.tier}, seed {args.seed}", flush=True)
    with lease:
        print(f"Preparing {args.model}, {args.tier}, seed {args.seed}", flush=True)
        configure(args.seed, args.model, args.port, output, tier=args.tier, resume_from=resume)
        if args.audit:
            audit_path = output / "action_validity.jsonl"
            with audit_path.open("x", encoding="utf-8"):
                pass
            audit_live_actions(audit_path)
        from scripts import run_local

        sys.argv = [str(SOURCE / "scripts/run_local.py")]
        raise SystemExit(run_local.main())


if __name__ == "__main__":
    main()
