"""Collect real decision contexts and evaluate the four Table 6 constraint levels."""

import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import csv
from datetime import time as day_time
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIELDS = ("invalid_json", "invalid_station", "infeasible_action", "invalid_schema")
SAFE_ACTIONS = {
    "IDLE": ("STAY_AND_WAIT", "LIGHT_SLEEP"),
    "DRIVING": ("KEEP_ROUTE", "COMMITTED"),
    "HUNTING": ("CONTINUE_TO_STATION", "COMMITTED"),
    "CHARGING": ("CONTINUE_CHARGING", "LIGHT_SLEEP"),
}


def configure_capture_replay(trace, replay_output):
    from runtime_support import ABLATION_OVERRIDES, CASE_INPUT_OVERRIDES

    trace = trace.resolve()
    manifest = json.loads((trace / "run_manifest.json").read_text(encoding="utf-8"))
    settings, runtime = manifest["scientific_settings"], manifest["runtime"]
    sim, model = settings["simulation"], settings["local_llm"]
    if os.environ.get("PYTHONHASHSEED") != str(runtime["seed"]):
        raise ValueError(f"Start the collector with PYTHONHASHSEED={runtime['seed']}")
    os.chdir(ROOT)
    os.environ.pop("DUALSYS_RESUME_FROM", None)
    os.environ.pop("DUALSYS_WARMUP_FROM", None)
    os.environ.update(
        DUALSYS_REPLAY_FROM=str(trace.resolve()),
        DUALSYS_REPLAY_DELAY_SCALE="0",
        DUALSYS_OUTPUT_ROOT=str(replay_output.resolve()),
        DUALSYS_CASE=runtime["case"],
        DUALSYS_INPUT_SET=runtime.get("input_set", "foundation"),
        DUALSYS_DAY_BOUNDARY=sim.get("day_boundary", "reset"),
        DUALSYS_SEED=str(runtime["seed"]),
        DUALSYS_DAYS=str(sim["days"]),
        DUALSYS_START_HOUR=str(sim["start_hour"]),
        DUALSYS_END_HOUR=str(sim["end_hour"]),
        DUALSYS_STEP_MINUTES=str(sim["step_minutes"]),
        DUALSYS_SUMO_STEP_LENGTH=str(sim["sumo_step_length"]),
        DUALSYS_QWEN_PRECISION=model["precision"],
        DUALSYS_QWEN_GGUF=model["gguf_file"],
        DUALSYS_SERVER_SLOTS=str(model["server_slots"]),
        DUALSYS_CONTEXT_PER_SLOT=str(model["context_per_slot"]),
        DUALSYS_SPECULATIVE=model.get("speculative", "none"),
        DUALSYS_CONCURRENCY=str(runtime["concurrency"]),
        DUALSYS_TORCH_THREADS=str(runtime["torch_threads"]),
        DUALSYS_OPTIMIZE=str(int(runtime.get("optimize", True))),
        DUALSYS_RUNTIME_PROFILE=runtime["profile"],
        DUALSYS_TRAFFIC_ENGINE=runtime.get("traffic_engine", "sumo"),
        DUALSYS_SUMO_BACKEND=runtime.get("sumo_backend", runtime["backend"]),
        DUALSYS_SUMO_THREADS=str(runtime.get("sumo_threads", 1)),
        DUALSYS_SUMO_BACKGROUND_ROUTING=sim.get("sumo_background_routing", "static"),
        DUALSYS_SCS_POWER_KW=str(settings["station"]["scs_max_power_kw"]),
        DUALSYS_BASELINE=settings["ablation"]["baseline_mode"],
        DUALSYS_COMPACT_REPLIES=str(int(manifest["protocol"]["compact_replies"])),
    )
    for field in ("policy_vehicles", "policy_cohort_seed"):
        variable = "DUALSYS_" + field.upper()
        if sim.get(field) is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = str(sim[field])
    for field, variable in ABLATION_OVERRIDES.items():
        os.environ[variable] = str(int(settings["ablation"].get(field, False)))
    for key, variable in CASE_INPUT_OVERRIDES.items():
        os.environ[variable] = manifest["inputs"][key]["path"]


@contextmanager
def stop_after_interrupted_capture():
    from src.utils.run_record import ReplySource, ReplayMismatch

    class EndOfCapturedReplies(ReplayMismatch):
        pass

    initialize, validate, reply = ReplySource.__init__, ReplySource.validate, ReplySource.reply

    def initialize_prefix(source, directory, resume=False, delay_scale=0., share_day_one=False):
        if resume or share_day_one or not os.environ.get("DUALSYS_REPLAY_FROM"):
            raise ReplayMismatch("The interrupted capture can only be inspected offline")
        initialize(source, directory, resume=True, delay_scale=delay_scale)
        manifest = source.manifest
        if (manifest["status"] != "failed_or_interrupted" or not source.records
                or manifest["recorded_replies"] != len(source.records)
                or manifest["memory_identities"] != len(source.memories)):
            raise ReplayMismatch("Use a finalized interrupted capture with matching reply and memory ledgers")

    def validate_prefix(source, config, root):
        source.resume = False
        try:
            validate(source, config, root)
        finally:
            source.resume = True

    async def replay_prefix(source, agent, system, user):
        recorded = await reply(source, agent, system, user)
        if recorded is None:
            raise EndOfCapturedReplies("Reached the first new request after the captured prefix")
        return recorded

    ReplySource.__init__, ReplySource.validate, ReplySource.reply = initialize_prefix, validate_prefix, replay_prefix
    try:
        yield ReplayMismatch
    finally:
        ReplySource.__init__, ReplySource.validate, ReplySource.reply = initialize, validate, reply


def matching_interrupted_contexts(trace, report, captured):
    source = json.loads((trace / "run_manifest.json").read_text(encoding="utf-8"))
    replay = json.loads(report.read_text(encoding="utf-8"))
    if (source["scientific_settings"]["simulation"]["days"] != 1
            or replay["kind"] != "development_replay" or replay["new_local_calls"] or replay["new_remote_calls"]
            or not 0 < replay["reused_replies"] <= source["recorded_replies"]
            or replay["memory_identities"] > source["memory_identities"]):
        raise ValueError("Use a single-day capture with a verified reply prefix and zero new inference")

    def records(directory, name):
        return [json.loads(line) for line in (directory / name).read_text(encoding="utf-8").splitlines()]

    for name in ("api_replies.jsonl", "memory_identities.jsonl"):
        prior, observed = records(trace, name), records(report.parent, name)
        for row in (*prior, *observed):
            row.pop("latency_ms", None)
        if observed != prior[:len(observed)]:
            raise ValueError(f"The replay and source disagree in {name}")

    def by_minute(directory, name):
        grouped = defaultdict(list)
        with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                grouped[(row["Day"], row["Time"])].append(row)
        return grouped

    complete = None
    for name in ("agent_trajectories.csv", "grid_stats.csv", "network_traffic.csv"):
        before, after = by_minute(trace, name), by_minute(report.parent, name)
        prefix = {}
        for minute, rows in before.items():
            if after.get(minute) != rows:
                break
            prefix[minute] = None
        complete = prefix if complete is None else {key: None for key in complete if key in prefix}
    selected = [row for row in captured if ("1", row["observation"]["current_time"][11:16]) in complete]
    original_usage = by_minute(trace, "llm_usage.csv")
    recorded_decisions = Counter((time, row["Agent_ID"]) for day, time in complete
                                 for row in original_usage.get((day, time), [])
                                 if row["Call_Type"] == "decision")
    if not selected or Counter((row["observation"]["current_time"][11:16], row["agent"]) for row in selected) != recorded_decisions:
        raise ValueError("The verified physical minutes do not contain the recorded set of decisions")
    return selected, dict(replay_manifest=str(report), complete_minutes=len(complete),
                          last_complete_minute=next(reversed(complete))[1], verified_action_replies=len(selected))


def collect(trace, output, verified_prefix=False, capture_system=False, recover_context=None, *, before_time=None):
    from scripts import run_local

    if verified_prefix and before_time is not None:
        raise ValueError("An interrupted source and a time-limited collection are separate replay modes")
    trace, output = trace.resolve(), output.resolve()
    configure_capture_replay(trace, output.parent / "context_replay")
    from src.agent.planner import Planner
    from src.utils.run_record import ReplayMismatch

    class EndOfContextWindow(ReplayMismatch):
        pass

    captured = []
    original = Planner._execute_llm_call
    arguments = sys.argv

    async def capture(planner, context, instruction, allowed_decisions=None, obs=None, retrieved_memories=None):
        row = None
        if obs is not None:
            if before_time is not None and obs.current_time.time() >= before_time:
                raise EndOfContextWindow(f"Decision context window stopped before {before_time.isoformat()}")
            if recover_context is not None:
                context, retrieved_memories = recover_context(planner, context, instruction, obs, retrieved_memories)
            match = re.search(r"\[Task\] Decision in (\w+) state", instruction)
            state = match[1] if match else None
            if instruction.startswith("[Task] Decide whether to keep the existing workplace refill plan"):
                state = "CHARGING"
            if state not in SAFE_ACTIONS:
                raise ValueError("The decision prompt no longer identifies a known physical state")
            row = dict(agent=planner.profile.agent_id, state=state, context=context,
                       instruction=instruction, allowed=list(allowed_decisions), observation=obs.model_dump(mode="json"))
            if capture_system:
                row["system_prompt"] = planner.profile.get_system_prompt()
        result = await original(planner, context, instruction, allowed_decisions, obs, retrieved_memories)
        if row is not None:
            captured.append(row)
        return result

    Planner._execute_llm_call = capture
    replay_stop_reason = None
    try:
        sys.argv = [arguments[0]]
        with (stop_after_interrupted_capture() if verified_prefix else nullcontext()) as boundary:
            try:
                run_local.main()
            except EndOfContextWindow as error:
                replay_stop_reason = str(error)
            except BaseException as error:
                if boundary is None or not isinstance(error, boundary):
                    raise
                replay_stop_reason = str(error)
            else:
                if verified_prefix:
                    raise ValueError("An interrupted-prefix inspection must stop before new inference")
    finally:
        Planner._execute_llm_call = original
        sys.argv = arguments
    metadata = dict(trace=str(trace.resolve()))
    if verified_prefix:
        report, = (output.parent / "context_replay/results").glob("*/run_manifest.json")
        captured, evidence = matching_interrupted_contexts(trace, report, captured)
        metadata["verified_interrupted_replay"] = evidence | {"stop_reason": replay_stop_reason}
    if before_time is not None:
        metadata["capture_before_time"] = before_time.isoformat(timespec="minutes")
    captured.sort(key=lambda row: (row["observation"]["current_time"], row["agent"], row["state"]))
    for index, row in enumerate(captured):
        row["index"] = index
    if not captured:
        raise ValueError("There were no model decision contexts in the capture")
    output.write_text(json.dumps(metadata | {"contexts": captured}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print("Contexts", dict(Counter(x["state"] for x in captured)))


def evaluate(text, context):
    from pydantic import ValidationError
    from src.agent.planner import ActionOutput, Planner, parse_action_object
    from src.common import EnvironmentObservation

    observation = EnvironmentObservation.model_validate(context["observation"])
    feasibility_args = (context["allowed"], observation)
    raw = parse_action_object(text)
    raw_errors = {"invalid_json"}
    if raw is not None:
        raw_errors = set()
        if isinstance(raw.get("decision"), str):
            raw_errors = Planner.action_feasibility_errors(raw, *feasibility_args)
        try:
            ActionOutput.parse_response(text)
        except ValidationError:
            raw_errors.add("invalid_schema")
    try:
        validated = ActionOutput.parse_response(text, allow_repairs=True).model_dump()
    except ValidationError as exc:
        validated = None
        residual = {"invalid_json"} if exc.errors()[0]["type"] in {"json_invalid", "json_type"} else {"invalid_schema"}
        applied = None
    else:
        residual = Planner.action_feasibility_errors(validated, *feasibility_args)
        applied = Planner.enforce_action_feasibility(validated, *feasibility_args)
    blocked = applied is None or applied["decision"] == "ERROR"
    if blocked:
        safe, attention = SAFE_ACTIONS[context["state"]]
        applied = {"decision": safe, "mental_state": attention}
    normalized = validated is not None and (
        raw is None or any(key not in raw or value != raw[key] or type(value) is not type(raw[key])
                           for key, value in validated.items()))
    return dict(raw_errors=sorted(raw_errors), residual=sorted(residual),
                schema_normalized=normalized, repaired=bool(raw_errors) and normalized and not residual,
                schema_rejected=validated is None, fsm_intercepted=validated is not None and blocked,
                final_errors=sorted(Planner.action_feasibility_errors(applied, *feasibility_args)),
                validated=validated, applied=applied)


def select_contexts(contexts, limit):
    by_state = defaultdict(list)
    for row in contexts:
        by_state[row["state"]].append(row)
    picks = {state: 0 for state in by_state}
    for _ in range(min(limit, len(contexts))):
        state = min((s for s in by_state if picks[s] < len(by_state[s])), key=picks.get)
        picks[state] += 1
    selected = []
    for state, count in picks.items():
        pool = by_state[state]
        selected.extend(pool[(len(pool) - 1) * index // max(1, count - 1)] for index in range(count))
    return sorted(selected, key=lambda row: row["index"])


def summarize(rows):
    names = ("raw", "prompt_masking", "prompt_pydantic", "dual_system")
    result = {}
    for name in names:
        selected = [r for r in rows if r["prompt"] == ("raw" if name == "raw" else "masked")]
        error_field = {"prompt_pydantic": "residual", "dual_system": "final_errors"}.get(name, "raw_errors")
        # A structural rejection does not send an action to the next stage.
        issued = [r for r in selected if name != "prompt_pydantic" or not r["schema_rejected"]]
        result[name] = dict(n=len(selected),
                            raw_errors={key: sum(key in r["raw_errors"] for r in selected) for key in FIELDS},
                            post_errors={key: sum(key in r[error_field] for r in issued) for key in FIELDS},
                            raw_flawed=sum(bool(r["raw_errors"]) for r in selected),
                            final_illegal=sum(bool(r[error_field]) for r in issued),
                            truncated_replies=sum(r.get("finish_reason") == "length" for r in selected),
                            pydantic_rejections=sum(r["schema_rejected"] for r in selected)
                            if name in ("prompt_pydantic", "dual_system") else None,
                            pydantic_repairs=sum(r["repaired"] for r in selected)
                            if name in ("prompt_pydantic", "dual_system") else None,
                            fsm_intercepts=sum(r["fsm_intercepted"] for r in selected) if name == "dual_system" else None)
    return result


def summarize_experiment(rows, contexts, seeds):
    return dict(contexts=len(contexts), distribution=Counter(row["state"] for row in contexts),
                overall=summarize(rows),
                by_seed={seed: summarize([r for r in rows if r["seed"] == seed]) for seed in seeds})


def reevaluate(rows, indexed_contexts):
    for row in rows:
        context = indexed_contexts[row["context"]]
        if row["state"] != context["state"]:
            raise ValueError("A captured reply has the wrong physical state")
        row.update(evaluate(row["content"], context))


def rescore(contexts_file, capture_dir, output):
    spec = json.loads((capture_dir / "spec.json").read_text(encoding="utf-8"))
    record = contexts_file.read_bytes()
    if hashlib.sha256(record).hexdigest() != spec["context_sha256"]:
        raise ValueError("The contexts do not match the captured inference inputs")
    observed = json.loads(record)["contexts"]
    contexts = select_contexts(observed, spec["limit"])
    indexed = {item["index"]: item for item in contexts}
    replies_file = capture_dir / "replies.jsonl"
    rows = [json.loads(line) for line in replies_file.read_text(encoding="utf-8").splitlines()]
    expected = {(seed, index, prompt) for seed in spec["seeds"] for index in indexed for prompt in ("raw", "masked")}
    actual = {(row["seed"], row["context"], row["prompt"]) for row in rows}
    if len(indexed) != len(contexts) or actual != expected or len(rows) != len(expected) or not rows:
        raise ValueError("Use a complete capture with one reply per context, seed, and prompt")
    reevaluate(rows, indexed)
    result = summarize_experiment(rows, contexts, spec["seeds"])
    result.update(available_contexts=len(observed), captured_replies=str(replies_file.resolve()),
                  context_sha256=spec["context_sha256"], new_model_calls=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))


def probe_prompt(row, arm, shared_context=False):
    if shared_context:
        state = "DRIVING_TO_CHARGE" if row["state"] == "HUNTING" else row["state"]
        prompt = (f"{row['context']}\n\n[Task] The current physical state is {state}. "
                  "Use the observation to choose the next action. Return the requested JSON fields.")
        if arm == "masked":
            prompt += " Choose only from the actions allowed in this state: " + ", ".join(row["allowed"]) + "."
        return prompt
    if arm == "masked":
        return f"{row['context']}\n\n{row['instruction']}"
    obs = row["observation"]
    return (f"It is {obs['current_time']}. I am at {obs['location']}, travelling at "
            f"{obs['current_speed']} km/h, with battery {obs['soc']:.1%} and charging power "
            f"{obs['charging_power_kw']} kW. Traffic is {obs['traffic_status']}. "
            f"{obs['upcoming_schedule_text'] or ''} The current market and charging context "
            f"is {obs['grid_status_intuition']}. As the driver, decide what to do next.")


async def run(contexts_file, output, limit, seeds, json_response, common_action_contract=False,
              max_output_tokens=512, explicit_mental_states=False, shared_context=False):
    from config import CONFIG
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server

    profile = ensure_local_server()
    capture = json.loads(contexts_file.read_text(encoding="utf-8"))
    observed = capture["contexts"]
    contexts = select_contexts(observed, limit)
    if not contexts:
        raise ValueError("No contexts selected")
    system = "You are an EV driver in a microscopic simulation."
    shared_contract = common_action_contract or explicit_mental_states or shared_context
    if shared_contract:
        commands = ", ".join(capture.get("action_vocabulary") or
                             sorted({command for row in observed for command in row["allowed"]}))
        system += (" Use the simulator fields decision, target_station_id, mental_state, thought_process "
                   "and reasoning_summary. The full simulator action vocabulary is " + commands + ". "
                   "Use the charging station identifier for target_station_id when choosing a station. "
                   "Otherwise leave it null.")
    if explicit_mental_states or shared_context:
        from src.agent.planner import ActionOutput

        states = ActionOutput.model_json_schema()["properties"]["mental_state"]["enum"]
        system += " Write mental_state as exactly one of these values: " + ", ".join(states) + "."
    output.mkdir(parents=True, exist_ok=True)
    sampling = sampling_parameters() | {"max_tokens": max_output_tokens}
    spec = dict(context_sha256=hashlib.sha256(contexts_file.read_bytes()).hexdigest(), limit=limit,
                seeds=seeds, profile=profile, temperature=CONFIG.llm.deepseek_temperature,
                structured_decoding=json_response, sampling=sampling,
                validation="runtime_action_constraints")
    if shared_contract:
        spec["common_action_contract"] = system
    if shared_context:
        spec["shared_context"] = True
    stamp = output / "spec.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != spec:
        raise ValueError("Use a new directory for changed Table 6 inputs or model settings")
    stamp.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    file = output / "replies.jsonl"
    rows = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []
    done = {(row["seed"], row["context"], row["prompt"]) for row in rows}
    expected = {(seed, row["index"], arm) for seed in seeds for row in contexts for arm in ("raw", "masked")}
    if len(expected) != 2 * len(contexts) * len(seeds) or len(done) != len(rows) or not done <= expected:
        raise ValueError("Table 6 replies must match unique context, seed, and prompt combinations")
    reevaluate(rows, {row["index"]: row for row in contexts})
    gate = asyncio.Semaphore(min(CONFIG.simulation.max_api_concurrency, profile["server_slots"]))
    started = time.perf_counter()
    async with make_async_client() as client:
        with file.open("a", encoding="utf-8", buffering=1) as log:
            async def infer(row, seed, arm):
                if (seed, row["index"], arm) in done:
                    return
                async with gate:
                    prompt = probe_prompt(row, arm, shared_context)
                    seed_int = (seed * 65537 + row["index"]) % (2 ** 31 - 1)
                    reply = await client.chat.completions.create(
                        model=CONFIG.local_llm.model_name,
                        messages=[{"role": "system", "content": system},
                                  {"role": "user", "content": prompt}],
                        response_format={"type": "json_object"} if json_response else None,
                        temperature=CONFIG.llm.deepseek_temperature, seed=seed_int, **sampling)
                    choice = reply.choices[0]
                    content = choice.message.content or ""
                    record = dict(seed=seed, context=row["index"], state=row["state"], prompt=arm,
                                  content=content, finish_reason=choice.finish_reason,
                                  usage=reply.usage.model_dump() if reply.usage else None,
                                  **evaluate(content, row))
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    rows.append(record)

            await asyncio.gather(*(infer(row, seed, arm) for seed in seeds for row in contexts
                                   for arm in ("raw", "masked")))
    if len(rows) != len(expected):
        raise ValueError("Incomplete Table 6 comparison")
    summary = summarize_experiment(rows, contexts, seeds)
    summary["available_contexts"] = len(observed)
    summary["seconds"] = time.perf_counter() - started
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("collect")
    capture.add_argument("--from", type=Path, required=True, dest="trace",
                         help="Recorded run directory or its run_manifest.json")
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--verified-prefix", action="store_true", help="Validate a finalized interrupted capture offline")
    capture.add_argument("--capture-system", action="store_true", help="Include the simulator persona prompt")
    capture.add_argument("--before-time", type=day_time.fromisoformat, metavar="HH:MM",
                         help="Collect decision contexts before a local clock time during a single day")
    probe = commands.add_parser("run")
    probe.add_argument("--contexts", type=Path, required=True)
    probe.add_argument("--output", type=Path, required=True)
    probe.add_argument("--limit", type=int, default=24)
    probe.add_argument("--seeds", type=int, nargs="+", default=[42])
    probe.add_argument("--json-response", action="store_true",
                       help="Use the simulator's JSON response envelope as a separate control")
    probe.add_argument("--common-action-contract", action="store_true",
                       help="Give both prompt arms the same full simulator action vocabulary and response fields")
    probe.add_argument("--explicit-mental-states", action="store_true",
                       help="Also provide the simulator's cognitive-state enumeration to both prompt arms")
    probe.add_argument("--shared-context", action="store_true",
                       help="Use identical observation and response fields, varying only the allowed-action list")
    probe.add_argument("--max-output-tokens", type=int, default=512,
                       help="Use the same response budget in both prompt arms")
    score = commands.add_parser("rescore", help="Recompute metrics from complete replies without new inference")
    score.add_argument("--contexts", type=Path, required=True)
    score.add_argument("--capture", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "collect":
        trace = args.trace.parent if args.trace.name == "run_manifest.json" and args.trace.is_file() else args.trace
        manifest = json.loads((trace / "run_manifest.json").read_text(encoding="utf-8"))
        seed = str(manifest["runtime"]["seed"])
        if os.environ.get("PYTHONHASHSEED") != seed:
            # Python fixes its hash seed at interpreter startup.
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                env=os.environ | {"PYTHONHASHSEED": seed},
            )
            raise SystemExit(completed.returncode)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        collect(trace, args.output, args.verified_prefix, args.capture_system, before_time=args.before_time)
    elif args.command == "rescore":
        rescore(args.contexts, args.capture, args.output)
    else:
        if min(args.limit, args.max_output_tokens) < 1 or len(set(args.seeds)) != len(args.seeds):
            parser.error("Use positive context and output limits and distinct seeds")
        asyncio.run(run(args.contexts, args.output, args.limit, args.seeds, args.json_response,
                        args.common_action_contract, args.max_output_tokens, args.explicit_mental_states,
                        args.shared_context))


if __name__ == "__main__":
    main()
