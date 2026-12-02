"""Audit the original 7B workdays from their archived replies and planner checks."""
import argparse
import ast
from collections import Counter, defaultdict, deque
import csv
from datetime import date, datetime, time
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock

from run_day import CASE_ROOT, HERE, LEASE, SEEDS, SOURCE


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def from_archived_ledgers(manifest):
    """Use the original run's feasibility flags where they determine the outcome."""
    day = json.loads(manifest.read_text(encoding="utf-8"))
    scientific = day["scientific_settings"]
    ablation = scientific["ablation"]
    if (day["status"] != "completed" or day["completed_steps"] != 1440 or day["reused_replies"]
            or not ablation["enforce_action_constraints"] or ablation["disable_fsm_intercept"]
            or ablation["disable_pydantic_validation"]):
        raise ValueError(f"No original constrained workday at {manifest}")
    for file in ("src/agent/planner.py", "src/utils/logger.py"):
        key = str(Path(file))
        if day["source_sha256"][key] != digest(SOURCE / file):
            raise ValueError(f"Planner or usage-logger source differs at {manifest}")
    tree = ast.parse((SOURCE / "src/agent/planner.py").read_text(encoding="utf-8"))
    planner, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Planner")
    target_actions, = (ast.literal_eval(node.value) for node in planner.body if isinstance(node, ast.Assign)
                       and any(isinstance(key, ast.Name) and key.id == "NEED_TARGET_DECISIONS" for key in node.targets))

    receipts_path = manifest.parent / "api_replies.jsonl"
    usage_path = manifest.parent / "llm_usage.csv"
    matches = defaultdict(list)
    with receipts_path.open(encoding="utf-8") as stream:
        for line in stream:
            reply = json.loads(line)
            tokens = reply["usage"]
            # Reproduce the historical logger's exact whitespace and truncation rule.
            preview = (reply["content"] or "").replace("\n", " ").replace("\r", " ")[:500]
            matches[reply["agent_id"], tokens["prompt_tokens"], tokens["completion_tokens"], preview].append(reply)
    with usage_path.open(encoding="utf-8-sig", newline="") as stream:
        usage = list(csv.DictReader(stream))
    usage_keys = [(r["Agent_ID"], int(r["Prompt_Tokens"]), int(r["Completion_Tokens"]), r["Raw_JSON"]) for r in usage]
    if Counter(usage_keys) != Counter({key: len(rows) for key, rows in matches.items()}):
        raise ValueError(f"Archived usage and reply ledgers differ at {manifest}")
    when = date.fromisoformat(scientific["simulation"]["base_date"])
    actions = []
    target_count = 0
    for row, key in zip(usage, usage_keys, strict=True):
        if row["Call_Type"] != "decision":
            continue
        reply, = matches[key]
        try:
            raw = json.loads(reply["content"])
        except (json.JSONDecodeError, TypeError):
            raw = None
        if not isinstance(raw, dict):
            raw = None
        raw_decision = raw.get("decision") if raw is not None else None
        if (row["Raw_Decision"] != (str(raw_decision) if raw_decision is not None else "")
                or row["Day"] != "1" or not row["Validated_Decision"]):
            raise ValueError(f"Invalid decision receipt or status at {manifest}")
        if raw_decision in target_actions:
            target_count += 1
            # The original flag subsumes the invalid-station check before repairs.
            # A nonzero flag could indicate any feasibility error, requiring context replay.
            if row["Is_Illegal"] != "0":
                raise ValueError(f"Station decision requires the original observation at {manifest}")
        # In the verified source all forwarded actions pass enforce_action_feasibility.
        final = row["Validated_Decision"]
        if final != "ERROR" and row["FSM_Intercepted"] != "0":
            raise ValueError(f"A forwarded action has an unexpected FSM state at {manifest}")
        actions.append(dict(agent=row["Agent_ID"], time=datetime.combine(when, time.fromisoformat(row["Time"])).isoformat(),
                            prompt_sha256=reply["prompt_sha256"], malformed=raw is None, invalid_station=False,
                            issued=final != "ERROR", final_decision=final, final_errors=[]))
    if not actions or len(usage) != day["recorded_replies"]:
        raise ValueError(f"Incomplete reply/decision coverage at {manifest}")
    details = {"mode": "Original reply bodies matched one-to-one to live decision logs and recorded guard outcomes",
               "manifest": str(manifest), "manifest_sha256": digest(manifest),
               "api_replies_sha256": digest(receipts_path), "llm_usage_sha256": digest(usage_path),
               "decision_replies": len(actions), "raw_station_actions_verified": target_count}
    return actions, details


def verify_archives(seeds):
    for seed in seeds:
        manifest, = (CASE_ROOT / "runs" / f"seed{seed}").glob("attempt_*/results/*/run_manifest.json")
        directory = HERE / "cross_model" / "reference_audit" / f"seed{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        outfile = directory / "action_validity.jsonl"
        actions, details = from_archived_ledgers(manifest)
        if outfile.is_file():
            archived = [json.loads(line) for line in outfile.read_text(encoding="utf-8").splitlines()]
            if Counter(json.dumps(row, sort_keys=True) for row in actions) != Counter(
                    json.dumps(row, sort_keys=True) for row in archived):
                raise ValueError(f"Direct log reconstruction and observation audit differ for seed {seed}")
            print(f"{seed}: live ledgers agree with the saved audit for all {len(actions)} decisions", flush=True)
            continue
        provenance = directory / "provenance.json"
        provenance.write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        temporary = outfile.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in actions), encoding="utf-8")
        temporary.replace(outfile)
        print(f"{seed}: {len(actions)} decisions and {details['raw_station_actions_verified']} station decisions verified", flush=True)


def audit(seed, contexts, trace, outfile):
    sys.path.insert(0, str(SOURCE))
    from pydantic import ValidationError
    from src.agent.planner import ActionOutput, Planner, parse_action_object
    from src.common import EnvironmentObservation
    from src.utils.run_record import prompt_digest

    original = json.loads((trace / "run_manifest.json").read_text(encoding="utf-8"))
    data = json.loads(contexts.read_text(encoding="utf-8"))
    if Path(data["trace"]).resolve() != trace.resolve():
        raise ValueError("Decision context source and reply run differ")
    receipts = defaultdict(deque)
    for line in (trace / "api_replies.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        receipts[r["agent_id"], r["prompt_sha256"]].append(r)
    scored = []
    for c in data["contexts"]:
        obs = EnvironmentObservation.model_validate(c["observation"])
        allowed = c["allowed"]
        prompt = prompt_digest(c["system_prompt"], c["context"] + "\n\n" + c["instruction"])
        receipt = receipts[c["agent"], prompt].popleft()
        raw = parse_action_object(receipt["content"])
        raw_station_error = raw is not None and "invalid_station" in Planner.action_feasibility_errors(raw, allowed, obs)
        try:
            action = ActionOutput.parse_response(receipt["content"], allow_repairs=True).model_dump()
            final = Planner.enforce_action_feasibility(action, allowed, obs)
        except ValidationError:
            final = {"decision": "ERROR"}
        issued = final["decision"] != "ERROR"
        scored.append(dict(agent=c["agent"], time=obs.current_time.isoformat(), prompt_sha256=prompt,
                           malformed=raw is None, invalid_station=raw_station_error, issued=issued,
                           final_decision=final["decision"],
                           final_errors=sorted(Planner.action_feasibility_errors(final, allowed, obs)) if issued else []))
    with (trace / "llm_usage.csv").open(encoding="utf-8-sig", newline="") as stream:
        usage = Counter((r["Agent_ID"], r["Time"], r["Validated_Decision"]) for r in csv.DictReader(stream)
                        if r["Call_Type"] == "decision")
    if (len(scored) != len(data["contexts"]) or
            usage != Counter((x["agent"], x["time"][11:16], x["final_decision"]) for x in scored)):
        raise ValueError("The reconstructed actions do not reproduce the archived run")
    if original["scientific_settings"]["agent"]["survival_buffer"] != .02:
        raise ValueError("Station reachability must be audited with the nominal reserve")
    tmp = outfile.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in scored), encoding="utf-8")
    tmp.replace(outfile)
    print(f"{seed}: {len(scored)} archived decision objects authenticated", flush=True)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--archived-ledgers", action="store_true", help="Audit the completed days without replaying them")
    p.add_argument("--score-only", nargs=4, metavar=("SEED", "CONTEXTS", "TRACE", "OUT"))
    args = p.parse_args()
    if args.score_only:
        seed, contexts, trace, outfile = args.score_only
        audit(int(seed), Path(contexts), Path(trace), Path(outfile))
        return
    if args.archived_ledgers:
        verify_archives(args.seeds)
        return
    for seed in args.seeds:
        manifest, = (CASE_ROOT / "runs" / f"seed{seed}").glob("attempt_*/results/*/run_manifest.json")
        trace = manifest.parent
        directory = HERE / "cross_model" / "reference_audit" / f"seed{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        outfile = directory / "action_validity.jsonl"
        with FileLock(str(LEASE)):
            if outfile.is_file():
                continue
            if seed == 42:
                contexts = CASE_ROOT / "table6_seed42/dual_replay_completed/contexts.json"
            else:
                successful = sorted(directory.glob("capture_*/contexts.json"))
                if successful:
                    contexts = successful[-1]
                else:
                    # Use a new directory if a previous collector stopped before saving its capture.
                    previous = list(directory.glob("capture_*"))
                    subdir = directory / f"capture_{len(previous)+1}"
                    contexts = subdir / "contexts.json"
                    subdir.mkdir()
                    command = [sys.executable, "-u", str(SOURCE / "scripts/paper_action_validity.py"), "collect",
                               "--from", str(trace), "--output", str(contexts), "--capture-system"]
                    env = os.environ | {"PYTHONHASHSEED": str(seed), "PYTHONIOENCODING": "utf-8",
                                        "SUMO_HOME": str(SOURCE / ".venv/Lib/site-packages/sumo")}
                    with (subdir / "collect.log").open("xb") as log:
                        subprocess.run(command, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            command = [sys.executable, "-u", str(Path(__file__)), "--score-only", str(seed),
                       str(contexts), str(trace), str(outfile)]
            subprocess.run(command, cwd=SOURCE, check=True)
            receipt = {"contexts": str(contexts), "contexts_sha256": hashlib.sha256(contexts.read_bytes()).hexdigest(),
                       "manifest": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
            (directory / "provenance.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
