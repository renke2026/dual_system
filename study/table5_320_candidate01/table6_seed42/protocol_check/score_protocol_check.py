"""Separate received JSON/field defects, action feasibility, and layer interventions."""

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from collections import Counter

from run_protocol_check import ARMS, CONTEXTS_FILE, EXTENSION_ARM, ORIGINAL, OUTPUT, SOURCE, read_records, write_json


FIELDS = ("invalid_json", "invalid_schema", "unknown_action", "invalid_station", "infeasible_action")
STRUCTURAL = frozenset({"invalid_json", "invalid_schema"})


def has_schema_error(payload, action_output):
    from pydantic import ValidationError

    try:
        action_output.model_validate(payload, strict=True)
    except ValidationError:
        return True
    # The action contract declares fractional SoC. The runtime also accepts percentages.
    soc = payload.get("target_soc")
    return soc is not None and (type(soc) not in (int, float) or not 0 <= soc <= 1)


def evaluate(text, row, vocabulary):
    from pydantic import ValidationError
    from scripts.paper_action_validity import SAFE_ACTIONS
    from src.agent.planner import ActionOutput, Planner, parse_action_object
    from src.common import EnvironmentObservation

    observation = EnvironmentObservation.model_validate(row["observation"])
    feasibility_args = (row["allowed"], observation)

    def semantics(action):
        if action is None or not isinstance(action.get("decision"), str):
            return set()
        if action["decision"] not in vocabulary:
            return {"unknown_action"}
        return Planner.action_feasibility_errors(action, *feasibility_args)

    direct = parse_action_object(text)
    candidate = direct
    raw_errors = set()
    if direct is None:
        raw_errors.add("invalid_json")
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
        if len(blocks) == 1:
            candidate = parse_action_object(blocks[0])
    if candidate is not None and has_schema_error(candidate, ActionOutput):
        raw_errors.add("invalid_schema")
    raw_errors.update(semantics(candidate))

    try:
        validated = ActionOutput.parse_response(text, allow_repairs=True).model_dump()
    except ValidationError:
        validated = None
    repaired = validated is not None and bool(raw_errors & STRUCTURAL)
    added_fields, changed_fields = [], []
    if validated is not None and candidate is not None:
        added_fields = sorted(validated.keys() - candidate.keys())
        changed_fields = sorted(key for key in validated.keys() & candidate.keys()
                                if type(validated[key]) is not type(candidate[key]) or validated[key] != candidate[key])
    after_pydantic = semantics(validated)
    filtered = validated is not None and Planner.enforce_action_feasibility(validated, *feasibility_args)["decision"] == "ERROR"
    applied = validated
    if validated is None or filtered:
        decision, state = SAFE_ACTIONS[row["state"]]
        applied = {"decision": decision, "mental_state": state}
        if Planner.action_feasibility_errors(applied, *feasibility_args):
            raise ValueError(f"Safe action unavailable in context {row['index']}")
    return dict(
        raw_errors=sorted(raw_errors), json_object_extracted=candidate is not None,
        json_envelope=direct is None and candidate is not None,
        raw_decision=candidate.get("decision") if candidate is not None else None,
        raw_station_id=candidate.get("target_station_id") if candidate is not None else None,
        pydantic_repaired=repaired, pydantic_rejected=validated is None, added_fields=added_fields,
        changed_fields=changed_fields,
        pydantic_errors=sorted(after_pydantic), fsm_intercepted=filtered,
        final_errors=sorted(semantics(applied)), direct_action_errors=sorted(semantics(direct)),
        final_decision=applied["decision"],
    )


def summarize(rows):
    return dict(
        n=len(rows), raw_errors={field: sum(field in row["raw_errors"] for row in rows) for field in FIELDS},
        raw_flawed=sum(bool(row["raw_errors"]) for row in rows),
        raw_patterns=dict(Counter("+".join(row["raw_errors"]) or "valid" for row in rows)),
        extracted=sum(row["json_object_extracted"] for row in rows),
        envelopes=sum(row["json_envelope"] for row in rows),
        pydantic_repaired=sum(row["pydantic_repaired"] for row in rows),
        repaired_envelope=sum(row["pydantic_repaired"] and row["json_envelope"] for row in rows),
        repaired_schema=sum(row["pydantic_repaired"] and "invalid_schema" in row["raw_errors"] for row in rows),
        optional_default_only=sum(bool(row["added_fields"]) and not STRUCTURAL.intersection(row["raw_errors"]) for row in rows),
        pydantic_rejected=sum(row["pydantic_rejected"] for row in rows),
        pydantic_errors={field: sum(field in row["pydantic_errors"] for row in rows) for field in FIELDS},
        after_pydantic=sum(bool(row["pydantic_errors"]) for row in rows),
        after_fsm=sum(bool(row["final_errors"]) for row in rows),
        direct_action_errors=sum(bool(row["direct_action_errors"]) for row in rows),
        fsm_intercepted=sum(row["fsm_intercepted"] for row in rows),
        finish_reasons=dict(Counter(row["finish_reason"] for row in rows)),
    )


def audit_live_day(trace, manifest, vocabulary):
    from src.agent.planner import COMPACT_ACTION_SUFFIX, parse_action_object
    from src.utils.run_record import prompt_digest

    capture_path = ORIGINAL / "dual_replay_completed/contexts.json"
    capture = json.loads(capture_path.read_bytes())
    if not trace.samefile(capture["trace"]) or manifest["status"] != "completed":
        raise ValueError("Full-day action audit requires the completed candidate trajectory")
    records = read_records(trace / "api_replies.jsonl")
    by_prompt = {(r["agent_id"], r["prompt_sha256"]): r for r in records}
    with (trace / "llm_usage.csv").open(encoding="utf-8-sig", newline="") as stream:
        recorded_actions = [r for r in csv.DictReader(stream) if r["Call_Type"] == "decision"]
    by_state_time = {(r["Agent_ID"], r["Time"]): r for r in recorded_actions}
    if len(by_prompt) != manifest["recorded_replies"] or len(by_state_time) != len(capture["contexts"]):
        raise ValueError("Full-day reply and context records must match the verified manifest")

    rows = []
    for row in capture["contexts"]:
        prompt = f"{row['context']}\n\n{row['instruction']}"
        if manifest["protocol"]["compact_replies"]:
            prompt += COMPACT_ACTION_SUFFIX
        reply = by_prompt[(row["agent"], prompt_digest(row["system_prompt"], prompt))]
        time = row["observation"]["current_time"][11:16]
        logged = by_state_time.pop((row["agent"], time))
        preview = reply["content"].replace("\n", " ").replace("\r", " ")
        if logged["Raw_JSON"] != preview[:500] or int(logged["Total_Tokens"]) != reply["usage"]["total_tokens"]:
            raise ValueError("Full reply and usage log do not match")
        outcome = evaluate(reply["content"], row, vocabulary)
        if (outcome["fsm_intercepted"] != (logged["FSM_Intercepted"] == "1") or
                (outcome["fsm_intercepted"] or outcome["pydantic_rejected"]) != (logged["Validated_Decision"] == "ERROR")):
            raise ValueError("Recomputed decisions disagree with the exact runtime guard log")
        rows.append(outcome | dict(finish_reason=None, context=row["index"], agent=row["agent"],
                                   state=row["state"], time=time, log_changed=int(logged["Pydantic_Changed"]),
                                   log_flagged=int(logged["Is_Illegal"]), truncated_preview=len(preview) > 500,
                                   preview_is_object=parse_action_object(logged["Raw_JSON"]) is not None,
                                   prompt_sha256=reply["prompt_sha256"]))
    summary = summarize(rows)
    summary.pop("finish_reasons")
    summary.update(truncated_preview=sum(r["truncated_preview"] for r in rows),
                   preview_non_object=sum(not r["preview_is_object"] for r in rows),
                   log_changed=sum(r["log_changed"] for r in rows), log_flagged=sum(r["log_flagged"] for r in rows),
                   repaired_changed_fields=dict(Counter(k for r in rows if r["pydantic_repaired"] for k in r["changed_fields"])),
                   reply_ledger=str(trace / "api_replies.jsonl"), context_ledger=str(capture_path))
    return rows, summary


def score():
    context_bytes = CONTEXTS_FILE.read_bytes()
    spec = json.loads((OUTPUT / "spec.json").read_text(encoding="utf-8"))
    if hashlib.sha256(context_bytes).hexdigest() != spec["context_sha256"]:
        raise ValueError("Context digest does not match the inference run")
    capture = json.loads(context_bytes)
    contexts = {row["index"]: row for row in capture["contexts"]}
    vocabulary = set(capture["action_vocabulary"])
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    manifest_path = Path(capture["source_manifests"]["dual_system"])
    manifest = json.loads(manifest_path.read_bytes())
    os.environ.update(DUALSYS_SEED=str(spec["seed"]), DUALSYS_CASE=manifest["runtime"]["case"])
    extension = OUTPUT / "grammar_control_extension"
    extension_spec = json.loads((extension / "spec.json").read_bytes())
    shared = ("context_sha256", "seed", "profile", "temperature", "sampling", "structured_decoding", "contract")
    if any(extension_spec[key] != spec[key] for key in shared):
        raise ValueError("The missing grammar control cell must use the same inference settings")
    rows = []
    for folder, cell_spec, cells in ((OUTPUT, spec, ARMS), (extension, extension_spec, (EXTENSION_ARM,))):
        replies = read_records(folder / "replies.jsonl")
        expected = {(idx, arm) for idx in contexts for arm in cells}
        if len(replies) != len(expected) or {(r["context"], r["arm"]) for r in replies} != expected:
            raise ValueError("Expected one recorded response per arm and context")
        for row in replies:
            idx = row["context"]
            call_seed = (spec["seed"] * 65537 + idx) % (2 ** 31 - 1)
            if (row["state"] != contexts[idx]["state"] or row["call_seed"] != call_seed
                    or row["model"] != spec["profile"]["model"]
                    or row["prompt_sha256"] != cell_spec["prompt_sha256"][f"{idx}/{row['arm']}"]):
                raise ValueError("Reply metadata does not match the recorded experiment")
            row.update(evaluate(row["content"], contexts[idx], vocabulary))
        rows.extend(replies)
    arms = {arm: summarize([row for row in rows if row["arm"] == arm]) for arm in (*ARMS, EXTENSION_ARM)}

    original_spec = json.loads((ORIGINAL / "measurement/spec.json").read_bytes())
    control = read_records(ORIGINAL / "measurement/replies.jsonl")
    if (original_spec["context_sha256"] != spec["context_sha256"] or not original_spec["structured_decoding"]
            or len(control) != 2 * len(contexts)
            or {(r["prompt"], r["context"]) for r in control} != {(arm, idx) for arm in ("masked", "raw") for idx in contexts}):
        raise ValueError("Previous JSON grammar control does not match the current contexts")
    for row in control:
        row.update(evaluate(row["content"], contexts[row["context"]], vocabulary))
    grammar_control = {arm: summarize([r for r in control if r["prompt"] == arm]) for arm in ("raw", "masked")}
    live_rows, live_day = audit_live_day(manifest_path.parent, manifest, vocabulary)

    for filename, scored in (("scored_replies.jsonl", rows), ("scored_grammar_control.jsonl", control),
                             ("scored_live_day.jsonl", live_rows)):
        with (OUTPUT / filename).open("w", encoding="utf-8") as stream:
            for row in scored:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = dict(seed=spec["seed"], scenarios=len(contexts), distinct_vehicles=len({r["agent"] for r in contexts.values()}),
                  stratum_counts=capture["stratum_counts"], new_model_calls=len(rows),
                  model=spec["profile"]["model"], context_sha256=spec["context_sha256"], arms=arms,
                  grammar_control=grammar_control, live_day_audit=live_day)
    write_json(OUTPUT / "table6_data.json", result)
    print(json.dumps({"arms": arms, "grammar_control": grammar_control, "live_day_audit": live_day}, indent=2))


if __name__ == "__main__":
    score()
