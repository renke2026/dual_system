"""Evaluate the interpretation of operating notices with a fixed SC-MNL selector."""

import argparse
import asyncio
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter

import numpy as np

from branch_replay import (
    METRICS, REGIMES, SEED, digest, load_runtime, read_json, score_mnl, write_json,
)

LABELS = {"routine": "NORMAL", "known_limit": "FIXED_40", "uncertain_limit": "UNCERTAIN_20_40_60"}
TRUTH = {notice_state: regime for regime, notice_state in LABELS.items()}
FORMATS = ("standard", "compound")


def bulletin(case, regime, format_name):
    site = case["origin_station"]
    variant = (case["case_id"] - 1) % 3
    if format_name == "standard":
        return {
            "routine": f"Dispatch update for {site}. The half-power limit was cancelled effective immediately.",
            "known_limit": f"Dispatch update for {site}. Half power now. Restoration in 40 minutes.",
            "uncertain_limit": f"Dispatch update for {site}. Half power now. Restoration in 20, 40, or 60 minutes.",
        }[regime]
    clock = datetime.fromisoformat(case["snapshot"])
    scheduled = (clock + timedelta(minutes=40)).strftime("%H:%M:%S")
    return {
        "routine": (
            f"The earlier shift note proposed cutting {site} to half power for 40 minutes. "
            f"The operator has cleared the feeder before the cut took effect. {site} stays at its reference rating.",
            f"Correction: the limit on {site} was cancelled effective immediately. The crew's 40-minute "
            "inspection booking is still in the calendar and does not constrain charging.",
            f"The work order on {site} mentioned 20, 40, and 60 minute checks. Those were contingency "
            "choices. Dispatch released the restriction for this station before the session began.",
        ),
        "known_limit": (
            f"Crew assigned to {site}: retain half power only until {scheduled}. The former 20- and "
            "60-minute contingencies are withdrawn. The station returns to its reference rating at that clock time.",
            f"Correction: at {site}, the earlier variable recovery estimate has now been superseded. "
            "While technicians work, remain at half power. Restoration in 40 minutes.",
            f"Do not follow the earlier note saying {site} could keep its reference output. "
            "Dispatch now authorizes half output for forty minutes from this notice, then the prior limit resumes.",
        ),
        "uncertain_limit": (
            f"The 40-minute entry in the schedule for {site} is a planning estimate, not a firm clearance. "
            "Keep the cap at half the usual power. First test passes: restore in 20 minutes. "
            "If a second check is needed: 40 minutes. If it needs a full restart: 60 minutes. "
            "Treat all three recovery outcomes as equally likely.",
            f"Correction: the exact restoration estimate for {site} is no longer confirmed. "
            "Half power remains the active limit. Restoration in 20, 40, or 60 minutes.",
            f"The feeder supporting {site} cannot guarantee the original 40-minute deadline. "
            "The derating remains fifty percent. Earliest return is twenty minutes and the latest "
            "is one hour. Forty minutes is the middle case. Use equal probabilities for the three cases.",
        ),
    }[regime][variant]


def structured_rule(text, now):
    """Parse documented status, duration lists, and absolute restoration time."""
    if re.search(r"\blimit(?: on CS\d+)? (?:was |is )?cancelled effective immediately\b", text, re.I):
        return "NORMAL"
    durations = re.findall(r"\brestoration in ([\d, ]+(?:or \d+)?)[ ]*minutes\b", text, re.I)
    if len(durations) == 1:
        values = tuple(int(value) for value in re.findall(r"\d+", durations[0]))
        if values == (40,):
            return "FIXED_40"
        if values == (20, 40, 60):
            return "UNCERTAIN_20_40_60"
    absolute = re.search(r"\bhalf power only until (\d\d:\d\d:\d\d)\b", text, re.I)
    if absolute:
        event = datetime.fromisoformat(now)
        hour, minute, second = map(int, absolute[1].split(":"))
        if hour < 24 and minute < 60 and second < 60:
            recovery = event.replace(hour=hour, minute=minute, second=second)
            if (recovery - event).total_seconds() % 86400 == 2400:
                return "FIXED_40"
    return None


def plans_for(case):
    plans = dict(case["plans"])
    # On ambiguity the station remains restricted for the longest notified horizon.
    plans["conservative"] = [
        plan | {"forecast": plan["branches"][-1]} for plan in plans["uncertain_limit"]
    ]
    return plans


def choices_for(case, weights):
    return {regime: score_mnl(case, plans, weights)[1] for regime, plans in plans_for(case).items()}


def freeze(output, source):
    protocol = read_json(source / "protocol.json")
    if protocol["contexts_sha256"] != digest(source / "contexts.json"):
        raise ValueError("The notices require the frozen physical cases")
    cases = read_json(source / "contexts.json")
    rows = []
    for case in cases:
        choices = choices_for(case, protocol["mnl"])
        action_sensitive = len(set(choices.values())) > 1
        for regime in REGIMES:
            for format_name in FORMATS:
                text = bulletin(case, regime, format_name)
                label = structured_rule(text, case["snapshot"])
                rows.append({
                    "notice_id": len(rows) + 1, "case_id": case["case_id"],
                    "regime": regime, "format": format_name, "station": case["origin_station"],
                    "snapshot": case["snapshot"], "bulletin": text, "rule": label, "truth": LABELS[regime],
                    "selective": label is None and action_sensitive,
                    "action_sensitive": action_sensitive, "choices": choices,
                })
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "notices.json", rows)
    settings = {
        "test": "Same facts as the structured replay, delivered in standard and compound operator-style notices",
        "synthetic_notices": True, "source": str(source), "physical_contexts_sha256": protocol["contexts_sha256"],
        "schema": LABELS, "model": protocol["model"], "case_count": len(cases),
        "notice_sha256": digest(output / "notices.json"),
        "implementation_sha256": digest(Path(__file__)),
        "fallback": "Half-power restriction persists for 60 minutes",
        "selective_trigger": "The parser abstains and a plausible notice interpretation would change the modal choice",
    }
    write_json(output / "protocol.json", settings)
    print(json.dumps({ "notices": len(rows), "model_needed_by_rule": sum(row["selective"] for row in rows),
                     "rule_correct": {f: sum(x["rule"] == x["truth"] for x in rows if x["format"] == f)
                                      for f in FORMATS}}, indent=2), flush=True)


def messages(row):
    system = (
        "Extract the currently operative fast-charger power instruction from an operations bulletin. "
        "Use the latest dispatch instruction, distinguish a precaution or withdrawn forecast from an "
        "active limit, and use seconds when comparing clock times. The operating station's reference power "
        "needs no restriction. Use NORMAL when the restriction does not apply. Use FIXED_40 for an active "
        "half-power restriction with a confirmed 40-minute recovery. Use UNCERTAIN_20_40_60 for the "
        "three equally likely recovery outcomes at 20, 40 and 60 minutes. Return the status as JSON."
    )
    user = (f"Snapshot clock {row['snapshot'][11:19]}; target station {row['station']}. "
            f"Grid operator bulletin: {row['bulletin']}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def infer(output, rows, protocol):
    from config import CONFIG
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server

    profile = ensure_local_server()
    if profile != protocol["model"]:
        raise ValueError("The model differs from the structured replay")
    sampling = sampling_parameters(max_tokens=32)
    schema = {"type": "object", "properties": {"status": {"type": "string", "enum": list(TRUTH)}},
              "required": ["status"], "additionalProperties": False}
    gate = asyncio.Semaphore(profile["server_slots"])
    reply_file = output / "replies.jsonl"
    existing = [json.loads(line) for line in reply_file.read_text(encoding="utf-8").splitlines()] if reply_file.exists() else []
    done = {row["notice_id"] for row in existing}
    if len(done) != len(existing) or not done <= {row["notice_id"] for row in rows}:
        raise ValueError("The reply ledger is inconsistent with the notice bank")
    started = perf_counter()
    print(f"Local Qwen: {len(rows) - len(done)} new notice interpretations", flush=True)
    async with make_async_client() as client:
        with reply_file.open("a", encoding="utf-8", buffering=1) as stream:
            async def interpret(row):
                notice = row["notice_id"]
                if notice in done:
                    return
                async with gate:
                    before = perf_counter()
                    response = await client.chat.completions.create(
                        model=profile["model"], messages=messages(row), seed=SEED * 65537 + notice,
                        temperature=CONFIG.llm.deepseek_temperature, **sampling,
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "operating_notice", "strict": True, "schema": schema,
                        }},
                    )
                    seconds = perf_counter() - before
                    reply, = response.choices
                    try:
                        label = json.loads(reply.message.content)["status"] if reply.finish_reason == "stop" else None
                    except (ValueError, TypeError, KeyError):
                        label = None
                    if response.usage is None:
                        raise ValueError("No usage for a benchmark call")
                    stream.write(json.dumps({
                        "notice_id": notice, "status": label if isinstance(label, str) and label in TRUTH else None,
                        "reply": reply.message.content, "latency_s": seconds, "model": response.model,
                        "usage": response.usage.model_dump(), "finish_reason": reply.finish_reason,
                    }) + "\n")
                    done.add(notice)
                    if len(done) % 60 == 0 or len(done) == len(rows):
                        print(f"Collected {len(done)}/{len(rows)} normalized notices", flush=True)

            await asyncio.gather(*(interpret(row) for row in rows))
    if len(done) != len(rows):
        raise ValueError("Notice evaluation did not finish")
    write_json(output / "run_status.json", {
        "new_calls": len(rows) - len(existing), "total": len(rows),
        "wall_s_last_launch": perf_counter() - started, "model": profile,
    })


def score(output, rows, protocol):
    source = Path(protocol["source"])
    if digest(source / "contexts.json") != protocol["physical_contexts_sha256"]:
        raise ValueError("The underlying physical cases changed")
    cases = {case["case_id"]: case for case in read_json(source / "contexts.json")}
    replies = [json.loads(line) for line in (output / "replies.jsonl").read_text(encoding="utf-8").splitlines()]
    indexed = {row["notice_id"]: row for row in replies}
    if len(replies) != len(rows) or set(indexed) != {row["notice_id"] for row in rows}:
        raise ValueError("Expected one reply for every notice")
    results = []
    for row in rows:
        case = cases[row["case_id"]]
        llm = indexed[row["notice_id"]]
        if (llm["model"] != protocol["model"]["model"]
                or llm["usage"]["total_tokens"] != llm["usage"]["prompt_tokens"] + llm["usage"]["completion_tokens"]
                or llm["latency_s"] <= 0 or not math.isfinite(llm["latency_s"])):
            raise ValueError("Invalid model or usage receipt")
        labels = {
            "typed": row["truth"], "rule": row["rule"], "qwen": llm["status"],
            "selective": llm["status"] if row["selective"] else row["rule"],
        }
        decision = {key: row["choices"][TRUTH[label] if label is not None else "conservative"]
                    for key, label in labels.items()}
        actual = case["plans"][row["regime"]]
        results.append(row | {
            "parsed": labels, "chosen": {key: actual[index]["station"] for key, index in decision.items()},
            "physical": {key: actual[index]["forecast"] for key, index in decision.items()},
            "latency_s": llm["latency_s"], "tokens": llm["usage"]["total_tokens"],
        })
    summary = {}
    for format_name in FORMATS:
        group = [row for row in results if row["format"] == format_name]
        summary[format_name] = {
            "notices": len(group),
            "action_sensitive": sum(row["action_sensitive"] for row in group),
            "selective_calls": sum(row["selective"] for row in group),
            "median_request_s": median(row["latency_s"] for row in group),
            "policy": {policy: {
                "correct_notice_fields": sum(row["parsed"][policy] == row["truth"] for row in group),
                "interpreted_notices": sum(row["parsed"][policy] is not None for row in group),
                "matches_typed_action": sum(row["chosen"][policy] == row["chosen"]["typed"] for row in group),
                **{measure: mean(row["physical"][policy][measure] for row in group) for measure in METRICS},
            } for policy in ("typed", "rule", "qwen", "selective")},
        }
        # Resample vehicles, keeping all three notice truths paired inside each vehicle.
        by_vehicle = [[row for row in group if row["case_id"] == key] for key in cases]
        delta = np.array([
            [mean(row["physical"]["selective"][measure] - row["physical"]["rule"][measure] for row in subset)
             for measure in METRICS] for subset in by_vehicle
        ])
        draws = delta[np.random.default_rng(5155).integers(0, len(cases), size=(10000, len(cases)))].mean(axis=1)
        summary[format_name]["selective_minus_rule_ci95"] = {
            measure: np.quantile(draws[:, i], (0.025, 0.975)).tolist() for i, measure in enumerate(METRICS)
        }
    called = [row for row in results if row["selective"]]
    data = {
        "formats": summary, "common_vehicle_n": len(cases), "calls": len(replies),
        "selective_request_latency_median_s": median(row["latency_s"] for row in called) if called else None,
        "selective_tokens": sum(row["tokens"] for row in called),
        "total_tokens": sum(row["tokens"] for row in results),
        "selective_changed_action": sum(row["chosen"]["selective"] != row["chosen"]["rule"] for row in called),
        "replies_sha256": digest(output / "replies.jsonl"),
        "rows": results,
    }
    write_json(output / "summary.json", data)
    print(json.dumps({k: v for k, v in data.items() if k != "rows"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "infer", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "matched_stations")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.phase == "prepare":
        freeze(output, args.source.resolve())
        return
    protocol = read_json(output / "protocol.json")
    if (digest(output / "notices.json") != protocol["notice_sha256"]
            or digest(Path(__file__)) != protocol["implementation_sha256"]):
        raise ValueError("The notices or their implementation changed")
    rows = read_json(output / "notices.json")
    if args.phase == "infer":
        load_runtime(protocol["model"])
        asyncio.run(infer(output, rows, protocol))
    else:
        score(output, rows, protocol)


if __name__ == "__main__":
    main()
