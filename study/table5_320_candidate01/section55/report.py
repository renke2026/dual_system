"""Verify and summarize the paired station-choice replay."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np

from branch_replay import METRICS, REGIMES, digest, read_json, score_mnl, write_json

NAMES = {
    "routine": "Reference operation",
    "known_limit": "Known restoration",
    "uncertain_limit": "Uncertain restoration",
}


def cost_deadline_conflict(plans):
    # Compare expected fees at billing precision.
    cheapest = min(plans, key=lambda plan: (round(plan["forecast"]["cost_cny"], 2), plan["forecast"]["late"]))
    return cheapest["forecast"]["late"] > min(plan["forecast"]["late"] for plan in plans)


def differences(rows, baseline, other="qwen"):
    delta = np.array([[row[other][metric] - row[baseline][metric] for metric in METRICS] for row in rows])
    indices = np.random.default_rng(5155).integers(0, len(delta), size=(10000, len(delta)))
    bounds = np.quantile(np.mean(delta[indices], axis=1), (0.025, 0.975), axis=0)
    return dict(zip(METRICS, (
        {"mean": float(value), "ci95": [float(lo), float(hi)]}
        for value, lo, hi in zip(np.mean(delta, axis=0), bounds[0], bounds[1])
    )))


def evaluate(folder):
    context_file = folder / "contexts.json"
    protocol = read_json(folder / "protocol.json")
    spec = read_json(folder / "inference_spec.json")
    status = read_json(folder / "run_status.json")
    source = Path(protocol["reference_manifest"])
    if digest(source) != protocol["reference_manifest_sha256"]:
        raise ValueError("The rule-based source run has changed")
    if digest(context_file) != protocol["contexts_sha256"] or spec["contexts_sha256"] != protocol["contexts_sha256"]:
        raise ValueError("The context bank is different")
    if spec["model"] != status["model"] or spec["model"] != protocol["model"]:
        raise ValueError("The inference profile changed")
    contexts = read_json(context_file)
    ledger = folder / "replies.jsonl"
    replies = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    index = {(row["case_id"], row["regime"]): row for row in replies}
    expected = {(case["case_id"], regime) for case in contexts for regime in REGIMES}
    if len(replies) != spec["calls"] or len(index) != len(replies) or set(index) != expected:
        raise ValueError("Each frozen case must have one reply in every regime")

    by_regime = {}
    cases = []
    for regime in REGIMES:
        rows = []
        for case in contexts:
            options = case["plans"][regime]
            key = (case["case_id"], regime)
            reply = index[key]
            options_by_id = {option["station"]: option for option in options}
            if (reply["station"] not in options_by_id or reply["model"] != spec["model"]["model"]
                    or reply["prompt_sha256"] != spec["prompt_sha256"][f"{key[0]}/{key[1]}"]):
                raise ValueError("Invalid station, model, or prompt")
            if reply["usage"]["prompt_tokens"] + reply["usage"]["completion_tokens"] != reply["usage"]["total_tokens"]:
                raise ValueError("Incomplete token accounting")
            if not all(
                math.isclose(branch["destination_soc"], case["terminal_soc"], abs_tol=1e-8)
                and branch["arrival_soc"] >= -1e-9 and branch["charge_target_soc"] <= 1.0
                for option in options for branch in option["branches"]
            ):
                raise ValueError("A candidate failed energy feasibility")
            future = [option["forecast"] for option in options]
            started = perf_counter()
            p, mode = score_mnl(case, options, protocol["mnl"])
            model_s = perf_counter() - started
            expected_metrics = {metric: sum(weight * track[metric] for weight, track in zip(p, future))
                                for metric in METRICS}
            chosen = options_by_id[reply["station"]]["forecast"]
            eligible = cost_deadline_conflict(options)
            rows.append({
                "case_id": case["case_id"], "regime": regime, "role": case["role"],
                "mnl": expected_metrics, "mnl_modal": future[mode], "qwen": chosen,
                "selective": chosen if eligible else expected_metrics,
                "price_deadline_conflict": eligible, "qwen_station": reply["station"],
                "modal_station": options[mode]["station"],
                "station_probabilities": dict(zip(options_by_id, p)), "fallback": reply["fallback"],
                "latency_s": reply["latency_s"], "mnl_compute_s": model_s,
                "input_tokens": reply["usage"]["prompt_tokens"],
                "output_tokens": reply["usage"]["completion_tokens"],
                "priority_eta_risk_span": max(option["forecast"]["late"] for option in options)
                    - min(option["forecast"]["late"] for option in options),
            })
        cases.extend(rows)
        policy_metrics = {
            policy: {metric: mean(row[policy][metric] for row in rows) for metric in METRICS}
            for policy in ("mnl", "mnl_modal", "qwen", "selective")
        }
        by_regime[regime] = {
            "vehicles": len(rows), "policy_metrics": policy_metrics, "delta_qwen": differences(rows, "mnl"),
            "delta_qwen_modal": differences(rows, "mnl_modal"),
            "delta_selective": differences(rows, "mnl", "selective"),
            "conflicting_cases": sum(row["price_deadline_conflict"] for row in rows),
            "deadline_sensitive_cases": sum(row["priority_eta_risk_span"] > 1e-10 for row in rows),
            "same_modal_station": sum(row["qwen_station"] == row["modal_station"] for row in rows),
            "qwen_fallback": sum(row["fallback"] for row in rows),
            "qwen_latency_median_s": median(row["latency_s"] for row in rows),
            "qwen_mean_input_tokens": mean(row["input_tokens"] for row in rows),
            "qwen_mean_output_tokens": mean(row["output_tokens"] for row in rows),
        }
    result = {
        "vehicles": len(contexts), "roles": dict(Counter(case["role"] for case in contexts)),
        "regimes": by_regime,
        "local_inference": {
            "calls": len(replies), "batch_wall_s": status["wall_s_last_launch"] if
                status["calls"] == status["new_calls_in_last_launch"] else None,
            "median_request_latency_s": median(row["latency_s"] for row in cases),
            "p95_request_latency_s": float(np.quantile([row["latency_s"] for row in cases], 0.95)),
            "total_input_tokens": sum(row["input_tokens"] for row in cases),
            "total_output_tokens": sum(row["output_tokens"] for row in cases),
            "fallbacks": sum(row["fallback"] for row in cases),
        },
        "protocol": protocol,
        "reply_sha256": digest(ledger),
        "cases": cases,
    }
    write_json(folder / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("protocol", "cases")}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    evaluate(args.folder.resolve())


if __name__ == "__main__":
    main()
