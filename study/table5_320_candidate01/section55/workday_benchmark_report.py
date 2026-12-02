"""Verify the workday benchmark, score paired choices and render Figure 6."""

import argparse
from collections import Counter
import json
from hashlib import sha256
import math
from statistics import median
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from branch_replay import digest, read_json, write_json
from compare_station_choices import WINDOWS, prompts
from score_station_choices import original_choice_check, routine_costs, scorer, summarize
from workday_benchmark import OUTPUT, REFERENCES, SEEDS


def reply_index(output, cases, protocol):
    spec = read_json(output / "inference_spec.json")
    run = read_json(output / "run_status.json")
    if digest(output / "contexts.json") != protocol["contexts_sha256"] or (
            protocol["contexts_sha256"] != spec["contexts_sha256"]):
        raise ValueError("The choices and context bank are from different experiments")
    if spec["model"] != protocol["model"] or run["model"] != protocol["model"]:
        raise ValueError("Local inference does not match the frozen model profile")
    ledger = [json.loads(line) for line in (output / "replies.jsonl").read_text(encoding="utf-8").splitlines()]
    by_key = {(row["case_id"], row["window"]): row for row in ledger}
    if len(ledger) != len(by_key) or len(ledger) != len(cases) * len(WINDOWS) or len(ledger) != run["calls"]:
        raise ValueError("A response is missing or duplicated")
    for case in cases:
        for window in WINDOWS:
            key = case["case_id"], window
            expected = sha256(json.dumps(prompts(case, window)).encode()).hexdigest()
            if by_key[key]["prompt_sha256"] != expected or spec["prompt_sha256"][f"{key[0]}/{key[1]}"] != expected:
                raise ValueError(f"Prompt hash differs for {key}")
    return by_key, run


def stratify(records):
    partial = [row for row in records if row["available"] == "some"]
    feasible = [row for row in records if row["available"] != "none"]
    return {"composition": dict(Counter(row["available"] for row in records)),
            "partial": summarize(partial), "at_least_one_ontime": summarize(feasible),
            "all_snapshots": summarize(records)}


def forecast_diagnostics(cases, records):
    counts = Counter()
    by_id = {case["case_id"]: case for case in cases}
    for row in records:
        case = by_id[row["case_id"]]
        due = case["deadlines_s"][row["window"]]
        options = case["common_options"]
        predicted_ontime = {option["station"] for option in options
                            if math.ceil(option["forecast"]["arrival_activity_s"]) <= due}
        replay_ontime = set(row["passing_stations"])
        counts["evaluations"] += 1
        counts["forecast_disagreement"] += predicted_ontime != replay_ontime
        counts["forecast_only_some_ontime"] += 0 < len(predicted_ontime) < len(options)
        if 0 < len(replay_ontime) < len(options):
            counts["replay_only_some_ontime"] += 1
            counts["replay_some_but_forecast_none_ontime"] += not predicted_ontime
            counts["replay_some_but_forecast_all_ontime"] += len(predicted_ontime) == len(options)
    return dict(counts)


def check_arrival_ranks(cases, rows):
    """Check whether the forecast alone identifies a timely station."""
    counts = Counter()
    by_id = {case["case_id"]: case for case in cases}
    for row in rows:
        ranked = sorted(by_id[row["case_id"]]["common_options"], key=lambda option: (
            math.ceil(option["forecast"]["arrival_activity_s"]),
            round(option["forecast"]["fee_cny"], 2),
        ))
        first = ranked[0]
        counts["decisions"] += 1
        counts["forecast_earliest_arrival_is_on_time"] += first["station"] in row["passing_stations"]
        counts["qwen_picks_forecast_earliest_arrival"] += first["station"] == row["qwen_choice"]
        counts["qwen_on_time"] += row["qwen_choice"] in row["passing_stations"]
    return dict(counts)


def render(summary, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#212a31", "xtick.color": "#394956",
        "ytick.color": "#394956", "axes.edgecolor": "#9faab3", "pdf.fonttype": 42,
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.65), gridspec_kw={"width_ratios": [1.07, 1]})
    variations = sorted(WINDOWS, key=WINDOWS.get)
    shifts = [WINDOWS[key] for key in variations]
    bottom = np.zeros(len(variations))
    for key, label, color in (("all", "All stations on time", "#bdcfdb"),
                              ("some", "Some stations on time", "#397b97"),
                              ("none", "No station on time", "#e8ab6f")):
        counts = np.array([summary["by_shift"][name]["composition"].get(key, 0) for name in variations])
        left.bar(shifts, counts, bottom=bottom, width=3.65, color=color, label=label)
        bottom += counts
    left.set_ylim(0, max(bottom) * 1.07)
    left.set_xticks(shifts, ["−15", "−10", "−5", "0", "+5", "+10", "+15"])
    for tick, shift in zip(left.get_xticklabels(), shifts):
        if shift == 0:
            tick.set_fontweight("bold")
    left.set_xlabel("Shift in latest arrival time (min)")
    left.set_ylabel("Decision snapshots")
    left.set_title("a   When station choice affects punctuality", loc="left", fontweight="bold", pad=10)
    left.legend(loc="upper left", bbox_to_anchor=(-0.015, -0.23), ncol=2, frameon=False,
                borderaxespad=0.0, handlelength=1.2, fontsize=8)

    groups = [("Original deadlines", summary["original"]["partial"]),
              ("Shifted deadlines", summary["shifted"]["partial"])]
    right.set_yticks([1, 0], [f"{label}\n(n = {group['decisions']})" for label, group in groups])
    right.tick_params(axis="y", length=0, pad=7)
    for method, label, color, marker, offset in (("sc_mnl", "SC-MNL", "#9e541d", "s", -0.135),
                                                 ("qwen", "Qwen", "#006da1", "o", 0.135)):
        for index, (_, group) in enumerate(groups):
            if not group["decisions"]:
                continue
            rate = 100 * group["on_time"][method]
            y = 1 - index + offset
            right.scatter(rate, y, s=41, c=color, marker=marker, label=label if index == 0 else None, zorder=3)
            dx, align = (3., "left") if rate < 86 else (-3., "right")
            right.text(rate + dx, y, f"{rate:.1f}%", ha=align, va="center", color=color, fontsize=8.5)
    right.set(xlim=(-1.5, 103.5), ylim=(-0.47, 1.46), xticks=range(0, 101, 20),
              xlabel="On-time arrival at equal terminal SoC (%) ↑")
    right.xaxis.grid(True, color="#e4e9ec", linewidth=0.8)
    right.set_title("b   When stations differ in punctuality", loc="left", fontweight="bold", pad=10)
    right.legend(loc="upper left", bbox_to_anchor=(-0.01, -0.23), ncol=2, frameon=False,
                 borderaxespad=0., handlelength=1., fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.29, top=0.895, wspace=0.38)
    fig.savefig(output / "Figure_6_station_choice.png", dpi=260, facecolor="white")
    fig.savefig(output / "Figure_6_station_choice.pdf", facecolor="white")
    plt.close(fig)


def report(output):
    cases = read_json(output / "contexts.json")
    protocol = read_json(output / "protocol.json")
    replies, run = reply_index(output, cases, protocol)
    rows = scorer(cases, replies)
    by_id = {case["case_id"]: case for case in cases}
    for row in rows:
        case = by_id[row["case_id"]]
        row.update(reference=case["reference"], reference_seed=case["reference_seed"])
    natural = [row for row in rows if row["window"] == "original"]
    shifted = [row for row in rows if row["window"] != "original"]
    routine = [row for row in natural if row["available"] == "all" and row["qwen_choice"] is not None]
    records = list(replies.values())
    summary = {
        "contexts": len(cases), "vehicles": len({case["vehicle_id"] for case in cases}),
        "roles": dict(Counter(case["role"] for case in cases)), "sample_flow": protocol["sample_flow"],
        "original": stratify(natural), "shifted": stratify(shifted),
        "by_shift": {key: stratify([row for row in rows if row["window"] == key]) for key in WINDOWS},
        "by_reference": {
            label: {group: stratify([row for row in part if row["reference"] == label])
                    for group, part in (("original", natural), ("shifted", shifted))}
            for label in REFERENCES
        },
        "by_seed": {
            str(seed): {group: stratify([row for row in part if row["reference_seed"] == seed])
                        for group, part in (("original", natural), ("shifted", shifted))}
            for seed in SEEDS
        },
        "original_routine_cost": routine_costs(routine),
        "fixed_choice_control": original_choice_check(natural, shifted, cases),
        "forecast_diagnostic": {"original": forecast_diagnostics(cases, natural),
                                "shifted": forecast_diagnostics(cases, shifted)},
        "earliest_arrival_diagnostic": {
            group: check_arrival_ranks(cases, [row for row in part if row["available"] == "some"])
            for group, part in (("original", natural), ("shifted", shifted))
        },
        "inference": {
            "calls": len(records), "invalid_replies": sum(row["choice"] is None for row in records),
            "latency_median_s": median(row["latency_s"] for row in records),
            "latency_p95_s": float(np.quantile([row["latency_s"] for row in records], 0.95)),
            "wall_seconds": run["wall_s_this_launch"],
            "prompt_tokens": sum(row["tokens"]["prompt_tokens"] for row in records),
            "completion_tokens": sum(row["tokens"]["completion_tokens"] for row in records),
        },
        "protocol_sha256": digest(output / "protocol.json"),
        "replies_sha256": digest(output / "replies.jsonl"),
    }
    write_json(output / "scored_choices.json", rows)
    write_json(output / "summary.json", summary)
    render(summary, output)
    for key in ("contexts", "vehicles", "roles", "sample_flow", "original", "shifted", "original_routine_cost",
                "fixed_choice_control", "forecast_diagnostic", "earliest_arrival_diagnostic", "inference"):
        print(key, json.dumps(summary[key], ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    report(parser.parse_args().output.resolve())
