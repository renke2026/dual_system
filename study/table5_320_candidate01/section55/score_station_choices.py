"""Score paired station choices and plot where station choice affects the task."""

from collections import Counter, defaultdict
import json
import math
from statistics import mean, median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare_station_choices import OUTPUT, WINDOWS
from branch_replay import digest, read_json, write_json


METHODS = ("sc_mnl", "qwen", "forecast_screened_sc_mnl")
WINDOWS_BY_TIME = sorted(WINDOWS, key=WINDOWS.get)
WINDOW_LABELS = {"all": "Every option on time", "some": "Only some on time", "none": "No option on time"}


def check_distribution(distribution, valid):
    if not distribution or not distribution.keys() <= valid:
        raise ValueError("A selector included an unavailable option")
    if not math.isclose(sum(distribution.values()), 1.0, abs_tol=1e-10):
        raise ValueError("Selector probabilities do not sum to one")
    if min(distribution.values()) < 0:
        raise ValueError("A choice probability is negative")


def scorer(cases, replies):
    records = []
    for case in cases:
        options = {option["station"]: option for option in case["common_options"]}
        for window, due in case["deadlines_s"].items():
            passed = {
                key for key, option in options.items()
                if option["replay"]["arrival_activity_s"] <= due
                and option["replay"]["terminal_soc"] >= case["terminal_soc"] - 1e-8
            }
            all_keys = options.keys()
            available = "all" if passed == all_keys else "some" if passed else "none"
            choice = replies[(case["case_id"], window)]["choice"]
            if choice is not None and choice not in all_keys:
                raise ValueError("Qwen chose an unlisted station")
            distributions = {
                "qwen": {choice: 1.0} if choice else {},
                "sc_mnl": case["sc_mnl"],
                "forecast_screened_sc_mnl": case["forecast_screened_sc_mnl"][window],
            }
            for method in ("sc_mnl", "forecast_screened_sc_mnl"):
                check_distribution(distributions[method], all_keys)
            cheapest_on_time = min((options[key]["replay"]["fee_cny"] for key in passed), default=None)
            results = {}
            for method, probabilities in distributions.items():
                chance = sum(probabilities.get(key, 0.0) for key in passed)
                cost_mass = sum(probabilities.get(key, 0.0) * options[key]["replay"]["fee_cny"]
                                for key in passed)
                results[method] = {
                    "on_time": chance,
                    "cost_cny_if_on_time": cost_mass / chance if chance else None,
                    "cost_gap_if_on_time": cost_mass / chance - cheapest_on_time if chance else None,
                }
            records.append({
                "case_id": case["case_id"], "vehicle_id": case["vehicle_id"], "role": case["role"],
                "window": window, "deadline_shift_min": WINDOWS[window], "available": available,
                "qwen_choice": choice, "passing_stations": sorted(passed),
                "best_sc_mnl_station": max(case["sc_mnl"], key=case["sc_mnl"].get),
                "best_sc_mnl_on_time": max(case["sc_mnl"], key=case["sc_mnl"].get) in passed,
                "options": len(options), "results": results,
            })
    return records


def bootstrap(records, left, right):
    per_vehicle = defaultdict(list)
    for row in records:
        score = row["results"]
        per_vehicle[row["vehicle_id"]].append(score[left]["on_time"] - score[right]["on_time"])
    if len(per_vehicle) <= 1:
        return None
    by_vehicle = list(per_vehicle.values())
    differences = np.array([sum(values) for values in by_vehicle])
    sizes = np.array([len(values) for values in by_vehicle])
    rng = np.random.default_rng(42)
    drawn = rng.integers(0, len(sizes), size=(10000, len(sizes)))
    deltas = differences[drawn].sum(axis=1) / sizes[drawn].sum(axis=1)
    return [float(value) for value in np.quantile(deltas, [0.025, 0.975])]


def summarize(records):
    if not records:
        return {"decisions": 0, "vehicles": 0}
    n = len(records)
    results = {method: mean(row["results"][method]["on_time"] for row in records)
               for method in METHODS}
    return {
        "decisions": n, "vehicles": len({row["vehicle_id"] for row in records}),
        "both_pass_or_both_fail_uninformative_for_station_choice": sum(
            row["available"] != "some" for row in records
        ),
        "on_time": results,
        "modal_sc_mnl_on_time": mean(row["best_sc_mnl_on_time"] for row in records),
        "qwen_on_time_count": sum(bool(row["results"]["qwen"]["on_time"]) for row in records),
        "qwen_minus_sc_mnl": results["qwen"] - results["sc_mnl"],
        "qwen_minus_sc_mnl_vehicle_bootstrap_95": bootstrap(records, "qwen", "sc_mnl"),
        "qwen_minus_screened_sc_mnl": results["qwen"] - results["forecast_screened_sc_mnl"],
        "qwen_minus_screened_sc_mnl_vehicle_bootstrap_95": bootstrap(records, "qwen", "forecast_screened_sc_mnl"),
        "sc_mnl_expected_ontime_count": sum(row["results"]["sc_mnl"]["on_time"] for row in records),
        "screened_sc_mnl_expected_ontime_count": sum(
            row["results"]["forecast_screened_sc_mnl"]["on_time"] for row in records
        ),
    }


def routine_costs(records):
    # Cost comparisons use the same all-timely cases for each method.
    if not records:
        return None
    return {
        "decisions": len(records),
        "vehicles": len({row["vehicle_id"] for row in records}),
        "method_mean_cost_cny": {
            method: mean(row["results"][method]["cost_cny_if_on_time"] for row in records)
            for method in METHODS
        },
        "method_mean_extra_cost_to_cheapest_cny": {
            method: mean(row["results"][method]["cost_gap_if_on_time"] for row in records)
            for method in METHODS
        },
    }


def sensitivity_switches(records):
    by_case = defaultdict(list)
    for row in records:
        by_case[row["case_id"]].append(row)
    results = Counter()
    for rows in by_case.values():
        chronological = sorted(rows, key=lambda row: row["deadline_shift_min"], reverse=True)
        for looser, tighter in zip(chronological, chronological[1:]):
            tighter_passing = set(tighter["passing_stations"])
            if (not tighter_passing or looser["qwen_choice"] not in looser["passing_stations"]
                    or looser["qwen_choice"] in tighter_passing):
                continue
            results["eligible_qwen_choices_that_become_late"] += 1
            if tighter["qwen_choice"] in tighter_passing:
                results["switches_to_a_timely_station"] += 1
    return dict(results)


def original_choice_check(original, shifted, cases):
    original_by_id = {row["case_id"]: row["qwen_choice"] for row in original}
    options_by_id = {case["case_id"]: case["common_options"] for case in cases}
    summary = {}
    for stratum, rows in {
        "all": shifted,
        "some": [row for row in shifted if row["available"] == "some"],
        "some_earlier": [row for row in shifted if row["available"] == "some"
                         and row["deadline_shift_min"] < 0],
        "some_later": [row for row in shifted if row["available"] == "some"
                        and row["deadline_shift_min"] > 0],
    }.items():
        frozen_hits = 0
        cheapest_hits = 0
        switches = 0
        for row in rows:
            case_id = row["case_id"]
            frozen_hits += original_by_id[case_id] in row["passing_stations"]
            switches += row["qwen_choice"] != original_by_id[case_id]
            options = options_by_id[case_id]
            minimum_fee = min(option["forecast"]["fee_cny"] for option in options)
            cheapest_hits += any(
                option["station"] == row["qwen_choice"]
                and math.isclose(option["forecast"]["fee_cny"], minimum_fee, abs_tol=0.005)
                for option in options
            )
        summary[stratum] = {
            "decisions": len(rows),
            "actual_on_time": sum(row["results"]["qwen"]["on_time"] for row in rows),
            "on_time_if_original_qwen_choice_retained": frozen_hits,
            "qwen_choices_differing_from_original": switches,
            "qwen_choices_matching_lowest_forecast_fee": cheapest_hits,
        }
    return summary


def plot(window_summary, original, shifted, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#1a2630", "xtick.color": "#344451",
        "ytick.color": "#344451", "axes.edgecolor": "#bac5cc", "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.07, 1]})
    left, right = axes
    shifts = [WINDOWS[key] for key in WINDOWS_BY_TIME]
    bottom = np.zeros(len(shifts))
    for feasibility, color in (("all", "#b6c9d6"), ("some", "#346f87"), ("none", "#e5a76e")):
        values = [window_summary[key]["composition"].get(feasibility, 0) for key in WINDOWS_BY_TIME]
        left.bar(shifts, values, bottom=bottom, color=color, width=3.5, label=WINDOW_LABELS[feasibility])
        bottom += np.array(values)
    left.axvline(0, ymin=0, ymax=1, color="#536775", linewidth=0.9, zorder=0)
    left.set_xticks(shifts, ["−15", "−10", "−5", "0", "+5", "+10", "+15"])
    left.set_xlabel("Shift in latest arrival time (min)")
    left.set_ylabel("Number of decisions")
    left.set_ylim(0, max(bottom) * 1.08)
    left.set_title("a  When station choice matters", loc="left", fontweight="bold", pad=9)
    left.legend(loc="upper left", bbox_to_anchor=(-0.01, -0.22), ncol=2, frameon=False,
                fontsize=8, borderaxespad=0.0, handlelength=1.1)

    settings = {
        "sc_mnl": ("SC-MNL", "#ffc071", "s"),
        "qwen": ("System 2 (Qwen)", "#006994", "o"),
        "forecast_screened_sc_mnl": ("SC-MNL after deadline screening", "#33745c", "^"),
    }
    rows = [("Original schedule", original), ("Shifted deadlines", shifted)]
    for offset, method in zip((0.19, 0.0, -0.19), METHODS):
        label, color, marker = settings[method]
        for index, (_, report) in enumerate(rows):
            if report["decisions"] == 0:
                continue
            rate = 100 * report["on_time"][method]
            y = (1 - index) + offset
            right.scatter(rate, y, s=40, color=color, marker=marker,
                          label=label if index == 0 else None, zorder=3)
            x, alignment = (rate + 2.2, "left") if rate < 88 else (rate - 2.2, "right")
            right.text(x, y, f"{rate:.1f}%", color=color if method != "sc_mnl" else "#8e4e16",
                       ha=alignment, va="center", fontsize=8)
    right.set_xlim(-2, 104)
    right.set_ylim(-0.48, 1.47)
    right.set_xticks(range(0, 101, 20))
    right.set_yticks([1, 0], [f"{label}\n(n = {item['decisions']})" for label, item in rows])
    right.tick_params(axis="y", length=0, pad=8)
    right.xaxis.grid(True, color="#dce4e8", linewidth=0.7)
    right.set_xlabel("On-time task completion (%)")
    right.set_title("b  Choices when only some options are on time", loc="left",
                    fontweight="bold", pad=9, fontsize=9)
    right.legend(loc="upper left", bbox_to_anchor=(0, -0.22), frameon=False, fontsize=8,
                 borderaxespad=0.0, handlelength=1.1, ncol=1)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.903, bottom=0.34, wspace=0.42)
    fig.savefig(output / "station_choice_deadlines.png", dpi=240, facecolor="white")
    fig.savefig(output / "station_choice_deadlines.pdf", facecolor="white")
    plt.close(fig)


def main():
    output = OUTPUT
    cases = read_json(output / "contexts.json")
    protocol = read_json(output / "protocol.json")
    spec = read_json(output / "inference_spec.json")
    ledger = [json.loads(line) for line in (output / "replies.jsonl").read_text(encoding="utf-8").splitlines()]
    keys = {(case["case_id"], window) for case in cases for window in WINDOWS}
    replies = {(row["case_id"], row["window"]): row for row in ledger}
    if keys != replies.keys() or len(ledger) != len(replies):
        raise ValueError("A response is missing or duplicated")
    if not digest(output / "contexts.json") == protocol["contexts_sha256"] == spec["contexts_sha256"]:
        raise ValueError("The ledger uses a different frozen case bank")
    for (case, window), row in replies.items():
        if row["prompt_sha256"] != spec["prompt_sha256"][f"{case}/{window}"]:
            raise ValueError("A reply is associated with the wrong prompt")
    records = scorer(cases, replies)
    by_window = {}
    for window in WINDOWS_BY_TIME:
        part = [row for row in records if row["window"] == window]
        by_window[window] = {
            "composition": dict(Counter(row["available"] for row in part)),
            "feasible": summarize([row for row in part if row["available"] != "none"]),
            "some": summarize([row for row in part if row["available"] == "some"]),
        }
    natural = [row for row in records if row["window"] == "original"]
    varied = [row for row in records if row["window"] != "original"]
    sensitivity = {
        group: summarize([row for row in varied if row["available"] == group])
        for group in ("all", "some", "none")
    }
    summary = {
        "cases": len(cases), "roles": dict(Counter(case["role"] for case in cases)),
        "source_flow": protocol["sample_flow"], "window_shifts_min": WINDOWS,
        "original": {group: summarize([row for row in natural if row["available"] == group])
                     for group in ("all", "some", "none")},
        "original_feasible": by_window["original"]["feasible"],
        "original_all_eligible_snapshots": summarize(natural),
        "sensitivity": sensitivity, "by_window": by_window,
        "original_routine_cost": routine_costs([row for row in natural if row["available"] == "all"]),
        "paired_deadline_switch": sensitivity_switches(records),
        "fixed_original_choice_check": original_choice_check(natural, varied, cases),
        "inference": {
            "calls": len(ledger), "invalid_replies": sum(row["choice"] is None for row in ledger),
            "latency_s_median": median(row["latency_s"] for row in ledger),
            "latency_s_p95": float(np.quantile([row["latency_s"] for row in ledger], 0.95)),
            "prompt_tokens": sum(row["tokens"]["prompt_tokens"] for row in ledger),
            "completion_tokens": sum(row["tokens"]["completion_tokens"] for row in ledger),
            "wall_s": read_json(output / "run_status.json")["wall_s_this_launch"],
        },
    }
    write_json(output / "scored_choices.json", records)
    write_json(output / "summary.json", summary)
    plot(by_window, summary["original"]["some"], sensitivity["some"], output)
    focus = {key: summary[key] for key in (
        "roles", "source_flow", "original_feasible", "original_routine_cost",
        "fixed_original_choice_check", "inference",
    )}
    focus["original_partial"] = summary["original"]["some"]
    focus["shifted_partial"] = summary["sensitivity"]["some"]
    print(json.dumps(focus, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
