"""Verify the six policies per seed and report Table 7 means and sample variances."""

import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import mean, variance
import sys


HERE = Path(__file__).resolve().parent
DEADLINE = HERE.parent / "table7_deadline"
sys.path.insert(0, str(DEADLINE))

import summary as audit
from explore_metrics import DISPLAY, measure as measure_operational


summary = audit.summary
METRICS = tuple(key for key, _, _ in DISPLAY)
SEED_FIELDS = {"seed", "reference", "archive_sha256", "shared_history"}


def verify_archives(protocol):
    for filename, expected in protocol["archive_sha256"].items():
        if sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"A frozen experiment input changed: {filename}")


def measure_seed(seed, existing_seed, requested_arm=None):
    directory = DEADLINE if seed == existing_seed else HERE / f"seed_{seed}"
    reference = summary.load_json(DEADLINE / "protocol.json")
    protocol_path = directory / "protocol.json"
    protocol = summary.load_json(protocol_path)
    if (protocol["seed"] != seed or
            {key: value for key, value in protocol.items() if key not in SEED_FIELDS} !=
            {key: value for key, value in reference.items() if key not in SEED_FIELDS}):
        raise ValueError(f"Seed {seed} did not use the frozen Table 7 setup")
    verify_archives(protocol)
    stamp = sha256(protocol_path.read_bytes()).hexdigest()
    audit.HERE = directory
    cohort = set(protocol["policy_vehicles"])
    history_path = (Path(protocol["shared_history"]) if seed == existing_seed
                    else audit.original_unique(directory / "runs/training"))
    history = summary.load_json(history_path)
    verify_history = audit.verify_scenario if seed == existing_seed else audit.previous.verify_scenario
    verify_history(history_path, history, "training", history, protocol, stamp, 1)
    summary.observed_supply(history_path, history, protocol, 1)
    if history["effective_local_server"] != summary.load_json(Path(protocol["reference"]))["effective_local_server"]:
        raise ValueError(f"The recorded local model differs in seed {seed}")

    plan = summary.fixed_trip_plan(history, cohort)
    offset = timedelta(days=1)
    timetable = {key: (start + offset).isoformat() for key, (start, _) in plan.items()}
    opening = history["study_battery_kwh"]["1"]
    prefix = summary.first_night_inputs(history_path)
    arms = (requested_arm,) if requested_arm else summary.ARMS
    rows = {}
    for arm in arms:
        path = audit.original_unique(directory / "runs" / arm)
        run = summary.load_json(path)
        audit.verify_scenario(path, run, arm, history, protocol, stamp, 2)
        summary.observed_supply(path, run, protocol, 2)
        window = run["physical_days"][1]
        if (datetime.fromisoformat(window["end"]["time"]) - datetime.fromisoformat(window["start"]["time"]) != offset
                or summary.scheduled_starts(path, plan) != timetable
                or any(not isclose(run["study_battery_kwh"]["2"][driver]["opening"], opening[driver]["opening"],
                                   rel_tol=0, abs_tol=1e-9) for driver in cohort)):
            raise ValueError(f"The evaluation day, schedule, or preset initial energy changed: {path}")

        if arm != "system1_only":
            summary.verify_shared_day_one(history_path, path, run, "full_day2")
            summary.verify_first_night_updates(history_path, path, arm)
            if summary.first_night_inputs(path)[:len(prefix)] != prefix:
                raise ValueError(f"The shared history or first-night responses changed: {path}")
        data = summary.measure(path, run, plan, cohort, protocol)
        if arm == "no_retrieval" and data["decision_replies_with_episodic_recall"]:
            raise ValueError(f"The no-retrieval configuration retrieved memory: {path}")
        scored = measure_operational(data, protocol, history)
        bills = run["reflection_billing"]["2"]
        energy = fsum(bills[driver]["energy_kwh"] for driver in sorted(cohort))
        if energy <= 0:
            raise ValueError(f"The mean charging cost requires positive metered energy: {path}")
        scored["avg_cost_cny_per_kwh"] = fsum(bills[driver]["paid_cny"] for driver in sorted(cohort)) / energy
        rows[arm] = {key: scored[key] for key in (*METRICS, "planned_trips", "completed_trips", "manifest")}

    if seed == existing_seed:
        previous = summary.load_json(DEADLINE / "table7_operational_metrics.json")["results"]
        for arm, row in rows.items():
            if any(row[key] != previous[arm][key] for key in METRICS):
                raise ValueError(f"The original Table 7 seed could not be reproduced for {arm}")
    return rows


def aggregate(per_seed):
    stats = {}
    for arm in summary.ARMS:
        stats[arm] = {}
        for key in METRICS:
            series = [rows[arm][key] for rows in per_seed.values()]
            stats[arm][key] = {"mean": mean(series), "sample_variance": variance(series)}
    return stats


def render(per_seed, stats):
    minima = {key: min(row[key]["mean"] for row in stats.values()) for key in METRICS}
    labels = [label for _, label, _ in DISPLAY]
    separator = "| --- | " + " | ".join(["---:"] * len(labels)) + " |"
    seeds_text = "、".join(str(seed) for seed in per_seed)
    lines = ["# Table 7. Behavioral ablation of architectural components", "",
             f"37 节点 SUMO–配电网完整场景。六种配置在种子 {seeds_text} 下各完成 24 小时评价。"
             "同一随机种子下各组使用同一批 26 辆策略车、相同出行日程及停运安排。", "",
             "每格为均值（样本方差）。先分别计算各随机种子的指标，再对五个种子等权汇总。"
             "样本方差以 $n-1$ 为分母，单位为对应指标单位的平方。", "",
             "| Configuration | " + " | ".join(labels) + " |", separator]
    for arm, label in summary.ARMS.items():
        values = []
        for key, _, precision in DISPLAY:
            value = stats[arm][key]
            cell = f"{value['mean']:{precision}} ({value['sample_variance']:.6g})"
            values.append(f"**{cell}**" if value["mean"] == minima[key] else cell)
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines += ["", "出行用时从计划出发计至实际到达，包含出发等待和途中充电，以实际完成的行程取均值。"
              "平均度电成本为策略车辆总实付电费除以总实充电量。"
              "电量折算成本按 0.6706 元/kWh 计入相对日初的储能缺口或抵扣结余，再按车求均值。", "",
              "## 逐种子结果", "",
              "| Seed | Configuration | " + " | ".join(labels) + " | 完成行程 |",
              "| ---: | --- | " + " | ".join(["---:"] * (len(labels) + 1)) + " |"]
    for seed, rows in per_seed.items():
        for arm, label in summary.ARMS.items():
            item = rows[arm]
            cells = [format(item[key], precision) for key, _, precision in DISPLAY]
            lines.append(f"| {seed} | {label} | {' | '.join(cells)} | {item['completed_trips']}/{item['planned_trips']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Audit a single seed before the batch finishes")
    parser.add_argument("--arm", choices=summary.ARMS, help="Audit an individual completed arm of --seed")
    args = parser.parse_args()
    roster = summary.load_json(HERE / "seeds.json")
    if args.arm and args.seed is None:
        parser.error("--arm requires --seed")
    if args.seed is not None:
        if args.seed not in roster["seeds"]:
            parser.error("The seed is outside the frozen roster")
        rows = measure_seed(args.seed, roster["existing_seed"], args.arm)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    per_seed = {seed: measure_seed(seed, roster["existing_seed"]) for seed in roster["seeds"]}
    stats = aggregate(per_seed)
    record = {"seed_count": len(per_seed), "sample_variance_denominator": len(per_seed) - 1,
              "per_seed": per_seed, "summary": stats}
    report = render(per_seed, stats)
    (HERE / "table7_five_seeds.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (HERE / "table7_five_seeds.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
