"""Verify five independent event-triggered LLM runs and report Table 5 in hours."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from summarize_table5 import ROOT, SEEDS, measure, read_json


FIELDS = (
    ("api_attempts", "API 调用次数"),
    ("prompt_tokens", "输入 token"),
    ("completion_tokens", "输出 token"),
    ("total_tokens", "总 token"),
    ("controller_wall_h", "墙钟时间（h）"),
    ("remote_api_cost_usd", "API 费用（USD）"),
)


def summarize(rows):
    return {key: {"mean": mean(row[key] for row in rows), "sample_sd": stdev(row[key] for row in rows)}
            for key, _ in FIELDS}


def with_hours(row):
    return row | {"controller_wall_h": row["controller_wall_s"] / 3600}


def verify_event(seed, batches, reference):
    name = f"event_table_seed{seed}"
    jobs = [batch["jobs"][name] for batch in batches if name in batch["jobs"]]
    completed = [job for job in jobs if job["status"] == "completed" and job["exit_code"] == 0]
    if len(completed) != 1:
        raise ValueError(f"Expected one complete fresh Table 5 evaluation for seed {seed}: "
                         f"{[job['status'] for job in jobs]}")
    return with_hours(measure(seed, completed[0]["output"], reference, mode="event_llm"))


def format_summary(stats):
    precision = (2, 0, 0, 0, 3, 2)
    cells = [f"{stats[key]['mean']:,.{digits}f} ± {stats[key]['sample_sd']:,.{digits}f}"
             for (key, _), digits in zip(FIELDS, precision)]
    return " | ".join(cells)


def format_seed(row):
    precision = (0, 0, 0, 0, 3, 2)
    return " | ".join(f"{row[key]:,.{digits}f}" for (key, _), digits in zip(FIELDS, precision))


def render(event_rows, event_stats, dual_stats, pure):
    columns = " | ".join(label for _, label in FIELDS)
    separator = " | ".join("---:" for _ in FIELDS)
    seed_text = "、".join(str(row["seed"]) for row in event_rows)
    count = len(event_rows)
    extrapolated = " | ".join([
        f"{pure['estimated_daily_api_calls']:,}", f"≈{pure['estimated_input_tokens']:,}",
        f"≈{pure['estimated_output_tokens']:,}", f"≈{pure['estimated_total_tokens']:,}",
        f"≈{pure['estimated_wall_s'] / 3600:,.1f}", "0.00",
    ])
    lines = ["# Table 5. 320 辆策略车的计算开销", "",
             f"双系统采用种子 42、123、456、789、1024。事件触发 LLM 采用种子 {seed_text}。"
             "每个种子在候选 01 的 37 节点场景中完成 24 小时 SUMO–配电网联仿真和日末反思。"
             "实测策略按各自的种子数报告均值 ± 样本标准差。Pure-LLM 的结果由短测外推。", "",
             f"| 策略 | {columns} |", f"| --- | {separator} |",
             f"| 双系统（5 个种子） | {format_summary(dual_stats)} |",
             f"| 事件触发 LLM（{count} 个种子） | {format_summary(event_stats)} |",
             f"| Pure-LLM（短测外推） | {extrapolated} |", "",
             "API 调用统计本地模型请求尝试，token 统计包含可计量的重试回执。"
             "墙钟时间覆盖联合仿真和日末反思。事件触发组逐种子串行运行，每次使用相同的四并发请求上限。"
             "实测使用同一本地 Qwen2.5-7B-Instruct（Q4_K_M），外部 API 账单为 0 美元。", "",
             "## 事件触发 LLM 逐种子结果", "", f"| 随机种子 | {columns} |", f"| ---: | {separator} |"]
    lines.extend(f"| {row['seed']} | {format_seed(row)} |" for row in event_rows)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--seed", type=int, choices=SEEDS, help="Verify one completed seed before publishing the table")
    scope.add_argument("--through-789", action="store_true", help="Report the four evaluated seeds up to seed 789")
    parser.add_argument("--retry-batch", type=Path, action="append", default=[],
                        help="A separate batch.json for a fresh rerun of a failed timing trial")
    args = parser.parse_args()
    previous = read_json(ROOT / "table5_data.json")
    reference = read_json(Path(previous["reference_manifest"]))
    batch_paths = [ROOT / "event_table_run/batch.json", ROOT / "event_table_five_seeds/batch.json", *args.retry_batch]
    batches = [read_json(path) for path in batch_paths if path.is_file()]
    if args.seed is not None:
        print(json.dumps(verify_event(args.seed, batches, reference), ensure_ascii=False, indent=2))
        return
    event_seeds = (42, 123, 456, 789) if args.through_789 else SEEDS
    event = [verify_event(seed, batches, reference) for seed in event_seeds]
    dual = [with_hours(row) for row in previous["seeds"]]
    if [row["seed"] for row in dual] != list(SEEDS):
        raise ValueError("The dual-system results use a different seed roster")
    if event[0] != with_hours(previous["event_triggered"]):
        raise ValueError("The archived seed 42 timing does not match Table 5")
    pure = read_json(ROOT / "pure_llm_estimate.json")
    event_stats, dual_stats = summarize(event), summarize(dual)
    data = dict(n=len(event), seeds=list(event_seeds), dual_system_seeds=list(SEEDS), event_triggered=event,
                event_triggered_mean_and_sample_sd=event_stats, dual_system_mean_and_sample_sd=dual_stats,
                pure_llm_estimate=pure)
    report = render(event, event_stats, dual_stats, pure)
    name = "table5_event_four_seeds" if args.through_789 else "table5_event_five_seeds"
    (ROOT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / f"{name}.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
