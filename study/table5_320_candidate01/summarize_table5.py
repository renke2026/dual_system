"""Verify the five live dual-system runs and produce the Table 5 row."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))
from scripts.paper_tables import SEEDS, read_rows, validate_reply_trace


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message, path):
    if not condition:
        raise ValueError(f"{message}: {path}")


def measure(seed, output, reference, mode="full"):
    path, = Path(output).glob("results/*/run_manifest.json")
    manifest = read_json(path)
    runtime = manifest["runtime"]
    scientific = manifest["scientific_settings"]
    expected_simulation = reference["scientific_settings"]["simulation"] | {
        "days": 1, "start_hour": 0, "end_hour": 24, "day_boundary": "reset",
    }
    expected_ablation = reference["scientific_settings"]["ablation"] | {
        "freeze_nightly_learning": False, "baseline_mode": mode,
        "baseline_no_cognitive_state": mode == "event_llm",
    }
    population = reference["decision_population"]
    expected_population = population | {"policies": {"pure_rule": population["policies"]["pure_rule"], mode: 320}}
    expected_runtime = reference["runtime"] | {"seed": seed, "day_boundary": "reset"}
    require(manifest["status"] == "completed" and manifest["error_type"] is None
            and manifest["expected_steps"] == manifest["completed_steps"] == 1440,
            "Incomplete full-day experiment", path)
    require(manifest["kind"] == "live_llm" and manifest["replay_source"] is None
            and manifest["reused_replies"] == manifest["new_remote_calls"] == 0,
            "Expected a fresh, strictly local run", path)
    require(manifest["source_sha256"] == reference["source_sha256"]
            and {key: item["sha256"] for key, item in manifest["inputs"].items()}
            == {key: item["sha256"] for key, item in reference["inputs"].items()},
            "The simulator or empirical inputs differ from Candidate 01", path)
    require(manifest["decision_population"] == expected_population
            and runtime == expected_runtime
            and scientific["station"] == reference["scientific_settings"]["station"]
            and scientific["simulation"] == expected_simulation
            and scientific["ablation"] == expected_ablation,
            "Vehicle selection or simulation settings differ", path)
    require(manifest["effective_local_server"] == reference["effective_local_server"]
            and manifest["local_model_provenance"]["gguf_sha256"]
            == reference["local_model_provenance"]["gguf_sha256"],
            "The Qwen model or server differs", path)

    grid_day, = manifest["distribution_network"]["days"]
    physical_day, = manifest["physical_days"]
    require(grid_day["day"] == physical_day["day"] == 1 and grid_day["solver_steps"] == {"optimal": 1440},
            "Unexpected distribution grid solver coverage", path)
    require(physical_day["start"] == reference["physical_days"][0]["start"]
            and all(abs(error) < 1e-4 for error in physical_day["balance_error_kwh"].values()),
            "The initial physical state or energy balance differs", path)

    validate_reply_trace(path.parent, manifest)
    calls = read_rows(path.parent, "llm_usage")
    selected = set(manifest["decision_population"]["selected_vehicle_ids"])
    require(len(selected) == 320 and len(calls) == manifest["new_local_calls"]
            and {row["Agent_ID"] for row in calls} <= selected
            and {row["Day"] for row in calls} == {"1"},
            "The local call log differs from the 320-car cohort or one-day horizon", path)
    for row in calls:
        require(int(row["Prompt_Tokens"]) + int(row["Completion_Tokens"]) == int(row["Total_Tokens"]),
                "Inconsistent token counts", path)
    operations = manifest["operations_by_day"]["1"]
    attempts = operations["api_attempts"]
    require(set(manifest["operations_by_day"]) == {"1"} and attempts >= len(calls),
            "The daily attempt counts differ from the request log", path)
    counts = dict(Counter(row["Call_Type"] for row in calls))
    require(counts.get("reflection_evolution") == 320,
            "Nightly evolution is incomplete", path)
    prompt = sum(int(row["Prompt_Tokens"]) for row in calls) + operations.get("discarded_prompt_tokens", 0)
    completion = (sum(int(row["Completion_Tokens"]) for row in calls)
                  + operations.get("discarded_completion_tokens", 0))
    controller = manifest["controller_wall_s"]
    require(controller > 0 and isclose(controller, manifest["wall_s"], abs_tol=120),
            "Unexpected controller timing", path)
    return dict(seed=seed, api_attempts=attempts, successful_calls=len(calls), calls_by_type=counts,
                prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion,
                controller_wall_s=controller, remote_api_cost_usd=0.0,
                grid_steps=grid_day["solver_steps"]["optimal"], energy_balance_kwh=physical_day["balance_error_kwh"],
                model_sha256=manifest["local_model_provenance"]["gguf_sha256"], manifest=str(path.resolve()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Check completed seeds without releasing Table 5")
    parser.add_argument("--with-baselines", action="store_true", help="Include the measured event run and Pure-LLM estimate")
    args = parser.parse_args()
    reference_path = (
        ROOT.parent / "dualfuxian" / "dualsystem-实验" / "diagnostics/fit320/f5_parked_fast_recheck"
        / "runs/full/attempt_1/results/20261124_181828_459226/run_manifest.json"
    )
    reference = read_json(reference_path)
    batch = read_json(ROOT / "runs/batch.json")
    rows = []
    for seed in SEEDS:
        job = batch["jobs"][f"seed{seed}"]
        if job["status"] == "completed":
            rows.append(measure(seed, job["output"], reference))
        elif not args.partial:
            raise ValueError(f"Seed {seed} is {job['status']}")
    if args.partial:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return

    fields = {
        "api_attempts": "API 调用次数",
        "prompt_tokens": "输入 token",
        "completion_tokens": "输出 token",
        "total_tokens": "总 token",
        "controller_wall_s": "墙钟时间（秒）",
        "remote_api_cost_usd": "API 费用（美元）",
    }
    summary = {key: dict(mean=mean(row[key] for row in rows), sample_sd=stdev(row[key] for row in rows))
               for key in fields}
    data = {
        "n": len(rows), "reference_manifest": str(reference_path.resolve()), "policy_vehicles": 320,
        "offline_seed": 42, "run_configuration": str(ROOT / "jobs.json"),
        "seeds": rows, "mean_and_sample_sd": summary,
    }

    header = " | ".join(fields.values())
    separator = " | ".join(":---:" for _ in fields)
    table = [f"| 随机种子 | {header} |", f"| :--- | {separator} |"]
    for row in rows:
        values = " | ".join(f"{row[key]:,.2f}" if isinstance(row[key], float) else f"{row[key]:,}" for key in fields)
        table.append(f"| {row['seed']} | {values} |")
    estimates = " | ".join(f"{stat['mean']:,.2f} ± {stat['sample_sd']:,.2f}" for stat in summary.values())
    table.append(f"| **均值 ± 样本标准差** | {estimates} |")
    report = [
        "# Table 5 双系统（320 辆）", "",
        "采用候选 01 的 37 节点 SUMO 场景。场景、320 辆车的名单和预设日初电量固定。",
        "每个运行种子独立完成 24 小时交通与配电网联合仿真，并执行日末反思。", "",
        *table, "",
        "API 调用列统计本地模型请求尝试。token 按模型回执计算，包含可计量的重试消耗。",
        "墙钟时间统计联合仿真控制器执行和日末反思。GPU 为 NVIDIA GeForce RTX 5060 Ti。",
        "使用本地 Qwen2.5-7B-Instruct（Q4_K_M），外部 API 账单为 0 美元。", "",
        "逐种子的调用类型、潮流步数、能量守恒误差和运行清单路径保存在 `table5_data.json`。", "",
    ]
    if args.with_baselines:
        event_state = read_json(ROOT / "event_table_run/batch.json")["jobs"]["event_table_seed42"]
        if event_state["status"] != "completed":
            raise ValueError("The separate event-triggered Table 5 run is incomplete")
        event = measure(42, event_state["output"], reference, mode="event_llm")
        pure = read_json(ROOT / "pure_llm_estimate.json")
        data.update(event_triggered=event, pure_llm_estimate=pure)
        event_values = " | ".join(f"{event[key]:,.2f}" if isinstance(event[key], float) else f"{event[key]:,}"
                                  for key in fields)
        pure_values = " | ".join([
            f"{pure['estimated_daily_api_calls']:,}", f"≈{pure['estimated_input_tokens']:,}",
            f"≈{pure['estimated_output_tokens']:,}", f"≈{pure['estimated_total_tokens']:,}",
            f"≈{pure['estimated_wall_s']:,.2f}", "0.00",
        ])
        report.extend([
            "## Table 5 策略对照", "",
            f"| 策略 | {header} |", f"| :--- | {separator} |",
            f"| 双系统（5 个种子） | {estimates} |",
            f"| 事件触发 LLM（种子 42，实测） | {event_values} |",
            f"| Pure-LLM（短测外推） | {pure_values} |", "",
            "Pure-LLM 的调用量按 320 辆 × 1,440 个时间步计算，假设每车每步发起一次请求。",
            "短测在规则策略提供的仿真状态上，抽取 24 辆车，在 8 个单分钟批次中运行连续 LLM 决策。",
            "token 按逐次使用量外推。时间按四并发请求的批次实测延时外推，再加一次全日物理仿真开销。",
            "策略演化及请求缓存会影响整日负载，Pure-LLM 的外推值用于比较开销量级。", "",
        ])
    (ROOT / "table5_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (ROOT / "table5_full.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(table))


if __name__ == "__main__":
    main()
