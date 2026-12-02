"""Summarize the six prespecified Table 7 configurations from completed day-2 runs."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "table7_behavioral"))

from summarize import csv_rows, first_night, fixed_trip_plan, load_json, metrics, unique_manifest, verify_run, verify_shared_day_one


ARMS = {
    "full_day2": "Full Model (Ours)",
    "no_retrieval": "No Memory (no retrieval)",
    "no_negative_bias": "No Neg.-Utility Bias",
    "fixed_personality": "Fixed Personality (no evolution)",
    "no_distillation": "No Reflection (memory w/o distillation)",
    "system1_only": "System 1 Only (Pure-Rule)",
}

EXPOSURES = {
    "no_retrieval": "首日存有原始经历",
    "no_negative_bias": "首日有 FAILURE 或 REGRET 经历",
    "fixed_personality": "首夜更新人格参数",
    "no_distillation": "首夜获得蒸馏规则",
    "system1_only": "参考轨迹首日有正电量快充",
}


def on_time_keys(path, day, plan):
    offset = timedelta(days=day - 1)
    return {(row["Agent_ID"], row["Trip_ID"]) for row in csv_rows(path, "activity_outcomes", day)
            if (row["Agent_ID"], row["Trip_ID"]) in plan and row["Status"] == "arrived"
            and datetime.fromisoformat(row["Actual_Arrival"]) <= plan[(row["Agent_ID"], row["Trip_ID"])][1] + offset}


def episode_groups(anchor, selected):
    episodes = csv_rows(anchor, "episode_logs", 1)
    memories = csv_rows(anchor, "raw_memories", 1)
    evolution = csv_rows(anchor, "agent_evolution", 1)
    charges = csv_rows(anchor, "charging_events", 1)
    subsets = {
        "no_retrieval": {row["Agent_ID"] for row in memories if row["Type"] == "EPISODE"},
        "no_negative_bias": {row["Agent_ID"] for row in episodes if row["Evaluation"] in ("FAILURE", "REGRET")},
        "fixed_personality": {row["Agent_ID"] for row in evolution if float(row["Old_Anxiety"]) != float(row["New_Anxiety"])
                              or float(row["Old_PriceSens"]) != float(row["New_PriceSens"])},
        "no_distillation": {row["Agent_ID"] for row in memories if row["Type"] == "HEURISTIC"},
        "system1_only": {row["ID"] for row in charges if row["Station_Type"] == "FCS" and float(row["Energy_kWh"] or 0) > 0},
    }
    return {arm: owners & selected for arm, owners in subsets.items()}


def negative_memory_previews(anchor):
    adverse = defaultdict(set)
    for row in csv_rows(anchor, "raw_memories", 1):
        content = row["Content_Str"]
        if row["Type"] == "EPISODE" and content.endswith(("[FAILURE]", "[REGRET]")):
            adverse[row["Agent_ID"]].add(content.replace("\n", " ").replace("\r", " "))
    return adverse


def memory_trace(path, selected, adverse):
    decisions = [row for row in csv_rows(path, "llm_usage", 2) if row["Agent_ID"] in selected and row["Call_Type"] == "decision"]
    return {
        "decision_replies": len(decisions),
        "with_any_retrieval": sum(bool((row["Retrieved_Memories"] or "").strip()) for row in decisions),
        "with_distilled_rule_visible_in_preview": sum("[RULE]" in row["Retrieved_Memories"] for row in decisions),
        "with_prior_negative_episode_visible_in_preview": sum(
            any(content in row["Retrieved_Memories"] for content in adverse[row["Agent_ID"]]) for row in decisions),
    }


def first_night_inputs(path):
    with path.with_name("api_replies.jsonl").open(encoding="utf-8") as stream:
        records = (json.loads(line) for line in stream)
        return [(record["agent_id"], record["prompt_sha256"], record["content"]) for record in records]


def scheduled_starts(path, plan):
    return {(row["Agent_ID"], row["Trip_ID"]): row["Planned_Departure"] for row in csv_rows(path, "activity_outcomes", 2)
            if (row["Agent_ID"], row["Trip_ID"]) in plan}


def verify_first_night_updates(full, variant, arm):
    full_memories = csv_rows(full, "raw_memories", 1)
    if arm == "no_distillation":
        full_memories = [row for row in full_memories if row["Type"] != "HEURISTIC"]
    actual_memories = csv_rows(variant, "raw_memories", 1)
    if Counter(tuple(row.items()) for row in full_memories) != Counter(tuple(row.items()) for row in actual_memories):
        raise ValueError(f"Unexpected first-night memory changes in {arm}")

    expected = {row["Agent_ID"]: row for row in csv_rows(full, "agent_evolution", 1)}
    observed = {row["Agent_ID"]: row for row in csv_rows(variant, "agent_evolution", 1)}
    if arm == "fixed_personality":
        for row in expected.values():
            for parameter in ("Anxiety", "PriceSens"):
                row[f"New_{parameter}"] = row[f"Old_{parameter}"]
                row[f"Delta_{parameter}"] = "0.000"
    if observed != expected:
        raise ValueError(f"Unexpected first-night personality or strategy changes in {arm}")


def measured(manifest, run, plan, selected, repeated):
    result = metrics(manifest, run, 2, plan, selected)
    visits = [r for r in csv_rows(manifest, "charging_events", 2) if r["ID"] in selected and r["Station_Type"] == "FCS"
              and r["Station_Arrival"] and r["Session_End_Status"] == "completed"]
    result["closed_fast_charge_visits"] = len(visits)
    result["zero_energy_fast_charge_visits"] = sum(float(r["Energy_kWh"] or 0) == 0 for r in visits)
    result["repeat_late_or_incomplete"] = len(repeated - on_time_keys(manifest, 2, plan))
    return result


def num(value, digits):
    return "—" if value is None else f"{value:.{digits}f}"


def render(data):
    r = data["whole_fleet"]
    lines = ["# Table 7 常规工作日诊断", "",
             "37 节点 SUMO–配电网联仿真，候选 01，主种子 42。同一批 320 辆策略车，统一统计第 2 天。"
             "Full 和四个组件消融组共享首日的路网、配网、行程和计量充电轨迹，并复用同一批首夜推理回复。"
             "纯规则组在同一预设初始 SoC、外部需求和原始车辆日程下独立运行两天。", "",
             "| Configuration | 准点率 ↑ | 平均迟延 ↓（min） | 实付单价 ↓（元/kWh） | 首日逾期行程复发 ↓ |",
             "| --- | ---: | ---: | ---: | ---: |"]
    repeats = data["first_day_late_or_incomplete_trips"]
    for arm, label in ARMS.items():
        x = r[arm]
        lines.append(f"| {label} | {x['on_time_pct']:.2f}% | {num(x['mean_lateness_min'], 2)} | "
                     f"{num(x['price_cny_per_kwh'], 3)} | {x['repeat_late_or_incomplete']}/{repeats} |")
    lines += ["", f"准点率以 {r['full_day2']['planned_trips']:,} 段原定行程为分母。"
              "平均迟延对已完成的行程按原定到达期限计正迟延。单价为实付金额除以计量电量。"
              "末列以 Full 首日逾期或未完成的行程为共同分母，统计各组在次日再次逾期或未完成的数量。"
              "各组行程完成数及覆盖情况见运行明细。", "",
              "## 首日暴露确定的同车对照", "",
              "下表每一行使用相同车辆与原定行程比较 Full 和该消融。暴露组按共享首日及首夜记录预先固定。"
              "各行车辆可以重叠。单元格按 Full、对应消融组的顺序列出。", "",
              "| Ablation | 首日暴露 | 车辆数 | 准点行程 ↑ | 平均迟延 ↓（min） | 实付单价 ↓（元/kWh） | 重复未准时 ↓ |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, name in EXPOSURES.items():
        e = data["exposed_vehicle_comparisons"][arm]
        a, b = e["full"], e["ablated"]
        n = a["planned_trips"]
        missed = e["first_day_late_or_incomplete_trips"]
        lines.append(f"| {ARMS[arm]} | {name} | {e['vehicles']} | {a['on_time_trips']}/{n}，{b['on_time_trips']}/{n} | "
                     f"{num(a['mean_lateness_min'], 2)}，{num(b['mean_lateness_min'], 2)} | "
                     f"{num(a['price_cny_per_kwh'], 3)}，{num(b['price_cny_per_kwh'], 3)} | "
                     f"{a['repeat_late_or_incomplete']}/{missed}，{b['repeat_late_or_incomplete']}/{missed} |")
    lines += ["", "## 干预核验", ""]
    traces = data["online_memory_trace"]
    nights = data["first_night"]
    a, n = traces["full_day2"], traces["no_retrieval"]
    neg = traces["no_negative_bias"]
    lines += [
        f"- 关闭检索后，有召回内容的动作回复从 {a['with_any_retrieval']}/{a['decision_replies']} 降至 "
        f"{n['with_any_retrieval']}/{n['decision_replies']}。",
        f"- 负效用排序对照保持最大检索配额。前 300 字符的已记录检索预览中，出现首日负面经历的次日回复为 "
        f"{a['with_prior_negative_episode_visible_in_preview']} 对 {neg['with_prior_negative_episode_visible_in_preview']}。"
        "该计数为可匹配的下限。",
        f"- 首夜更新人格的车辆为 Full {nights['full_day2']['personality_updates']} 辆，固定人格组 "
        f"{nights['fixed_personality']['personality_updates']} 辆。首夜写入规则为 Full {nights['full_day2']['rule_count']} 条，"
        f"无蒸馏组 {nights['no_distillation']['rule_count']} 条。",
        "- 全部带 LLM 的配置沿用相同首夜日程调整。固定人格保留原始焦虑及价格敏感度。无蒸馏组保留原始经历、人格更新和排程。", "",
        "各组计量电量、快充到访分子分母、运行清单及组件暴露车队见 `table7_data.json`。", "",
    ]
    return "\n".join(lines)


def main():
    prior = load_json(BASE / "table7_behavioral/table7_data.json")["results"]
    anchor, full = (Path(prior[key]["manifest"]) for key in ("full_day1", "full_day2"))
    reference = load_json(anchor)
    selected = set(reference["decision_population"]["selected_vehicle_ids"])
    if len(selected) != 320:
        raise ValueError("Expected the fixed 320-vehicle cohort")
    plan = fixed_trip_plan(reference, selected)
    repeated = plan.keys() - on_time_keys(anchor, 1, plan)
    groups = episode_groups(anchor, selected)
    adverse = negative_memory_previews(anchor)
    manifests = {"full_day2": full, "system1_only": unique_manifest(HERE / "rule_runs" / "system1_only_seed42")}
    manifests.update({arm: unique_manifest(HERE / "runs" / arm) for arm in ARMS if arm not in manifests})
    archived = first_night_inputs(anchor)
    full_starts = scheduled_starts(full, plan)
    whole, traces, nights, exposures = {}, {}, {}, {}
    runs = {}
    for arm in ARMS:
        path = manifests[arm]
        run = verify_run(reference, path, arm, 2)
        runs[arm] = run
        if arm != "system1_only":
            verify_shared_day_one(anchor, path, run, "full_day2")
            if arm != "full_day2" and run["table7_components"]["variant"] != arm:
                raise ValueError(f"Unexpected intervention in {path}")
            if (first_night_inputs(path)[:len(archived)] != archived or len(full_starts) != len(plan)
                    or scheduled_starts(path, plan) != full_starts):
                raise ValueError(f"The nightly replies or day-2 planned departures changed in {arm}")
            if arm != "full_day2":
                verify_first_night_updates(full, path, arm)
        whole[arm] = measured(path, run, plan, selected, repeated)
        traces[arm] = memory_trace(path, selected, adverse)
        nights[arm] = first_night(path, selected)
    if (traces["no_retrieval"]["with_any_retrieval"] or traces["system1_only"]["decision_replies"]
            or nights["fixed_personality"]["personality_updates"] or nights["no_distillation"]["rule_count"]
            or nights["fixed_personality"]["rule_count"] != nights["full_day2"]["rule_count"]
            or nights["no_distillation"]["personality_updates"] != nights["full_day2"]["personality_updates"]
            or runs["no_distillation"]["operations_by_day"]["1"]["table7_omitted_distilled_rules"] != nights["full_day2"]["rule_count"]):
        raise ValueError("At least one expected component intervention did not activate correctly")
    for arm, members in groups.items():
        subset = {key: value for key, value in plan.items() if key[0] in members}
        missed = repeated & subset.keys()
        exposures[arm] = dict(vehicles=len(members), vehicle_ids=sorted(members),
                              first_day_late_or_incomplete_trips=len(missed),
                              full=measured(full, runs["full_day2"], subset, members, missed),
                              ablated=measured(manifests[arm], runs[arm], subset, members, missed))
    data = dict(seed=42, whole_fleet=whole, first_night=nights,
                first_day_late_or_incomplete_trips=len(repeated), online_memory_trace=traces,
                exposed_vehicle_comparisons=exposures)
    (HERE / "table7_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text = render(data)
    (HERE / "table7.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
