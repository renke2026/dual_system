"""Compute Table 7 from completed, matched co-simulations and the fixed trip plan."""

from collections import Counter
import csv
from datetime import datetime, timedelta
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
from statistics import mean

from run_variant import BASE, HERE, load_json


SEED = 42
PANELS = {
    "Day 1 — Routing and charging decisions": (
        ("full_day1", "Full dual system"),
        ("system1_only", "System 1 only"),
        ("no_auto_departure", "w/o System 1 scheduled SCS departure"),
        ("no_committed_shield", "w/o COMMITTED shielding"),
        ("no_episodic_memory", "w/o episodic memory"),
    ),
    "Day 2 — Nightly adaptation after common first-day experience": (
        ("full_day2", "Full dual system"),
        ("no_night_learning", "w/o first-night adaptation"),
    ),
}


def csv_rows(manifest, name, day):
    with manifest.with_name(f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if int(row["Day"]) == day]


def unique_manifest(directory):
    matches = list(directory.glob("attempt_*/results/*/run_manifest.json"))
    completed = [path for path in matches if load_json(path)["status"] == "completed"]
    if len(completed) != 1:
        raise ValueError(f"Expected one completed manifest in {directory}, found {len(completed)}")
    return completed[0]


def verify_run(reference, manifest, case, simulated_days):
    run = load_json(manifest)
    runtime = run["runtime"]
    if (run["status"] != "completed" or run["completed_steps"] != simulated_days * 1440
            or runtime["seed"] != SEED or runtime["traffic_engine"] != "sumo" or runtime["day_boundary"] != "reset"
            or run["source_sha256"] != reference["source_sha256"]
            or run["decision_population"]["selected_vehicle_ids"] != reference["decision_population"]["selected_vehicle_ids"]
            or {k: v["sha256"] for k, v in run["inputs"].items()}
            != {k: v["sha256"] for k, v in reference["inputs"].items()}):
        raise ValueError(f"Incomplete or unmatched run for {case}: {manifest}")

    expected = dict(reference["scientific_settings"])
    expected["simulation"] = expected["simulation"] | {"days": simulated_days}
    flags = expected["ablation"]
    if case == "system1_only":
        flags = flags | dict(baseline_mode="pure_rule", baseline_no_cognitive_state=True, freeze_nightly_learning=True)
    elif case == "no_episodic_memory":
        flags = flags | dict(disable_memory=True, freeze_nightly_learning=True)
    elif case in ("no_auto_departure", "no_committed_shield"):
        flags = flags | dict(freeze_nightly_learning=True)
    expected["ablation"] = flags
    for key, value in expected.items():
        actual = run["scientific_settings"].get(key)
        if key == "local_llm" and Path(actual["gguf_file"]).samefile(value["gguf_file"]):
            actual = actual | {"gguf_file": value["gguf_file"]}
        if actual != value:
            raise ValueError(f"Unexpected scientific setting for {case}: {key}")
    if case in ("no_auto_departure", "no_committed_shield", "full_day2", "no_night_learning"):
        if run.get("table7_ablation", {}).get("variant") != case:
            raise ValueError(f"Missing experiment-scoped intervention details for {case}")
    if case != "system1_only" and run["effective_local_server"] != reference["effective_local_server"]:
        raise ValueError(f"Model changed for {case}")
    reference_energy = reference["physical_days"][0]["start"]["battery_kwh"]
    if len(run["physical_days"]) != simulated_days or any(
        not all(isclose(day["start"]["battery_kwh"][group], expected, abs_tol=1e-9)
                for group, expected in reference_energy.items()) for day in run["physical_days"]
    ):
        raise ValueError(f"Preset initial SoC did not match on each day for {case}")
    return run


def verify_shared_day_one(anchor, candidate, run, case):
    anchor_run = load_json(anchor)
    for name in ("grid_stats", "network_traffic", "activity_outcomes", "trips"):
        parent, branch = csv_rows(anchor, name, 1), csv_rows(candidate, name, 1)
        if Counter(tuple(row.items()) for row in parent) != Counter(tuple(row.items()) for row in branch):
            raise ValueError(f"First-day replay differed in {name} for {case}")
    parent, branch = csv_rows(anchor, "charging_events", 1), csv_rows(candidate, "charging_events", 1)
    for row in branch:
        if row["Session_End_Status"] == "open_at_reset":
            row["Session_End_Status"] = "open_at_horizon"
    if Counter(tuple(row.items()) for row in parent) != Counter(tuple(row.items()) for row in branch):
        raise ValueError(f"First-day metered charge ledger changed for {case}")
    day1_decisions = len([row for row in csv_rows(anchor, "llm_usage", 1) if row["Call_Type"] == "decision"])
    expected = anchor_run["recorded_replies"] if case == "full_day2" else day1_decisions
    if (run["first_day_warmup"]["replies"] != day1_decisions or run["reused_replies"] != expected
            or run["replay_source"] != str(anchor.parent.resolve())):
        raise ValueError(f"Incomplete archived warm-up for {case}")


def fixed_trip_plan(reference, selected):
    source = reference["inputs"]["agents_file"]
    path = Path(source["path"])
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != source["sha256"]:
            raise ValueError("The planned trip denominator changed")
    fleet = json.loads(path.read_text(encoding="utf-8-sig"))
    plan = {(vehicle["id"], trip["trip_id"]): (datetime.fromisoformat(trip["depart_time"]),
                                              datetime.fromisoformat(trip["latest_arrival_time"]))
            for vehicle in fleet if vehicle["id"] in selected for trip in vehicle["schedule"]["trips"]}
    if {driver for driver, _ in plan} != selected:
        raise ValueError("The policy cohort is incomplete in the fixed trip plan")
    return plan


def metrics(manifest, run, day, plan, selected):
    grid = csv_rows(manifest, "grid_stats", day)
    traffic = csv_rows(manifest, "network_traffic", day)
    if len(grid) != 1440 or len(traffic) != 1440 or len({row["Time"] for row in grid}) != 1440:
        raise ValueError(f"Expected all 1,440 controller steps for {manifest}, day {day}")
    offset = timedelta(days=day - 1)
    arrivals = {}
    activity = set()
    shifts = Counter()
    incomplete = Counter()
    for row in csv_rows(manifest, "activity_outcomes", day):
        key = (row["Agent_ID"], row["Trip_ID"])
        if key not in plan:
            continue
        if key in activity:
            raise ValueError(f"Duplicate scheduled activity {key} in {manifest}")
        activity.add(key)
        departure, deadline = plan[key]
        shift = (datetime.fromisoformat(row["Planned_Departure"]) - (departure + offset)).total_seconds() / 60
        shifts[shift] += 1
        if row["Status"] == "arrived":
            arrived = datetime.fromisoformat(row["Actual_Arrival"])
            arrivals[key] = max(0., (arrived - (deadline + offset)).total_seconds() / 60)
        else:
            incomplete[row["Reason"] or row["Status"]] += 1
    paid = [row for row in csv_rows(manifest, "charging_events", day)
            if row["ID"] in selected and float(row["Energy_kWh"] or 0) > 0]
    energy = sum(float(row["Energy_kWh"]) for row in paid)
    expense = sum(float(row["Cost"]) for row in paid)
    all_calls = [row for row in csv_rows(manifest, "llm_usage", day) if row["Agent_ID"] in selected]
    decisions = [row for row in all_calls if row["Call_Type"] == "decision"]
    on_time = sum(delay == 0 for delay in arrivals.values())
    operations = run["operations_by_day"].get(str(day), {})
    result = {
        "planned_trips": len(plan), "completed_trips": len(arrivals), "on_time_trips": on_time,
        "incomplete_trip_reasons": dict(incomplete),
        "planned_trips_not_in_activity_log": len(plan) - len(activity),
        "completion_pct": 100 * len(arrivals) / len(plan), "on_time_pct": 100 * on_time / len(plan),
        "mean_lateness_min": mean(arrivals.values()) if arrivals else None,
        "metered_kwh": energy, "metered_charge_spending_cny": expense, "price_cny_per_kwh": expense / energy if energy else None,
        "daytime_decisions": len(decisions), "decision_replies_with_episodic_recall": sum(
            bool((row.get("Retrieved_Memories") or "").strip()) for row in decisions),
        "charged_sessions": len(paid), "departure_shift_histogram_minutes": dict(shifts),
        "adjusted_departures": sum(count for shift, count in shifts.items() if shift),
        "maximum_absolute_departure_shift_min": max(map(abs, shifts), default=0),
        "charge_sessions_by_action_source": dict(Counter(row["Decision_Source"] for row in paid)),
        "model_calls_by_type": dict(Counter(row["Call_Type"] for row in all_calls)),
        "rule_preempted_events": operations.get("edge_preempted_by_rule", 0),
        "detected_events": operations.get("decision_edges", 0),
        "scheduled_departures_withheld": operations.get("table7_scheduled_departures_withheld", 0),
        "commitment_filter_bypassed": operations.get("table7_commitment_filter_bypassed", 0),
        "within_day_memory_queries": operations.get("local_memory_queries", 0),
        "manifest": str(manifest.resolve()),
    }
    if run["scientific_settings"]["simulation"]["days"] == 1:
        for key in ("deferred_recharge_choices", "deferred_recharge_dispatches", "deferred_recharge_reopened"):
            result[key] = run["execution_stats"].get(key, 0)
    return result


def first_night(manifest, selected):
    evolution = [row for row in csv_rows(manifest, "agent_evolution", 1) if row["Agent_ID"] in selected]
    rules = [row for row in csv_rows(manifest, "raw_memories", 1) if row["Agent_ID"] in selected and row["Type"] == "HEURISTIC"]
    calls = [row for row in csv_rows(manifest, "llm_usage", 1)
             if row["Agent_ID"] in selected and row["Call_Type"].startswith("reflection_")]
    return dict(rule_count=len(rules), personality_updates=sum(
        float(row["Old_Anxiety"]) != float(row["New_Anxiety"]) or float(row["Old_PriceSens"]) != float(row["New_PriceSens"])
        for row in evolution), model_reply_count=len(calls))


def render(results):
    lines = [
        "# Table 7. Behavioral ablation of architectural components", "",
        "候选 01，37 节点 SUMO–配电网联仿真，主种子 42，同一批 320 辆策略电动车。"
        "日初 SoC、背景需求、车辆与电价参数、Pydantic 和 FSM 检查采用同一配置。",
        "Panel A 在首次 24 小时评估当日分工、认知状态和经历检索。Panel B 共用完整的首日轨迹，"
        "在相同预设日初 SoC 下评估次日行为。后一组在首日午夜冻结价格锚点、人格、日程调整及规则蒸馏，保留首日原始经历。", "",
        "慢充发车消融仅禁用具备出发电量时的定时自动发车，车辆进入原有充电状态处理路径。"
        "COMMITTED 消融仅在门控判断中把该状态按 ALERT 处理。经历消融关闭首日个体经历的存取。", "",
    ]
    for title, rows in PANELS.items():
        lines += [f"## {title}", "",
                  "| Configuration | Trip completion (%) ↑ | On-time arrival (%) ↑ | Mean lateness (min) ↓ | Charging price (CNY/kWh) ↓ | LLM decisions ↓ |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for key, label in rows:
            r = results[key]
            lines.append(f"| {label} | {r['completion_pct']:.2f} | {r['on_time_pct']:.2f} | "
                         f"{r['mean_lateness_min']:.2f} | {r['price_cny_per_kwh']:.3f} | {r['daytime_decisions']} |")
        lines.append("")
    n = results["full_day1"]["planned_trips"]
    lines += [f"完成率和准点率均以事先固定的 {n} 段计划行程为分母。"
              "平均迟延为已完成行程超过原定到达期限的分钟数，不迟到计 0。"
              "充电单价为累计实付金额除以计量电量，含当日结束尚未关闭会话已经交付的电量。LLM 决策列统计当日动作回复。", "",
              "## 干预生效记录", "",
              f"- 完整模型在首日由规则直接处理 {results['full_day1']['rule_preempted_events']} 个物理候选。"
              f"取消定时慢充发车分支后，有 {results['no_auto_departure']['scheduled_departures_withheld']} 段计划行程遇到该干预。",
              f"- 移除 COMMITTED 护盾时，有 {results['no_committed_shield']['commitment_filter_bypassed']} 个事件通过了原本会拦截它的护盾。",
              f"- 首日完整模型有 {results['full_day1']['decision_replies_with_episodic_recall']} 条决策检索到经历。"
              f"禁用经历后为 {results['no_episodic_memory']['decision_replies_with_episodic_recall']} 条。",
              f"- 首日完整模型接受了 {results['full_day1']['deferred_recharge_choices']} 次延后补能方案，实际发起了"
              f" {results['full_day1']['deferred_recharge_dispatches']} 次延后补能行程。",
              f"- 首夜完整模型写入 {results['full_day2']['first_night']['rule_count']} 条蒸馏规则，"
              f"{results['full_day2']['first_night']['personality_updates']} 辆车的至少一个人格参数发生变化。"
              f"冻结组分别为 {results['no_night_learning']['first_night']['rule_count']} 和 "
              f"{results['no_night_learning']['first_night']['personality_updates']}。"
              f"完整组的首夜学习使用 {results['full_day2']['first_night']['model_reply_count']} 条反思及日程回复。"
              f"次日有 {results['full_day2']['adjusted_departures']} 段和 {results['no_night_learning']['adjusted_departures']} 段"
              f"计划发车时间偏离原始日程，完整组的最大绝对调整为 {results['full_day2']['maximum_absolute_departure_shift_min']:g} 分钟。", "",
              "当前结果为主种子 42 的配对统计。各组分子、能源总量、日程变更及来源均记录在 `table7_data.json`。", "",
              "组件级逐项改动的设计参照 [Modular Agentic Planner 的 Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12485071/)。", ""]
    return "\n".join(lines)


def main():
    entry, = (row for row in load_json(BASE / "table5_data.json")["seeds"] if row["seed"] == SEED)
    anchor = Path(entry["manifest"])
    reference = load_json(anchor)
    selected = set(reference["decision_population"]["selected_vehicle_ids"])
    if len(selected) != 320:
        raise ValueError("Expected the Candidate 01 cohort of 320 policy vehicles")
    plan = fixed_trip_plan(reference, selected)
    manifests = {
        "full_day1": anchor,
        "system1_only": unique_manifest(HERE / "rule_runs" / "system1_only_seed42"),
        "no_episodic_memory": unique_manifest(HERE / "day1_runs" / "no_episodic_memory_seed42"),
    }
    for case in ("no_auto_departure", "no_committed_shield", "full_day2", "no_night_learning"):
        manifests[case] = unique_manifest(HERE / "variants" / f"{case}_seed{SEED}")
    results = {}
    for case, manifest in manifests.items():
        day = 2 if case in ("full_day2", "no_night_learning") else 1
        run = verify_run(reference, manifest, case, day)
        stats = metrics(manifest, run, day, plan, selected)
        if day == 2:
            verify_shared_day_one(anchor, manifest, run, case)
            stats["first_night"] = first_night(manifest, selected)
        results[case] = stats
    if (results["system1_only"]["daytime_decisions"] or results["no_episodic_memory"]["within_day_memory_queries"]
            or results["no_night_learning"]["first_night"] != dict(rule_count=0, personality_updates=0, model_reply_count=0)):
        raise ValueError("A disabled component was active in its ablation")
    (HERE / "table7_data.json").write_text(json.dumps({"seed": SEED, "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = render(results)
    (HERE / "table7.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
