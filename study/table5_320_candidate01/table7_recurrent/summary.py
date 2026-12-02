"""Verify the common experiment, then report the six evaluated full days."""

from datetime import datetime, timedelta
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "table7_components"))
from report import (ARMS, csv_rows, first_night, first_night_inputs, fixed_trip_plan, load_json, metrics, scheduled_starts,
                    unique_manifest, verify_first_night_updates, verify_shared_day_one)


PRIMARY = ("critical_miss_pct", "mean_lateness_min", "normalized_charging_cost_cny_per_driver")


def verify_scenario(path, run, arm, training, protocol, digest, day):
    if (run["status"] != "completed" or run["completed_steps"] != day * 1440
            or run["runtime"]["seed"] != protocol["seed"] or run["runtime"]["traffic_engine"] != "sumo"
            or run["runtime"]["day_boundary"] != "reset"
            or run["decision_population"]["selected_vehicle_ids"] != protocol["policy_vehicles"]
            or run["source_sha256"] != training["source_sha256"] or run["inputs"] != training["inputs"]):
        raise ValueError(f"Incomplete or unmatched scene: {path}")
    record = run["table7_recurrent"]
    if (record["protocol_sha256"] != digest or record["arm"] != arm
            or record["adapter_sha256"] != training["table7_recurrent"]["adapter_sha256"]):
        raise ValueError(f"Different intervention source or protocol: {path}")
    expected = training["scientific_settings"] | {
        "simulation": training["scientific_settings"]["simulation"] | {"days": day}}
    if arm == "system1_only":
        expected["ablation"] = expected["ablation"] | dict(
            baseline_mode="pure_rule", baseline_no_cognitive_state=True, freeze_nightly_learning=True)
        if run["recorded_replies"]:
            raise ValueError("The rule-only arm invoked a model")
    elif run["effective_local_server"] != training["effective_local_server"]:
        raise ValueError(f"The local model changed: {path}")
    if run["scientific_settings"] != expected:
        raise ValueError(f"The scientific configuration changed: {path}")


def observed_supply(path, run, protocol, day):
    # Supply control uses the interval start, while the station ledger is labeled at its end.
    declared = {(window["station"], (minute + 1) % 1440) for window in protocol["interruptions"]
                for minute in range(window["start_minute"], window["end_minute"])}
    observed = set()
    occupied = 0
    for row in csv_rows(path, "station_stats", day):
        hour, minute = (int(value) for value in row["Time"].split(":"))
        if float(row["Limit_Factor"]) == protocol["power_fraction"]:
            observed.add((row["Station_ID"], hour * 60 + minute))
            occupied += int(row["Occupied_Slots"]) > 0
    stats = run["distribution_network"]["days"][day - 1]
    if (declared != observed or sum(stats["solver_steps"].values()) != 1440
            or run["operations_by_day"][str(day)]["study_interrupted_station_minutes"] != len(declared)):
        raise ValueError(f"Outages or full-day grid intervals disagreed with the protocol: {path}")
    return dict(interrupted_station_minutes=len(declared), occupied_interrupted_station_minutes=occupied,
                curtailed_kwh=sum(float(row["Curtailed_Charging_kWh"]) for row in csv_rows(path, "grid_intervals", day)))


def measure(path, run, plan, cohort, protocol):
    result = metrics(path, run, 2, plan, cohort)
    if result["planned_trips_not_in_activity_log"]:
        raise ValueError(f"A planned trip is unaccounted for: {path}")
    day = timedelta(days=1)
    critical = len(plan) - result["completed_trips"]
    late = []
    for row in csv_rows(path, "activity_outcomes", 2):
        key = (row["Agent_ID"], row["Trip_ID"])
        if key not in plan or row["Status"] != "arrived":
            continue
        delay = max(0., (datetime.fromisoformat(row["Actual_Arrival"]) - plan[key][1] - day).total_seconds() / 60)
        late.append(delay)
        critical += delay > protocol["critical_lateness_minutes"]
    inventory = run["study_battery_kwh"]["2"]
    opening = sum(inventory[name]["opening"] for name in sorted(cohort))
    terminal = sum(inventory[name]["terminal"] for name in sorted(cohort))
    normalized = result["metered_charge_spending_cny"] + protocol["closing_battery_cny_per_kwh"] * (opening - terminal)
    midnight = datetime.fromisoformat(run["physical_days"][1]["start"]["time"]).replace(hour=0, minute=0, second=0, microsecond=0)
    windows = {window["station"]: (midnight + timedelta(minutes=window["start_minute"]),
                                    midnight + timedelta(minutes=window["end_minute"]))
               for window in protocol["interruptions"]}
    interrupted_connection_minutes = 0.
    for row in csv_rows(path, "charging_events", 2):
        if row["ID"] in cohort and row["Connected_At"] and row["Station_ID"] in windows:
            first, last = windows[row["Station_ID"]]
            connected = datetime.fromisoformat(row["Connected_At"])
            disconnected = datetime.fromisoformat(row["Disconnected_At"] or row["Observed_Until"])
            interrupted_connection_minutes += max(0., (min(disconnected, last) - max(connected, first)).total_seconds() / 60)
    return dict(result, critical_misses=critical, critical_miss_pct=100 * critical / len(plan),
                non_arrivals=len(plan) - result["completed_trips"], max_lateness_min=max(late, default=None),
                interrupted_connection_minutes=interrupted_connection_minutes,
                opening_battery_kwh=opening, terminal_battery_kwh=terminal,
                normalized_charging_cost_cny_per_driver=normalized / len(cohort))


def render(protocol, results):
    best = {name: min(row[name] for row in results.values() if row[name] is not None) for name in PRIMARY}
    lines = ["# Table 7. Behavioral ablation under recurring fast-charger interruptions", "",
             f"37 节点 SUMO–配电网完整联仿真，种子 {protocol['seed']}。每组的评价覆盖完整 24 小时。"
             f"全部 {len(protocol['policy_vehicles'])} 辆策略车共 {protocol['planned_trips']} 段计划行程。"
             "车辆由名义运行中充电会话与预定停运窗口重叠的条件确定。各组共用初始 SoC、日程、背景出行及停运时段。"
             "五个 Qwen 组共享首日经历，按配置分别撤掉一个组件。", "",
             "| Configuration | 严重迟到或未到达 ↓ | 平均迟延 ↓（min） | 日末电量折算成本 ↓（元/车） |",
             "| --- | ---: | ---: | ---: |"]
    for arm, label in ARMS.items():
        row = results[arm]
        fields = [f"{row['critical_miss_pct']:.2f}%（{row['critical_misses']}/{row['planned_trips']}）",
                  f"{row['mean_lateness_min']:.3f}" if row["mean_lateness_min"] is not None else "—",
                  f"{row['normalized_charging_cost_cny_per_driver']:.3f}"]
        fields = [f"**{value}**" if row[k] == best[k] else value for k, value in zip(PRIMARY, fields)]
        lines.append(f"| {label} | {' | '.join(fields)} |")
    lines += ["", f"严重迟到指超过原定到达期限 {protocol['critical_lateness_minutes']} 分钟。"
              "平均迟延对完成行程的正迟延求均值，准时计零。"
              f"折算成本以实际账单为基础，按 {protocol['closing_battery_cny_per_kwh']:.4f} 元/kWh 对日末电量缺口计费、对结余抵扣，再按车辆求均值。", "",
              "## 过程核验", "",
              "| Configuration | 未到达数 | 迟到数（含未到达） | 实付电费（元） | 日末减日初电量（kWh） | 策略车接枪停运时间（车·min） |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in ARMS.items():
        row = results[arm]
        lines.append(f"| {label} | {row['non_arrivals']} | {row['planned_trips'] - row['on_time_trips']} | "
                     f"{row['metered_charge_spending_cny']:.2f} | {row['terminal_battery_kwh'] - row['opening_battery_kwh']:.2f} | "
                     f"{row['interrupted_connection_minutes']:.1f} |")
    return "\n".join(lines) + "\n"


def main():
    protocol_path = HERE / "protocol.json"
    protocol = load_json(protocol_path)
    stamp = sha256(protocol_path.read_bytes()).hexdigest()
    history = unique_manifest(HERE / "runs/training")
    training = load_json(history)
    verify_scenario(history, training, "training", training, protocol, stamp, 1)
    first_day_supply = observed_supply(history, training, protocol, 1)
    cohort = set(protocol["policy_vehicles"])
    plan = fixed_trip_plan(training, cohort)
    timetable = {key: (starts + timedelta(days=1)).isoformat() for key, (starts, _) in plan.items()}
    replay_prefix = first_night_inputs(history)
    opening = training["study_battery_kwh"]["1"]
    results = {}
    for arm in ARMS:
        path = unique_manifest(HERE / "runs" / arm)
        run = load_json(path)
        verify_scenario(path, run, arm, training, protocol, stamp, 2)
        if scheduled_starts(path, plan) != timetable:
            raise ValueError(f"The original departure schedule was modified: {path}")
        if any(not isclose(run["study_battery_kwh"]["2"][name]["opening"], opening[name]["opening"], abs_tol=1e-9)
               for name in cohort):
            raise ValueError(f"The initial SoC changed: {path}")
        if arm != "system1_only":
            verify_shared_day_one(history, path, run, "full_day2")
            verify_first_night_updates(history, path, arm)
            if first_night_inputs(path)[:len(replay_prefix)] != replay_prefix:
                raise ValueError(f"The common first-day or overnight replies changed: {path}")
        results[arm] = measure(path, run, plan, cohort, protocol)
        results[arm]["supply"] = observed_supply(path, run, protocol, 2)
        results[arm]["first_night"] = first_night(path, cohort)
    if results["no_retrieval"]["decision_replies_with_episodic_recall"]:
        raise ValueError("The no-retrieval model retrieved memory during evaluation")
    if results["fixed_personality"]["first_night"]["personality_updates"] or results["no_distillation"]["first_night"]["rule_count"]:
        raise ValueError("A targeted ablation did not activate")
    data = dict(protocol=protocol, history_manifest=str(history), history_supply=first_day_supply, results=results)
    (HERE / "table7_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = render(protocol, results)
    (HERE / "table7.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
