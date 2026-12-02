"""Compare operational measures from the six matched evaluation days."""

from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean
import json

from original_metrics import measure as measure_original_metrics
from summary import summary


HERE = Path(__file__).resolve().parent
DISPLAY = (
    ("departure_to_arrival_min", "计划出发至实到 ↓（min/段）", ".3f"),
    ("avg_cost_cny_per_kwh", "平均度电成本 ↓（元/kWh）", ".4f"),
    ("normalized_charging_cost_cny_per_driver", "电量折算成本 ↓（元/车）", ".3f"),
)


def measure(data, protocol, history):
    cohort = set(protocol["policy_vehicles"])
    planned = summary.fixed_trip_plan(history, cohort)
    path = Path(data["manifest"])
    run = summary.load_json(path)
    if run["status"] != "completed" or run["completed_steps"] != 2880 or len(planned) != data["planned_trips"]:
        raise ValueError(f"Expected the audited full evaluation day: {path}")
    day_offset = timedelta(days=1)
    one_step = run["scientific_settings"]["simulation"]["step_minutes"] * 60
    arrival_times = []
    missed = data["non_arrivals"]
    for row in summary.csv_rows(path, "activity_outcomes", 2):
        key = (row["Agent_ID"], row["Trip_ID"])
        if key not in planned or row["Status"] != "arrived":
            continue
        depart, deadline = planned[key]
        arrival = datetime.fromisoformat(row["Actual_Arrival"])
        arrival_times.append((arrival - depart - day_offset).total_seconds() / 60)
        missed += (arrival - deadline - day_offset).total_seconds() > one_step
    if len(arrival_times) != data["completed_trips"] or any(value < 0 for value in arrival_times):
        raise ValueError(f"The departure and arrival records could not be aligned: {path}")

    start = datetime.fromisoformat(run["physical_days"][1]["start"]["time"])
    end = start + day_offset
    dwell = queue = 0.0
    zeros = closed = observed = 0
    for row in summary.csv_rows(path, "charging_events", 2):
        if row["ID"] not in cohort or row["Station_Type"] != "FCS" or not row["Station_Arrival"]:
            continue
        arrival = datetime.fromisoformat(row["Station_Arrival"])
        stop = datetime.fromisoformat(row["Disconnected_At"] or row["Observed_Until"])
        connected = datetime.fromisoformat(row["Connected_At"]) if row["Connected_At"] else stop
        dwell += max(0, (min(end, stop) - max(start, arrival)).total_seconds()) / 60
        queue += max(0, (min(end, stop, connected) - max(start, arrival)).total_seconds()) / 60
        if start <= arrival < end:
            observed += 1
            if row["Session_End_Status"] == "completed":
                closed += 1
                zeros += not row["First_Positive_Power"]
    return dict(
        departure_to_arrival_min=mean(arrival_times), commitments_missed_by_one_step=missed,
        fast_charge_dwell_min_per_driver=dwell / len(cohort), fast_charge_queue_min_per_driver=queue / len(cohort),
        zero_delivery_visits=zeros, closed_fast_charge_visits=closed, recorded_fast_charge_visits=observed,
        normalized_charging_cost_cny_per_driver=data["normalized_charging_cost_cny_per_driver"],
        price_cny_per_kwh=data["price_cny_per_kwh"], mean_lateness_min=data["mean_lateness_min"],
        feeder_peak_mw=max(float(row["Total_Load_MW"]) for row in summary.csv_rows(path, "grid_intervals", 2)),
        planned_trips=data["planned_trips"], completed_trips=data["completed_trips"], manifest=str(path),
    )


def table(rows, columns):
    best = {key: min(row[key] for row in rows.values()) for key, _, _ in columns}
    labels = [title for _, title, _ in columns]
    lines = ["| Configuration | " + " | ".join(labels) + " |",
             "| --- | " + " | ".join(["---:"] * len(columns)) + " |"]
    for arm, label in summary.ARMS.items():
        row = rows[arm]
        values = [format(row[key], style) for key, _, style in columns]
        values = [f"**{value}**" if row[key] == best[key] else value for value, (key, _, _) in zip(values, columns)]
        lines.append(f"| {label} | {' | '.join(values)} |")
    return lines


def main():
    original = summary.load_json(HERE / "table7_data.json")
    protocol = original["protocol"]
    history = summary.load_json(Path(original["history_manifest"]))
    cohort = set(protocol["policy_vehicles"])
    rows = {}
    for arm, data in original["results"].items():
        costs = measure_original_metrics(data, cohort)
        unit_cost = costs["avg_cost_cny_per_kwh"]
        if unit_cost is None:
            raise ValueError(f"Average charging cost requires positive metered energy: {arm}")
        rows[arm] = measure(data, protocol, history) | {"avg_cost_cny_per_kwh": unit_cost}
    full = rows["full_day2"]
    optimal = {key: all(full[key] <= row[key] for row in rows.values()) for key, _, _ in DISPLAY}
    poorer = {arm: any(full[key] < row[key] for key, _, _ in DISPLAY) for arm, row in rows.items() if arm != "full_day2"}
    trip_counts = {row["planned_trips"] for row in rows.values()}
    all_completed = len(trip_counts) == 1 and all(row["completed_trips"] == row["planned_trips"] for row in rows.values())
    lines = ["# Table 7. Behavioral ablation of architectural components", "",
             f"37 节点 SUMO–配电网完整场景，种子 {protocol['seed']}，同一批 {len(cohort)} 辆策略车。"
             "每组评价完整 24 小时。下表为基于同一评价日的描述性对照。"]
    if all_completed:
        lines[-1] += f"各组均完成 {full['planned_trips']} 段原定行程。"
    lines += ["", *table(rows, DISPLAY), "",
              "计划出发至实到按完成的计划行程取均值，包含出发等待和途中补能。"
              "平均度电成本为总实付充电费用除以总实充电量。"
              f"电量折算成本按 {protocol['closing_battery_cny_per_kwh']:.4f} 元/kWh 计入相对日初的电量缺口或抵扣结余，"
              "再按车求均值。", "",
              "原稿的平均迟到、后悔率和紧急干预率另见 `table7_original_metrics.md`。", ""]
    report = "\n".join(lines)
    (HERE / "table7_operational_metrics.md").write_text(report, encoding="utf-8")
    data = dict(results=rows, full_model_optimal=optimal, comparator_worse_on_at_least_one_metric=poorer)
    (HERE / "table7_operational_metrics.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
