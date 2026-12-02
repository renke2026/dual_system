"""Report the manuscript's four behavioral measures from the verified evaluation days."""

from collections import Counter
from datetime import datetime, timedelta
from math import fsum, isclose
from pathlib import Path
import json

from summary import summary


HERE = Path(__file__).resolve().parent
EVAL_DAY = 2


def measure(data, cohort):
    path = Path(data["manifest"])
    run = summary.load_json(path)
    window = run["physical_days"][EVAL_DAY - 1]
    day = str(EVAL_DAY)
    if (run["status"] != "completed" or run["completed_steps"] != 2880
            or set(run["decision_population"]["selected_vehicle_ids"]) != cohort
            or datetime.fromisoformat(window["end"]["time"]) - datetime.fromisoformat(window["start"]["time"])
            != timedelta(days=1)):
        raise ValueError(f"Unexpected evaluation window or cohort: {path}")

    episodes = Counter(row["Evaluation"] for row in summary.csv_rows(path, "episode_logs", EVAL_DAY)
                       if row["Agent_ID"] in cohort)
    episode_count = episodes.total()
    negative_count = episodes["REGRET"] + episodes["FAILURE"]
    calls = sum(row["Agent_ID"] in cohort and row["Call_Type"] == "decision"
                for row in summary.csv_rows(path, "llm_usage", EVAL_DAY))
    interventions = run["operations_by_day"][day].get("survival_overrides", 0)
    pure_rule = run["scientific_settings"]["ablation"]["baseline_mode"] == "pure_rule"
    if (interventions > calls or calls != data["daytime_decisions"] or (pure_rule and (calls or episode_count))):
        raise ValueError(f"Inconsistent decision or episode counts: {path}")

    meter = run["reflection_billing"][day]
    cost = fsum(meter[driver]["paid_cny"] for driver in sorted(cohort))
    energy = fsum(meter[driver]["energy_kwh"] for driver in sorted(cohort))
    # The per-session ledger is rounded to cents and hundredths of a kWh.
    session_count = sum(row["ID"] in cohort for row in summary.csv_rows(path, "charging_events", EVAL_DAY))
    maximum_rounding = 0.005 * session_count + 1e-8
    if (not isclose(energy, data["metered_kwh"], rel_tol=0, abs_tol=maximum_rounding)
            or not isclose(cost, data["metered_charge_spending_cny"], rel_tol=0, abs_tol=maximum_rounding)):
        raise ValueError(f"The metered totals and charging ledger disagree: {path}")

    return dict(avg_delay_min=data["mean_lateness_min"], completed_trips=data["completed_trips"],
                avg_cost_cny_per_kwh=cost / energy if energy else None, energy_kwh=energy, paid_cny=cost,
                regret_rate_pct=100 * negative_count / episode_count if episode_count else None,
                negative_episodes=negative_count, episode_count=episode_count, episode_labels=dict(episodes),
                emergency_intervention_pct=100 * interventions / calls if calls else None,
                interventions=interventions, system2_decisions=calls, evaluation_manifest=str(path))


def render(rows):
    keys = ("avg_delay_min", "avg_cost_cny_per_kwh", "regret_rate_pct", "emergency_intervention_pct")
    minima = {key: min(row[key] for row in rows.values() if row[key] is not None) for key in keys}
    lines = ["# Table 7. Behavioral ablation of architectural components", "",
             "37 节点 SUMO–配电网完整场景，同一批 26 辆策略车，六组各评估完整 24 小时。"
             "各组均完成 84 段原定行程。", "",
             "| Configuration | Avg. Delay ↓ (min) | Avg. Cost ↓ (CNY/kWh) | Regret Rate ↓ (%) | Emergency Interven. ↓ (%) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, label in summary.ARMS.items():
        row = rows[arm]
        values = [f"{row[key]:.{digits}f}" if row[key] is not None else "—"
                  for key, digits in zip(keys, (4, 3, 2, 2))]
        for index, numerator, denominator in ((2, "negative_episodes", "episode_count"),
                                               (3, "interventions", "system2_decisions")):
            if row[denominator]:
                values[index] += f" ({row[numerator]}/{row[denominator]})"
        values = [f"**{value}**" if row[key] == minima[key] else value for key, value in zip(keys, values)]
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines += ["", "平均迟到按原定到达期限逐秒计算，准时和提前到达均计零。度电成本为实付费用除以实充电量。"
              "后悔率以 `FAILURE` 或 `REGRET` 标记的经历数除以已评价经历数。"
              "紧急干预率以因电量不足而被 System 1 拦下的 System 2 出发或离桩动作数除以当日 System 2 决策数。"
              "纯规则组的两项分母均为零，以 — 标示。括号报告计数及其分母。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    verified = summary.load_json(HERE / "table7_data.json")
    cohort = set(verified["protocol"]["policy_vehicles"])
    results = {arm: measure(verified["results"][arm], cohort) for arm in summary.ARMS}
    report = render(results)
    (HERE / "table7_original_metrics.md").write_text(report, encoding="utf-8")
    (HERE / "table7_original_metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                                                        encoding="utf-8")
    print(report)
