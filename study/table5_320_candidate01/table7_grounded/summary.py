"""Validate the corrected runs and report the original, fixed Table 7 metrics."""

from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location
from math import isclose, isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("recurrent_summary", HERE.parent / "table7_recurrent/summary.py")
summary = module_from_spec(spec)
spec.loader.exec_module(summary)
summary.HERE = HERE
original_verify = summary.verify_scenario
original_render = summary.render


def verify_scenario(path, run, arm, training, protocol, digest, days):
    original_verify(path, run, arm, training, protocol, digest, days)
    study_drivers = protocol["policy_vehicles"]
    for day in range(1, days + 1):
        grid = run["distribution_network"]["days"][day - 1]
        if grid["solver_steps"] != {"optimal": protocol["durations"]["controller_steps_per_day"]}:
            raise ValueError(f"Incomplete power-flow solution on day {day}: {path}")
        bills = run["reflection_billing"][str(day)]
        recorded = defaultdict(list)
        for row in summary.csv_rows(path, "charging_events", day):
            if row["ID"] in bills:
                recorded[row["ID"]].append((float(row["Energy_kWh"]), float(row["Cost"])))
        for driver in study_drivers:
            bill = bills[driver]
            sessions = recorded[driver]
            # The session export rounds energy and bills to two decimals.
            tolerance = 0.005 * len(sessions) + 1e-8
            pairs = (("energy_kwh", sum(item[0] for item in sessions)),
                     ("paid_cny", sum(item[1] for item in sessions)))
            if any(not isclose(bill[key], total, rel_tol=0, abs_tol=tolerance) for key, total in pairs):
                raise ValueError(f"Daily meter did not match the charging ledger for {driver} on day {day}: {path}")
            price = bill["reference_cny_per_kwh"]
            if not isfinite(price) or (price > 0) != (bill["energy_kwh"] > 0):
                raise ValueError(f"Missing or invalid comparable tariff for {driver} on day {day}: {path}")
        if run["operations_by_day"][str(day)].get("congestion_adjusted_travel_quotes", 0) <= 0:
            raise ValueError(f"Live travel-time observations were not exercised on day {day}: {path}")


def render(protocol, results):
    lines = [original_render(protocol, results).rstrip(), "", "## 与前次实验的对照", "",
             "充电价格反思采用实际计量电费及同时段同类报价。出行时间预估使用相同执行路线的实时道路状态。"
             "夜间规则须引用该车的具体负面经历，并交由次日决策结合当时条件判断。"
             "车队、停运计划、评价窗口、指标及其分母沿用前次协议。", "",
             "| Configuration | 首夜人格更新（辆） | 首夜保留的蒸馏规则（条） |",
             "| --- | ---: | ---: |"]
    for arm, label in summary.ARMS.items():
        night = results[arm]["first_night"]
        lines.append(f"| {label} | {night['personality_updates']} | {night['rule_count']} |")
    full = results["full_day2"]
    wins = [name for name in summary.PRIMARY
            if full[name] is not None
            and all(stats[name] is not None and full[name] <= stats[name] for stats in results.values())]
    degraded = [label for arm, label in summary.ARMS.items() if arm != "full_day2"
                and any(full[name] is not None and results[arm][name] is not None
                        and full[name] < results[arm][name] for name in summary.PRIMARY)]
    lines += ["", f"完整模型在 {len(wins)}/{len(summary.PRIMARY)} 项指标取得最优或并列最优，"
              f"有 {len(degraded)}/{len(summary.ARMS) - 1} 组对照至少一项指标的表现逊于完整模型。"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    summary.verify_scenario = verify_scenario
    summary.render = render
    summary.main()
