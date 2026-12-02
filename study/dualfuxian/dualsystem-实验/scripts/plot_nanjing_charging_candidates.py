"""Render the Figure 5 charging comparisons available for one SUMO workday."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from audit_panel_alignment import require_matplotlib_panel_alignment
from plot_nanjing_foundation import OBSERVED, SIMULATED, shares


def simulated_shares(values):
    return shares(values) if any(values) else np.zeros(len(values))


def hourly_profile(axis, simulated, observed, ylabel):
    hours = np.arange(24) + .5
    axis.plot(hours, shares(observed), color=OBSERVED, ls="--")
    if any(simulated):
        axis.plot(hours, shares(simulated), color=SIMULATED)
    axis.set(xlim=(0, 24), ylim=(0, None), xticks=np.arange(0, 25, 6),
             xlabel="时刻（小时）", ylabel=ylabel)


def grouped_sessions(axis, simulated, observed, labels, xlabel):
    positions = np.arange(len(simulated))
    axis.bar(positions - .17, shares(observed), .30, color=OBSERVED, alpha=.78)
    if any(simulated):
        axis.bar(positions + .17, shares(simulated), .30, color=SIMULATED)
    axis.set(xticks=positions, xticklabels=labels, ylim=(0, None),
             xlabel=xlabel, ylabel="会话占比（%）")


def soc_histogram(axis, simulated, edges, xlabel, ylabel, ceiling, observed=None):
    edges_percent = 100 * np.asarray(edges)
    if observed is not None:
        axis.stairs(shares(observed), edges_percent, baseline=None, color=OBSERVED, ls="--")
    if any(simulated):
        axis.stairs(shares(simulated), edges_percent, baseline=None, color=SIMULATED)
    axis.set(xlim=(0, 100), ylim=(0, ceiling), xticks=np.arange(0, 101, 20),
             yticks=np.arange(0, ceiling, 10), xlabel=xlabel, ylabel=ylabel)


def hourly_errors(fit):
    if fit is None:
        return "无可比较的仿真样本"
    r = fit["pearson_r"]
    correlation = fr"Pearson $r={r:.3f}$" if r is not None else "Pearson r 未定义"
    return f"{correlation}  ·  时段 MAE {fit['mean_abs_hourly_error_pp']:.2f} 个百分点"


def distribution_errors(fit):
    if fit["mean_abs_share_error_pp"] is None:
        return "无可比较的仿真样本"
    return (f"分箱 MAE {fit['mean_abs_share_error_pp']:.2f}"
            f"  ·  最大累计差 {fit['max_abs_cumulative_error_pp']:.2f} 个百分点")


def plot(evidence, formal, output):
    run, = evidence["runs"]
    if (formal["simulation_manifest"] != run["manifest"]
            or formal["duration_reference"] != evidence["charging_reference"]):
        raise ValueError("All panels must use the same simulation and published orders")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.size": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
        "axes.labelpad": 3, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.45,
    })
    figure, grid = plt.subplots(4, 2, figsize=(7.15, 9.65))
    figure.subplots_adjust(left=.107, right=.977, bottom=.088, top=.874, hspace=.77, wspace=.32)
    axes = list(grid.flat)
    load, starts, duration, energy, arrival, departure, private_end, event_arrival = axes

    private_start = run["private_charge_start_time"]
    total_reference = formal["hourly_charging_energy_reference"]
    cohort_size = formal.get("policy_cohort_size")
    hourly_profile(load, formal["hourly_combined_charging_kwh"], total_reference["percent_by_hour"],
                   "占全天充电电量（%）")
    weighted_load = formal.get("hourly_standardized_charging_weight")
    if weighted_load and any(weighted_load):
        load.plot(np.arange(24) + .5, shares(weighted_load), color=SIMULATED, ls=":")
    expanded_load = formal.get("hourly_stratified_energy_estimate_kwh")
    if expanded_load and any(expanded_load):
        load.plot(np.arange(24) + .5, shares(expanded_load), color="#647240", ls="-.")
    load.set_ylim(0, 1.05 * max(np.max(line.get_ydata()) for line in load.lines))
    hourly_profile(starts, private_start["simulated_counts_by_hour"],
                   evidence["private_charge_start_reference"]["percent_by_hour"],
                   "占全天启动次数（%）")

    orders = formal["duration_reference"]
    operation = formal["operating_fast_charge_duration"]
    grouped_sessions(duration, operation["duration_counts"], orders["duration_counts"],
                     ("<20", "20–90", "(90, 120]"), "会话时长（min）")
    duration.set(ylim=(0, 100), yticks=np.arange(0, 101, 20))
    grouped_sessions(energy, operation["energy_counts"], orders["energy_counts"],
                     ("<10", "10–20", "20–40", "40–60", "60–90", "(90, 200]"), "单次电量（kWh）")

    national_arrival = formal["national_taxi_arrival_reference"]
    national_departure = formal["national_taxi_departure_reference"]
    operating_arrival = formal["paired_completed_fast_charge_arrival_soc"]
    operating_departure = formal["paired_completed_fast_charge_departure_soc"]
    operating_edges = national_arrival["bin_edges_soc"]
    operating_ceiling = 1.13 * max(simulated_shares(values).max() for values in (
        operating_arrival["simulated_counts"], operating_departure["simulated_counts"],
        national_arrival["fast_charge_percent_by_bin"],
    ))
    soc_histogram(arrival, operating_arrival["simulated_counts"], operating_edges,
                  "逐车平均到站 SoC（%）", "车辆占比（%）", operating_ceiling,
                  observed=national_arrival["fast_charge_percent_by_bin"])
    soc_histogram(departure, operating_departure["simulated_counts"], operating_edges,
                  "逐车平均离开 SoC（%）", "车辆占比（%）", operating_ceiling)
    observed_end = 100 * national_departure["mean_end_soc"]
    mean_end = operating_departure["simulated_mean_soc"]
    simulated_end = 100 * mean_end if mean_end is not None else None
    departure.axvline(observed_end, color=OBSERVED, ls="--", lw=1.2)

    private_charge_end = run["private_charge_end_soc"]
    private_end_reference = evidence["private_charge_end_reference"]
    private_bins = private_end_reference["bins_soc"]
    private_edges = [private_bins[0][0]] + [high for _, high in private_bins]
    sessions_at_arrival = run["operating_fast_arrival_soc"]
    event_ceiling = 1.13 * max(simulated_shares(values).max() for values in (
        private_charge_end["end_soc_counts"], private_end_reference["percent_by_bin"],
        sessions_at_arrival["arrival_soc_counts"],
    ))
    soc_histogram(private_end, private_charge_end["end_soc_counts"], private_edges,
                  "单次充电终止 SoC（%）", "会话占比（%）", event_ceiling,
                  observed=private_end_reference["percent_by_bin"])
    soc_histogram(event_arrival, sessions_at_arrival["arrival_soc_counts"], sessions_at_arrival["bin_edges_soc"],
                  "单次快充到站 SoC（%）", "会话占比（%）", event_ceiling)

    n_private_starts = sum(private_start["simulated_counts_by_hour"])
    n_private_end = private_charge_end["completed_sessions"]
    n_operating_vehicles = operating_arrival["simulated_vehicle_days"]
    n_operating_sessions = sessions_at_arrival["sessions_started"]
    end_metric = "无可比较的仿真样本"
    if simulated_end is not None:
        mean_delta = f"{simulated_end - observed_end:+.2f}".replace("-", "−")
        end_metric = f"仿真 {simulated_end:.1f}% · 实测 {observed_end:.1f}% · 差 {mean_delta} 个百分点"
    event_median = sessions_at_arrival["arrival_soc_q25_q50_q75"]
    event_metric = (f"仿真 {n_operating_sessions} 次 · 中位数 {100 * event_median[1]:.1f}%"
                    if event_median is not None else "无仿真样本")
    energy_metric = distribution_errors(operation["energy_distribution_error"])
    support = operation.get("energy_within_calibration_support")
    if support and support["distribution_error"]["mean_abs_share_error_pp"] is not None:
        full = operation["energy_distribution_error"]["mean_abs_share_error_pp"]
        conditional = support["distribution_error"]["mean_abs_share_error_pp"]
        energy_metric = f"全档 MAE {full:.2f}  ·  <{support['upper_kwh']} kWh 内 {conditional:.2f} 个百分点"
    load_source = "七城工作日（2020–2021）· Zhan 等分车型曲线加权"
    load_metric = hourly_errors(formal["hourly_charging_energy_fit"])
    if cohort_size:
        raw_fit = formal["hourly_raw_charging_energy_fit"]
        weighted_fit = formal["hourly_charging_energy_fit"]
        load_metric = hourly_errors(raw_fit)
        if weighted_fit is not None and weighted_fit["pearson_r"] is not None:
            load_source = fr"七城工作日 · 点线固定权重 $r={weighted_fit['pearson_r']:.3f}$"
            sample_fit = formal.get("hourly_stratified_energy_fit")
            if sample_fit is not None and sample_fit["pearson_r"] is not None:
                load_source = (fr"七城 · 点线固定权重 $r={weighted_fit['pearson_r']:.3f}$"
                               fr" · 点划线分层 $r={sample_fit['pearson_r']:.3f}$")
    captions = [
        ("私家车与营运车分时充电电量", load_source, load_metric),
        ("私家车分时充电启动", f"南京（2018）· WRI 图 11 · 仿真 {n_private_starts} 次",
         hourly_errors(private_start["hourly_fit"])),
        ("营运车快充会话时长", f"南京（2021）· 快充订单表 8 · 仿真 {operation['duration_sample_n']} 次",
         distribution_errors(operation["duration_distribution_error"])),
        ("营运车单次快充电量", f"南京（2021）· 快充订单表 9 · 仿真 {operation['energy_sample_n']} 次",
         energy_metric),
        ("营运车逐车平均快充到站 SoC", f"全国纯电出租车（2021）· 图 5.43 · 仿真 {n_operating_vehicles} 辆",
         distribution_errors(operating_arrival["distribution_error"])),
        ("营运车逐车平均快充离开 SoC", "全国纯电出租车（2021）· 图 6.21 · 快慢充合计月均",
         end_metric),
        ("私家车单次充电终止 SoC", f"南京（2018）· WRI 图 14 · 已结束 {n_private_end} 次"
         + (f" · 跨日未结束 {private_charge_end['open_sessions']} 次" if private_charge_end.get("open_sessions") else ""),
         distribution_errors(private_charge_end["distribution_error"])),
        ("营运车单次快充到站 SoC", "仅展示仿真会话分布", event_metric),
    ]
    panel_ids = list("ABCDEFGH")
    for axis, letter, (title, source, metric) in zip(axes, panel_ids, captions):
        axis.set_title(f"{letter}   {title}", loc="left", fontsize=9.8, fontweight="bold", pad=24)
        axis.text(0, 1.129, source, transform=axis.transAxes, va="bottom", color="#404B56", fontsize=7.4)
        axis.text(0, 1.022, metric, transform=axis.transAxes, va="bottom", color="#404B56", fontsize=7.4)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E8ECEF", lw=.55)

    figure.text(.107, .978, "图 5 候选子图", fontsize=13, fontweight="bold", va="top")
    simulated_label = "双系统仿真" if formal.get("policy_cohort_strategy") == "full" else "规则仿真"
    if cohort_size:
        simulated_label += f"（{cohort_size} 辆）"
    subtitle = f"37 节点 SUMO · {simulated_label} · 同一工作日 · 预设日初电量"
    figure.text(.107, .951, subtitle,
                fontsize=8, color="#404B56", va="top")
    figure.legend(handles=[
        (Line2D([], [], color=OBSERVED, ls="--"), Patch(facecolor=OBSERVED, alpha=.78)),
        (Line2D([], [], color=SIMULATED), Patch(facecolor=SIMULATED)),
    ], labels=["实测参照", simulated_label], handler_map={tuple: HandlerTuple(ndivide=None)},
        loc="lower center", bbox_to_anchor=(.5, .018), ncols=2, handlelength=3)

    output.parent.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(figure, axes=axes, panel_ids=panel_ids,
                                       json_out=output.with_suffix(".alignment.json"), strict=True)
    figure.savefig(output.with_suffix(".pdf"))
    figure.savefig(output.with_suffix(".svg"))
    figure.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--formal-source-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output path without extension")
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    formal = json.loads(args.formal_source_data.read_text(encoding="utf-8"))
    plot(evidence, formal, args.output)


if __name__ == "__main__":
    main()
