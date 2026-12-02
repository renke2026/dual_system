"""Plot charging distributions with empirical references for a matched policy comparison."""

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
from matplotlib.ticker import MaxNLocator

from audit_panel_alignment import require_matplotlib_panel_alignment
from plot_nanjing_charging_policy_comparison import POLICY_STYLE as FOUR_POLICY_STYLE
from plot_nanjing_charging_policy_comparison import metric_text
from plot_nanjing_foundation import OBSERVED, SIMULATED, shares


THREE_POLICY_STYLE = {
    "full": ("双系统", SIMULATED, "-", 1.6),
    "rule": ("纯规则", "#B25624", "-.", 1.15),
    "mnl": ("MNL", "#754C90", (0, (2.3, 1.6)), 1.25),
}
INK = "#18232E"
SUBDUED = "#414E5C"
TAXI_FACE = "#F7F9FA"
TAXI_EDGE = "#657282"
OBSERVED_LINE = (0, (3.2, 2.1))
OBSERVED_WIDTH = 1.25


def annotate_panel(axis, letter, title, source, label, values):
    def place(message, x, offset, *, indent=0, **style):
        axis.annotate(message, (x, 1), xycoords="axes fraction", xytext=(indent, offset),
                      textcoords="offset points", va="baseline", annotation_clip=False, **style)

    place(letter, 0, 24, fontsize=8, fontweight="bold", color=INK)
    place(title, 0, 24, indent=12, fontsize=7, fontweight="bold", color=INK)
    place(source, 0, 14, fontsize=6.35, color=SUBDUED)
    place(label, 0, 4, fontsize=6.2, color=SUBDUED)
    columns = np.linspace(.33 if len(values) == 4 else .44, .90, len(values))
    for x, value in zip(columns, values, strict=True):
        place(value, x, 4, ha="center", fontsize=6.2, color=INK)


def hourly_panel(axis, observed, values, ylabel, styles):
    hours = np.arange(24) + .5
    axis.plot(hours, shares(observed), color=OBSERVED, ls=OBSERVED_LINE, lw=OBSERVED_WIDTH, zorder=4)
    for policy, (_, color, pattern, width) in styles.items():
        axis.plot(hours, shares(values[policy]), color=color, ls=pattern, lw=width,
                  zorder=5 if policy == "full" else 3)
    axis.set(xlim=(0, 24), ylim=(0, None), xticks=np.arange(0, 25, 6),
             xlabel="时刻（h）", ylabel=ylabel)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def session_panel(axis, observed, values, labels, xlabel, styles, taxi_orders=None):
    positions = np.arange(len(observed))
    groups = [(observed, dict(color=OBSERVED, alpha=.78))]
    if taxi_orders is not None:
        groups.append((taxi_orders, dict(facecolor=TAXI_FACE, edgecolor=TAXI_EDGE, lw=.65)))
    groups.extend((values[policy], dict(color=color)) for policy, (_, color, _, _) in styles.items())
    width = .86 / len(groups)
    for column, (data, style) in enumerate(groups):
        centers = positions + (column - (len(groups) - 1) / 2) * width
        axis.bar(centers, shares(data), width * .89, **style)
    axis.set(xticks=positions, xticklabels=labels, xlim=(-.52, len(positions) - .48),
             ylim=(0, None), xlabel=xlabel, ylabel="会话占比（%）")
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def soc_panel(axis, observed, edges, values, xlabel, ylabel, styles):
    edges = 100 * np.asarray(edges)
    axis.stairs(shares(observed), edges, baseline=None, color=OBSERVED, ls=OBSERVED_LINE,
                lw=OBSERVED_WIDTH, zorder=4)
    for policy, (_, color, pattern, width) in styles.items():
        axis.stairs(shares(values[policy]), edges, baseline=None, color=color, ls=pattern, lw=width,
                    zorder=5 if policy == "full" else 3)
    axis.set(xlim=(0, 100), ylim=(0, None), xticks=np.arange(0, 101, 20),
             xlabel=xlabel, ylabel=ylabel)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))


def matched_charging_data(comparison, policies):
    results = comparison["policies"]
    formal = {key: results[key]["figure_data"]["figure_data"] for key in policies}
    evidence = {key: results[key]["figure_data"]["evidence"] for key in policies}
    runs = {key: evidence[key]["runs"][0] for key in policies}
    first = formal["full"]
    observed = evidence["full"]
    cohort_size = comparison["policy_cohort_size"]
    for method in policies:
        if formal[method]["policy_cohort_size"] != cohort_size:
            raise ValueError(f"The cohort size differs for {method}")
        for key in ("hourly_charging_energy_reference", "duration_reference", "national_taxi_arrival_reference",
                    "sample_expansion_strata"):
            if formal[method][key] != first[key]:
                raise ValueError(f"The calibration reference or sampling weights differ for {method}")
        for key in ("private_charge_start_reference", "private_charge_end_reference"):
            if evidence[method][key] != observed[key]:
                raise ValueError(f"The private-car reference differs for {method}")
    return formal, observed, runs


def plot(comparison, output, configuration_label=None):
    results = comparison["policies"]
    if results.keys() == FOUR_POLICY_STYLE.keys():
        styles = FOUR_POLICY_STYLE
    elif results.keys() == THREE_POLICY_STYLE.keys():
        styles = THREE_POLICY_STYLE
    else:
        raise ValueError("The figure requires matched full, rule and MNL results, with optional event LLM")
    formal, observed, runs = matched_charging_data(comparison, styles)
    first = formal["full"]
    cohort_size = comparison["policy_cohort_size"]
    metrics = {key: results[key]["metrics"] for key in styles}

    def metric(field, digits=2, n_field=None, *, detail=None):
        return [
            metric_text(row[field] if detail is None else row[field][detail],
                        digits, row[n_field] if n_field else None)
            for row in metrics.values()
        ]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.size": 6.7, "axes.labelsize": 7,
        "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "legend.fontsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
        "axes.labelpad": 3, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 600,
    })
    figure, grid = plt.subplots(3, 2, figsize=(183 / 25.4, 164 / 25.4))
    figure.subplots_adjust(left=.078, right=.977, bottom=.143, top=.884, hspace=.81, wspace=.24)
    axes = list(grid.flat)
    load, starts, duration, energy, arrival, private_end = axes

    hourly_panel(load, first["hourly_charging_energy_reference"]["percent_by_hour"],
                 {key: data["hourly_stratified_energy_estimate_kwh"] for key, data in formal.items()},
                 "全天充电电量占比（%）", styles)
    annotate_panel(load, "a", "私家车与营运车分时充电电量", "七城工作日（2020–2021） · 图 3 · 加权实测参照",
                   "r", metric("A_hourly_energy_stratified", 3, detail="pearson_r"))

    hourly_panel(starts, observed["private_charge_start_reference"]["percent_by_hour"],
                 {key: run["private_charge_start_time"]["simulated_counts_by_hour"] for key, run in runs.items()},
                 "全天启动次数占比（%）", styles)
    annotate_panel(starts, "b", "私家车充电启动时刻", "南京私家插电式电动车（2018） · WRI 图 11",
                   "r", metric("B_private_start", 3, "B_private_start_n", detail="pearson_r"))

    orders = first["duration_reference"]
    operation = {key: data["operating_fast_charge_duration"] for key, data in formal.items()}
    session_panel(duration, orders["duration_counts"],
                  {key: data["duration_counts"] for key, data in operation.items()},
                  ("<20", "20–90", "(90, 120]"), "会话时长（min）", styles)
    annotate_panel(duration, "c", "营运车快充会话时长", "南京营运车快充订单（2021） · 表 8",
                   "分档 MAE", metric("C_operating_duration_mae_pp", n_field="C_operating_duration_n"))

    taxi = comparison.get("external_taxi_station_reference")
    session_panel(energy, orders["energy_counts"],
                  {key: data["energy_counts"] for key, data in operation.items()},
                  ("<10", "10–20", "20–40", "40–60", "60–90", "(90, 200]"),
                  "单次电量（kWh）", styles, taxi_orders=taxi["energy_counts"] if taxi else None)
    energy_source = "南京（2021） · 表 9 · 两座出租车站（2024）" if taxi else "南京营运车快充订单（2021） · 表 9"
    annotate_panel(energy, "d", "营运车单次快充电量", energy_source,
                   "南京 MAE" if taxi else "分档 MAE",
                   metric("D_operating_energy_mae_pp", n_field="D_operating_energy_n"))

    for axis in (duration, energy):
        axis.set(ylim=(0, 100), yticks=(0, 25, 50, 75, 100))

    arrival_ref = first["national_taxi_arrival_reference"]
    taxi_arrival = {key: data["paired_completed_fast_charge_arrival_soc"] for key, data in formal.items()}
    soc_panel(arrival, arrival_ref["fast_charge_percent_by_bin"], arrival_ref["bin_edges_soc"],
              {key: v["simulated_counts"] for key, v in taxi_arrival.items()},
              "逐车平均 SoC（%）", "车辆占比（%）", styles)
    annotate_panel(arrival, "e", "营运车快充前 SoC", "全国纯电出租车（2021） · 图 5.43",
                   "分档 MAE", metric("E_per_vehicle_arrival_soc_mae_pp", n_field="E_per_vehicle_arrival_soc_n"))

    private_ref = observed["private_charge_end_reference"]
    private_data = {key: run["private_charge_end_soc"] for key, run in runs.items()}
    private_edges = [private_ref["bins_soc"][0][0], *[high for _, high in private_ref["bins_soc"]]]
    soc_panel(private_end, private_ref["percent_by_bin"], private_edges,
              {key: v["end_soc_counts"] for key, v in private_data.items()},
              "单次充电终止 SoC（%）", "会话占比（%）", styles)
    annotate_panel(private_end, "f", "私家车充电终止 SoC", "南京（2018） · WRI 图 14 · 已完成会话",
                   "分档 MAE", metric("G_private_departure_soc_mae_pp", n_field="G_private_departure_soc_complete_n"))

    handles = [(Line2D([], [], color=OBSERVED, ls=OBSERVED_LINE, lw=OBSERVED_WIDTH),
                Patch(facecolor=OBSERVED, alpha=.78))]
    labels = ["实测参照"]
    if taxi:
        handles.append(Patch(facecolor=TAXI_FACE, edgecolor=TAXI_EDGE, linewidth=.65))
        labels.append("两站实测（d）")
    handles.extend((Line2D([], [], color=color, ls=pattern, lw=width), Patch(facecolor=color))
                   for _, color, pattern, width in styles.values())
    labels.extend(style[0] for style in styles.values())
    figure.legend(handles, labels, ncols=len(labels), handler_map={tuple: HandlerTuple(ndivide=None)},
                  loc="upper center", bbox_to_anchor=(.5275, .988), handlelength=3.25, columnspacing=1.8,
                  borderaxespad=0)
    context = f"37 节点 SUMO · 同一批 {cohort_size} 辆电动车 · 单个工作日（24 h） · 预设日初 SoC"
    if configuration_label:
        context = f"{configuration_label} · {context}"
    figure.text(.078, .070, context, fontsize=6.3, color=SUBDUED)
    figure.text(.078, .050, "a 的参照按早期情景的充电电量权重合成七城分车型实测曲线，仿真按分层抽样权重扩展。",
                fontsize=6.3, color=SUBDUED)
    figure.text(.078, .031, "e 比较仿真到站 SoC 与实测快充起始 SoC，均逐车取平均。",
                fontsize=6.3, color=SUBDUED)
    figure.text(.078, .012, "r 为 Pearson 相关系数，MAE 以百分点计。数值按图例中的策略顺序排列，括号内为仿真样本数。",
                fontsize=6.3, color=SUBDUED)

    output.parent.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(figure, axes=axes, panel_ids=list("abcdef"),
                                      json_out=output.with_suffix(".alignment.json"),
                                      require_panel_labels=True, strict=True)
    figure.savefig(output.with_suffix(".pdf"))
    figure.savefig(output.with_suffix(".svg"))
    figure.savefig(output.with_suffix(".png"), dpi=600)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output path without extension")
    parser.add_argument("--configuration-label", help="Configuration name to show in the figure note")
    args = parser.parse_args()
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    plot(comparison, args.output, args.configuration_label)


if __name__ == "__main__":
    main()
