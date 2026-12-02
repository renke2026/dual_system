"""Plot the observed charging benchmarks for the matched four-policy workday."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from audit_panel_alignment import require_matplotlib_panel_alignment
from compare_nanjing_charging_policies import POLICIES
from distribution_metrics import grouped_share_errors, hourly_share_fit
from plot_nanjing_foundation import OBSERVED, SIMULATED, shares


POLICY_STYLE = {
    "full": ("双系统", SIMULATED, "-", 1.55),
    "rule": ("规则", "#606C47", "-.", 1.05),
    "event": ("事件触发 LLM", "#785B84", (0, (6, 2)), 1.05),
    "mnl": ("MNL", "#A25D39", ":", 1.15),
}


def annotate(axis, title, source, metric, scores):
    axis.set_title(title, loc="left", fontsize=9.4, fontweight="bold", pad=31)
    axis.annotate(source, (0, 1), xycoords="axes fraction", xytext=(0, 16),
                  textcoords="offset points", va="bottom", fontsize=7)
    axis.annotate(metric, (0, 1), xycoords="axes fraction", xytext=(0, 3),
                  textcoords="offset points", va="bottom", fontsize=7)
    for column, (policy, score) in enumerate(scores.items()):
        axis.annotate(score, (.29 + .195 * column, 1), xycoords="axes fraction", xytext=(0, 3),
                      textcoords="offset points", va="bottom", ha="center",
                      fontsize=7, color=POLICY_STYLE[policy][1])
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E5EAF0", lw=.5)


def metric_text(value, digits, sample_size=None):
    result = "—" if value is None else f"{value:.{digits}f}".replace("-", "−")
    return result if sample_size is None else f"{result} ({sample_size})"


def hourly_panel(axis, observed, series, title, source, ylabel, *, show_n=False):
    hours = np.arange(24) + .5
    axis.plot(hours, shares(observed), color=OBSERVED, ls="--", lw=1.35)
    scores = {}
    for policy, values in series.items():
        _, color, pattern, width = POLICY_STYLE[policy]
        fit = hourly_share_fit(values, observed)
        if fit is not None:
            axis.plot(hours, shares(values), color=color, ls=pattern, lw=width,
                      zorder=3 if policy == "full" else 2)
        scores[policy] = metric_text(fit["pearson_r"] if fit else None, 3, sum(values) if show_n else None)
    annotate(axis, title, source, "r (n)" if show_n else "Pearson r", scores)
    axis.set(xlim=(0, 24), ylim=(0, None), xticks=np.arange(0, 25, 6),
             xlabel="时刻（小时）", ylabel=ylabel)


def session_panel(axis, observed, series, title, source, labels, xlabel):
    positions = np.arange(len(observed))
    profiles = [observed, *series.values()]
    width = .84 / len(profiles)
    colors = [OBSERVED, *(POLICY_STYLE[policy][1] for policy in series)]
    for column, (values, color) in enumerate(zip(profiles, colors)):
        if sum(values):
            center = positions + (column - (len(profiles) - 1) / 2) * width
            axis.bar(center, shares(values), width * .91, color=color)
    scores = {policy: metric_text(grouped_share_errors(values, observed)["mean_abs_share_error_pp"],
                                  2, sum(values)) for policy, values in series.items()}
    annotate(axis, title, source, "MAE (n)", scores)
    axis.set(xticks=positions, xticklabels=labels, ylim=(0, None), xlabel=xlabel,
             ylabel="会话占比（%）")


def plot(bundles, output):
    figure_data = {policy: bundle["figure_data"] for policy, bundle in bundles.items()}
    evidence = {policy: bundle["evidence"] for policy, bundle in bundles.items()}
    first = figure_data["full"]
    pooled = first["hourly_charging_energy_reference"]
    orders = first["duration_reference"]
    private = evidence["full"]["private_charge_start_reference"]
    for policy, data in figure_data.items():
        if (data["hourly_charging_energy_reference"] != pooled or data["duration_reference"] != orders
                or evidence[policy]["private_charge_start_reference"] != private
                or data["sample_expansion_strata"] != first["sample_expansion_strata"]):
            raise ValueError(f"{policy} does not share the observation references and sample weights")

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.size": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
        "axes.labelpad": 3, "xtick.major.size": 2.8, "ytick.major.size": 2.8,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    figure, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 139 / 25.4))
    axis_a, axis_b, axis_c, axis_d = axes.flat
    figure.subplots_adjust(left=.113, right=.982, bottom=.166, top=.778, hspace=.94, wspace=.31)
    hourly_panel(axis_a, pooled["percent_by_hour"],
                 {policy: data["hourly_stratified_energy_estimate_kwh"] for policy, data in figure_data.items()},
                 "a  分时充电电量", "七城工作日 · 私家与营运电动车 · 分层加权",
                 "占全天充电电量（%）")
    hourly_panel(axis_b, private["percent_by_hour"],
                 {policy: data["runs"][0]["private_charge_start_time"]["simulated_counts_by_hour"]
                  for policy, data in evidence.items()},
                 "b  私家车充电启动", "南京私家插电式电动车 · WRI（2018）",
                 "占全天启动次数（%）", show_n=True)
    sessions = {policy: data["operating_fast_charge_duration"] for policy, data in figure_data.items()}
    session_panel(axis_c, orders["duration_counts"],
                  {policy: data["duration_counts"] for policy, data in sessions.items()},
                  "c  营运车快充时长", "南京网约车与出租车快充订单 · ≤120 min",
                  ("<20", "20–90", ">90"), "会话时长（min）")
    session_panel(axis_d, orders["energy_counts"],
                  {policy: data["energy_counts"] for policy, data in sessions.items()},
                  "d  营运车单次快充电量", "南京网约车与出租车快充订单 · ≤200 kWh",
                  ("<10", "10–20", "20–40", "40–60", "60–90", ">90"), "会话电量（kWh）")
    figure.text(.113, .966, "同一批电动车的充电行为对照", fontsize=13, fontweight="bold", va="top")
    figure.text(.113, .92, f"37 节点 SUMO · {first['policy_cohort_size']} 辆电动车 · 24 小时 · 预设日初电量",
                fontsize=8, color="#404B56", va="top")
    handles = [Line2D([], [], color=color, ls=pattern, lw=width, label=label)
               for policy, (label, color, pattern, width) in POLICY_STYLE.items() if policy in bundles]
    handles.insert(0, Line2D([], [], color=OBSERVED, ls="--", lw=1.35, label="实测参照"))
    figure.legend(handles=handles, loc="lower center", ncols=len(handles), bbox_to_anchor=(.5, .035))
    figure.text(.113, .027, "MAE 为分箱比例误差，单位为百分点。括号内为纳入比较的会话数。", fontsize=7)

    output.parent.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(figure, axes=list(axes.flat), panel_ids=list("abcd"),
                                       json_out=output.with_suffix(".alignment.json"), strict=True)
    figure.savefig(output.with_suffix(".pdf"))
    figure.savefig(output.with_suffix(".svg"))
    figure.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output path without extension")
    args = parser.parse_args()
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    policies = comparison["policies"]
    if set(policies) != set(POLICIES) or comparison["policy_cohort_size"] != 320:
        raise ValueError("The matched four-policy comparison must contain all 320 vehicles")
    plot({policy: policies[policy]["figure_data"] for policy in POLICIES}, args.output)


if __name__ == "__main__":
    main()
