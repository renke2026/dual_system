"""Plot traffic and charging evidence for the single-workday 37-node case."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from audit_panel_alignment import require_matplotlib_panel_alignment
from distribution_metrics import hourly_share_fit
from nanjing_foundation_evidence import operating_mean_soc_distribution, operating_mean_soc_histogram
from paper_tables import read_rows
from plot_nanjing_foundation import OBSERVED, SIMULATED, shares
from plot_parking_validation import set_panels


def export(figure, axes, output):
    require_matplotlib_panel_alignment(figure, axes=axes, panel_ids=list("abcd"[:len(axes)]),
                                       json_out=output.with_suffix(".alignment.json"), strict=True)
    figure.savefig(output.with_suffix(".pdf"))
    figure.savefig(output.with_suffix(".svg"))
    figure.savefig(output.with_suffix(".png"), dpi=300)
    figure.savefig(output.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


def workday_axes(titles):
    figure, axes = plt.subplots(1, 2, figsize=(7.15, 2.62))
    figure.subplots_adjust(left=.10, right=.974, bottom=.291, top=.883, wspace=.313)
    set_panels(axes, titles)
    return figure, list(axes)


def plot_traffic(traffic, output):
    figure, axes = workday_axes(("分时道路活动", "车辆活动半径"))
    activity, radius = axes
    hours = np.arange(24) + .5
    radii = traffic["activity_radius"]
    edges = radii["bin_lower_bounds_km"]
    for color, style, label, hourly_counts, radius_counts in (
        (OBSERVED, "--", "南京出租车观测", traffic["reference"]["moving_vehicle_minutes_by_hour"],
         radii["observed_counts"]),
        (SIMULATED, "-", "37 节点 SUMO", traffic["simulated_operating_road_minutes_by_hour"],
         radii["simulated_counts"]),
    ):
        activity.plot(hours, shares(hourly_counts), color=color, ls=style, label=label)
        radius.plot(edges, np.r_[0, np.cumsum(shares(radius_counts))[:-1]],
                    color=color, ls=style, marker="o", ms=2.5)
    activity.set(xlim=(0, 24), ylim=(0, None), xticks=np.arange(0, 25, 4),
                 xlabel="时刻（小时）", ylabel="在路活动时间占比（%）")
    radius.set(xlim=(0, edges[-1] + .5), ylim=(0, 104), xticks=np.arange(0, edges[-1] + 1, 6),
               yticks=np.arange(0, 101, 20), xlabel=r"活动半径 $r_g$（km）",
               ylabel="累计车辆日占比（%）")
    figure.legend(*activity.get_legend_handles_labels(), loc="lower center",
                  bbox_to_anchor=(.5, .035), ncols=2)
    export(figure, axes, output)


def plot_charging(evidence, run, references, output):
    if "battery_energy_ledger" not in run:
        raise ValueError("The combined charging profile expects a fleet without background charging")
    sessions = read_rows(Path(run["manifest"]).parent, "charging_events", 1)
    completed = [row for row in sessions if row["Session_End_Status"] == "completed" and row["Disconnected_At"]]
    soc_reference = references["taxi_arrival_soc"]
    arrival = operating_mean_soc_distribution(completed, soc_reference)
    bins = np.asarray(soc_reference["bin_edges_soc"])
    departure = operating_mean_soc_histogram(completed, bins, "Exit_SoC")

    figure, grid = plt.subplots(2, 2, figsize=(7.15, 4.72))
    figure.subplots_adjust(left=.098, right=.978, bottom=.163, top=.873, hspace=.67, wspace=.34)
    axes = list(grid.flat)
    load, duration, arrival_soc, departure_soc = axes
    set_panels(axes, ("分时充电电量", "快充会话时长", "逐车平均到站 SoC", "逐车平均离开 SoC"))
    for axis in axes:
        axis.set_title(axis.get_title(loc="left"), loc="left", fontsize=9, fontweight="bold", pad=15)

    def metric(axis, label):
        axis.text(0, 1.024, label, transform=axis.transAxes, va="bottom", fontsize=7.5, color="#45535D")

    def grouped_metric(axis, reference_label, errors):
        mae = errors["mean_abs_share_error_pp"]
        cumulative = errors["max_abs_cumulative_error_pp"]
        metric(axis, f"{reference_label}  ·  MAE {mae:.2f}  ·  最大累计差 {cumulative:.2f} 个百分点")

    hours = np.arange(24) + .5
    metered = run["metered_charging"]
    simulated_energy = metered["energy_kwh_by_hour"]
    observed_energy = references["hourly_charging_energy"]["percent_by_hour"]
    energy_fit = hourly_share_fit(simulated_energy, observed_energy)
    observed_energy_share, simulated_energy_share = shares(observed_energy), shares(simulated_energy)
    load.plot(hours, observed_energy_share, color=OBSERVED, ls="--")
    load.plot(hours, simulated_energy_share, color=SIMULATED)
    energy_ceiling = max(10, 1.05 * max(observed_energy_share.max(), simulated_energy_share.max()))
    load.set(xlim=(0, 24), ylim=(0, energy_ceiling), xticks=np.arange(0, 25, 6),
             xlabel="时刻（小时）", ylabel="占全天充电电量（%）")
    metric(load, fr"七城参照  ·  $r={energy_fit['pearson_r']:.3f}$  ·  MAE {energy_fit['mean_abs_hourly_error_pp']:.2f} 个百分点")

    reference = evidence["charging_reference"]
    operating = run["operating_ev_public_fast_charge"]["all_operating_evs"]
    duration_counts = operating["duration_counts"]
    x = np.arange(len(duration_counts))
    duration.bar(x - .17, shares(reference["duration_counts"]), .31, color=OBSERVED)
    duration.bar(x + .17, shares(duration_counts), .31, color=SIMULATED)
    duration.set(xticks=x, xticklabels=("<20", "20–90", "(90, 120]"), ylim=(0, 100),
                 xlabel="会话时长（min）", ylabel="会话占比（%）")
    grouped_metric(duration, "南京订单", operating["duration_distribution_error"])

    arrival_observed = shares(soc_reference["fast_charge_percent_by_bin"])
    arrival_simulated = shares(arrival["simulated_counts"])
    departure_simulated = shares(departure["simulated_counts"])
    arrival_soc.stairs(arrival_observed, 100 * bins, baseline=None, color=OBSERVED, ls="--")
    arrival_soc.stairs(arrival_simulated, 100 * bins, baseline=None, color=SIMULATED)
    grouped_metric(arrival_soc, "全国出租车", arrival["distribution_error"])
    departure_soc.stairs(departure_simulated, 100 * bins, baseline=None, color=SIMULATED)
    published_mean = references["taxi_departure_soc"]["mean_end_soc"]
    if not 0 <= published_mean <= 1:
        raise ValueError("Observed end SoC must be a fraction between 0 and 1")
    observed_mean = 100 * published_mean
    simulation_mean = 100 * departure["simulated_mean_soc"]
    departure_soc.axvline(observed_mean, color=OBSERVED, ls="--", lw=1.1)
    metric(departure_soc, f"仿真均值 {simulation_mean:.1f}%  ·  全国实测月均 {observed_mean:.1f}%")
    ceiling = 1.10 * max(arrival_observed.max(), arrival_simulated.max(), departure_simulated.max())
    for axis, label in ((arrival_soc, "到站 SoC"), (departure_soc, "离开 SoC")):
        axis.set(xlim=(0, 100), ylim=(0, ceiling), xticks=np.arange(0, 101, 20), yticks=np.arange(0, ceiling, 10),
                 xlabel=f"{label}（%）", ylabel="车辆占比（%）")

    figure.legend(handles=[Line2D([], [], color=OBSERVED, ls="--", label="实测参照"),
                           Line2D([], [], color=SIMULATED, label="37 节点规则仿真")],
                  loc="lower center", bbox_to_anchor=(.5, .032), ncols=2)
    export(figure, axes, output)
    data = {
        "simulation_manifest": run["manifest"],
        "hourly_combined_charging_kwh": simulated_energy,
        "hourly_charging_energy_reference": references["hourly_charging_energy"],
        "hourly_charging_energy_fit": energy_fit,
        "operating_fast_charge_duration": operating,
        "duration_reference": reference,
        "national_taxi_arrival_reference": soc_reference,
        "national_taxi_departure_reference": references["taxi_departure_soc"],
        "paired_completed_fast_charge_arrival_soc": arrival,
        "paired_completed_fast_charge_departure_soc": departure,
        "departure_mean_difference_pp": simulation_mean - observed_mean,
    }
    output.with_suffix(".data.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--charging-references", type=Path, required=True)
    parser.add_argument("--traffic", type=Path, help="Also render the traffic comparison from this workday")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    references = json.loads(args.charging_references.read_text(encoding="utf-8"))
    run, = evidence["runs"]
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"],
        "font.size": 8.7, "legend.fontsize": 7.7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
        "axes.labelpad": 3.5, "legend.handlelength": 1.7, "legend.columnspacing": 1,
        "pdf.fonttype": 42, "svg.fonttype": "none", "lines.linewidth": 1.3,
    })
    if args.traffic:
        traffic = json.loads(args.traffic.read_text(encoding="utf-8"))
        if (traffic["simulated_operating_road_minutes_by_hour"] !=
                run["traffic"]["simulated_operating_road_minutes_by_hour"]):
            raise ValueError("Both figures must use the same simulation day")
        plot_traffic(traffic, args.output / "figure4_nanjing_traffic")
    plot_charging(evidence, run, references, args.output / "figure5_nanjing_charging")


if __name__ == "__main__":
    main()
