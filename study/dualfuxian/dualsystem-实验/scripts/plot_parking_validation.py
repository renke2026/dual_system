"""Export separate transport and charging/feeder figures using the matched rule days."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_panel_alignment import require_matplotlib_panel_alignment
from plot_nanjing_foundation import OBSERVED, SIMULATED, VOLTAGE, interval_data, shares
from plot_policy_results import plt, set_style


def set_panels(axes, titles):
    for label, axis, title in zip("abcdef", axes, titles):
        axis.set_title(f"{label}   {title}", loc="left", fontsize=9, fontweight="bold")
        axis.set_axisbelow(True)
        axis.yaxis.grid(linewidth=.45, color="#E1E7EA")
        axis.tick_params(length=2.5, width=.6)


def legend_below(axis, columns=2):
    axis.legend(loc="upper left", bbox_to_anchor=(0, -.34), ncols=columns, borderaxespad=0)


def save(figure, axes, output):
    require_matplotlib_panel_alignment(figure, axes=axes, panel_ids=list("abcdef"[:len(axes)]),
                                       json_out=output.with_suffix(".alignment.json"), strict=True)
    figure.savefig(output.with_suffix(".pdf"))
    figure.savefig(output.with_suffix(".svg"))
    figure.savefig(output.with_suffix(".png"), dpi=600)
    figure.savefig(output.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


def plot_traffic(traffic, output):
    figure, axes = plt.subplots(1, 2, figsize=(7.15, 2.72), layout="constrained")
    radius, activity = axes
    set_panels(axes, ("Individual activity radius", "Hourly operating activity"))
    radii = traffic["activity_radius"]
    edge = radii["bin_lower_bounds_km"][1:]
    hour = np.arange(24) + .5
    for color, style, label, radius_counts, activity_counts in (
        (OBSERVED, "--", "Nanjing taxi GPS", radii["observed_counts"], traffic["reference"]["moving_vehicle_minutes_by_hour"]),
        (SIMULATED, "-", "SUMO rule fleet", radii["simulated_counts"], traffic["simulated_operating_road_minutes_by_hour"]),
    ):
        radius.plot(edge, np.cumsum(shares(radius_counts))[:-1], color=color, ls=style, marker="o", ms=3, label=label)
        activity.plot(hour, shares(activity_counts), color=color, ls=style, label=label)
    radius.set(xlim=(0, 24.5), xticks=range(0, 25, 6), ylim=(0, 104), xlabel="Activity radius (km)",
               ylabel="Cumulative vehicle-days (%)")
    activity.set(xlim=(0, 24), xticks=range(0, 25, 4), xlabel="Hour of day", ylabel="Road-active minutes (%)")
    legend_below(radius)
    save(figure, list(axes), output)


def plot_power(benchmarks, before, revised, stress, output):
    figure, grid = plt.subplots(3, 2, figsize=(7.15, 6.6), layout="constrained")
    axes = list(grid.flat)
    timing, duration, soc, load, voltage, limit = axes
    set_panels(axes, ("Private charging starts", "Operating fast-charge duration", "Mean arrival SoC by vehicle",
                     "Charging energy by hour", "Feeder voltage verification", "Low-voltage limiter replay"))
    hour = np.arange(24) + .5
    timing.plot(hour, shares(benchmarks["private_charge_start_reference"]["percent_by_hour"]),
                color=OBSERVED, ls="--", label="Nanjing prior")
    timing.plot(hour, shares(before["private_charge_start_time"]["simulated_counts_by_hour"]),
                color="#A96947", ls=":", label="Previous rule")
    timing.plot(hour, shares(revised["private_charge_start_time"]["simulated_counts_by_hour"]),
                color=SIMULATED, label="Revised rule")
    timing.set(xlim=(0, 24), xticks=range(0, 25, 4), ylim=(0, None), xlabel="Hour of day", ylabel="Charging starts (%)")
    legend_below(timing, columns=3)

    reference = benchmarks["charging_reference"]
    duration_bins = np.arange(len(reference["duration_counts"]))
    sessions = revised["operating_ev_public_fast_charge"]["all_operating_evs"]["duration_counts"]
    duration.bar(duration_bins - .17, shares(reference["duration_counts"]), width=.32, color=OBSERVED, label="Nanjing orders")
    duration.bar(duration_bins + .17, shares(sessions), width=.32, color=SIMULATED, label=f"SUMO (n = {sum(sessions)})")
    duration.set(xticks=duration_bins, xticklabels=reference["duration_min_bands"], ylim=(0, 105),
                 xlabel="Fast-charge session (min)", ylabel="Sessions (%)")
    legend_below(duration)

    soc_reference = benchmarks["operating_mean_soc_reference"]
    soc_bins = np.asarray(soc_reference["bin_edges_soc"]) * 100
    soc_count = revised["operating_mean_soc_distribution"]["simulated_counts"]
    soc.stairs(shares(soc_reference["fast_charge_percent_by_bin"]), soc_bins, color=OBSERVED, ls="--",
               label="National taxi prior")
    soc.stairs(shares(soc_count), soc_bins, color=SIMULATED, label=f"SUMO (n = {sum(soc_count)})")
    soc.set(xlim=(0, 100), xticks=range(0, 101, 20), ylim=(0, None), xlabel="Mean entry SoC (%)", ylabel="Vehicle-days (%)")
    legend_below(soc)

    load_fit = revised["pooled_workday_charging_load"]
    load.plot(hour, load_fit["combined_reference_hourly_percent"], color=OBSERVED, ls="--", label="Seven-city reference")
    load.plot(hour, load_fit["combined_simulated_hourly_percent"], color=SIMULATED, label="SUMO rule fleet")
    load.set(xlim=(0, 24), xticks=range(0, 25, 4), ylim=(0, None), xlabel="Hour of day", ylabel="Daily EV energy share (%)")
    legend_below(load)

    time, _, simulated_voltage = interval_data(Path(revised["manifest"]).parent)
    voltage.plot(time, revised["engineering_feeder_verification"]["minimum_ac_voltage_by_interval_pu"],
                 color=OBSERVED, label="AC power flow")
    voltage.plot(time, simulated_voltage, color=VOLTAGE, ls="--", label="LinDistFlow")
    voltage.set(xlim=(0, 24), xticks=range(0, 25, 4), xlabel="Hour of day", ylabel="Minimum bus voltage (p.u.)")
    legend_below(voltage)

    trials = stress["trials"]
    limit.bar(range(len(trials)), [trial["withheld_charge_kwh"] for trial in trials], width=.55, color=SIMULATED)
    limit.set(xticks=range(len(trials)), xticklabels=[f'{trial["slack_voltage_pu"]:.2f}' for trial in trials],
              xlabel="Upstream setpoint (p.u.)", ylabel="Curtailed charging (kWh)", ylim=(0, None))
    save(figure, axes, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path, help="Matched comparison with previous and revised mechanism first")
    p.add_argument("traffic", type=Path, help="Revised-day traffic results")
    p.add_argument("stress", type=Path, help="Revised-day feeder replay")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
    before, revised = evidence["runs"][:2]
    traffic = json.loads(args.traffic.read_text(encoding="utf-8"))
    stress = json.loads(args.stress.read_text(encoding="utf-8"))
    if (traffic["simulated_operating_road_minutes_by_hour"] != revised["traffic"]["simulated_operating_road_minutes_by_hour"]
            or Path(stress["run_manifest"]) != Path(revised["manifest"])):
        raise ValueError("Traffic, charging and feeder figures require the same revised rule day")
    args.output.mkdir(parents=True, exist_ok=True)
    set_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "legend.frameon": False, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    plot_traffic(traffic, args.output / "traffic_validation")
    plot_power(evidence, before, revised, stress, args.output / "charging_feeder_validation")
