"""Show how a full Nanjing simulation day compares with local traffic and charging data."""

import argparse
import csv
import json
from pathlib import Path

from audit_panel_alignment import require_matplotlib_panel_alignment
from plot_policy_results import plt, set_style
import numpy as np


OBSERVED = "#626B78"
SIMULATED = "#147888"
VOLTAGE = "#80587F"


def shares(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("Nonempty, finite, nonnegative counts are required")
    return 100 * values / values.sum()


def interval_data(folder):
    with (folder / "grid_intervals.csv").open(encoding="utf-8-sig", newline="") as stream:
        intervals = list(csv.DictReader(stream))
    with (folder / "grid_bus_intervals.csv").open(encoding="utf-8-sig", newline="") as stream:
        voltage = {}
        for row in csv.DictReader(stream):
            stamp = row["End"]
            value = float(row["Voltage_pu"])
            voltage[stamp] = min(value, voltage.get(stamp, float("inf")))
    ends = [row["End"] for row in intervals]
    if len(ends) != 1440 or len(set(ends)) != len(ends) or set(voltage) != set(ends):
        raise ValueError("The same 1,440 intervals must have charging power and nodal voltage")
    power = [1000 * (float(row["Agent_Charging_MW"]) + float(row["Background_Charging_MW"]))
             for row in intervals]
    return np.arange(1, 1441) / 60, power, [voltage[end] for end in ends]


def plot(evidence, destination):
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    run, = payload["runs"]
    if run["policy"] != "full":
        raise ValueError("Use the completed dual-system day")
    traffic = run["traffic"]
    observed_traffic = traffic["reference"]["moving_vehicle_minutes_by_hour"]
    simulated_traffic = traffic["simulated_operating_road_minutes_by_hour"]
    reference = payload["charging_reference"]
    charging = run["operating_ev_public_fast_charge"]
    time, power, voltage = interval_data(Path(run["manifest"]).parent)

    set_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "svg.fonttype": "none", "pdf.fonttype": 42, "legend.frameon": False})
    figure = plt.figure(figsize=(7.15, 4.7), layout="constrained")
    layout = figure.add_gridspec(2, 2, height_ratios=[1, 1.04])
    roads = figure.add_subplot(layout[0, 0])
    duration = figure.add_subplot(layout[0, 1])
    grid = figure.add_subplot(layout[1, :])
    volts = grid.twinx()
    for ax, title in ((roads, "a  Taxi activity by hour"),
                      (duration, "b  Operating-EV fast charging"),
                      (grid, "c  Metered charging and V2Sim feeder voltage")):
        ax.set_title(title, loc="left", fontweight="bold", pad=7)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#E8EDF1", linewidth=.6)
        ax.tick_params(length=2.5, width=.6)

    hours = np.arange(24) + .5
    roads.plot(hours, shares(observed_traffic), color=OBSERVED, ls="--", lw=1.2, label="Nanjing GPS")
    roads.plot(hours, shares(simulated_traffic), color=SIMULATED, lw=1.55, label="SUMO")
    roads.set(xlim=(0, 24), xticks=range(0, 25, 4), ylim=(0, 10), yticks=(0, 2, 4, 6, 8),
              xlabel="Hour of day", ylabel="Share of road minutes (%)")
    roads.legend(loc="upper center", ncols=2)
    roads.text(.035, .055, f"Hourly overlap {100 * traffic['distance']['common_part']:.1f}%",
               transform=roads.transAxes, ha="left", color=SIMULATED)

    bins = np.arange(3, dtype=float)
    visits = (reference["duration_counts"], charging["all_operating_evs"]["duration_counts"],
              charging["policy_operating_evs"]["duration_counts"])
    labels = ("Nanjing observed", f"All simulated (n = {sum(visits[1])})", f"Qwen (n = {sum(visits[2])})")
    for offset, counts, color, name in zip((-.24, 0, .24), visits, (OBSERVED, "#8DB1BA", SIMULATED), labels):
        duration.bar(bins + offset, shares(counts), width=.22, color=color, label=name, zorder=3)
    duration.set(xticks=bins, xticklabels=("<20", "20–90", ">90–120"), ylim=(0, 140),
                 yticks=(0, 25, 50, 75, 100), xlabel="Session duration (min)", ylabel="Share of sessions (%)")
    duration.legend(loc="upper left", ncols=2, handlelength=1.2, columnspacing=1,
                    labelspacing=.45, borderaxespad=.55)
    duration.text(bins[0] + .24, 2.2, f"{visits[2][0]}/{sum(visits[2])}", ha="center", color=SIMULATED)

    grid.fill_between(time, 0, power, color=SIMULATED, alpha=.18, linewidth=0)
    grid.plot(time, power, color=SIMULATED, lw=.8)
    volts.plot(time, voltage, color=VOLTAGE, lw=1.05, ls=(0, (4, 2)))
    grid.set(xlim=(0, 24), xticks=range(0, 25, 3), ylim=(0, 450), yticks=(0, 100, 200, 300, 400),
             xlabel="Hour of day", ylabel="EV charging load (kW)")
    volts.set(ylim=(1.074, 1.10), yticks=(1.075, 1.085, 1.095), ylabel="Minimum bus voltage (p.u.)")
    grid.yaxis.label.set_color(SIMULATED)
    volts.yaxis.label.set_color(VOLTAGE)
    volts.tick_params(axis="y", colors=VOLTAGE, length=2.5, width=.6)
    volts.spines["right"].set_visible(True)
    volts.spines["right"].set_color(VOLTAGE)

    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "nanjing_foundation"
    require_matplotlib_panel_alignment(
        figure, axes=[roads, duration, grid], panel_ids=["a", "b", "c"],
        json_out=target.with_suffix(".alignment.json"), strict=True)
    figure.savefig(target.with_suffix(".svg"))
    figure.savefig(target.with_suffix(".pdf"))
    figure.savefig(target.with_suffix(".png"), dpi=400)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.evidence, args.output)
