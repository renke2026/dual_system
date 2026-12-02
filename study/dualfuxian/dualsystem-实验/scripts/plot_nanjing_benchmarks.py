"""Compare the 37-node simulation with local traffic and fast-charge observations."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

from audit_panel_alignment import require_matplotlib_panel_alignment
from plot_nanjing_foundation import OBSERVED, SIMULATED, shares
from plot_policy_results import plt, set_style


def plot_network(ax, inputs):
    network = ET.parse(inputs["net_file"]["path"]).getroot()
    stations = ET.parse(inputs["station_file"]["path"]).getroot()
    junctions = {
        node.attrib["id"]: (float(node.attrib["x"]), float(node.attrib["y"]))
        for node in network.findall("junction")
        if node.get("type") == "traffic_light"
    }
    edges = {
        edge.attrib["id"]: (edge.attrib["from"], edge.attrib["to"])
        for edge in network.findall("edge")
        if edge.get("function") != "internal"
    }
    links = {
        tuple(sorted((origin, destination)))
        for origin, destination in edges.values()
        if origin in junctions and destination in junctions
    }
    fast_junctions = [edges[station.attrib["edge"]][0] for station in stations.findall("fcs")]
    ax.add_collection(LineCollection(
        [[junctions[origin], junctions[destination]] for origin, destination in sorted(links)],
        colors="#AEBAC3", linewidths=.85, zorder=1,
    ))
    ax.scatter(*zip(*junctions.values()), s=8, color="#627180", linewidths=0, zorder=2)
    ax.scatter(*zip(*(junctions[node] for node in fast_junctions)), s=24, marker="D",
               color=SIMULATED, edgecolor="white", linewidth=.55,
               label=f"{len(fast_junctions)} fast-charge stations", zorder=3)
    ax.autoscale()
    ax.margins(.1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    ax.legend(loc="upper left", handletextpad=.4, borderaxespad=0)
    ax.add_artist(AnchoredSizeBar(ax.transData, 5_000, "5 km", loc="lower right",
                                  color="#627180", frameon=False, sep=3,
                                  fontproperties=FontProperties(size=7)))


def plot_traffic(ax, traffic):
    hours = np.arange(24) + .5
    ax.plot(hours, shares(traffic["reference"]["moving_vehicle_minutes_by_hour"]),
            color=OBSERVED, ls="--", linewidth=1.2, label="Nanjing observations")
    ax.plot(hours, shares(traffic["simulated_operating_road_minutes_by_hour"]),
            color=SIMULATED, linewidth=1.6, label="SUMO simulation")
    ax.set(xlim=(0, 24), xticks=range(0, 25, 4), ylim=(0, 9.8), yticks=range(0, 9, 2),
           xlabel="Hour of day", ylabel="Share of road minutes (%)")
    ax.legend(loc="upper center", ncols=2, columnspacing=1.1, handlelength=1.6)
    ax.text(.045, .058, f"Hourly overlap {100 * traffic['distance']['common_part']:.1f}%",
            transform=ax.transAxes, color=SIMULATED)


def plot_sessions(ax, labels, observed, simulated, xlabel):
    x = np.arange(len(labels))
    if len(labels) != len(observed) or len(observed) != len(simulated):
        raise ValueError("Observed and simulated sessions must use the same bins")
    ax.bar(x - .18, shares(observed), width=.34, color=OBSERVED, zorder=3)
    ax.bar(x + .18, shares(simulated), width=.34, color=SIMULATED, zorder=3)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 100), yticks=range(0, 101, 25),
           xlabel=xlabel, ylabel="Share of sessions (%)")
    ax.text(.96, .92, f"{sum(simulated)} simulated sessions", ha="right",
            transform=ax.transAxes, color=SIMULATED)


def plot(evidence, destination):
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    candidates = [
        run for run in payload["runs"]
        if run["policy"] == "full" and "public_tariff_preparation" in run
    ]
    if len(candidates) != 1:
        raise ValueError("Pass evidence for one completed dual-system day with the local tariff")
    run, = candidates
    manifest = json.loads(Path(run["manifest"]).read_text(encoding="utf-8"))
    observed = payload["charging_reference"]
    simulated = run["operating_ev_public_fast_charge"]["all_operating_evs"]
    set_style()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 4.9), layout="constrained")
    network, traffic, duration, energy = axes.flat
    for ax, title in zip(axes.flat, (
        "a  Nanjing study network", "b  Hourly taxi activity",
        "c  Operating-EV fast-charge duration", "d  Operating-EV fast-charge energy",
    )):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9, pad=6)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#E8EDF1", linewidth=.6)
        ax.tick_params(length=2.5, width=.6, labelsize=7.5)

    plot_network(network, manifest["inputs"])
    plot_traffic(traffic, run["traffic"])
    plot_sessions(duration, observed["duration_min_bands"],
                  observed["duration_counts"], simulated["duration_counts"], "Session duration (min)")
    plot_sessions(energy, observed["energy_kwh_bands"],
                  observed["energy_counts"], simulated["energy_counts"], "Session energy (kWh)")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "nanjing_traffic_charging"
    require_matplotlib_panel_alignment(
        fig, axes=list(axes.flat), panel_ids=["a", "b", "c", "d"],
        json_out=target.with_suffix(".alignment.json"), strict=True,
    )
    fig.savefig(target.with_suffix(".svg"))
    fig.savefig(target.with_suffix(".pdf"))
    fig.savefig(target.with_suffix(".png"), dpi=600)
    fig.savefig(target.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.evidence, args.output)


if __name__ == "__main__":
    main()
