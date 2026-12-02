"""Draw the Nanjing case and observed distributions for Section 4."""

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


OBSERVED = "#505C69"
SIMULATION = "#116E80"
RETURN_TRIP = "#A65A37"
ROAD = "#B3BDC6"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def road_geometries(net_path):
    root = ET.parse(net_path).getroot()
    roads = {}
    for edge in root.findall("edge"):
        if edge.get("function") == "internal":
            continue
        lane = edge.find("lane")
        points = [point.split(",")[:2] for point in lane.get("shape").split()]
        roads[edge.attrib["id"]] = np.asarray(points, dtype=float) / 1000
    return roads


def station_points(stations, roads, tag):
    midpoints = []
    for station in stations.findall(tag):
        road = roads[station.attrib["edge"]]
        distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(road, axis=0), axis=1))]
        keep = np.r_[True, np.diff(distances) > 0]
        road, distances = road[keep], distances[keep]
        assert len(distances) >= 2 and np.all(np.diff(distances) > 0)
        middle = distances[-1] / 2
        midpoints.append([np.interp(middle, distances, road[:, i]) for i in (0, 1)])
    return np.asarray(midpoints).T


def label_axis(axis, letter, title):
    axis.set_title(f"{letter}   {title}", loc="left", pad=21, fontweight="bold")
    axis.tick_params(length=2.5, width=0.55, pad=3)
    axis.set_axisbelow(True)
    axis.yaxis.grid(color="#E1E6EA", linewidth=0.55)


def panel_legend(axis, columns):
    axis.legend(
        loc="lower left", bbox_to_anchor=(0, 1.015), borderaxespad=0,
        ncols=columns, handlelength=1.65, handletextpad=0.5, columnspacing=1.35,
    )


def draw_map(axis, job):
    roads = road_geometries(Path(job["net_file"]))
    stations = ET.parse(job["station_file"]).getroot()
    assert len(roads) == 150 and len(stations.findall("fcs")) == 10
    assert len(stations.findall("scs")) == 130

    axis.add_collection(LineCollection(roads.values(), colors=ROAD, linewidths=1.25))
    axis.scatter(*station_points(stations, roads, "scs"), s=11, marker="s",
                 facecolors="#B6D8DD", edgecolors=SIMULATION, linewidths=0.45,
                 label="Destination slow", zorder=3)
    axis.scatter(*station_points(stations, roads, "fcs"), s=24, marker="o",
                 facecolors=RETURN_TRIP, edgecolors="white", linewidths=0.5,
                 label="Public fast", zorder=4)

    all_points = np.concatenate(list(roads.values()))
    lo, hi = all_points.min(axis=0), all_points.max(axis=0)
    midpoint = (lo + hi) / 2
    bounds = axis.get_position()
    height_pt = bounds.height * axis.figure.get_figheight()
    width_pt = bounds.width * axis.figure.get_figwidth()
    plot_aspect = width_pt / height_pt
    half_span = max((hi[0] - lo[0]) / (2 * plot_aspect), (hi[1] - lo[1]) / 2) * 1.12

    axis.set(
        xlim=(midpoint[0] - half_span * plot_aspect, midpoint[0] + half_span * plot_aspect),
        ylim=(midpoint[1] - half_span, midpoint[1] + half_span),
        xlabel="Local easting (km)", ylabel="Local northing (km)",
        xticks=(0, 10, 20, 30, 40), yticks=(0, 10, 20, 30),
    )
    axis.set_aspect("equal", adjustable="box")
    axis.yaxis.grid(False)
    panel_legend(axis, 2)


def plot(payload, traffic, job, output_path, qa):
    from audit_panel_alignment import require_matplotlib_panel_alignment
    from plot_nanjing_foundation import shares

    old, revised = payload["runs"][:2]
    assert traffic["reference"]["date"] == "2019-10-18"
    assert revised["traffic"]["simulated_operating_road_minutes_by_hour"] == traffic[
        "simulated_operating_road_minutes_by_hour"
    ]
    assert old["controlled_vehicles"] == revised["controlled_vehicles"] == 1111

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.1,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.1,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#48525B",
        "text.color": "#202A31",
        "axes.labelcolor": "#202A31",
        "xtick.color": "#39434B",
        "ytick.color": "#39434B",
        "legend.fontsize": 7.1,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    figure = plt.figure(figsize=(7.15, 4.95))
    grid = figure.add_gridspec(2, 2, left=0.092, right=0.985, bottom=0.105,
                              top=0.860, wspace=0.36, hspace=0.63)
    axes = [figure.add_subplot(grid[row, col]) for row, col in np.ndindex(2, 2)]
    road, activity, duration, load = axes
    titles = ("Nanjing road and charging network", "For-hire vehicle activity",
              "For-hire EV fast-charge duration", "Hourly EV charging energy")
    for axis, letter, title in zip(axes, "abcd", titles):
        label_axis(axis, letter, title)

    draw_map(road, job)

    hour = np.arange(24) + 0.5
    activity.plot(hour, shares(traffic["reference"]["moving_vehicle_minutes_by_hour"]),
                  color=OBSERVED, ls=(0, (4, 2)), lw=1.2, label="Nanjing taxi GPS")
    activity.plot(hour, shares(traffic["simulated_operating_road_minutes_by_hour"]),
                  color=SIMULATION, lw=1.5, label="Simulation")
    activity.set(xlim=(0, 24), xticks=range(0, 25, 4), ylim=(0, 9.6),
                 yticks=range(0, 9, 2), xlabel="Hour of day", ylabel="Road-active minutes (%)")
    panel_legend(activity, 2)

    reference_duration = payload["charging_reference"]
    simulated_duration = revised["operating_ev_public_fast_charge"]["all_operating_evs"]
    assert sum(simulated_duration["duration_counts"]) == simulated_duration["duration_sample_n"] == 69
    assert sum(reference_duration["duration_counts"]) == 8_352_633
    centers = np.arange(3)
    duration.bar(centers - 0.18, shares(reference_duration["duration_counts"]), width=0.33,
                 color="#9EA9B4", label="Nanjing orders")
    duration.bar(centers + 0.18, shares(simulated_duration["duration_counts"]), width=0.33,
                 color=SIMULATION, label="Simulation")
    duration.set(xticks=centers, xticklabels=("<20", "20–90", ">90–120"),
                 ylim=(0, 100), yticks=range(0, 101, 25),
                 xlabel="Fast-charge duration (min)", ylabel="Sessions (%)")
    panel_legend(duration, 2)

    old_load = old["pooled_workday_charging_load"]
    new_load = revised["pooled_workday_charging_load"]
    series = (
        (new_load["combined_reference_hourly_percent"], OBSERVED, (0, (4, 2)), "Seven cities", 1.15),
        (old_load["combined_simulated_hourly_percent"], RETURN_TRIP, (0, (2, 2)), "Return trip", 1.25),
        (new_load["combined_simulated_hourly_percent"], SIMULATION, "-", "Parking window", 1.5),
    )
    for values, color, style, name, width in series:
        load.plot(hour, shares(values), color=color, ls=style, lw=width, label=name)
    load.set(xlim=(0, 24), xticks=range(0, 25, 4), ylim=(0, 20),
             yticks=range(0, 21, 5), xlabel="Hour of day", ylabel="Share of daily charge (%)")
    panel_legend(load, 3)

    require_matplotlib_panel_alignment(
        figure, axes=axes, panel_ids=list("abcd"),
        json_out=qa / "chapter4_nanjing_case.alignment.json", strict=True,
    )
    figure.savefig(output_path.with_suffix(".pdf"))
    figure.savefig(output_path.with_suffix(".png"), dpi=360)
    figure.savefig(qa / "chapter4_nanjing_case.svg")
    figure.savefig(qa / "chapter4_nanjing_case.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("audit_scripts", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("qa", type=Path)
    args = parser.parse_args()
    sys.path[:0] = [str(args.audit_scripts), str(args.experiment / "scripts")]
    inputs = args.experiment / "diagnostics/37nodes_seed42/parking_validation"
    plot(
        read_json(inputs / "quantitative_evidence.json"),
        read_json(inputs / "paired/traffic_holdout.json"),
        read_json(inputs / "parking_job.json")[0],
        args.destination,
        args.qa,
    )


