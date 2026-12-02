"""Render the released Nanjing road network, charging inventory, and feeders."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator


COLORS = {"fcs": "#99401D", "scs": "#147C80", "line": "#3D5B7E", "bus": "#233146"}


def in_km(node):
    return float(node.attrib["x"]) / 1000, float(node.attrib["y"]) / 1000


def passenger_links(net):
    for edge in net.findall("edge"):
        if edge.get("function") == "internal":
            continue
        for lane in edge.findall("lane"):
            allowed = lane.get("allow", "passenger").split()
            prohibited = lane.get("disallow", "").split()
            if "passenger" in allowed and "all" not in prohibited and "passenger" not in prohibited:
                yield [tuple(float(v) / 1000 for v in xy.split(",")[:2])
                       for xy in lane.attrib["shape"].split()]
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    network, output = args.network, args.output
    net = ET.parse(network / "nanjing.net.xml").getroot()
    sites = ET.parse(network / "nanjing.cs.price.xml").getroot()
    grid = ET.parse(network / "nanjing.grid.xml").getroot()
    bus = {row.attrib["ID"]: in_km(row) for row in grid.findall("bus")}
    feeders = [(bus[row.attrib["From"]], bus[row.attrib["To"]]) for row in grid.findall("line")]
    extents = [float(v) / 1000 for v in net.find("location").attrib["convBoundary"].split(",")]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.65})
    figure, (traffic, power) = plt.subplots(1, 2, figsize=(7.1, 4.15), layout="constrained", sharey=True)
    roads = list(passenger_links(net))
    for ax, title in ((traffic, "a   Road links and charging stations"), (power, "b   Distribution feeders")):
        ax.add_collection(LineCollection(roads, colors="#D2D7DC", linewidths=0.35))
        ax.set_aspect("equal", adjustable="box")
        ax.set(xlim=(min(extents[0], min(x for x, _ in bus.values())) - .2,
                     max(extents[2], max(x for x, _ in bus.values())) + .2),
               ylim=(min(extents[1], min(y for _, y in bus.values())) - .2,
                     max(extents[3], max(y for _, y in bus.values())) + .2),
               xlabel="Local easting (km)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=9)
        ax.xaxis.set_major_locator(MultipleLocator(3))
        ax.yaxis.set_major_locator(MultipleLocator(3))
        ax.tick_params(length=2.5, width=0.6)
    traffic.set_ylabel("Local northing (km)")

    for tag, label, marker in (("scs", "Slow charge", "s"), ("fcs", "Fast charge", "o")):
        positions = [in_km(row) for row in sites.findall(tag)]
        xs, ys = zip(*positions)
        traffic.scatter(xs, ys, s=6, c=COLORS[tag], marker=marker, linewidths=0, alpha=.84,
                        label=f"{label} ({len(positions)})")
    legend = dict(loc="upper center", bbox_to_anchor=(.5, -.16), ncols=2, frameon=False, fontsize=7)
    traffic.legend(markerscale=1.5, **legend)

    power.add_collection(LineCollection(feeders, colors=COLORS["line"], linewidths=.75))
    power.scatter(*zip(*bus.values()), s=7, c=COLORS["bus"], linewidths=0, zorder=4)
    power.legend(handles=[Line2D([], [], color=COLORS["line"], label=f"Feeder lines ({len(feeders)})"),
                          Line2D([], [], color=COLORS["bus"], marker="o", linestyle="none", markersize=3.5,
                                 label=f"Buses ({len(bus)})")], **legend)

    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "nanjing_case_overview.pdf")
    figure.savefig(output / "nanjing_case_overview.png", dpi=400)
    plt.close(figure)


if __name__ == "__main__":
    main()
