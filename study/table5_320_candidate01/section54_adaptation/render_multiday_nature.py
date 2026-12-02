"""Refine the original paired points and two daily series from the ten-workday study."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from PIL import Image

from figure6_multiday import ROOT, configure, plt, require_matplotlib_panel_alignment
from render_panel_a_options import (
    ARCHIVE, CONDITIONS, DISPLAY, NAMES, SUBCAPTIONS, WORKSPACE, read_evidence, sign, window_label,
)


WIDTH_MM = 183
HEIGHT_MM = 119.5
INK, MUTED, AXIS = "#202B34", "#53636E", "#4D5D67"
NAVY, SLATE, PRICE, COPPER = "#205B77", "#65707A", "#3C6885", "#A45F3B"
RULE, WINDOW_FILL = "#D6E0E5", "#EDF3F6"


def style():
    configure()
    mpl.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 6.75,
        "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 7,
        "axes.edgecolor": AXIS, "axes.linewidth": .62, "axes.labelpad": 4.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
        "xtick.major.width": .62, "ytick.major.width": .62,
        "xtick.major.size": 2.55, "ytick.major.size": 2.55,
        "xtick.major.pad": 3, "ytick.major.pad": 3,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def paired_rates(outer, evidence):
    y_limits = (-.51, 2.49)
    outer.set(xlim=(0, 1), ylim=y_limits)
    outer.set_axis_off()
    axis = outer.inset_axes((.308, 0, .552, 1))
    axis.patch.set_visible(False)
    axis.set(xlim=(19.2, 28.55), ylim=y_limits, yticks=[], xticks=[20, 22, 24, 26, 28],
             xlabel="Vehicles changing charging hours from the previous day (%)")
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_bounds(19.5, 28.25)
    outer.hlines([.50, 1.50], 0, 1, color=RULE, linewidth=.55)
    outer.vlines(.866, -.34, 2.38, color=RULE, linewidth=.62)
    outer.text(.935, 1.091, "Additional decline\nwith retention (pp)",
               transform=outer.transAxes, fontsize=6.45, ha="center", va="center",
               linespacing=1.13, color=MUTED)

    handles = []
    for phase, face in (("early", "white"), ("late", INK)):
        name = f"{phase.capitalize()} (days {window_label(evidence.data, phase)})"
        handles.append(Line2D([], [], marker="o", linestyle="none", markerfacecolor=face,
                              markeredgecolor=INK, markeredgewidth=.82, markersize=4.05, label=name))
    outer.legend(handles=handles, loc="center", bbox_to_anchor=(.584, 1.092),
                 ncol=2, fontsize=6.5, handlelength=.82, handletextpad=.49, columnspacing=1.45,
                 borderaxespad=0)

    cohort_names = ("Day 1 charging cohort", NAMES["COMMUTER"], NAMES["GIG_WORKER"])
    for y, name, row, rates, effect in zip(
        (2, 1, 0), cohort_names, evidence.data["cohort_changes"], evidence.rates, evidence.extra,
        strict=True,
    ):
        outer.text(0, y + .115, name, va="center", fontsize=7.05, weight="bold")
        outer.text(0, y - .175, f"{row['vehicles']} vehicles", va="center", fontsize=6.25, color=MUTED)
        outer.text(.935, y, sign(effect), va="center", ha="center", weight="bold",
                   fontsize=7.45, color=INK)
        for offset, condition, (early, late), color, linestyle in zip(
            (.178, -.178), DISPLAY, rates, (NAVY, SLATE), ("-", (0, (3.2, 2.15))), strict=True,
        ):
            row_y = y + offset
            outer.text(.181, row_y, condition, va="center", fontsize=6.45)
            axis.plot([early, late], [row_y, row_y], color=color, linewidth=1.16,
                      linestyle=linestyle, solid_capstyle="round", zorder=2)
            axis.plot(early, row_y, marker="o", linestyle="none", markersize=4.45,
                      markeredgewidth=.88, markeredgecolor=color, markerfacecolor="white", zorder=3)
            equal = early == late
            axis.plot(late, row_y, marker="o", linestyle="none", markersize=2.45 if equal else 3.8,
                      markeredgewidth=.55, markeredgecolor=color, markerfacecolor=color, zorder=4)
            if equal:
                endpoints = ((early, f"{early:.2f}% (both periods)", 1),)
            else:
                side = 1 if early > late else -1
                endpoints = ((early, f"{early:.2f}%", side), (late, f"{late:.2f}%", -side))
            for value, label, side in endpoints:
                axis.annotate(label, (value, row_y), xytext=(4.9 * side, 0), textcoords="offset points",
                              ha="left" if side > 0 else "right", va="center",
                              fontsize=6.35, annotation_clip=False)


def daily_panels(preferences, charging, data):
    for axis in (preferences, charging):
        axis.set(xlim=(1.75, 10.25), xticks=[2, 4, 6, 8, 10], xlabel="Workday")
    preferences.set(ylim=(0, .025), yticks=[0, .005, .010, .015, .020, .025],
                    ylabel="Mean absolute daily update")
    preferences.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    charging.set(ylim=(0, 34), yticks=[0, 10, 20, 30], ylabel="Vehicles changing\ncharging hours (%)")
    count = data["charging"]["full"]["vehicles"]
    for axis, detail in (
        (preferences, f"Retained experience · {data['vehicles']} vehicles"),
        (charging, f"Day 1 charging cohort · {count} vehicles"),
    ):
        axis.text(0, 1.105, detail, transform=axis.transAxes, fontsize=6.55, color=MUTED,
                  va="center")

    days = np.array(data["days"][1:])
    for field, label, color, marker, linestyle in (
        ("price_sensitivity", "Price sensitivity", PRICE, "o", "-"),
        ("anxiety", "Range anxiety", COPPER, "^", (0, (3.0, 2.0))),
    ):
        changes = data["preferences"][field]["mean_absolute_update"]
        preferences.plot(days, changes, label=label, color=color, linewidth=1.25, marker=marker,
                         markersize=3.35, markeredgewidth=.58, linestyle=linestyle, zorder=3)
        preferences.annotate(f"{changes[-1]:.4f}", (days[-1], changes[-1]), xytext=(0, 5.2),
                             textcoords="offset points", ha="right", va="bottom", fontsize=6.4)

    for phase in ("early", "late"):
        window = data[phase]
        charging.axvspan(window[0] - .25, window[-1] + .25, color=WINDOW_FILL, linewidth=0, zorder=0)
        charging.text(float(np.mean(window)), 31.8, phase.capitalize(), ha="center",
                      va="center", fontsize=6.3, color=MUTED)
    for arm, label, color, marker, linestyle, face in zip(
        CONDITIONS, DISPLAY, (NAVY, SLATE), ("o", "s"), ("-", (0, (3.25, 2.15))),
        (NAVY, "none"), strict=True,
    ):
        rates = 100 * np.asarray(data["charging"][arm]["changed"]) / count
        charging.plot(days, rates, label=label, color=color, linewidth=1.27, marker=marker,
                      markersize=3.55, markeredgewidth=.76, markerfacecolor=face,
                      linestyle=linestyle, zorder=3)

    for axis in (preferences, charging):
        axis.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.291), borderaxespad=0,
                    fontsize=6.55, handlelength=1.55, handletextpad=.44, columnspacing=1.48)


def figure(evidence):
    style()
    canvas = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    grid = canvas.add_gridspec(2, 2, left=17.45 / WIDTH_MM, right=178.5 / WIDTH_MM,
                              bottom=21.7 / HEIGHT_MM, top=111 / HEIGHT_MM,
                              height_ratios=(36, 32), hspace=.62647, wspace=.39)
    a, b, c = (canvas.add_subplot(grid[0, :]), canvas.add_subplot(grid[1, 0]),
               canvas.add_subplot(grid[1, 1]))
    paired_rates(a, evidence)
    daily_panels(b, c, evidence.data)
    return canvas, (a, b, c)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, default=ROOT / "nature")
    args = cli.parse_args()
    sys.path.insert(0, str(ARCHIVE / "figure8" / "bc_options"))
    from manuscript_subcaptions import export_with_subcaptions

    evidence = read_evidence()
    canvas, axes = figure(evidence)
    qa = args.output_dir / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "Multiday_adaptation"
    layout = require_matplotlib_panel_alignment(
        canvas, axes=axes, panel_ids=["a", "b", "c"], row_groups=[["b", "c"]], strict=True,
    )
    fonts = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts"
    layout["subcaptions"] = export_with_subcaptions(
        canvas, axes, SUBCAPTIONS, output, WORKSPACE / "dual_system.pdf",
        fonts / "ttf/sfss0800-7.970.ttf", source_type1=fonts / "type1/sfss0800.pfb",
    )
    (qa / f"{output.name}.alignment.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    with Image.open(output.with_suffix(".png")) as raster:
        raster.save(output.with_suffix(".tiff"), dpi=(600, 600), compression="tiff_lzw")
    plt.close(canvas)


if __name__ == "__main__":
    main()
