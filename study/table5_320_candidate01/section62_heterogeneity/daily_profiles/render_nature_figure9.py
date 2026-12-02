"""Render the daily profiles and their matched charging choices for Figure 9.

The manuscript subcaption exporter writes editable .pdf and .svg and a .png preview.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

from plot_figure import AUDIT, HERE, MARKERS, STAGES, WORDS, mpl, plt
from summarize import ANXIETY, PRICE, PROFILES


WORKSPACE = HERE.parents[2]
WIDTH_MM = 183
HEIGHT_MM = 71.0
TIFF_DPI = 600
INK, MUTED, GUIDE = "#252E35", "#48575F", "#E5EAED"
COLORS = dict(zip(PRICE, ("#205B77", "#A45F3B"), strict=True))
ROLES = {"COMMUTER": "private", "GIG_WORKER": "operating"}
TEXT = WORDS["en"]
SUBCAPTIONS = ("(a) Mean daily travel and charging.", "(b) Charging choices in matched replays.")


def read_tables():
    means = pd.read_csv(HERE / "profile_daily_means.csv")
    choices = pd.read_csv(HERE / "choice_proportions.csv").set_index(["state", "price", "anxiety"])
    group_keys = list(means[PROFILES].itertuples(index=False, name=None))
    if len(group_keys) != 8 or set(group_keys) != set(product(ROLES, PRICE, ANXIETY)):
        raise ValueError("Expected one mean for each vehicle and preference profile")
    if len(choices) != 12 or set(choices.index) != set(product(STAGES, PRICE, ANXIETY)):
        raise ValueError("Expected one proportion for each decision stage and preference profile")
    if not means.distance_km.between(0, 100).all() or not means.energy_kwh.between(0, 22.5).all():
        raise ValueError("A vehicle-profile mean lies outside the displayed ranges")
    if not choices.opportunities.gt(0).all() or not choices.percent.between(0, 100).all():
        raise ValueError("Charging choice ratios must have positive denominators and lie between 0 and 100")
    np.testing.assert_allclose(choices.percent, choices.selected / choices.opportunities * 100, atol=1e-8, rtol=0)
    return means, choices


def configure_style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.9, "axes.labelsize": 7.0, "xtick.labelsize": 6.7, "ytick.labelsize": 6.7,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.62,
        "axes.labelpad": 3.6, "axes.spines.right": False, "axes.spines.top": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.60, "ytick.major.width": 0.60,
        "xtick.major.size": 2.55, "ytick.major.size": 2.55, "xtick.major.pad": 2.65,
        "ytick.major.pad": 2.65, "pdf.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white", "legend.frameon": False,
    })


def draw_point(axis, x, y, price, anxiety):
    axis.plot(x, y, linestyle="none", marker=MARKERS[anxiety],
              markersize=6.0 if anxiety == "ANXIOUS" else 5.4,
              markerfacecolor=COLORS[price], markeredgecolor="white", markeredgewidth=0.54, zorder=3)


def draw_daily(axis, means):
    axis.set(xlim=(0, 100), ylim=(0, 22.5), xticks=[0, 25, 50, 75, 100], yticks=[0, 5, 10, 15, 20],
             xlabel=TEXT["distance"], ylabel=TEXT["energy"])
    for row in means.itertuples(index=False):
        draw_point(axis, row.distance_km, row.energy_kwh, row.price, row.anxiety)
    for role, key in ROLES.items():
        group = means[means.role.eq(role)]
        axis.annotate(TEXT[key], (group.distance_km.mean(), group.energy_kwh.max()),
                      xytext=(0, 6.5), textcoords="offset points", ha="center", va="bottom",
                      fontsize=7.0, fontweight="semibold", color=MUTED)


def draw_choices(axis, choices):
    upper = 75 if choices.percent.max() < 72 else 100
    axis.set(xlim=(-0.5, 2.5), ylim=(0, upper), yticks=range(0, upper + 1, 25), ylabel=TEXT["choice"])
    axis.set_xticks(range(len(STAGES)), TEXT["stages"], fontsize=6.85, linespacing=1.2)
    axis.hlines(list(range(25, upper, 25)), -0.5, 2.5, color=GUIDE, linewidth=0.48, zorder=0)

    # The horizontal offsets keep profiles at the same percentage visible.
    for position, stage in enumerate(STAGES):
        for price, price_offset in zip(PRICE, (-0.17, 0.17), strict=True):
            for anxiety, anxiety_offset in zip(ANXIETY, (-0.065, 0.065), strict=True):
                percent = choices.loc[(stage, price, anxiety), "percent"]
                draw_point(axis, position + price_offset + anxiety_offset, percent, price, anxiety)


def build_figure(means, choices):
    configure_style()
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    grid = fig.add_gridspec(1, 2, left=12.7 / WIDTH_MM, right=179.0 / WIDTH_MM,
                           bottom=16.7 / HEIGHT_MM, top=60.8 / HEIGHT_MM, wspace=0.27)
    a, b = [fig.add_subplot(grid[0, index]) for index in range(2)]
    draw_daily(a, means)
    draw_choices(b, choices)

    prices = [Line2D([], [], color=COLORS[price], linewidth=2.6, solid_capstyle="round",
                     label=f"{level} price sensitivity")
              for price, level in zip(PRICE, ("Low", "High"), strict=True)]
    anxiety = [Line2D([], [], linestyle="none", marker=MARKERS[key], markersize=5.0,
                      color=MUTED, label=f"{level} range anxiety")
               for key, level in zip(ANXIETY, ("Low", "High"), strict=True)]
    fig.legend(handles=prices + anxiety, loc="center", bbox_to_anchor=(0.5, 66.0 / HEIGHT_MM),
               ncols=4, fontsize=6.9, handlelength=1.75, handletextpad=0.48,
               columnspacing=1.7, borderpad=0.15)
    return fig, (a, b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "nature")
    args = parser.parse_args()
    qa = args.output_dir / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "Figure_9_heterogeneity"

    sys.path.insert(0, str(AUDIT))
    sys.path.insert(0, str(HERE.parents[1] / "figure8" / "bc_options"))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    from manuscript_subcaptions import export_with_subcaptions

    means, choices = read_tables()
    fig, axes = build_figure(means, choices)
    fig.canvas.draw()
    report = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=["a", "b"], row_groups=[["a", "b"]], strict=True,
    )
    fonts = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts"
    report["subcaptions"] = export_with_subcaptions(
        fig, axes, SUBCAPTIONS, output, WORKSPACE / "dual_system.pdf",
        fonts / "ttf/sfss0800-7.970.ttf", row_sizes=(2,), source_type1=fonts / "type1/sfss0800.pfb",
    )
    with Image.open(output.with_suffix(".png")) as raster:
        raster.save(output.with_suffix(".tiff"), dpi=(TIFF_DPI, TIFF_DPI), compression="tiff_lzw")
    report["source_data"] = {
        "a": {"file": "profile_daily_means.csv", "rows": len(means), "x": "distance_km", "y": "energy_kwh"},
        "b": {"file": "choice_proportions.csv", "rows": len(choices), "x": "state", "y": "percent"},
        "summary": "Panel a shows per-vehicle means in one simulated workday. Panel b shows matched replay proportions by decision context.",
        "point_position": "Points within each decision stage are offset horizontally by price sensitivity and range anxiety.",
    }
    (qa / "alignment.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
