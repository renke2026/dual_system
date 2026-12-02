"""Render the three ten-workday memory and outcome panels in one row.

The manuscript subcaption exporter writes editable .pdf and .svg and a .png preview.
"""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from PIL import Image

from analyze import read_json
from figure6_memory_and_outcomes import (
    DAYS, LABELS, OUT, ROOT, STEM, configure, plt, require_matplotlib_panel_alignment,
)


WORKSPACE = ROOT.parents[1]
SOURCE = OUT / f"{STEM}.csv"
REFERENCE_RUNS = ROOT.parent / "table7_components/runs/no_retrieval/attempt_2/results"
WIDTH_MM = 183
HEIGHT_MM = 61.2
PLOT_WIDTH_MM = 37.7
PLOT_LEFT_MM = 10.6
PLOT_STEP_MM = 59.8
TIFF_DPI = 600
INK, AXIS, GRID = "#252A2E", "#24292D", "#EDF0F2"
BLUE, GRAY, ORANGE = "#0072B2", "#737373", "#E69F00"
REFERENCE_TEAL = "#206D62"
SUBCAPTIONS = (
    "(a) Cross-day memory retrieval.",
    "(b) Nightly updates with retained experience.",
    "(c) Daily regret rate.",
)
SOURCE_NOTE = (
    "Reflection off allows within-day retrieval with daily memory reset. "
    "No retrieval shows the day 2 rate from a separate ablation."
)
DASH = (0, (3.0, 2.0))


def no_retrieval_reference():
    manifest_path, = REFERENCE_RUNS.glob("*/run_manifest.json")
    manifest = read_json(manifest_path)
    reference_cohort = set(manifest["decision_population"]["selected_vehicle_ids"])
    study = read_json(ROOT / "results_scheduled/summary.json")
    full = read_json(Path(study["manifests"]["full"]["path"]))
    if (
        manifest["status"] != "completed"
        or manifest["table7_components"]["variant"] != "no_retrieval"
        or reference_cohort != set(full["decision_population"]["selected_vehicle_ids"])
        or any(manifest["runtime"][key] != full["runtime"][key] for key in ("case", "seed", "model"))
    ):
        raise ValueError("Expected the completed no-retrieval ablation for the same case, model and vehicle cohort")

    day = 2  # The ablation withheld online retrieval during its evaluation day.
    folder = manifest_path.parent
    calls = pd.read_csv(folder / "llm_usage.csv", keep_default_na=False)
    decisions = calls.loc[calls.Day.eq(day) & calls.Agent_ID.isin(reference_cohort)
                          & calls.Call_Type.eq("decision"), "Retrieved_Memories"]
    if decisions.empty or decisions.str.strip().ne("").any():
        raise ValueError("Retrieval was not absent from all recorded reference decisions")
    episodes = pd.read_csv(folder / "episode_logs.csv", keep_default_na=False)
    outcomes = episodes.loc[episodes.Day.eq(day) & episodes.Agent_ID.isin(reference_cohort), "Evaluation"]
    if outcomes.empty or not outcomes.isin(LABELS).all():
        raise ValueError("The no-retrieval reference has missing or unknown episode outcomes")
    adverse = int(outcomes.isin(("REGRET", "FAILURE")).sum())
    return {
        "manifest": manifest_path.relative_to(WORKSPACE).as_posix(),
        "day": day,
        "regret_or_failure": adverse,
        "evaluated_episodes": len(outcomes),
        "rate_pct": 100 * adverse / len(outcomes),
    }


def configure_style():
    configure()
    mpl.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 6.6,
        "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 7.0,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.63, "axes.labelpad": 3.0,
        "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.labelsize": 6.45, "ytick.labelsize": 6.45,
        "xtick.major.width": 0.59, "ytick.major.width": 0.59,
        "xtick.major.size": 2.55, "ytick.major.size": 2.55,
        "xtick.major.pad": 2.8, "ytick.major.pad": 2.8,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def plot_series(axis, values, label, color, marker, *, percentage=True, control=False,
                label_color=None, vertical_offset_pt=0):
    axis.plot(
        DAYS, values, linewidth=0.93 if control else 1.10,
        color=color, linestyle=DASH if control else "-", solid_capstyle="round",
        marker=marker, markersize=3.36 if control else 2.74,
        markerfacecolor="none" if control else color,
        markeredgewidth=0.65 if control else 0.42, zorder=4 if control else 3,
    )
    last = Decimal(str(values.iloc[-1]))
    number = f"{last:.1f}%" if percentage else f"{last:.4f}"
    axis.annotate(
        f"{label}\n{number}", (DAYS[-1], values.iloc[-1]),
        xytext=(4.1, vertical_offset_pt), textcoords="offset points", annotation_clip=False,
        ha="left", va="center", linespacing=1.37, fontsize=6.35,
        color=label_color or color,
    )


def build_figure(frame, reference_rate):
    configure_style()
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    right_mm = PLOT_LEFT_MM + 2 * PLOT_STEP_MM + PLOT_WIDTH_MM
    grid = fig.add_gridspec(
        1, 3, left=PLOT_LEFT_MM / WIDTH_MM, right=right_mm / WIDTH_MM,
        bottom=21.2 / HEIGHT_MM, top=57.6 / HEIGHT_MM,
        wspace=(PLOT_STEP_MM - PLOT_WIDTH_MM) / PLOT_WIDTH_MM,
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    a, b, c = axes
    for axis in axes:
        axis.set(xlim=(0.70, 10.29), xticks=[1, 4, 7, 10], xlabel="Day")
        axis.grid(axis="y", color=GRID, linewidth=0.46)
    a.set(ylabel="System 2 decisions (%)", ylim=(-4, 104), yticks=[0, 25, 50, 75, 100])
    b.set(ylabel="Mean absolute update", ylim=(-0.0007, 0.0258),
          yticks=[0, 0.005, 0.010, 0.015, 0.020, 0.025])
    b.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    c.set(ylabel="Regret rate (%)", ylim=(-0.55, 20.65), yticks=[0, 5, 10, 15, 20])
    c.axhline(reference_rate, color=REFERENCE_TEAL, linewidth=1.0,
              linestyle=(0, (1.2, 1.65)), zorder=2)
    c.annotate(f"No retrieval  {reference_rate:.1f}%", (10, reference_rate),
               xytext=(0, 6.75), textcoords="offset points", ha="right", va="bottom",
               fontsize=6.35, color=REFERENCE_TEAL)

    full, reset = (frame.xs(arm) for arm in ("full", "daily_reset"))
    for daily, fields in (
        (full, ["prior_memory_pct", "regret_rate_pct", "mean_abs_price_sensitivity", "mean_abs_anxiety"]),
        (reset, ["prior_memory_pct", "regret_rate_pct"]),
    ):
        if daily.index.to_list() != DAYS or not np.isfinite(daily[fields].to_numpy()).all():
            raise ValueError("The archived figure must have a finite value for each workday and series")

    # Offset the two multiline labels in c to give the close endpoints more clearance.
    for axis, column, full_offset, reset_offset in (
        (a, "prior_memory_pct", 1.5, 0), (c, "regret_rate_pct", -2.7, 2.5),
    ):
        plot_series(axis, full[column], "Reflection on", BLUE, "o", vertical_offset_pt=full_offset)
        plot_series(axis, reset[column], "Reflection off", GRAY, "s", control=True,
                    label_color="#646464", vertical_offset_pt=reset_offset)
    plot_series(b, full["mean_abs_price_sensitivity"], "Price\nsensitivity", BLUE, "o", percentage=False)
    plot_series(b, full["mean_abs_anxiety"], "Range\nanxiety", ORANGE, "D",
                percentage=False, label_color="#995C00")
    fig.text(PLOT_LEFT_MM / WIDTH_MM, 4.15 / HEIGHT_MM, SOURCE_NOTE,
             ha="left", va="baseline", fontsize=6.15, color="#48525A")
    return fig, axes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "nature" / "memory_outcomes" / "reflection_comparison")
    args = parser.parse_args()
    qa_dir = args.output_dir / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "Reflection_retrieval_regret"

    sys.path.insert(0, str(ROOT.parent / "figure8" / "bc_options"))
    from manuscript_subcaptions import export_with_subcaptions

    frame = pd.read_csv(SOURCE, encoding="utf-8-sig", index_col=["arm", "day"]).sort_index()
    reference = no_retrieval_reference()
    fig, axes = build_figure(frame, reference["rate_pct"])
    fig.canvas.draw()
    layout = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=list("abc"), row_groups=[list("abc")], strict=True,
    )
    fonts = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts"
    layout["subcaptions"] = export_with_subcaptions(
        fig, axes, SUBCAPTIONS, output, WORKSPACE / "dual_system.pdf",
        fonts / "ttf/sfss0800-7.970.ttf", row_sizes=(3,), source_type1=fonts / "type1/sfss0800.pfb",
    )
    with Image.open(output.with_suffix(".png")) as raster:
        raster.save(output.with_suffix(".tiff"), dpi=(TIFF_DPI, TIFF_DPI), compression="tiff_lzw")
    layout["source_data"] = {
        "file": str(SOURCE.relative_to(ROOT)),
        "no_retrieval_reference": reference,
        "conditions": {
            "full": "Prior-day memory carryover and nightly reflection are enabled.",
            "daily_reset": "The morning reset clears prior-day memory and freezes nightly reflection. Within-day memory retrieval is enabled.",
        },
        "a": "Daily share of System 2 behavioural decisions with a log-verified prior-day memory from the same driver. Each decision contributes at most one hit.",
        "b": "Mean absolute update from the corresponding evening reflection, across all 320 vehicles in the retained-experience arm including zero updates.",
        "c": "Daily count of episodes evaluated as REGRET or FAILURE divided by all evaluated episodes.",
        "scope": "The daily curves come from the ten-workday comparison. The horizontal reference is the observed rate on day 2 of a separate retrieval ablation.",
        "replication": "Each condition is one simulation. The mean in panel b is across vehicles within a workday.",
    }
    (qa_dir / "alignment.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
