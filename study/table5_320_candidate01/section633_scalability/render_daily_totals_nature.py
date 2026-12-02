"""Redraw the audited daily scalability panels with compact linear insets.

The manuscript subcaption exporter writes editable .pdf and .svg and a .png preview.
"""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter
from PIL import Image

from render_daily_totals import daily_totals
from render_scalability import plt, require_matplotlib_panel_alignment, style
from run_scaling import ROOT, SIZES


WORKSPACE = ROOT.parents[1]
OUT = ROOT / "compute" / "daily_totals" / "nature"
WIDTH_MM = 183
HEIGHT_MM = 78.5
LEFT_MM, RIGHT_MM = 12.8, 178.8
TIFF_DPI = 600
INK, AXIS, DETAIL_AXIS = "#242B31", "#303A42", "#49545C"
POLICIES = (
    ("pure_llm", "Pure LLM", "#697079", "D", (0, (1.1, 2.0))),
    ("event_llm", "Event-triggered LLM", "#A45F3B", "s", (0, (4.2, 2.4))),
    ("full", "Dual-system", "#205B77", "o", "-"),
)
SUBCAPTIONS = ("(a) Wall-clock time per simulated day.", "(b) Token use per simulated day.")


def configure_style():
    style()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.85, "axes.labelsize": 7.0, "xtick.labelsize": 6.75, "ytick.labelsize": 6.75,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": AXIS,
        "axes.linewidth": 0.64, "axes.labelpad": 3.1,
        "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.62, "ytick.major.width": 0.62,
        "xtick.major.size": 2.65, "ytick.major.size": 2.65,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
    })


def draw_series(axis, x, y, color, marker, linestyle, *, overview, primary, focus):
    axis.plot(x, y, color=color, linestyle=linestyle,
              linewidth=1.43 if primary else 1.10, zorder=2)
    size = 10.0 if overview else 11.5
    axis.scatter(x, y, s=[size + 3.5 if n == focus else size for n in x], marker=marker,
                 facecolors=color, edgecolors=color, linewidths=0.75, clip_on=False, zorder=3)


def draw_panel(axis, rows, focus, *, field, divisor, ylabel, major_ticks, upper,
               detail_upper, detail_title):
    axis.set(xlim=(0, 1088), ylim=(-0.016 * upper, upper), xlabel="Number of EV agents", ylabel=ylabel)
    axis.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
    axis.set_yticks(major_ticks)
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
    axis.get_xticklabels()[SIZES.index(focus)].set_weight("bold")
    axis.xaxis.set_minor_locator(NullLocator())
    axis.yaxis.set_minor_locator(NullLocator())

    detail = axis.inset_axes((0.075, 0.703, 0.496, 0.252))
    detail.set(xlim=axis.get_xlim(), ylim=(-0.065 * detail_upper, detail_upper))
    detail.set_xticks([64, 320, 640, 1024], ["64", "320", "640", "1,024"])
    detail.set_yticks([0, detail_upper / 2, detail_upper])
    detail.tick_params(axis="both", color=DETAIL_AXIS, length=1.9, width=0.49,
                       labelsize=6.05, pad=1.7)
    detail.get_xticklabels()[1].set_weight("bold")
    detail.set_title(detail_title, loc="left", pad=3.15, fontsize=6.65, color=INK)
    detail.spines[["left", "bottom"]].set_color(DETAIL_AXIS)
    detail.spines[["left", "bottom"]].set_linewidth(0.51)

    for policy, name, color, marker, linestyle in POLICIES:
        group = [row for row in rows if row["policy"] == policy]
        x = tuple(row["assigned_evs"] for row in group)
        y = [row[field] / divisor for row in group]
        if x != SIZES or not all(isfinite(value) and 0 <= value <= upper for value in y):
            raise ValueError(f"Invalid linear-axis data for {name} and {field}")
        draw_series(axis, x, y, color, marker, linestyle,
                    overview=True, primary=policy == "full", focus=focus)

        value = y[x.index(focus)]
        if policy == "pure_llm":
            if min(y) <= detail_upper:
                raise ValueError(f"The {field} detail must also include Pure LLM")
            axis.annotate(f"{value:,.1f}", (focus, value), xytext=(-5, 5.1),
                          textcoords="offset points", ha="right", va="bottom", fontsize=6.8)
        else:
            if max(y) > detail_upper:
                raise ValueError(f"The {field} detail would clip {name}")
            draw_series(detail, x, y, color, marker, linestyle,
                        overview=False, primary=policy == "full", focus=focus)
            above_left = (policy == "event_llm")
            detail.annotate(f"{value:.3f}", (focus, value),
                            xytext=(-4.7 if above_left else 4.7, 3.6), textcoords="offset points",
                            ha="right" if above_left else "left", va="bottom", fontsize=6.45)
    return detail


def build_figure(rows, focus):
    configure_style()
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    grid = fig.add_gridspec(1, 2, left=LEFT_MM / WIDTH_MM, right=RIGHT_MM / WIDTH_MM,
                           bottom=17.0 / HEIGHT_MM, top=65.4 / HEIGHT_MM, wspace=0.224)
    a, b = [fig.add_subplot(grid[0, index]) for index in range(2)]
    a_detail = draw_panel(a, rows, focus, field="wall_hours", divisor=1,
                          ylabel="Wall-clock time (h)", major_ticks=(0, 100, 200, 300, 400, 500),
                          upper=527, detail_upper=10, detail_title="Detail (0–10 h)")
    b_detail = draw_panel(b, rows, focus, field="total_tokens", divisor=1e6,
                          ylabel="Total tokens (million)", major_ticks=(0, 500, 1_000, 1_500, 2_000),
                          upper=2_110, detail_upper=30, detail_title="Detail (0–30 million tokens)")

    strategy_keys = [Line2D([], [], color=color, linestyle=linestyle, linewidth=1.4, label=name)
                     for _, name, color, _, linestyle in reversed(POLICIES)]
    fig.legend(handles=strategy_keys, loc="center", bbox_to_anchor=(0.5, 73.15 / HEIGHT_MM),
               ncols=len(strategy_keys), fontsize=6.75, handlelength=2.3, handletextpad=0.55,
               columnspacing=1.55, borderpad=0.15)
    return fig, (a, b), (a_detail, b_detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    qa = args.output_dir / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "Scalability_daily_totals"

    sys.path.insert(0, str(ROOT.parent / "figure8" / "bc_options"))
    from manuscript_subcaptions import export_with_subcaptions

    rows, focus = daily_totals()
    fig, axes, details = build_figure(rows, focus)
    fig.canvas.draw()
    layout = require_matplotlib_panel_alignment(
        fig, axes=axes, panel_ids=["a", "b"], row_groups=[["a", "b"]], strict=True,
    )
    layout["insets"] = require_matplotlib_panel_alignment(
        fig, axes=details, panel_ids=["a_detail", "b_detail"], row_groups=[["a_detail", "b_detail"]], strict=True,
    )
    fonts = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts"
    layout["subcaptions"] = export_with_subcaptions(
        fig, axes, SUBCAPTIONS, output, WORKSPACE / "dual_system.pdf",
        fonts / "ttf/sfss0800-7.970.ttf", row_sizes=(2,), source_type1=fonts / "type1/sfss0800.pfb",
    )
    with Image.open(output.with_suffix(".png")) as raster:
        raster.save(output.with_suffix(".tiff"), dpi=(TIFF_DPI, TIFF_DPI), compression="tiff_lzw")
    layout["source_data"] = {
        "source": "Audited daily_totals() used to render the supplied linear figure.",
        "mapping": {"x": "assigned_evs", "a": "wall_hours", "b": "total_tokens / 1e6"},
        "rows": len(rows),
        "annotated_ev_count": focus,
        "insets": "Repeat the two low-range series on linear axes. Pure LLM lies above the range in both insets.",
        "scope": "Point values from full-day runs or source projections. Each measured point represents one run.",
    }
    (qa / "alignment.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
