"""Render the comparison layouts and the selected Figure 8."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as RibbonPath
from matplotlib.ticker import NullLocator, StrMethodFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np


HERE = Path(__file__).resolve().parent
FIGURE_DIR = HERE.parent
SOURCE = FIGURE_DIR / "combined_options" / "Figure_8_combined_source_data.json"
sys.path.insert(0, str(FIGURE_DIR / "curve_ribbons"))
from render_figure8_ribbons import draw_ribbons, place, set_style
from audit_panel_alignment import require_matplotlib_panel_alignment


WIDTH_MM = 164.5
HEIGHT_MM = 115
NAVY, COPPER, GRAY = "#205B77", "#A45F3B", "#6D7279"
INK, MUTED, RULE = "#18232C", "#495761", "#D6DDE1"
SLATE, JADE, PLUM, OCHRE = "#557786", "#2D725B", "#6F527F", "#8C651B"
STATES = (
    ("alert", "ALERT"),
    ("committed", "COMMITTED"),
    ("light_sleep", "LIGHT SLEEP"),
    ("deep_focus", "DEEP FOCUS"),
)
OPTIONS = (
    ("A_slate", "A  Slate and navy", "Waterfall and ranked bars", SLATE),
    ("B_jade", "B  Jade and ink", "Branching flow and log-scale dots", JADE),
    ("C_plum", "C  Plum and lavender", "Sankey flow and 100% composition strip", PLUM),
    ("D_ochre", "D  Ochre and graphite", "Stage counts and run-level dots", OCHRE),
)
ROW_Y = np.array([3.0, 2.0, 1.0, 0.0])
ROW_LIMITS = (-0.70, 4.05)


def load_data():
    data = json.loads(SOURCE.read_text(encoding="utf-8"))
    runs = data["mechanism_by_seed"]
    seed = str(data["mechanism_example_seed"])
    counts = np.array([[row["states"][key] for key, _ in STATES] for row in runs.values()])
    blocked = np.array([row["blocked"] for row in runs.values()])
    if np.any(counts < 0) or np.any(blocked <= 0) or not np.array_equal(counts.sum(axis=1), blocked):
        raise ValueError("Blocked-state counts do not reconcile with the run totals")
    rates = data["calls_per_hour_by_seed"]
    for run_seed, row in runs.items():
        if (row["recorded"] - row["handled"] != row["remaining"]
                or row["remaining"] - row["blocked"] != row["calls"]
                or 2 * sum(rates["Dual-system"][run_seed]) != row["calls"]):
            raise ValueError(f"Decision-event ledger does not reconcile for seed {run_seed}")
    pooled = counts.sum(axis=0)
    shares = pooled * 100 / blocked.sum()
    per_run = counts * 100 / blocked[:, None]
    edges = np.array(data["hour_edges"])
    stats = {}
    for policy, series in rates.items():
        observations = np.array(list(series.values()))
        if observations.shape[1] != len(edges) - 1:
            raise ValueError(f"{policy} does not match the time bins")
        stats[policy] = (observations.mean(axis=0), observations.std(axis=0, ddof=1))
    return seed, runs[seed], pooled, shares, per_run, edges, stats, data["pure_llm_scheduled_calls_per_hour"]


def new_page(height_mm):
    return plt.figure(figsize=(WIDTH_MM / 25.4, height_mm / 25.4), facecolor="white")


def heading(axis, letter, title, context=None):
    dpi_scale = axis.figure.dpi_scale_trans
    offset = ScaledTranslation(0, 8.5 / 72, dpi_scale)
    left = ScaledTranslation(-12 / 72, 0, dpi_scale)
    baseline = axis.transAxes + offset
    axis.text(0, 1, letter, transform=axis.transAxes + left + offset, fontsize=8, weight="bold")
    axis.text(0, 1, title, transform=baseline, fontsize=7, weight="bold")
    if context:
        axis.text(1, 1, context, transform=baseline, ha="right", fontsize=6.1, color=MUTED)


def no_axes(axis, *, ylim=(0, 1)):
    axis.set(xlim=(0, 1), ylim=ylim)
    axis.set_axis_off()


def frame(axis, x, y, width, height, fill, *, edge="none", lw=0):
    axis.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge, linewidth=lw))


def stage_rate(row):
    return f'{100 * row["blocked"] / row["remaining"]:.1f}%'


def waterfall(axis, row, *, colors=("#C5D4DC", "#8C9DA7", "#ADC3CE", SLATE, NAVY), ylabel="Count"):
    raw, handled, remaining, blocked, calls = (
        row[key] for key in ("recorded", "handled", "remaining", "blocked", "calls")
    )
    bar_width = .70
    axis.bar(range(5), (raw, handled, remaining, blocked, calls),
             bottom=(0, remaining, 0, calls, 0), width=bar_width, color=colors, linewidth=0)
    for x, count in enumerate((raw, remaining, remaining, calls)):
        axis.hlines(count, x + bar_width / 2, x + 1 - bar_width / 2, color="#7A8A94",
                    linewidth=.6, linestyles=(0, (2, 2)))
    for x, count, top in ((0, raw, raw), (1, -handled, raw), (2, remaining, remaining), (4, calls, calls)):
        number = f"{count:,}".replace("-", "−")
        axis.annotate(number, (x, top), xytext=(0, 3.3), textcoords="offset points",
                      va="bottom", ha="center", fontsize=6.5, weight="bold")
    middle = calls + blocked / 2
    for label, shift in ((f"−{blocked:,}", 4.0), (stage_rate(row), -4.2)):
        axis.annotate(label, (3, middle), xytext=(0, shift), textcoords="offset points",
                      ha="center", va="center", fontsize=6.7, color="white", weight="bold")
    axis.set(xlim=(-.57, 4.57), ylim=(0, 6230), yticks=[0, 2000, 4000, 6000], ylabel=ylabel)
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set_xticks(range(5), ("Candidate\nevents", "System 1\nhandled", "After\nSystem 1",
                              "Gate\nblocked", "Decision\ncalls"))
    axis.tick_params(axis="x", labelsize=5.9, pad=2.5, length=2.3)
    axis.spines["left"].set_bounds(0, 6000)


def arrow(axis, start, stop, color):
    axis.add_patch(FancyArrowPatch(start, stop, arrowstyle="-|>", mutation_scale=5.5,
                                  linewidth=.7, color=color, shrinkA=0, shrinkB=0))


def branching_flow(axis, row):
    no_axes(axis)
    left_x, center_x, height = .005, .228, .216
    centers = (.866, .503, .140)
    edges = (.6845, .3215)
    for high, low, branch_y in zip(centers, centers[1:], edges):
        arrow(axis, (center_x, high - height / 2), (center_x, low + height / 2), "#71867F")
        arrow(axis, (center_x, branch_y), (.550, branch_y), "#71867F")
    for i, (y, key, label, color) in enumerate(zip(
        centers, ("recorded", "remaining", "calls"), ("Candidate events", "After System 1", "Decision calls"),
        ("#ECF2EF", "#D9EAE2", NAVY),
    )):
        frame(axis, left_x, y - height / 2, .446, height, color)
        foreground = "white" if i == 2 else INK
        axis.text(center_x, y + .041, f"{row[key]:,}", ha="center", va="center", weight="bold",
                  fontsize=7, color=foreground)
        axis.text(center_x, y - .050, label, ha="center", va="center", fontsize=6.1, color=foreground)
    for y, value, label in (
        (edges[0], f'{row["handled"]:,}', "System 1 handled"),
        (edges[1], f'{row["blocked"]:,} ({stage_rate(row)})', "Cognitive gate blocked"),
    ):
        frame(axis, .555, y - height / 2, .444, height, "#F6F8F7", edge="#D6E2DC", lw=.6)
        axis.text(.777, y + .041, value, ha="center", va="center", weight="bold", fontsize=7)
        axis.text(.777, y - .050, label, ha="center", va="center", fontsize=6.0)


def ribbon(axis, x0, x1, source, target, color):
    low0, high0 = source
    low1, high1 = target
    p, q = x0 + .46 * (x1 - x0), x1 - .46 * (x1 - x0)
    vertices = [(x0, high0), (p, high0), (q, high1), (x1, high1), (x1, low1),
                (q, low1), (p, low0), (x0, low0), (x0, high0)]
    codes = [RibbonPath.MOVETO, *[RibbonPath.CURVE4] * 3, RibbonPath.LINETO,
             *[RibbonPath.CURVE4] * 3, RibbonPath.CLOSEPOLY]
    axis.add_patch(PathPatch(RibbonPath(vertices, codes), facecolor=color, edgecolor="none"))


def sankey_flow(axis, row):
    no_axes(axis)
    left, middle, right, node_width = .017, .417, .954, .038
    total_top, total_height = .779, .533
    unit = total_height / row["recorded"]
    handled, passed, blocked, calls = (unit * row[key] for key in ("handled", "remaining", "blocked", "calls"))
    first_base, middle_top = total_top - total_height, .747
    lower_branch, gate_bottom, call_top = .132, .221, .757
    passed_from = (total_top - passed, total_top)
    passed_to = (middle_top - passed, middle_top)
    ribbon(axis, left + node_width, middle, passed_from, passed_to, "#E2DAE9")
    ribbon(axis, left + node_width, middle, (first_base, first_base + handled),
           (lower_branch, lower_branch + handled), "#C6BCCF")
    ribbon(axis, middle + node_width, right, (middle_top - passed, middle_top - calls),
           (gate_bottom, gate_bottom + blocked), "#C2ABC9")
    ribbon(axis, middle + node_width, right, (middle_top - calls, middle_top),
           (call_top - calls, call_top), NAVY)
    for x, y, depth, color in (
        (left, first_base, total_height, PLUM), (middle, passed_to[0], passed, PLUM),
        (middle, lower_branch, handled, "#93839D"), (right, gate_bottom, blocked, PLUM),
        (right, call_top - calls, calls, NAVY),
    ):
        frame(axis, x, y, node_width, depth, color)
    for x, align, key, label in (
        (left, "left", "recorded", "Candidate events"),
        (middle + node_width / 2, "center", "remaining", "After System 1"),
        (right + node_width, "right", "calls", "Decision calls"),
    ):
        axis.text(x, .943, f"{row[key]:,}", ha=align, va="center", fontsize=7, weight="bold")
        axis.text(x, .859, label, ha=align, va="center", fontsize=6.1)
    axis.text(.705, .500, f'{row["blocked"]:,} blocked', ha="center", va="center", fontsize=7, weight="bold")
    axis.text(.705, .408, f"{stage_rate(row)} at the gate", ha="center", va="center", fontsize=6.2)
    axis.text(middle + node_width + .028, lower_branch + handled / 2, f'{row["handled"]:,} handled by System 1',
              va="center", fontsize=6.1)


def stage_bars(axis, row):
    raw, handled, remaining, blocked, calls = (
        row[key] for key in ("recorded", "handled", "remaining", "blocked", "calls")
    )
    bar_y, label_y = (2.62, 1.63, .64), (2.99, 2.00, 1.01)
    axis.barh(bar_y, (raw, remaining, calls), height=.29, color=("#C4CDD2", "#566570", NAVY), linewidth=0)
    axis.barh(bar_y[1:], (handled, blocked), left=(remaining, calls), height=.29,
              color=("#D1A154", "#EBDEC0"), linewidth=0)
    for y, stage, count in zip(label_y, ("Candidate events", "After System 1", "Decision calls"),
                               (raw, remaining, calls)):
        axis.text(0, y, stage, va="center", fontsize=6.6)
        axis.text(5090, y, f"{count:,}", va="center", ha="right", fontsize=7, weight="bold")
    axis.text(raw - 25, 1.32, f"{handled:,} handled by System 1", ha="right", va="center", fontsize=6)
    axis.text((remaining + calls) / 2, bar_y[2], f"{blocked:,} blocked by gate ({stage_rate(row)})",
              ha="center", va="center", fontsize=6.45, weight="bold")
    axis.set(xlim=(0, 5130), ylim=(0, 3.26), yticks=[], xticks=[0, 2500, 5000], xlabel="Count")
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_bounds(0, 5000)
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.tick_params(axis="x", labelsize=6.2, pad=2.3, length=2.3)


def state_table(axis, pooled, shares, rows, header, *, left=.006):
    axis.text(.850, header, "Share", ha="right", va="center", fontsize=6.0, color=MUTED)
    axis.text(.998, header, "Count", ha="right", va="center", fontsize=6.0, color=MUTED)
    for i, (_, label) in enumerate(STATES):
        weight = "bold" if i == 0 else "normal"
        axis.text(left, rows[i], label, fontsize=6.2, weight=weight, va="center")
        axis.text(.850, rows[i], f"{shares[i]:.2f}%", ha="right", va="center", fontsize=6.4, weight=weight)
        axis.text(.998, rows[i], f"{pooled[i]:,}", ha="right", va="center", fontsize=6.4, weight=weight)


def state_axis(axis, pooled, shares, *, log=False):
    no_axes(axis, ylim=ROW_LIMITS)
    state_table(axis, pooled, shares, ROW_Y, 3.77)
    chart = axis.inset_axes((.274, 0, .426, 1))
    chart.patch.set_visible(False)
    chart.set(ylim=ROW_LIMITS, yticks=[])
    chart.spines["left"].set_visible(False)
    if log:
        chart.set(xscale="log", xlim=(.065, 132), xlabel="Share (%) · log scale")
        chart.set_xticks([.1, 1, 10, 100], ["0.1", "1", "10", "100"])
        chart.xaxis.set_minor_locator(NullLocator())
        chart.spines["bottom"].set_bounds(.1, 100)
    else:
        chart.set(xlim=(0, 104), xlabel="Share of blocked events (%)")
        chart.set_xticks([0, 50, 100])
        chart.spines["bottom"].set_bounds(0, 100)
    chart.xaxis.label.set_fontsize(6.4)
    chart.tick_params(axis="x", labelsize=6, pad=2.0, length=2.3)
    return chart


def ranked_bars(axis, pooled, shares, _per_run):
    chart = state_axis(axis, pooled, shares)
    chart.barh(ROW_Y, shares, height=.47, color=(SLATE, "#7B99A7", "#7B99A7", "#7B99A7"), linewidth=0)


def log_dots(axis, pooled, shares, _per_run):
    if np.any(shares <= 0):
        raise ValueError("Log-scaled displays require positive pooled shares")
    chart = state_axis(axis, pooled, shares, log=True)
    for y, value in zip(ROW_Y, shares):
        chart.hlines(y, .1, 100, color="#DEF0E7", linewidth=.75)
        chart.plot(value, y, "o", markerfacecolor=JADE, markeredgecolor="white", markersize=5.4,
                   markeredgewidth=.55, zorder=3)


def composition_strip(axis, pooled, shares, _per_run):
    no_axes(axis)
    chart = axis.inset_axes((.006, .792, .992, .15))
    chart.set(xlim=(0, 100), ylim=(0, 1), yticks=[])
    chart.set_xticks([0, 50, 100], ["0", "50", "100%"])
    chart.spines["left"].set_visible(False)
    chart.spines["bottom"].set_position(("outward", 2))
    chart.tick_params(axis="x", labelsize=6, pad=2.0, length=2.3)
    colors = (PLUM, "#B89DC1", "#547C77", "#A49364")
    cumulative = np.r_[0, np.cumsum(shares)]
    for start, stop, color in zip(cumulative, cumulative[1:], colors):
        frame(chart, start, 0, stop - start, 1, color)
    chart.text(shares[0] / 2, .503, "ALERT", ha="center", va="center",
               fontsize=6.7, color="white", weight="bold")
    rows = (.496, .366, .236, .106)
    state_table(axis, pooled, shares, rows, .617, left=.050)
    for y, color in zip(rows, colors):
        frame(axis, .008, y - .018, .022, .036, color)


def run_dots(axis, pooled, shares, per_run):
    chart = state_axis(axis, pooled, shares)
    chart.set_xlim(-3.4, 104)
    offsets = np.linspace(-.39, .12, len(per_run))
    for index, y in enumerate(ROW_Y):
        samples = per_run[:, index]
        chart.hlines(y - .135, min(samples), max(samples), color="#D1BA8C", linewidth=.8)
        chart.plot(samples, y + offsets, "o", markerfacecolor="white", markeredgecolor="#7D807C",
                   markersize=2.35, markeredgewidth=.58, zorder=3)
        chart.plot(shares[index], y + .37, "D", markerfacecolor=OCHRE, markeredgecolor="white",
                   markersize=4.4, markeredgewidth=.5, zorder=4)
    axis.plot(.015, 3.77, "o", markerfacecolor="white", markeredgecolor="#7D807C",
              markersize=3.2, markeredgewidth=.65)
    axis.text(.042, 3.77, "Run", fontsize=6.0, color=MUTED, va="center")
    axis.plot(.185, 3.77, "D", markerfacecolor=OCHRE, markeredgecolor="none", markersize=4.15)
    axis.text(.214, 3.77, "Pooled", fontsize=6.0, color=MUTED, va="center")


FILTERS = (waterfall, branching_flow, sankey_flow, stage_bars)
STATES_PLOTS = (ranked_bars, log_dots, composition_strip, run_dots)


def lower_axes(figure, offset=0):
    left = place(figure, 17.5, 10.5 + offset, 78.0, 45.0 + offset)
    right = place(figure, 96.5, 10.5 + offset, 157.0, 45.0 + offset)
    return left, right


def lower_row(figure, index, seed, ledger, pooled, shares, per_run, offset=0):
    left, right = lower_axes(figure, offset)
    FILTERS[index](left, ledger)
    STATES_PLOTS[index](right, pooled, shares, per_run)
    heading(left, "b", "Two-stage event filtering", f"Seed {seed}")
    heading(right, "c", "States of blocked events", f"{pooled.sum():,} total")
    return left, right


def decision_calls(figure, edges, stats, scheduled, *, offset=0):
    upper = place(figure, 17.5, 61.5 + offset, 126, 107.0 + offset)
    draw_ribbons(upper, edges, stats, scheduled, colors=(NAVY, COPPER, GRAY))
    for label in upper.texts:
        label.set_fontsize(min(label.get_fontsize(), 7))
    return upper


def full_figure(index, data):
    figure = new_page(HEIGHT_MM)
    seed, ledger, pooled, shares, per_run, edges, stats, scheduled = data
    upper = decision_calls(figure, edges, stats, scheduled)
    heading(upper, "a", "Decision calls over 24 h")
    left, right = lower_row(figure, index, seed, ledger, pooled, shares, per_run)
    return figure, (upper, left, right)


def tint(color, strength):
    return to_hex([1 - strength * (1 - channel) for channel in to_rgb(color)])


def final_figure(data):
    figure = new_page(HEIGHT_MM)
    _, ledger, _, shares, _, edges, stats, scheduled = data
    footer_space = 4.5
    upper = decision_calls(figure, edges, stats, scheduled, offset=footer_space)
    left, right = lower_axes(figure, offset=footer_space)
    stage_colors = (tint(NAVY, .27), tint(GRAY, .76), tint(NAVY, .43), tint(NAVY, .86), NAVY)
    waterfall(left, ledger, colors=stage_colors, ylabel="Events")

    limits = (-.74, 3.58)
    no_axes(right, ylim=limits)
    chart = right.inset_axes((.275, 0, .554, 1))
    chart.patch.set_visible(False)
    chart.set(xlim=(0, 104), ylim=limits, yticks=[], xticks=[0, 50, 100],
              xlabel="Share of blocked events (%)")
    chart.spines["left"].set_visible(False)
    chart.spines["bottom"].set_bounds(0, 100)
    chart.xaxis.label.set_fontsize(6.4)
    chart.tick_params(axis="x", labelsize=6, pad=2.0, length=2.3)
    secondary = tint(NAVY, .55)
    chart.barh(ROW_Y, shares, height=.46, color=(NAVY, secondary, secondary, secondary), linewidth=0)
    for index, ((_, label), y, share) in enumerate(zip(STATES, ROW_Y, shares)):
        weight = "bold" if index == 0 else "normal"
        right.text(.006, y, label, fontsize=6.3, weight=weight, va="center")
        right.text(.998, y, f"{share:.2f}%", fontsize=6.7, weight=weight, ha="right", va="center")
    return figure, (upper, left, right)


def gallery(data):
    height_mm = 228
    figure = new_page(height_mm)
    for index, (_, name, description, accent) in enumerate(OPTIONS):
        offset = (len(OPTIONS) - 1 - index) * 56
        figure.text(13.27 / WIDTH_MM, (offset + 52.5) / height_mm, name,
                    fontsize=8.2, weight="bold", color=accent)
        figure.text(157 / WIDTH_MM, (offset + 52.5) / height_mm, description,
                    fontsize=6.6, color=MUTED, ha="right")
        lower_row(figure, index, *data[:5], offset=offset)
        if index < len(OPTIONS) - 1:
            line_y = (offset + 1.6) / height_mm
            figure.add_artist(Line2D((13.27 / WIDTH_MM, 157 / WIDTH_MM), (line_y, line_y),
                                     transform=figure.transFigure, color=RULE, linewidth=.56))
    figure.savefig(HERE / "Figure_8_bc_comparison.png", dpi=320)
    plt.close(figure)


def export_full(figure, axes, folder, stem, *, subcaptions=None):
    qa_dir = folder / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    alignment = qa_dir / f"{stem}.alignment.json"
    report = require_matplotlib_panel_alignment(
        figure, axes=axes, panel_ids=("a", "b", "c"), row_groups=[["b", "c"]],
        require_panel_labels=subcaptions is None, strict=True, json_out=alignment,
    )
    if subcaptions is None:
        figure.savefig(folder / f"{stem}.pdf")
        figure.savefig(folder / f"{stem}.svg")
        figure.savefig(folder / f"{stem}.png", dpi=600)
    else:
        from manuscript_subcaptions import export_with_subcaptions

        workspace = FIGURE_DIR.parents[1]
        ttf = workspace / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts/ttf/sfss0800-7.970.ttf"
        report["subcaptions"] = export_with_subcaptions(
            figure, axes, subcaptions, folder / stem, workspace / "dual_system.pdf", ttf,
        )
        alignment.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="export the selected three-panel Figure 8")
    args = parser.parse_args()
    set_style()
    mpl.rcParams.update({
        "font.size": 6.6, "font.sans-serif": ["Arial", "DejaVu Sans"],
        "text.color": INK, "axes.labelsize": 7, "axes.labelcolor": INK, "axes.labelpad": 4,
        "axes.edgecolor": INK, "axes.linewidth": .60, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3,
        "xtick.major.size": 2.65, "ytick.major.size": 2.65,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    data = load_data()
    if args.final:
        figure, axes = final_figure(data)
        subcaptions = ("(a) Decision calls over 24 h.", "(b) Two-stage event filtering.", "(c) States of blocked events.")
        export_full(figure, axes, FIGURE_DIR / "final", "Figure_8", subcaptions=subcaptions)
        return

    for index, (name, _, _, _) in enumerate(OPTIONS):
        figure, axes = full_figure(index, data)
        export_full(figure, axes, HERE, f"Figure_8_{name}")
    gallery(data)


if __name__ == "__main__":
    main()
