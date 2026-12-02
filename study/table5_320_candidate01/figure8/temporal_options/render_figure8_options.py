"""Render four standalone views of the verified Table 5 decision-call profiles."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator, StrMethodFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from render_figure8_inference import DUAL, EVENT, PURE, load_data
from audit_panel_alignment import require_matplotlib_panel_alignment


width_mm = 164.5  # Match the manuscript's full text width.
INK = "#23272C"
SUBTLE = "#505761"
SCHEDULE = "#626A74"
CLOCK_TICKS = tuple(range(0, 25, 4))
LOG_TICKS = [1, 10, 100, 1_000, 10_000]
MEASURED = (DUAL, EVENT)
OPTIONS = (
    ("A_stepped", "A   Stepped time series"),
    ("B_intervals", "B   Points and error bars"),
    ("C_tracks", "C   Aligned linear tracks"),
    ("D_heatmap", "D   Run-level heatmap"),
)


def read_profiles():
    source = load_data()
    edges = np.array(source["hour_edges"])
    runs = {name: np.array(list(source["calls_per_hour_by_seed"][name].values())) for name in MEASURED}
    scheduled = source["pure_llm_scheduled_calls_per_hour"]
    if (edges.tolist() != list(range(0, 25, 2)) or scheduled != 19_200
            or any(values.shape[1] != len(edges) - 1 or np.any(values <= 0) for values in runs.values())):
        raise ValueError("Expected twelve positive 2-h rate bins and the fixed Pure-LLM cadence")
    stats = {name: (values.mean(axis=0), values.std(axis=0, ddof=1)) for name, values in runs.items()}
    if any(np.any(mean - spread <= 0) for mean, spread in stats.values()):
        raise ValueError("A bin's mean minus one sample SD is nonpositive on a log axis")
    return source, edges, runs, stats, scheduled


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .64,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 6,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .64, "ytick.major.width": .64,
        "xtick.major.size": 2.75, "ytick.major.size": 2.75, "xtick.major.pad": 3.75, "ytick.major.pad": 3.75,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def new_figure(height_mm):
    return plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")


def place(figure, left, bottom, right, top, **kwargs):
    width, height = figure.get_size_inches() * 25.4
    return figure.add_axes((left / width, bottom / height, (right - left) / width, (top - bottom) / height),
                           **kwargs)


def log_rate_axes(axis):
    axis.set_yscale("log")
    axis.set(xlim=(0, 24), ylim=(.36, 38_000), ylabel="Decision calls per hour")
    axis.set_yticks(LOG_TICKS, [f"{value:,}" for value in LOG_TICKS])
    axis.yaxis.set_minor_locator(NullLocator())


def clock_axis(axis):
    axis.set(xlim=(0, 24), xticks=CLOCK_TICKS, xlabel="Simulated time (h)")


def draw_stepped(edges, stats, scheduled):
    figure = new_figure(72)
    axis = place(figure, 23, 13.2, 129, 66.0)
    log_rate_axes(axis)
    clock_axis(axis)
    colors = {DUAL: "#194E75", EVENT: "#AC5A32"}
    for policy in MEASURED:
        mean, spread = stats[policy]
        lower, upper = mean - spread, mean + spread
        color = colors[policy]
        axis.fill_between(edges, np.r_[lower, lower[-1]], np.r_[upper, upper[-1]], step="post",
                          color=color, alpha=.16, linewidth=0)
        axis.stairs(mean, edges, baseline=None, linewidth=1.36, color=color)
        axis.annotate(policy, (24, mean[-1]), xytext=(8.5, 0), textcoords="offset points",
                      ha="left", va="center", annotation_clip=False, fontsize=8.05)

    dash = (0, (4.6, 2.5))
    axis.hlines(scheduled, 0, 24, color=SCHEDULE, linewidth=1.02, linestyle=dash)
    axis.annotate(PURE, (24, scheduled), xytext=(8.5, 1.6), textcoords="offset points",
                  ha="left", va="center", annotation_clip=False, fontsize=8.05)
    axis.annotate(f"{scheduled:,} scheduled calls/h", (24, scheduled), xytext=(8.5, -8), textcoords="offset points",
                  ha="left", va="center", annotation_clip=False, fontsize=7.05, color=SUBTLE)
    return figure, [axis]


def draw_intervals(edges, stats, scheduled):
    figure = new_figure(76)
    axis = place(figure, 23, 13.4, 159.5, 63.9)
    log_rate_axes(axis)
    axis.set_xlabel("Simulated time bin (h)")
    midpoints = (edges[:-1] + edges[1:]) / 2
    axis.set_xticks(midpoints, [f"{left}–{right}" for left, right in zip(edges[:-1], edges[1:])])
    colors = {DUAL: "#00756A", EVENT: "#923D63"}
    marks = {DUAL: "o", EVENT: "D"}
    handles = []
    for policy in MEASURED:
        mean, spread = stats[policy]
        color = colors[policy]
        marker_size = 3.9 if policy == DUAL else 3.45
        axis.errorbar(midpoints, mean, yerr=spread, fmt=marks[policy], linestyle="none", color=color,
                      markersize=marker_size, markeredgewidth=.65, ecolor=color, elinewidth=.85, capsize=2.7,
                      capthick=.75)
        handles.append(Line2D([], [], label=policy, marker=marks[policy], color=color,
                              markersize=4.35, linestyle="none"))

    dash = (0, (4.6, 2.5))
    axis.hlines(scheduled, 0, 24, color=SCHEDULE, linewidth=1.02, linestyle=dash)
    axis.annotate(f"{scheduled:,} scheduled calls per hour", (24, scheduled), xytext=(-2, -7),
                  textcoords="offset points", ha="right", va="top", color=SUBTLE, fontsize=7.25)
    handles.append(Line2D([], [], label=PURE, color=SCHEDULE, linewidth=1.02, linestyle=dash))
    axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=3,
                handlelength=1.6, handletextpad=.5, columnspacing=1.9, borderaxespad=0,
                frameon=False, fontsize=7.65, borderpad=0)
    return figure, [axis]


def track_title(axis, label):
    axis.annotate(label, (0, 1), xycoords="axes fraction", xytext=(0, 6), textcoords="offset points",
                  va="baseline", ha="left", fontweight="bold", fontsize=8.2)


def draw_tracks(edges, stats, scheduled):
    figure = new_figure(90)
    dual_axis = place(figure, 23, 59, 159.5, 80)
    event_axis = place(figure, 23, 30, 159.5, 51, sharex=dual_axis)
    pure_axis = place(figure, 23, 12, 159.5, 22, sharex=dual_axis)
    mids = (edges[:-1] + edges[1:]) / 2
    for axis, policy, palette, ceiling, ticks in (
        (dual_axis, DUAL, ("#BD503F", "#873A2D"), 33.5, [0, 15, 30]),
        (event_axis, EVENT, ("#585D66", "#353944"), 1_575, [0, 750, 1_500]),
    ):
        color, whisker = palette
        mean, spread = stats[policy]
        axis.bar(mids, mean, width=1.55, color=color, linewidth=0, zorder=2)
        axis.errorbar(mids, mean, yerr=spread, fmt="none", ecolor=whisker, elinewidth=.78,
                      capsize=2, capthick=.68, zorder=3)
        axis.set(ylim=(0, ceiling), yticks=ticks)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
        track_title(axis, policy)

    dual_axis.annotate("Separate linear scales", (1, 1), xycoords="axes fraction", xytext=(0, 6),
                       textcoords="offset points", ha="right", va="baseline", fontsize=7.2, color=SUBTLE)
    figure.text(.04, .608, "Decision calls per hour", rotation=90, rotation_mode="anchor",
                ha="center", va="center", fontsize=8)
    track_title(pure_axis, PURE)
    pure_axis.annotate(f"{scheduled:,} scheduled calls per hour", (1, 1), xycoords="axes fraction",
                       xytext=(0, 6), textcoords="offset points", va="baseline", ha="right",
                       color=SUBTLE, fontsize=7.35)
    pure_axis.hlines(.55, 0, 24, color=SCHEDULE, linestyle=(0, (4.6, 2.5)), linewidth=1.02)
    pure_axis.set(ylim=(0, 1), yticks=[])
    pure_axis.spines["left"].set_visible(False)
    clock_axis(pure_axis)
    return figure, [dual_axis, event_axis, pure_axis]


def draw_heatmap(edges, runs, scheduled):
    figure = new_figure(81)
    axis = place(figure, 39.5, 12.6, 159.5, 61.7)
    scale_axis = place(figure, 77, 70.3, 159.5, 72.6)
    violet = LinearSegmentedColormap.from_list(
        "lavender_to_plum", ["#F3EAF7", "#DFCEE9", "#BDA3D3", "#9271B4", "#65458A", "#37244F"]
    )
    smallest = min(values.min() for values in runs.values())
    maximum = max(scheduled, *(values.max() for values in runs.values()))
    if smallest <= 0 or maximum <= smallest:
        raise ValueError("A logarithmic color scale requires positive rates")
    norm = LogNorm(vmin=smallest, vmax=maximum)

    group_centers = []
    start = 0.
    for name in MEASURED:
        values = runs[name]
        stop = start + len(values)
        mesh = axis.pcolormesh(edges, np.arange(len(values) + 1) + start, values,
                               cmap=violet, norm=norm, shading="flat", edgecolors="white", linewidth=.28)
        group_centers.append((start + stop) / 2)
        start = stop + .52

    height = .91
    axis.add_patch(Rectangle((0, start), 24, height, linewidth=0, facecolor=violet(norm(scheduled))))
    group_centers.append(start + height / 2)
    axis.text(12, group_centers[-1], f"{scheduled:,} scheduled calls per hour", color="white",
              ha="center", va="center", fontsize=7.7)
    axis.set_ylim(start + height, 0)
    axis.set_yticks(group_centers, [DUAL, EVENT, PURE])
    axis.tick_params(axis="y", length=0, pad=6.5)
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_position(("outward", 2.0))
    clock_axis(axis)

    colorbar = figure.colorbar(mesh, cax=scale_axis, orientation="horizontal", ticks=LOG_TICKS)
    colorbar.ax.xaxis.set_minor_locator(NullLocator())
    colorbar.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    colorbar.ax.tick_params(labelsize=7.1, length=2, width=.55, pad=2.2)
    colorbar.outline.set_visible(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.solids.set_linewidth(.25)
    colorbar.solids.set_rasterized(False)
    scale_axis.set_title("Decision calls per hour (log scale)", loc="left", pad=3.5, fontsize=7.35)
    return figure, [axis]


def export_option(name, figure, axes):
    key = f"Figure_8_{name}"
    options = {"column_groups": [["1", "2", "3"]]} if len(axes) > 1 else {}
    require_matplotlib_panel_alignment(figure, axes=axes, panel_ids=[str(i + 1) for i in range(len(axes))],
                                       strict=True, json_out=HERE / "qa" / f"{key}.alignment.json", **options)
    figure.savefig(HERE / f"{key}.pdf")
    figure.savefig(HERE / f"{key}.svg")
    figure.savefig(HERE / f"{key}.png", dpi=600)
    plt.close(figure)


def comparison_preview():
    sheet_height = 5.72
    preview = plt.figure(figsize=(9.65, sheet_height), facecolor="white")
    title_heights = (5.56, 2.99)
    row_heights = (2.12, 2.48)
    for index, (name, title) in enumerate(OPTIONS):
        row, col = divmod(index, 2)
        left = .022 + col * .492
        top = title_heights[row] / sheet_height
        preview.text(left + .016, top, title, fontweight="bold", fontsize=9.25, ha="left", va="top")
        bottom = (title_heights[row] - .236 - row_heights[row]) / sheet_height
        axis = preview.add_axes([left, bottom, .462, row_heights[row] / sheet_height])
        axis.imshow(plt.imread(HERE / f"Figure_8_{name}.png"), interpolation="hanning")
        axis.set_anchor("N")
        axis.set_axis_off()

    divider = 3.105 / sheet_height
    for x, y in (([.499, .499], [.05, .97]), ([.038, .959], [divider, divider])):
        preview.add_artist(Line2D(x, y, transform=preview.transFigure, color="#D9DDE2", linewidth=.65))
    preview.savefig(HERE / "Figure_8_options_preview.png", dpi=300)
    plt.close(preview)


BASE_CAPTION = (
    "Fig. 8. Temporal distribution of LLM decision calls in the 37-node, 320-vehicle SUMO scenario. "
    "Logged decision calls within each 2-h bin are expressed as calls per hour. Each bin includes its "
    "final minute. Pure-LLM uses a fixed schedule of one call per vehicle per minute."
)

CAPTION_VARIANTS = (
    "On the logarithmic axis, the step lines show the mean across five dual-system runs and four "
    "event-triggered LLM runs. Shading shows ± one sample standard deviation. The dashed line shows "
    "the scheduled Pure-LLM rate.",
    "On the logarithmic axis, markers show the mean of each time bin across five dual-system runs and "
    "four event-triggered LLM runs. Whiskers show ± one sample standard deviation. The dashed line "
    "shows the scheduled Pure-LLM rate.",
    "Bars show the mean across five dual-system runs and four event-triggered LLM runs. Whiskers show "
    "± one sample standard deviation. Separate linear axes show the two policies' rates. The bottom "
    "track indicates the fixed Pure-LLM schedule.",
    "In the two upper groups, each row represents one full simulation run, grouped by strategy. "
    "Cell color encodes the logged decision rate on a common logarithmic scale. The bottom row shows "
    "the scheduled Pure-LLM rate on the same color scale.",
)


def main():
    set_style()
    (HERE / "qa").mkdir(exist_ok=True)
    data, edges, runs, stats, scheduled = read_profiles()
    views = (draw_stepped(edges, stats, scheduled), draw_intervals(edges, stats, scheduled),
             draw_tracks(edges, stats, scheduled), draw_heatmap(edges, runs, scheduled))
    for (name, _), (figure, axes) in zip(OPTIONS, views):
        export_option(name, figure, axes)
    comparison_preview()

    captions = [f"{title}\n{BASE_CAPTION} {detail}" for (_, title), detail in zip(OPTIONS, CAPTION_VARIANTS)]
    (HERE / "Figure_8_options_captions.txt").write_text("\n\n".join(captions) + "\n", encoding="utf-8")
    plotted = {key: data[key] for key in ("hour_edges", "bin_interval", "calls_per_hour_by_seed",
                                          "pure_llm_scheduled_calls_per_hour")}
    (HERE / "Figure_8_temporal_source_data.json").write_text(json.dumps(plotted, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
