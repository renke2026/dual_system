"""Make end values readable with panel keys and room at the last observation."""
import sys
from decimal import Decimal

import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from readable_common import DATA, INK, MUTED, axes_at, export, figure_text, get_stage, legend_at, start, subcaption

sys.path.insert(0, str(DATA / "section54_adaptation"))
from render_memory_outcomes_nature import BLUE, DASH, DAYS, GRAY, ORANGE, REFERENCE_TEAL, SOURCE, SOURCE_NOTE, SUBCAPTIONS, no_retrieval_reference


def series(axis, values, color, marker, offset, *, percentage=True, control=False):
    line, = axis.plot(DAYS, values, color=color, marker=marker, markersize=3.15,
                      markerfacecolor="white" if control else color, markeredgewidth=.63,
                      linestyle=DASH if control else "-", linewidth=1.08 if control else 1.27,
                      solid_capstyle="round")
    value = Decimal(str(values.iloc[-1]))
    label = f"{value:.1f}%" if percentage else f"{value:.4f}"
    axis.annotate(label, (DAYS[-1], values.iloc[-1]), xytext=(4.3, offset), textcoords="offset points",
                  ha="left", va="center", color=INK, fontsize=6.5, annotation_clip=False)
    return line


def key(line, label):
    return Line2D([], [], color=line.get_color(), linewidth=line.get_linewidth(), marker=line.get_marker(),
                  markersize=3.15, markerfacecolor=line.get_markerfacecolor(), markeredgewidth=.63,
                  linestyle=line.get_linestyle(), label=label)


def main():
    stage = get_stage()
    frame = pd.read_csv(SOURCE, encoding="utf-8-sig", index_col=["arm", "day"]).sort_index()
    full, reset = (frame.xs(arm) for arm in ("full", "daily_reset"))
    assert full.index.to_list() == reset.index.to_list() == DAYS
    reference = no_retrieval_reference()["rate_pct"]
    figure = start(181, stage=stage, number=6)
    axes = [axes_at(figure, x, 43.0, 90.5, 102.0) for x in (28.5, 176.5, 324.5)]
    a,b,c = axes
    for axis in axes:
        axis.set(xlim=(0.70, 10.30), xticks=[1, 4, 7, 10], xlabel="Day")

    a.set(ylabel="System 2 decisions (%)", ylim=(-4, 104), yticks=[0, 25, 50, 75, 100])
    blue_a = series(a, full.prior_memory_pct, BLUE, "o", .0)
    gray_a = series(a, reset.prior_memory_pct, GRAY, "s", .0, control=True)
    key_a = [key(blue_a, "Reflection on"), key(gray_a, "Reflection off")]

    b.set(ylabel="Mean absolute update", ylim=(-0.0007, 0.0258), yticks=[0, .005, .010, .015, .020, .025])
    b.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    blue_b = series(b, full.mean_abs_price_sensitivity, BLUE, "o", .0, percentage=False)
    orange_b = series(b, full.mean_abs_anxiety, ORANGE, "D", .0, percentage=False)
    key_b = [key(blue_b, "Price sensitivity"), key(orange_b, "Range anxiety")]

    c.set(ylabel="Regret rate (%)", ylim=(-.55, 20.65), yticks=[0, 5, 10, 15, 20])
    baseline_style = (0, (1.25, 1.65))
    c.axhline(reference, color=REFERENCE_TEAL, linewidth=1.10, linestyle=baseline_style, zorder=1)
    series(c, full.regret_rate_pct, BLUE, "o", -.9)
    series(c, reset.regret_rate_pct, GRAY, "s", +.8, control=True)
    no_retrieval = Line2D([], [], color=REFERENCE_TEAL, lw=1.10, linestyle=baseline_style,
                         label=f"No retrieval  {reference:.1f}%")
    legend_setup = dict(size=6.7, handlelength=1.6, handletextpad=.43, columnspacing=1.0)
    for center, handles in zip((78., 226., 374.), (key_a, key_b, key_a), strict=True):
        legend_at(figure, center, 171.0, handles, **legend_setup)
    legend_at(figure, 374, 158.0, [no_retrieval], **legend_setup)

    for center, label in zip((78., 226., 374.), SUBCAPTIONS, strict=True):
        subcaption(figure, center, 16.1, label)
    figure_text(figure, 12.3, 4.6, SOURCE_NOTE, fontsize=6.5, color=MUTED)
    export(figure, axes, stage, 6, row_groups=[["a", "b", "c"]])


if __name__ == "__main__":
    main()
