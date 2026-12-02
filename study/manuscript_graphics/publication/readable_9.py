"""Reflow the daily profile and matched-choice scatterplots."""
import sys
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from readable_common import DATA, INK, MUTED, axes_at, export, get_stage, legend_at, start, subcaption

sys.path.insert(0, str(DATA / "section62_heterogeneity/daily_profiles"))
from render_nature_figure9 import ANXIETY, COLORS, MARKERS, PRICE, SUBCAPTIONS, draw_choices, draw_daily, read_tables


def main():
    stage = get_stage()
    means, choices = read_tables()
    figure = start(187, stage=stage, number=9)
    a, b = (axes_at(figure, x, 37.0, 172.0, 126.0) for x in (36.0, 267.0))
    draw_daily(a, means)
    draw_choices(b, choices)
    for guide in b.collections:
        if isinstance(guide, LineCollection):
            guide.set_alpha(.45)
    for axis in (a,b):
        axis.tick_params(axis="y", labelsize=6.5)
        axis.yaxis.label.set_size(7)
    b.tick_params(axis="x", labelsize=6.5, pad=3.4)
    for annotation in a.texts:
        annotation.set_fontsize(7)
        annotation.set_color(INK)

    prices = [Line2D([], [], color=COLORS[price], lw=2.45, solid_capstyle="round", label=f"{level} price sensitivity")
              for price, level in zip(PRICE, ("Low","High"), strict=True)]
    anxiety = [Line2D([], [], color=MUTED, linestyle="none", marker=MARKERS[preference],
                      markersize=4.7, label=f"{level} range anxiety")
               for preference, level in zip(ANXIETY, ("Low","High"), strict=True)]
    legend_at(figure, 223.925, 177.0, prices + anxiety, size=7, handlelength=1.6, columnspacing=1.25)
    subcaption(figure, 117.5, 8.0, SUBCAPTIONS[0])
    subcaption(figure, 343.5, 8.0, SUBCAPTIONS[1])
    export(figure, (a,b), stage, 9, row_groups=[["a","b"]])


if __name__ == "__main__":
    main()
