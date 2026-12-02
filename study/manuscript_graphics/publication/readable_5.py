"""Reflow the selected invocation figure with its archived rates and counts."""
import sys

from readable_common import DATA, INK, axes_at, export, get_stage, start, subcaption

sys.path.insert(0, str(DATA / "figure8/bc_options"))
from render_bc_options import COPPER, GRAY, NAVY, ROW_Y, STATES, draw_ribbons, load_data, no_axes, tint, waterfall


def main():
    stage = get_stage()
    _, ledger, _, shares, _, edges, stats, scheduled = load_data()
    figure = start(322, stage=stage, number=5)
    upper = axes_at(figure, 39.0, 181.5, 310.0, 127.0)
    draw_ribbons(upper, edges, stats, scheduled, colors=(NAVY, COPPER, GRAY))
    for label in upper.texts:
        label.set_fontsize(7)
        label.set_color(INK)
    upper.tick_params(labelsize=6.5)
    upper.xaxis.label.set_size(7)
    upper.yaxis.label.set_size(7)

    left = axes_at(figure, 39.0, 35.7, 181.0, 91.3)
    right = axes_at(figure, 251.5, 35.7, 181.0, 91.3)
    stage_colors = (tint(NAVY, .27), tint(GRAY, .76), tint(NAVY, .43), tint(NAVY, .86), NAVY)
    waterfall(left, ledger, colors=stage_colors, ylabel="Events")
    left.tick_params(axis="x", labelsize=6.5, pad=2.8)
    left.tick_params(axis="y", labelsize=6.5)
    for annotation in left.texts:
        annotation.set_fontsize(6.8)

    limits = (-.74, 3.58)
    no_axes(right, ylim=limits)
    chart = right.inset_axes((.329, 0, .497, 1))
    chart.patch.set_visible(False)
    chart.set(xlim=(0, 104), ylim=limits, yticks=[], xticks=[0,50,100], xlabel="Share of blocked events (%)")
    chart.spines["left"].set_visible(False)
    chart.spines["bottom"].set_bounds(0, 100)
    chart.tick_params(axis="x", labelsize=6.5, pad=2.6)
    secondary = tint(NAVY, .55)
    chart.barh(ROW_Y, shares, height=.46, color=(NAVY, secondary, secondary, secondary), linewidth=0)
    for index, ((_, label), y, share) in enumerate(zip(STATES, ROW_Y, shares, strict=True)):
        weight = "bold" if index == 0 else "normal"
        right.text(.001, y, label, fontsize=6.65, weight=weight, va="center")
        right.text(1.027, y, f"{share:.2f}%", fontsize=7, weight=weight, ha="right", va="center", clip_on=False)

    subcaption(figure, 224.0, 143.7, "(a) Decision calls over 24 h.")
    subcaption(figure, 132.0, 6.6, "(b) Two-stage event filtering.")
    subcaption(figure, 342.0, 6.6, "(c) States of blocked events.")
    export(figure, (upper, left, right), stage, 5, row_groups=[["b","c"]])


if __name__ == "__main__":
    main()
