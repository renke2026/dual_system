"""Compare the charging error, its time decomposition, and matched choices."""
import sys

from matplotlib.patches import Patch, Rectangle
from readable_common import DATA, INK, MUTED, axes_at, export, get_stage, legend_at, start, subcaption

sys.path.insert(0, str(DATA / "section55/workday_policy_swap"))
from plot_day import OTHER_FILL, PEAK_FILL, SUBCAPTIONS, draw_classes, draw_reduction
from render_choice_options import ACTION_LABELS, BLUE, PLUM, block, crossing_ribbon, label, load_evidence


def flow(axis, choices):
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    label(axis, 0, 1.232, f"{100 * choices.agreed / choices.total:.1f}% agreement", size=7, weight="bold")
    label(axis, 1, 1.232, f"{choices.agreed}/{choices.total} · {choices.drivers} drivers",
          size=7, align="right", color=MUTED)
    outcomes = (choices.agreed, *choices.directions)
    assert sum(outcomes) == choices.total
    left = 0.0
    for count, color in zip(outcomes, ("#DEE7EB", BLUE, PLUM), strict=True):
        width = count / choices.total
        axis.add_patch(Rectangle((left, 1.065), width, .064, color=color, linewidth=0, clip_on=False))
        left += width
    label(axis, 0, .981, f"{choices.disagreed} disagreements on whether to charge", size=7, weight="bold")
    label(axis, 0, .816, "SC-MNL modal choice", size=7, weight="bold")
    label(axis, 1, .816, "LLM actual choice", size=7, align="right", weight="bold")

    left, right = .353, .647
    top, bottom = .600, .270
    for y0, y1, count, color, boundary in zip(
        (top, bottom), (bottom, top), choices.directions, (BLUE, PLUM), (None, "white"), strict=True
    ):
        thickness = .17 * count / choices.disagreed
        crossing_ribbon(axis, left, right, y0, y1, thickness, color, boundary)
        block(axis, left - .012, y0, .012, thickness, color)
        block(axis, right, y1, .012, thickness, color)
    for y, action, count in zip((top, bottom), ACTION_LABELS, choices.directions, strict=True):
        label(axis, 0, y + .026, action, size=7)
        label(axis, 0, y - .072, str(count), size=7, weight="bold")
        label(axis, 1, y, action, size=7, align="right")


def main():
    stage = get_stage()
    errors, reductions, peak, choices = load_evidence()
    figure = start(180, stage=stage, number=7)
    a = axes_at(figure, 31.5, 45, 108, 100)
    b = axes_at(figure, 168.8, 45, 108, 100)
    c = axes_at(figure, 283.1, 45, 159.4, 100)
    draw_classes(a, errors)
    draw_reduction(b, reductions, peak)
    a.set_xlim(-.36, 2.36)
    b.set_xlim(-.40, 2.40)
    for axis in (a, b):
        axis.get_legend().remove()
        axis.set_xticks([0, 1, 2], ["SC-MNL", "Matched-\ncondition\nLLM", "Complete\ndual-system"],
                        fontsize=6.5, linespacing=1.15)
        axis.tick_params(axis="y", labelsize=6.5)
        axis.yaxis.label.set_size(7)
        for text in axis.texts:
            text.set_fontsize(7)
    for text in a.texts:
        text.set_color(INK)
        x_offset, y_offset = text.get_position()
        if y_offset > 0:
            text.set_position((x_offset, y_offset - 1.6))
    for bar in b.patches:
        width = .59
        bar.set_x(bar.get_x() + (bar.get_width() - width) / 2)
        bar.set_width(width)
    legend_at(figure, 83.0, 165.2, list(a.lines[:2]), size=7, columnspacing=.75,
              handlelength=1.45, handletextpad=.45)
    legend_at(figure, 221.0, 165.2, [Patch(facecolor=PEAK_FILL, label=f"{peak:02d}:00–{peak+1:02d}:00"),
                                  Patch(facecolor=OTHER_FILL,label="Other 23 h")],
              size=7, columnspacing=1.05, handlelength=1.45)
    flow(c, choices)
    for center, text in zip((77, 219, 362), SUBCAPTIONS, strict=True):
        subcaption(figure, center, 10.0, text)
    # The flow diagram needs more width while sharing the vertical edges of both axes.
    assert c.get_position().intervaly.tolist() == a.get_position().intervaly.tolist()
    export(figure, (a, b, c), stage, 7, row_groups=[["a", "b"]])


if __name__ == "__main__":
    main()
