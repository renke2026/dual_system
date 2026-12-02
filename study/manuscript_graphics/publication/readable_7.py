"""Reflow the matched-state flow and both charging-error panels."""
import sys
from matplotlib.patches import Patch
from readable_common import DATA, INK, MUTED, axes_at, export, get_stage, legend_at, start, subcaption

sys.path.insert(0, str(DATA / "section55/workday_policy_swap"))
from plot_day import OTHER_FILL, PEAK_FILL, SUBCAPTIONS, draw_classes, draw_reduction
from render_choice_options import ACTION_LABELS, BLUE, PLUM, RULE, block, crossing_ribbon, label, load_evidence


def draw_flow(axis, choices):
    axis.set(xlim=(0,1), ylim=(0,1))
    axis.set_axis_off()
    label(axis, 0, 1.145, f"{choices.agreed / choices.total * 100:.1f}% agreement", size=7, weight="bold")
    label(axis, 1, 1.145, f"{choices.agreed}/{choices.total} · {choices.drivers} drivers",
          size=6.5, align="right", color=MUTED)
    label(axis, 0, .964, f"{choices.disagreed} disagreements on whether to charge", size=6.8, weight="bold")
    label(axis, 0, .839, "SC-MNL modal choice", size=6.6, weight="bold")
    label(axis, 1, .839, "LLM actual choice", size=6.6, align="right", weight="bold")
    left, right = .316, .684
    top, bottom = .679, .398
    for y0, y1, count, color, boundary in zip(
        (top,bottom), (bottom,top), choices.directions, (BLUE,PLUM), (None,"white"), strict=True
    ):
        thickness = count * .198 / choices.disagreed
        crossing_ribbon(axis, left, right, y0, y1, thickness, color, boundary)
        block(axis, left-.017, y0, .017, thickness, color)
        block(axis, right, y1, .017, thickness, color)
    for y, action, count in zip((top,bottom), ACTION_LABELS, choices.directions, strict=True):
        label(axis, 0, y+.024, action, size=6.55)
        label(axis, 0, y-.080, str(count), size=7, weight="bold")
        label(axis, 1, y, action, size=6.55, align="right")
    axis.hlines(.116, 0, 1, color=RULE, linewidth=.55)
    label(axis, 0, .027, "Operating vehicles", size=6.65, weight="bold")
    label(axis, 0, -.075, f"{choices.operating_total}/{choices.total} decisions", size=6.55)
    label(axis, 1, -.075, f"{choices.operating_disagreements}/{choices.disagreed} disagreements", size=6.55, align="right")


def main():
    stage=get_stage()
    errors, reductions, peak, choices=load_evidence()
    figure=start(196, stage=stage, number=7)
    a=axes_at(figure, 32.5, 43.5, 106.5, 115.0)
    b=axes_at(figure, 177.5, 43.5, 106.5, 115.0)
    c=axes_at(figure, 303.0, 43.5, 138.0, 115.0)
    draw_classes(a, errors)
    draw_reduction(b, reductions, peak)
    for axis in (a,b):
        axis.get_legend().remove()
        axis.set_xticks([0,1,2], ["SC-MNL","Matched-\ncondition\nLLM","Complete\ndual-system"],
                        fontsize=6.5, linespacing=1.13)
        axis.tick_params(axis="y", labelsize=6.5)
        axis.yaxis.label.set_size(7)
        for annotation in axis.texts:
            annotation.set_fontsize(7)
    for annotation in a.texts:
        annotation.set_color(INK)
    legend_at(figure, 81.2, 175.15, a.lines[:2], size=6.6, columnspacing=.85,
              handlelength=1.3, handletextpad=.40)
    legend_at(figure, 223.9, 175.15, [
        Patch(facecolor=PEAK_FILL,label=f"{peak:02d}:00–{peak+1:02d}:00"),
        Patch(facecolor=OTHER_FILL,label="Other 23 h"),
    ], size=6.6, columnspacing=1.0, handlelength=1.5)
    draw_flow(c, choices)
    for center, text in zip((77,224,373), SUBCAPTIONS, strict=True):
        subcaption(figure,center,8,text)
    export(figure,(a,b,c),stage,7,row_groups=[["a","b"]])


if __name__=="__main__":
    main()
