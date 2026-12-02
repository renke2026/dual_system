"""Render four views of the matched charging choices in Figure 6c."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

import numpy as np

from plot_day import (
    ARCHIVE, AXIS, HEIGHT_MM, HERE, INK, OPERATING_COLOR, PRIVATE_COLOR,
    SUBCAPTIONS, WIDTH_MM, WORKSPACE, class_profiles, compare_workday,
    decision_counts, draw_classes, draw_reduction, plt, set_style, three_panel_layout,
)
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as RibbonPath


RIGHT_EDGE_MM = 180
CHOICES_LEFT_MM = 124
CHOICES_WIDTH_MM = RIGHT_EDGE_MM - CHOICES_LEFT_MM
PANEL_HEIGHT_MM = 39.5
SUBTLE, RULE = "#4F616B", "#D8E0E3"
BLUE, PLUM = "#486F84", "#8C5976"
DIRECTION = "SC-MNL mode → LLM choice"
ACTION_LABELS = ("Continue trip", "Select station")
CHOICE_LABELS = ("Continue trip → select station", "Select station → continue trip")


@dataclass(frozen=True)
class Decisions:
    total: int
    agreed: int
    drivers: int
    by_direction: tuple[tuple[int, int], tuple[int, int]]
    operating_total: int

    @property
    def directions(self):
        return tuple(sum(roles) for roles in self.by_direction)

    @property
    def disagreed(self):
        return sum(self.directions)

    @property
    def operating_disagreements(self):
        return sum(operating for operating, _ in self.by_direction)


def load_evidence():
    results = json.loads((HERE / "workday_results.json").read_text(encoding="utf-8"))
    observed, profiles, _, _, _, reductions, peak = compare_workday(results)
    observed_classes, simulated_classes = class_profiles(results, observed, profiles)
    class_errors = np.abs(simulated_classes - observed_classes).mean(axis=2)

    counts, drivers, _, agreed = decision_counts(HERE / "qwen_42/choices.jsonl", results["arms"]["qwen_shared"])
    total = int(counts.sum())
    if int(counts.sum(axis=0).trace()) != agreed:
        raise ValueError("Some disagreements differ in station choice without changing the charge-or-continue action")
    directions = (tuple(int(counts[role, 0, 1]) for role in (1, 0)),
                  tuple(int(counts[role, 1, 0]) for role in (1, 0)))
    choices = Decisions(total, agreed, drivers, directions, int(counts[1].sum()))
    if choices.agreed + choices.disagreed != choices.total or min(choices.directions) <= 0:
        raise ValueError("The two directions do not account for the matched decisions")
    return class_errors, reductions, peak, choices


def label(axis, x, y, value, *, size=6.5, weight="normal", align="left", color=INK):
    axis.text(x, y, value, fontsize=size, weight=weight, ha=align, va="center",
              color=color, clip_on=False, linespacing=1.2)


def block(axis, x, center, width, height, color, *, edge="none", linewidth=0):
    axis.add_patch(Rectangle((x, center - height / 2), width, height, facecolor=color,
                             edgecolor=edge, linewidth=linewidth))


def start_panel(axis, choices):
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    label(axis, 0, 1.147, f"{100 * choices.agreed / choices.total:.1f}% agreement", size=8.5, weight="bold")
    label(axis, 1, 1.147, f"{choices.agreed}/{choices.total} · {choices.drivers} drivers",
          size=6.4, align="right", color=SUBTLE)


def disagreement_heading(axis, choices):
    label(axis, 0, .952, f"{choices.disagreed} disagreements on whether to charge", size=6.8, weight="bold")


def operating_summary(axis, choices):
    axis.hlines(.112, 0, 1, color=RULE, linewidth=.55)
    label(axis, 0, .026, "Operating vehicles", size=6.5, weight="bold")
    label(axis, 0, -.082, f"{choices.operating_total}/{choices.total} decisions", size=6.8)
    label(axis, 1, -.082, f"{choices.operating_disagreements}/{choices.disagreed} disagreements",
          size=6.8, align="right")


def direction_bars(axis, choices):
    disagreement_heading(axis, choices)
    label(axis, 0, .852, DIRECTION, size=6.1, color=SUBTLE)
    upper = int(10 * np.ceil(max(choices.directions) / 10))
    axis_width = .811
    for y, action, count in zip((.647, .424), CHOICE_LABELS, choices.directions, strict=True):
        label(axis, 0, y + .106, action, size=6.5)
        width = axis_width * count / upper
        block(axis, 0, y, width, .077, "#3D626D")
        label(axis, width + .031, y, str(count), size=7.1, weight="bold")
    axis.hlines(.298, 0, axis_width, linewidth=.53, color=AXIS)
    for tick in (0, upper / 2, upper):
        x = axis_width * tick / upper
        axis.vlines(x, .276, .298, color=AXIS, linewidth=.53)
        label(axis, x, .237, f"{tick:g}", align="left" if tick == 0 else "center", size=5.85)
    label(axis, 1, .298, "Decisions", size=6, color=SUBTLE, align="right")
    operating_summary(axis, choices)


def crossing_ribbon(axis, x0, x1, source_y, target_y, thickness, color, boundary=None):
    start, end = source_y - thickness / 2, target_y - thickness / 2
    p, q = x0 + (x1 - x0) * .48, x1 - (x1 - x0) * .48
    points = [
        (x0, start), (p, start), (q, end), (x1, end), (x1, end + thickness),
        (q, end + thickness), (p, start + thickness), (x0, start + thickness), (x0, start),
    ]
    codes = [RibbonPath.MOVETO, *[RibbonPath.CURVE4] * 3, RibbonPath.LINETO,
             *[RibbonPath.CURVE4] * 3, RibbonPath.CLOSEPOLY]
    path = RibbonPath(points, codes)
    if boundary is not None:
        axis.add_patch(PathPatch(path, facecolor="none", edgecolor=boundary, linewidth=.65))
    axis.add_patch(PathPatch(path, facecolor=color, edgecolor="none"))


def crossed_flows(axis, choices):
    disagreement_heading(axis, choices)
    label(axis, 0, .832, "SC-MNL modal choice", size=6.25, weight="bold")
    label(axis, 1, .832, "LLM actual choice", size=6.25, align="right", weight="bold")
    left, right = .280, .720
    top, bottom = .682, .407
    unit = .198 / choices.disagreed
    for y0, y1, count, fill, boundary in zip(
        (top, bottom), (bottom, top), choices.directions, (BLUE, PLUM), (None, "white"), strict=True,
    ):
        thickness = count * unit
        crossing_ribbon(axis, left, right, y0, y1, thickness, fill, boundary)
        block(axis, left - .021, y0, .021, thickness, fill)
        block(axis, right, y1, .021, thickness, fill)
    for y, action, count in zip((top, bottom), ACTION_LABELS, choices.directions, strict=True):
        label(axis, 0, y + .025, action, size=6.15)
        label(axis, 0, y - .066, str(count), size=7.1, weight="bold")
        label(axis, 1, y, action, size=6.15, align="right")
    operating_summary(axis, choices)


def decision_tiles(axis, operating, private, start):
    cell_width = .0375
    cell_height = cell_width * CHOICES_WIDTH_MM / PANEL_HEIGHT_MM
    columns = 15
    for index in range(operating + private):
        row, column = divmod(index, columns)
        if index < operating:
            fill, edge, stroke = OPERATING_COLOR, "none", 0
        else:
            fill, edge, stroke = "white", PRIVATE_COLOR, .72
        block(axis, .005 + .058 * column, start - .076 * row, cell_width, cell_height, fill,
              edge=edge, linewidth=stroke)


def unit_squares(axis, choices):
    disagreement_heading(axis, choices)
    label(axis, 0, .859, DIRECTION, size=6.1, color=SUBTLE)
    for y, action, (operating, private) in zip(
        (.765, .452), CHOICE_LABELS, choices.by_direction, strict=True,
    ):
        label(axis, 0, y, action, size=6.4)
        label(axis, 1, y, str(operating + private), size=7.1, weight="bold", align="right")
        decision_tiles(axis, operating, private, y - .078)
    key_y = .255
    block(axis, 0, key_y, .020, .028, OPERATING_COLOR)
    label(axis, .032, key_y, "Operating vehicles", size=5.95)
    block(axis, .395, key_y, .020, .028, "white", edge=PRIVATE_COLOR, linewidth=.58)
    label(axis, .427, key_y, "Private cars", size=5.95)
    label(axis, 1, key_y, "1 square = 1 decision", size=5.8, color=SUBTLE, align="right")
    operating_summary(axis, choices)


def nested_composition(axis, choices):
    label(axis, 0, .952, f"All {choices.total} decisions", size=6.8, weight="bold")
    same = choices.agreed / choices.total
    block(axis, 0, .815, same, .130, "#DDE8EB")
    block(axis, same, .815, 1 - same, .130, "#465C69")
    label(axis, .027, .815, f"{choices.agreed} agreed", size=6.8, weight="bold")
    label(axis, (1 + same) / 2, .815, str(choices.disagreed), size=6.6, weight="bold", align="center", color="white")
    label(axis, 0, .650, f"Among {choices.disagreed} disagreements", size=6.8, weight="bold")
    label(axis, 0, .566, DIRECTION, size=6.05, color=SUBTLE)
    first, second = choices.directions
    fraction = first / choices.disagreed
    block(axis, 0, .433, fraction, .128, "#446378")
    block(axis, fraction, .433, 1 - fraction, .128, "#D8C6A3")
    label(axis, fraction / 2, .433, str(first), size=7.1, weight="bold", color="white", align="center")
    label(axis, (fraction + 1) / 2, .433, str(second), size=7.1, weight="bold", align="center")
    label(axis, .009, .280, "Continue trip → select station", size=6.05)
    label(axis, 1, .280, "Select station →\ncontinue trip", size=6.05, align="right")
    operating_summary(axis, choices)


OPTIONS = (
    ("A_bars", "A  Direction bars", direction_bars),
    ("B_flows", "B  Crossed choice flows", crossed_flows),
    ("C_squares", "C  One square per decision", unit_squares),
    ("D_composition", "D  Two-level composition", nested_composition),
)


def print_figure(class_errors, reductions, peak, choices, draw):
    figure, axes = three_panel_layout()
    draw_classes(axes[0], class_errors)
    draw_reduction(axes[1], reductions, peak)
    position = axes[2].get_position()
    axes[2].set_position((CHOICES_LEFT_MM / WIDTH_MM, position.y0,
                          CHOICES_WIDTH_MM / WIDTH_MM, position.height))
    start_panel(axes[2], choices)
    draw(axes[2], choices)
    return figure, axes


def gallery(choices, output):
    width, height = 129, 125
    figure = plt.figure(figsize=(width / 25.4, height / 25.4))
    for i, (_, name, draw) in enumerate(OPTIONS):
        row, column = divmod(i, 2)
        left = (5, 68)[column]
        bottom = (69, 9)[row]
        axis = figure.add_axes((left / width, bottom / height,
                                CHOICES_WIDTH_MM / width, PANEL_HEIGHT_MM / height))
        figure.text(left / width, (bottom + 50.7) / height, name, fontsize=8.8, weight="bold")
        start_panel(axis, choices)
        draw(axis, choices)
    figure.add_artist(Line2D((5 / width, 124 / width), (63.5 / height, 63.5 / height),
                              transform=figure.transFigure, color=RULE, linewidth=.65))
    figure.add_artist(Line2D((64.5 / width, 64.5 / width), (4 / height, 121 / height),
                              transform=figure.transFigure, color=RULE, linewidth=.65))
    figure.savefig(output, dpi=400)
    plt.close(figure)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, default=HERE / "choice_options")
    scripts = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
    cli.add_argument("--audit-tools", type=Path, default=os.environ.get("NATURE_FIGURE_AUDIT_TOOLS", scripts))
    args = cli.parse_args()
    sys.path.insert(0, str(args.audit_tools))
    sys.path.insert(0, str(ARCHIVE / "figure8" / "bc_options"))
    from audit_panel_alignment import require_matplotlib_panel_alignment
    from manuscript_subcaptions import export_with_subcaptions

    set_style()
    evidence = load_evidence()
    qa = args.output_dir / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    fonts = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts"
    for name, _, draw in OPTIONS:
        figure, axes = print_figure(*evidence, draw)
        output = args.output_dir / f"Figure_6_{name}"
        alignment = require_matplotlib_panel_alignment(
            figure, axes=axes, panel_ids=["a", "b", "c"], row_groups=[["a", "b", "c"]], strict=True,
            exemptions=[{"panels": ["c"], "checks": ["panel-width", "horizontal-gutter"],
                         "reason": "Panel c uses the space previously reserved for the matrix row labels."}],
        )
        alignment["subcaptions"] = export_with_subcaptions(
            figure, axes, SUBCAPTIONS, output, WORKSPACE / "dual_system.pdf", fonts / "ttf/sfss0800-7.970.ttf",
            row_sizes=(3,), source_type1=fonts / "type1/sfss0800.pfb",
        )
        (qa / f"{output.name}.alignment.json").write_text(json.dumps(alignment, indent=2) + "\n", encoding="utf-8")
        plt.close(figure)
    gallery(evidence[-1], args.output_dir / "Figure_6c_options.png")


if __name__ == "__main__":
    main()
