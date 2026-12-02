"""Plot changes in realized charging hours in the matched ten-day fleet."""
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from analyze import read_json
from figure import ARM, configure, require_matplotlib_panel_alignment, title


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_behavioral_stability"


def main():
    results = read_json(RESULTS / "behavioral_stability.json")
    early = results["early_days"]
    late = results["late_days"]
    configure()
    mpl.rcParams.update({"font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, (timeline, transitions) = plt.subplots(1, 2, figsize=(176 / 25.4, 76 / 25.4))
    fig.subplots_adjust(left=.085, right=.98, bottom=.28, top=.82, wspace=.32)
    title(timeline, "a", "每天改变充电时段的车辆占比")
    title(transitions, "b", "同一辆车在早期和后期的变化")
    for window in (early, late):
        timeline.axvspan(window[0] - .3, window[-1] + .3, color="#f1f4f6", linewidth=0, zorder=0)
    timeline.set(xlim=(1.6, 10.4), ylim=(0, 32), xticks=np.arange(2, 11),
                 yticks=[0, 10, 20, 30], xlabel="工作日", ylabel="相对前一天时段有变的车辆（%）")
    transitions.set(xlim=(-.43, 1.43), ylim=(0, 18), xticks=[0, 1], yticks=[0, 5, 10, 15],
                    xticklabels=["从有变化到固定", "从固定到有变化"], ylabel="车辆数")
    handles = []
    for arm, offset in (("full", -.145), ("daily_reset", .145)):
        label, color, style, marker = ARM[arm]
        group = results[arm]["day1"]
        daily = np.asarray(group["daily_switches"]) / group["vehicles"] * 100
        days = np.arange(2, 2 + len(daily))
        if days[-1] != 10 or group["vehicles"] != results["full"]["day1"]["vehicles"]:
            raise ValueError("Expected one common cohort and nine successive-day comparisons")
        face = color if arm == "full" else "white"
        timeline.plot(days, daily, color=color, marker=marker, ls=style, lw=1.45, ms=3.8,
                      mfc=face, mew=.9, zorder=3)
        counts = group["four_day_routines"]
        values = [counts["late_only"], counts["early_only"]]
        bars = transitions.bar(np.array([0, 1]) + offset, values, width=.25, facecolor=face,
                               edgecolor=color, linewidth=.9, zorder=3)
        transitions.bar_label(bars, padding=2.2, fontsize=7.6, color=color)
        handles.append(Line2D([], [], label=label, color=color, marker=marker, ls=style,
                              mfc=face, mew=.9, ms=4, lw=1.45))
    for axis in (timeline, transitions):
        axis.grid(axis="y", color="#dfe5e8", lw=.55, zorder=1)
    transitions.tick_params(axis="x", length=0, pad=6)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .02),
               ncol=2, fontsize=7.5, columnspacing=2, handlelength=2.3)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=[timeline, transitions], panel_ids=["a", "b"],
                                       tolerance_pt=1.5, strict=True, require_panel_labels=True,
                                       json_out=ROOT / "qa/charging_figure_alignment.json")
    fig.savefig(RESULTS / "figure6_charging.pdf")
    fig.savefig(RESULTS / "figure6_charging.svg")
    fig.savefig(RESULTS / "figure6_charging.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
