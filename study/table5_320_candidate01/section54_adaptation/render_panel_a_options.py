"""Compare four presentations of charging-hour changes in a redrawn multiday figure."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from figure6_multiday import ARM, INK, ROOT, configure, plt, require_matplotlib_panel_alignment, source_data


ARCHIVE = ROOT.parent
WORKSPACE = ARCHIVE.parent
WIDTH_MM = 183
HEIGHT_MM = 128
NAMES = {"day1": "All day 1 chargers", "COMMUTER": "Private cars", "GIG_WORKER": "Operating vehicles"}
CONDITIONS = ("full", "daily_reset")
DISPLAY = ("Retained experience", "Daily reset")
RETAINED = ARM["full"][1]
RESET = ARM["daily_reset"][1]
RUST = "#A66746"
TICK = "#53636D"
CONTRAST = "#B9C8CF"
SUBCAPTIONS = (
    "(a) Changes in charging hours by vehicle type.",
    "(b) Day-to-day updates in driver preferences.",
    "(c) Charging-hour changes from the previous day.",
)


@dataclass(frozen=True)
class Evidence:
    data: dict
    counts: np.ndarray
    denominators: np.ndarray
    rates: np.ndarray
    declines: np.ndarray
    extra: np.ndarray


def read_evidence():
    data = source_data()
    rows = data["cohort_changes"]
    if tuple(row["group"] for row in rows) != tuple(NAMES):
        raise ValueError("Unexpected vehicle-type order in the verified data")
    counts = np.array([[[row[arm][phase]["changed"] for phase in ("early", "late")]
                        for arm in CONDITIONS] for row in rows], dtype=int)
    denominators = np.array([row["comparisons_per_window"] for row in rows], dtype=int)
    if np.any(denominators <= 0) or np.any(counts < 0) or np.any(counts > denominators[:, None, None]):
        raise ValueError("The change counts must use the fixed vehicle-day denominators")
    np.testing.assert_array_equal(counts[0], counts[1:].sum(axis=0))
    np.testing.assert_array_equal(denominators[0], denominators[1:].sum())
    rates = counts * 100 / denominators[:, None, None]
    drops = counts[:, :, 0] - counts[:, :, 1]
    declines = drops * 100 / denominators[:, None]
    extra = (drops[:, 0] - drops[:, 1]) * 100 / denominators
    np.testing.assert_allclose(extra, [row["extra_decline_pp"] for row in rows], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rates, [[[row[arm][phase]["pct"] for phase in ("early", "late")]
                                        for arm in CONDITIONS] for row in rows], rtol=0, atol=1e-12)
    return Evidence(data, counts, denominators, rates, declines, extra)


def text_at(axis, x, y, text, *, size=6.6, align="left", weight="normal", color=INK):
    axis.text(x, y, text, transform=axis.transAxes, fontsize=size, ha=align, va="center",
              weight=weight, color=color, linespacing=1.15, clip_on=False)


def sign(value):
    return (f"{value:+.2f}" if value else "0.00").replace("-", "−")


def window_label(data, window):
    days = data[window]
    return f"{days[0]}–{days[-1]}"


def period_note(axis, evidence):
    early = window_label(evidence.data, "early")
    late = window_label(evidence.data, "late")
    text_at(axis, 0, 1.046, f"Early days {early}   ·   Late days {late}", color=TICK)


def condition_key(axis, *, bars=False):
    if bars:
        handles = [Rectangle((0, 0), 1, 1, facecolor=RETAINED, linewidth=0),
                   Rectangle((0, 0), 1, 1, facecolor="#DFE4E7", edgecolor=RESET, linewidth=.6)]
    else:
        handles = [Line2D([], [], color=RETAINED, marker="o", ls="-", lw=1.15, ms=3.6),
                   Line2D([], [], color=RESET, marker="s", mfc="white", ls="--", lw=1.1, ms=3.5)]
    axis.legend(handles, DISPLAY, ncol=2, loc="center right", bbox_to_anchor=(1, 1.046),
                fontsize=6.5, handlelength=1.7, columnspacing=1.35, borderaxespad=0)


def extra_decline_plot(outer, evidence):
    period_note(outer, evidence)
    axis = outer.inset_axes((.231, .133, .739, .717))
    axis.set(xlim=(-4.45, 4.45), ylim=(-.62, 2.58), yticks=[], xticks=[-4, -2, 0, 2, 4],
             xlabel="Additional decline with retained experience (pp)")
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_bounds(-4, 4)
    axis.axvline(0, color="#83929A", linewidth=.72, zorder=0)
    text_at(outer, .401, .916, "Larger decline with daily reset", align="center", color=TICK)
    text_at(outer, .788, .916, "Larger decline with retained experience", align="center", color=TICK)
    for y, name, value in zip((2, 1, 0), NAMES.values(), evidence.extra, strict=True):
        axis.text(-.3126, y, name, transform=axis.get_yaxis_transform(), va="center",
                  fontsize=7.1, color=INK, clip_on=False)
        if value:
            axis.barh(y, value, height=.42, color=RETAINED if value > 0 else RUST, linewidth=0)
        else:
            axis.plot(0, y, "o", ms=4.6, mec="#6A7A83", mew=.85, mfc="white", zorder=3)
        align = "right" if value < 0 else "left"
        x = value + (-.12 if value < 0 else .16)
        axis.text(x, y, sign(value), ha=align, va="center", fontsize=7.4, weight="bold")


def early_late_slopes(outer, evidence):
    period_note(outer, evidence)
    condition_key(outer)
    text_at(outer, 0, .910, "Charging-hour change rate (%)", size=6.4, color=TICK)
    for i, (start, name, rates, effect) in enumerate(zip(
        (.079, .397, .715), NAMES.values(), evidence.rates, evidence.extra, strict=True,
    )):
        width = .245
        axis = outer.inset_axes((start, .228, width, .537))
        axis.set(xlim=(-.16, 1.16), ylim=(19.2, 28.5), yticks=[20, 24, 28])
        axis.set_xticks([0, 1], ["Early", "Late"])
        axis.spines["bottom"].set_bounds(0, 1)
        axis.spines["left"].set_bounds(20, 28)
        if i > 0:
            axis.tick_params(axis="y", labelleft=False)
        for arm, points in zip(CONDITIONS, rates, strict=True):
            _, color, style, marker = ARM[arm]
            axis.plot([0, 1], points, color=color, ls=style, marker=marker, ms=3.9, lw=1.25,
                      mfc="white" if arm == "daily_reset" else color, mew=.75)
        text_at(outer, start + width / 2, .832, name, align="center", size=6.95, weight="bold")
        text_at(outer, start + width / 2, .016, f"Additional decline {sign(effect)} pp",
                align="center", size=6.4)


def condition_declines(outer, evidence):
    period_note(outer, evidence)
    condition_key(outer, bars=True)
    axis = outer.inset_axes((.104, .225, .847, .649))
    axis.set(xlim=(-.5, 2.5), ylim=(-1.13, 4.14), yticks=[-1, 0, 1, 2, 3, 4], ylabel="Decline (pp)")
    axis.set_xticks(range(3), list(NAMES.values()))
    axis.spines["bottom"].set_visible(False)
    axis.spines["left"].set_bounds(-1, 4)
    axis.tick_params(axis="x", length=0, pad=3.5)
    axis.axhline(0, color="#A8B9BF", linewidth=.55, zorder=0)
    for arm, offset, fill, edge in ((0, -.145, RETAINED, RETAINED), (1, .145, "#DFE4E7", RESET)):
        values = evidence.declines[:, arm]
        axis.bar(np.arange(3) + offset, values, width=.234, color=fill, edgecolor=edge, linewidth=.60)
        for x, value in enumerate(values):
            above = value >= 0
            axis.annotate(sign(value), (x + offset, value), xytext=(0, 2.9 if above else -2.9),
                          textcoords="offset points", ha="center", va="bottom" if above else "top",
                          fontsize=6.65)
    for i, effect in enumerate(evidence.extra):
        text_at(outer, .104 + .847 * (i + .5) / 3, .016,
                f"Additional decline {sign(effect)} pp", align="center", size=6.4)


def mix(low, high, fraction):
    return tuple((1 - fraction) * a + fraction * b for a, b in zip(
        mpl.colors.to_rgb(low), mpl.colors.to_rgb(high), strict=True,
    ))


def exact_rate_matrix(outer, evidence):
    period_note(outer, evidence)
    centers = (.277, .422, .580, .725, .917)
    text_at(outer, .0, .927, "Charging-hour change rate (%)", color=TICK)
    text_at(outer, np.mean(centers[:2]), .792, DISPLAY[0], align="center", size=7, weight="bold")
    text_at(outer, np.mean(centers[2:4]), .792, DISPLAY[1], align="center", size=7, weight="bold")
    text_at(outer, centers[4], .723, "Additional decline\n(pp)", align="center", size=6.7, weight="bold")
    for x, heading in zip(centers[:4], ("Early", "Late", "Early", "Late"), strict=True):
        text_at(outer, x, .659, heading, align="center", color=TICK)
    minimum, maximum = 20, 28
    if np.any(evidence.rates < minimum) or np.any(evidence.rates > maximum):
        raise ValueError("One absolute charging-hour rate falls outside the matrix color scale")
    for name, rates, effect, y in zip(NAMES.values(), evidence.rates, evidence.extra, (.50, .332, .164), strict=True):
        text_at(outer, 0, y, name, size=7.05)
        for x, value in zip(centers[:4], rates.ravel(), strict=True):
            fill = mix("#F4F7F8", "#BDD9DE", (value - minimum) / (maximum - minimum))
            outer.add_patch(Rectangle((x - .067, y - .065), .134, .130, facecolor=fill, linewidth=0))
            text_at(outer, x, y, f"{value:.2f}", align="center", size=7.2)
        fill = "#ECF0F1"
        if effect:
            fill = "#F2E4DA" if effect < 0 else "#D8EBEE"
        outer.add_patch(Rectangle((centers[4] - .078, y - .065), .156, .130, facecolor=fill, linewidth=0))
        text_at(outer, centers[4], y, sign(effect), align="center", size=7.45, weight="bold")
    outer.vlines(.818, .099, .855, color="#D9E1E4", linewidth=.58)


OPTIONS = (
    ("01_additional_decline", "01  Additional decline", extra_decline_plot),
    ("02_early_late_slopes", "02  Early-to-late slopes", early_late_slopes),
    ("03_condition_declines", "03  Declines by condition", condition_declines),
    ("04_exact_rate_matrix", "04  Exact rates", exact_rate_matrix),
)


def draw_a(axis, evidence, renderer):
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.set_axis_off()
    renderer(axis, evidence)


def draw_daily_panels(preferences, charging, data):
    xlim = (1.72, 13.1)
    for axis in (preferences, charging):
        axis.set(xlim=xlim, xticks=[2, 4, 6, 8, 10], xlabel="Workday")
        axis.spines["bottom"].set_bounds(xlim[0], 10)
        axis.xaxis.set_label_coords((6 - xlim[0]) / (xlim[1] - xlim[0]), -.182)
        axis.tick_params(axis="both", labelsize=6.3)
    preferences.set(ylim=(0, .025), yticks=[0, .005, .010, .015, .020, .025], ylabel="Mean absolute update")
    preferences.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    charging.set(ylim=(0, 35), yticks=[0, 10, 20, 30], ylabel="Vehicles changing\ncharging hours (%)")
    charging.spines["left"].set_bounds(0, 30)
    text_at(preferences, 0, 1.120, f"Retained experience · {data['vehicles']} vehicles", color=TICK)
    common = data["charging"]["full"]["vehicles"]
    text_at(charging, 0, 1.120, f"Day 1 charging cohort · {common} vehicles", color=TICK)
    days = np.asarray(data["days"][1:])

    for key, label, color, style, marker, offset in (
        ("price_sensitivity", "Price sensitivity", "#356B8C", "-", "o", 0),
        ("anxiety", "Range anxiety", "#AD6A46", "--", "^", 3),
    ):
        updates = data["preferences"][key]["mean_absolute_update"]
        preferences.plot(days, updates, color=color, ls=style, marker=marker, ms=3.1, lw=1.32)
        preferences.annotate(f"{label}\n{updates[-1]:.4f}", (days[-1], updates[-1]),
                             xytext=(5, offset), textcoords="offset points", fontsize=6.3,
                             ha="left", va="center", linespacing=1.22, annotation_clip=False)
    for phase in ("early", "late"):
        window = data[phase]
        charging.hlines(31.3, window[0], window[-1], color=CONTRAST, linewidth=1.05)
        charging.text(float(np.mean(window)), 33.0, phase.capitalize(), ha="center", va="center",
                      color=TICK, fontsize=6.35)
    for arm, label in zip(CONDITIONS, ("Retained\nexperience", "Daily reset"), strict=True):
        _, color, style, marker = ARM[arm]
        rates = np.asarray(data["charging"][arm]["changed"]) * 100 / common
        charging.plot(days, rates, color=color, ls=style, marker=marker, ms=3.15,
                      mfc="white" if arm == "daily_reset" else color, mew=.72, lw=1.30)
        charging.annotate(label, (days[-1], rates[-1]), xytext=(5, 0), textcoords="offset points",
                          fontsize=6.3, ha="left", va="center", linespacing=1.18, annotation_clip=False)


def figure_layout():
    figure = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4))
    grid = figure.add_gridspec(2, 2, left=.102, right=.972, top=.898, bottom=.165,
                              height_ratios=(1.18, 1), hspace=.68, wspace=.41)
    return figure, (figure.add_subplot(grid[0, :]), figure.add_subplot(grid[1, 0]), figure.add_subplot(grid[1, 1]))


def gallery(evidence, output, panel_width, panel_height, qa):
    pitch = panel_height + 18
    height = pitch * len(OPTIONS) + 2.5
    figure = plt.figure(figsize=(WIDTH_MM / 25.4, height / 25.4))
    axes = []
    for i, (_, title, draw) in enumerate(OPTIONS):
        bottom = 4.4 + (len(OPTIONS) - 1 - i) * pitch
        axis = figure.add_axes((.102, bottom / height, panel_width / WIDTH_MM, panel_height / height))
        axes.append(axis)
        figure.text(.102, (bottom + panel_height + 8.8) / height, title, fontweight="bold", fontsize=8.7)
        draw_a(axis, evidence, draw)
    ids = [f"v{i + 1}" for i in range(len(axes))]
    require_matplotlib_panel_alignment(figure, axes=axes, panel_ids=ids, column_groups=[ids],
                                       strict=True, json_out=qa / f"{output.name}.alignment.json")
    figure.savefig(output.with_suffix(".pdf"))
    figure.savefig(output.with_suffix(".png"), dpi=320)
    plt.close(figure)


def write_source(evidence, path):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("vehicle_type", "vehicles", "vehicle_day_comparisons_per_window", "early_workdays",
                         "late_workdays", "retained_early_changes", "retained_late_changes",
                         "daily_reset_early_changes", "daily_reset_late_changes",
                         "retained_early_pct", "retained_late_pct", "daily_reset_early_pct",
                         "daily_reset_late_pct", "retained_decline_pp", "daily_reset_decline_pp",
                         "additional_decline_with_retained_experience_pp"))
        for i, (name, row) in enumerate(zip(NAMES.values(), evidence.data["cohort_changes"], strict=True)):
            writer.writerow((name, row["vehicles"], evidence.denominators[i],
                             window_label(evidence.data, "early"), window_label(evidence.data, "late"),
                             *evidence.counts[i].ravel(), *evidence.rates[i].ravel(), *evidence.declines[i],
                             evidence.extra[i]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, default=ROOT / "panel_a_options")
    args = cli.parse_args()
    sys.path.insert(0, str(ARCHIVE / "figure8" / "bc_options"))
    from manuscript_subcaptions import export_with_subcaptions

    configure()
    mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 6.8,
                         "axes.labelsize": 7, "xtick.labelsize": 6.4, "ytick.labelsize": 6.4,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    evidence = read_evidence()
    qa = args.output_dir / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    fonts = WORKSPACE / "dual-system-返修-稿子/tmp/word_fidelity_20261120/fonts"
    for name, _, draw in OPTIONS:
        figure, axes = figure_layout()
        draw_a(axes[0], evidence, draw)
        draw_daily_panels(axes[1], axes[2], evidence.data)
        output = args.output_dir / f"Multiday_{name}"
        layout_audit = require_matplotlib_panel_alignment(
            figure, axes=axes, panel_ids=["a", "b", "c"], row_groups=[["b", "c"]], strict=True,
        )
        layout_audit["subcaptions"] = export_with_subcaptions(
            figure, axes, SUBCAPTIONS, output, WORKSPACE / "dual_system.pdf",
            fonts / "ttf/sfss0800-7.970.ttf", source_type1=fonts / "type1/sfss0800.pfb",
        )
        (qa / f"{output.name}.alignment.json").write_text(json.dumps(layout_audit, indent=2) + "\n", encoding="utf-8")
        a = axes[0].get_position()
        plt.close(figure)
    gallery(evidence, args.output_dir / "Multiday_panel_a_options",
            a.width * WIDTH_MM, a.height * HEIGHT_MM, qa)
    write_source(evidence, args.output_dir / "Multiday_panel_a_source.csv")


if __name__ == "__main__":
    main()
