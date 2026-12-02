"""Combine the verified two-stage decision ledger and the three-policy daily profiles."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as ArtistPath
from matplotlib.ticker import NullLocator, StrMethodFormatter
from matplotlib.transforms import ScaledTranslation
import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "temporal_options"))
from render_figure8_options import (DUAL, EVENT, INK, LOG_TICKS, PURE, SCHEDULE, SUBTLE,
                                    clock_axis, log_rate_axes, place, read_profiles, set_style)
from audit_panel_alignment import require_matplotlib_panel_alignment


width_mm = 164.5  # The manuscript's full text width.
STATE_LABELS = {"alert": "ALERT", "committed": "COMMITTED", "light_sleep": "LIGHT SLEEP",
                "deep_focus": "DEEP FOCUS"}
OPTIONS = (
    ("A_waterfall", "A   Waterfall and stepped profiles"),
    ("B_partitions", "B   Stacked counts and point ranges"),
    ("C_tracks", "C   Count bars and aligned linear tracks"),
    ("D_flow", "D   Event flows and run-level heatmap"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_evidence():
    source, edges, runs, stats, scheduled = read_profiles()
    original = read_json(ARCHIVE / "figure_e1" / "Figure_E1_data.json")
    seed = original["runtime_seed"]
    table = read_json(ARCHIVE / "table5_data.json")
    ledgers = {}
    for entry in table["seeds"]:
        manifest = read_json(Path(entry["manifest"]))
        counter = manifest["operations_by_day"]["1"]
        recorded = counter["decision_edges"]
        handled = counter["edge_preempted_by_rule"]
        blocked = counter["edge_suppressed_by_filter"]
        states = {name: counter.get(f"edge_suppressed_in_{name}", 0) for name in STATE_LABELS}
        remaining = recorded - handled
        calls = entry["calls_by_type"]["decision"]
        profile = source["calls_per_hour_by_seed"][DUAL][entry["seed"]]
        if remaining <= 0 or sum(states.values()) != blocked or remaining != blocked + calls:
            raise ValueError(f"Decision ledger does not reconcile for seed {entry['seed']}")
        if 2 * sum(profile) != calls:
            raise ValueError(f"Decision-call bins do not reconcile for seed {entry['seed']}")
        ledgers[entry["seed"]] = dict(recorded=recorded, handled=handled, remaining=remaining, blocked=blocked,
                                       calls=calls, states=states, block_pct=100 * blocked / remaining)

    ledger = ledgers[seed]
    expected = original["panel_a"]
    baseline_counts = [expected[key] for key in ("all_candidates", "preempted_by_system1", "candidates_after_system1",
                                                   "suppressed", "accepted_decision_calls")]
    if [ledger[key] for key in ("recorded", "handled", "remaining", "blocked", "calls")] != baseline_counts:
        raise ValueError("The seed-42 ledger differs from Figure E.1")
    e1_states = expected["suppressed_by_state"]
    if list(ledger["states"].values()) != [e1_states[key] for key in ("ALERT", "COMMITTED", "SLEEP", "FOCUS")]:
        raise ValueError("The seed-42 state decomposition differs from Figure E.1")

    previous = original["panel_b"]
    for policy, name in ((DUAL, "dual_system_calls"), (EVENT, "event_triggered_calls")):
        consolidated = np.array(previous[name]).reshape(-1, 4).sum(axis=1) / 2
        if consolidated.tolist() != source["calls_per_hour_by_seed"][policy][seed]:
            raise ValueError(f"Figure E.1 and Figure 8 temporal bins differ for {policy} at seed {seed}")

    return source, edges, runs, stats, scheduled, ledgers, seed


def page(height_mm):
    return plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")


def heading(axis, letter, text, height=8.5):
    dpi_scale = axis.figure.dpi_scale_trans
    for offset, label, size in ((-13.5, letter, 8.75), (0, text, 8.3)):
        where = axis.transAxes + ScaledTranslation(offset / 72, height / 72, dpi_scale)
        axis.text(0, 1, label, transform=where, va="baseline", ha="left", fontweight="bold", fontsize=size)


def context(axis, seed):
    axis.annotate(f"Dual-system, seed {seed}", (1, 1), xycoords="axes fraction", xytext=(0, 8.5),
                  textcoords="offset points", ha="right", va="baseline", fontsize=7.15, color=SUBTLE)


def fig_label(figure, x_mm, y_mm, text, **kwargs):
    w_mm, h_mm = figure.get_size_inches() * 25.4
    return figure.text(x_mm / w_mm, y_mm / h_mm, text, **kwargs)


def fig_rule(figure, x0, x1, y_mm):
    width, height = figure.get_size_inches() * 25.4
    figure.add_artist(Line2D([x0 / width, x1 / width], [y_mm / height] * 2,
                             transform=figure.transFigure, color="#D4D9DE", linewidth=.6))


def counted_rectangle(axis, left, center, width, height, fill):
    axis.add_patch(Rectangle((left, center - height / 2), width, height, facecolor=fill, edgecolor="none"))


def waterfall_layout(ledger, seed, *, accepted_color="#1F5277",
                     stage_colors=("#BCCAD4", "#A4A5A4", "#94ACBB"),
                     state_palette=("#62778B", "#A6B2BC", "#DCE3E8")):
    figure = page(114)
    upper = place(figure, 22.5, 69, 123, 105.1)
    lower = place(figure, 22.5, 12.8, 123, 53.3)
    heading(upper, "a", "Two-stage filtering")
    heading(lower, "b", "Decision calls over 24 h")
    fig_label(figure, 159.5, 108.1, f"Dual-system, seed {seed}", ha="right", fontsize=7.15, color=SUBTLE)

    raw, handled, remains, blocked, calls = (ledger[k] for k in ("recorded", "handled", "remaining", "blocked", "calls"))
    recorded_color, handled_color, remaining_color = stage_colors
    width = .59
    for x, height, base, color in ((0, raw, 0, recorded_color), (1, handled, remains, handled_color),
                                   (2, remains, 0, remaining_color), (4, calls, 0, accepted_color)):
        upper.bar(x, height, bottom=base, width=width, color=color, linewidth=0, zorder=2)
    base = calls
    for amount, color in zip(ledger["states"].values(), state_palette):
        upper.bar(3, amount, bottom=base, width=width, color=color, linewidth=0, zorder=2)
        base += amount
    for x, count in enumerate((raw, remains, remains, calls)):
        upper.hlines(count, x + width / 2, x + 1 - width / 2, color="#82909C", linewidth=.66, linestyle=(0, (2, 2)))
    for x, value, top in ((0, raw, raw), (1, -handled, raw), (2, remains, remains),
                          (3, -blocked, remains), (4, calls, calls)):
        label = f"−{abs(value):,}" if value < 0 else f"{value:,}"
        upper.annotate(label, (x, top), xytext=(0, 3.4), textcoords="offset points", va="bottom",
                       ha="center", fontsize=7.5, fontweight="bold")
    upper.set(xlim=(-.53, 4.53), ylim=(0, 6000), yticks=[0, 2000, 4000], ylabel="Count")
    upper.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    upper.set_xticks(range(5), ["Recorded\nedges", "System 1\nhandled", "After\nSystem 1",
                               "Cognitive gate\nblocked", "Decision\ncalls"], fontsize=7.05)

    fig_label(figure, 130, 101.2, f"{ledger['block_pct']:.1f}%", fontsize=11.0, fontweight="bold")
    fig_label(figure, 130, 96.7, "of post-System 1 edges\nblocked by the gate", fontsize=7.1, va="top", linespacing=1.35)
    fig_rule(figure, 130, 159.5, 88.0)
    fig_label(figure, 130, 84.4, "Blocked by state", fontsize=7.4, fontweight="bold")
    for j, ((key, value), color) in enumerate(zip(ledger["states"].items(), state_palette)):
        y = 79.7 - j * 4.4
        figure.add_artist(Rectangle((127.25 / width_mm, (y + .25) / 114), 1.65 / width_mm, 1.65 / 114,
                                    transform=figure.transFigure, facecolor=color, edgecolor="none"))
        fig_label(figure, 130, y, STATE_LABELS[key], fontsize=7.0)
        fig_label(figure, 159.5, y, f"{value:,}", fontsize=7.1, ha="right")

    return figure, (upper, lower), ("a", "b")


def waterfall(ledger, edges, stats, scheduled, seed):
    figure, axes, ids = waterfall_layout(ledger, seed)
    lower = axes[1]
    hero, event = "#1F5277", "#9B5934"
    log_rate_axes(lower)
    clock_axis(lower)
    for policy, color in ((DUAL, hero), (EVENT, event)):
        mean, sd = stats[policy]
        lower.fill_between(edges, np.r_[mean - sd, mean[-1] - sd[-1]], np.r_[mean + sd, mean[-1] + sd[-1]],
                           step="post", linewidth=0, color=color, alpha=.18)
        lower.stairs(mean, edges, baseline=None, linewidth=1.35, color=color)
        lower.annotate(policy, (24, mean[-1]), xytext=(7.5, 0), textcoords="offset points", va="center",
                       ha="left", annotation_clip=False, fontsize=7.75)
    lower.hlines(scheduled, 0, 24, color=SCHEDULE, linewidth=1.05, linestyle=(0, (4.6, 2.5)))
    lower.annotate(PURE, (24, scheduled), xytext=(7.5, 1.8), textcoords="offset points", va="center", ha="left",
                   annotation_clip=False, fontsize=7.75)
    lower.annotate(f"{scheduled:,} scheduled calls/h", (24, scheduled), xytext=(7.5, -7.6),
                   textcoords="offset points", va="center", ha="left", annotation_clip=False,
                   fontsize=7.05, color=SUBTLE)
    return figure, axes, ids


def partitions(ledger, edges, stats, scheduled, seed):
    figure = page(111)
    upper = place(figure, 23, 65, 159.5, 102)
    lower = place(figure, 23, 13.1, 159.5, 54.7)
    heading(upper, "a", "Two-stage filtering")
    context(upper, seed)
    heading(lower, "b", "Decision calls over 24 h")
    upper.set(xlim=(0, 1), ylim=(0, 1))
    upper.set_axis_off()

    unit = .997 / ledger["recorded"]
    remaining = ledger["remaining"] * unit
    kept = ledger["calls"] * unit
    hero, event = "#08776A", "#953E64"
    tones = ("#CBC8D8", "#A19BB7", "#665F88")
    upper.text(0, .887, "System 1", fontweight="bold", fontsize=7.75)
    upper.text(.50, .887, f"{ledger['recorded']:,} recorded edges", ha="center", fontsize=7.45)
    upper.text(.997, .887, f"{ledger['handled']:,} handled", ha="right", fontsize=7.45)
    counted_rectangle(upper, 0, .736, remaining, .15, "#DDEBE7")
    counted_rectangle(upper, remaining, .736, ledger["handled"] * unit, .15, "#9CA8AE")
    upper.text(remaining / 2, .736, f"{ledger['remaining']:,} passed to the gate", ha="center", va="center", fontsize=7.6)
    upper.vlines(remaining, .43, .66, color="#879797", linewidth=.62, linestyle=(0, (2, 2)))

    upper.text(0, .485, "Cognitive gate", fontweight="bold", fontsize=7.75)
    counted_rectangle(upper, 0, .345, kept, .15, hero)
    start = kept
    for count, color in zip(ledger["states"].values(), tones):
        counted_rectangle(upper, start, .345, count * unit, .15, color)
        start += count * unit
    upper.text(.47, .345, f"{ledger['blocked']:,} blocked ({ledger['block_pct']:.1f}%)", va="center",
               ha="center", fontsize=7.65, fontweight="bold")
    upper.vlines(kept / 2, .192, .27, color=hero, linewidth=.65)
    upper.text(0, .126, f"{ledger['calls']:,} decision calls", fontsize=7.45, fontweight="bold")
    upper.text(.29, .126, "Blocked by state", fontsize=7.0, color=SUBTLE)
    for left, (key, count), color in zip((.29, .515, .769), ledger["states"].items(), tones):
        counted_rectangle(upper, left, .048, .017, .054, color)
        upper.text(left + .026, .048, f"{STATE_LABELS[key]}  {count:,}", va="center", fontsize=7.05)

    log_rate_axes(lower)
    mids = (edges[:-1] + edges[1:]) / 2
    lower.set_xticks(mids, [f"{a}–{b}" for a, b in zip(edges[:-1], edges[1:])], fontsize=7.2)
    lower.set_xlabel("Simulated time bin (h)")
    handles = []
    for policy, color, marker, size in ((DUAL, hero, "o", 3.9), (EVENT, event, "D", 3.45)):
        mean, sd = stats[policy]
        lower.errorbar(mids, mean, yerr=sd, fmt=marker, linestyle="none", color=color, markersize=size,
                       markeredgewidth=.65, elinewidth=.84, capsize=2.55, capthick=.7)
        handles.append(Line2D([], [], label=policy, color=color, marker=marker, linestyle="none", markersize=4.2))
    dash = (0, (4.6, 2.5))
    lower.hlines(scheduled, 0, 24, color=SCHEDULE, linewidth=1.02, linestyle=dash)
    lower.annotate(f"{scheduled:,} scheduled calls per hour", (24, scheduled), xytext=(-1, -6),
                   textcoords="offset points", ha="right", va="top", color=SUBTLE, fontsize=7.15)
    handles.append(Line2D([], [], label=PURE, linestyle=dash, linewidth=1.05, color=SCHEDULE))
    lower.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.049), ncol=3, fontsize=7.35,
                 frameon=False, borderaxespad=0, handlelength=1.6, handletextpad=.45, columnspacing=1.15)
    return figure, (upper, lower), ("a", "b")


def tracks(ledger, edges, stats, scheduled, seed):
    figure = page(94)
    grid = figure.add_gridspec(3, 2, left=9.5 / width_mm, right=159.5 / width_mm, bottom=11.5 / 94,
                               top=79.5 / 94, wspace=.48, hspace=.47, width_ratios=(51, 78),
                               height_ratios=(2, 2, .96))
    left = figure.add_subplot(grid[:, 0])
    dual_track = figure.add_subplot(grid[0, 1])
    event_track = figure.add_subplot(grid[1, 1], sharex=dual_track)
    pure_track = figure.add_subplot(grid[2, 1], sharex=dual_track)
    heading(left, "a", "Two-stage filtering", height=19)
    heading(dual_track, "b", "Decision calls over 24 h", height=19)
    left.set(xlim=(0, 1), ylim=(0, 1))
    left.set_axis_off()
    left.text(0, .986, f"Dual-system, seed {seed}", va="top", fontsize=7.15, color=SUBTLE)
    hero = "#B54B3B"
    for top, label, value, color in ((.841, "Recorded edges", ledger["recorded"], "#B3B8BD"),
                                     (.643, "After System 1", ledger["remaining"], "#777F88"),
                                     (.404, "Decision calls", ledger["calls"], hero)):
        left.text(0, top, label, fontsize=7.7)
        left.text(1, top, f"{value:,}", ha="right", fontsize=7.8, fontweight="bold")
        counted_rectangle(left, 0, top - .055, value / ledger["recorded"], .054, color)
    left.text(0, .51, f"{ledger['handled']:,} handled by System 1", fontsize=7.05, color=SUBTLE)
    left.hlines(.273, 0, 1, color="#C8CDD2", linewidth=.6)
    left.text(0, .21, f"{ledger['blocked']:,} blocked by gate ({ledger['block_pct']:.1f}%)", fontsize=7.65,
              fontweight="bold")
    for j, (key, value) in enumerate(list(ledger["states"].items())[:3]):
        y = .143 - j * .064
        left.text(0, y, STATE_LABELS[key], fontsize=7.05)
        left.text(1, y, f"{value:,}", fontsize=7.15, ha="right")

    mids = (edges[:-1] + edges[1:]) / 2
    for axis, name, color, dark, ymax, ticks in (
        (dual_track, DUAL, hero, "#863D33", 33, (0, 15, 30)),
        (event_track, EVENT, "#555B65", "#363C46", 1550, (0, 750, 1500)),
    ):
        mean, sd = stats[name]
        axis.bar(mids, mean, width=1.54, color=color, linewidth=0, zorder=2)
        axis.errorbar(mids, mean, yerr=sd, fmt="none", ecolor=dark, elinewidth=.73,
                      capsize=1.7, capthick=.65, zorder=3)
        axis.set(ylim=(0, ymax), yticks=ticks)
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.tick_params(axis="both", labelsize=7.1)
        axis.tick_params(axis="x", bottom=False, labelbottom=False)
        axis.annotate(name, (0, 1), xycoords="axes fraction", xytext=(0, 4.3), textcoords="offset points",
                      fontsize=7.35, fontweight="bold")

    dual_track.annotate("Separate linear scales", (1, 1), xycoords="axes fraction", xytext=(0, 4.3),
                        textcoords="offset points", ha="right", fontsize=7.0, color=SUBTLE)
    rate_x = (left.get_position().x1 + dual_track.get_position().x0) / 2 - .016
    rate_y = (dual_track.get_position().y1 + event_track.get_position().y0) / 2
    figure.text(rate_x, rate_y, "Decision calls per hour", rotation=90, rotation_mode="anchor",
                ha="center", va="center", fontsize=7.35)
    pure_track.annotate(PURE, (0, 1), xycoords="axes fraction", xytext=(0, 4.3), textcoords="offset points",
                        fontsize=7.35, fontweight="bold")
    pure_track.annotate(f"{scheduled:,} scheduled calls/h", (1, 1), xycoords="axes fraction", xytext=(0, 4.3),
                        textcoords="offset points", ha="right", fontsize=7.1, color=SUBTLE)
    pure_track.hlines(.56, 0, 24, color=SCHEDULE, linestyle=(0, (4.6, 2.6)), linewidth=1.04)
    pure_track.set(ylim=(0, 1), yticks=[])
    pure_track.spines["left"].set_visible(False)
    pure_track.tick_params(labelsize=7.25)
    clock_axis(pure_track)
    return figure, (left, dual_track, event_track, pure_track), ("a", "b1", "b2", "b3")


def ribbon(axis, x0, x1, start, end, width, color):
    """Draw a path whose vertical thickness represents a number of events."""
    mid = (x0 + x1) / 2
    vertices = [(x0, start), (mid, start), (mid, end), (x1, end), (x1, end + width),
                (mid, end + width), (mid, start + width), (x0, start + width), (x0, start)]
    commands = [ArtistPath.MOVETO] + [ArtistPath.CURVE4] * 3 + [ArtistPath.LINETO] + [ArtistPath.CURVE4] * 3 + [ArtistPath.CLOSEPOLY]
    axis.add_patch(PathPatch(ArtistPath(vertices, commands), facecolor=color, edgecolor="none"))


def flow(ledger, edges, runs, scheduled, seed):
    figure = page(115)
    upper = place(figure, 21.5, 63.6, 159.5, 106.5)
    lower = place(figure, 21.5, 12.8, 159.5, 46.9)
    colour_axis = place(figure, 90, 51.35, 159.5, 53.55)
    heading(upper, "a", "Two-stage filtering")
    context(upper, seed)
    heading(lower, "b", "Decision calls over 24 h")
    upper.set(xlim=(0, 1), ylim=(0, 1))
    upper.set_axis_off()
    unit = .54 / ledger["recorded"]
    handled = unit * ledger["handled"]
    remaining = unit * ledger["remaining"]
    accepted = unit * ledger["calls"]
    palette = ("#A398BC", "#C6B5D5", "#E5D6E8")
    raw_base, mid_base = .17, .17
    rule_end = .757
    ribbon(upper, .036, .748, raw_base + remaining, rule_end, handled, "#ADB5BD")
    ribbon(upper, .036, .365, raw_base, mid_base, remaining, "#C9C5D9")
    ribbon(upper, .381, .748, mid_base, .08, accepted, "#50356C")
    source_base, target_base = mid_base + accepted, .201
    for (name, amount), color in zip(ledger["states"].items(), palette):
        thickness = amount * unit
        ribbon(upper, .381, .748, source_base, target_base, thickness, color)
        source_base += thickness
        target_base += thickness
    counted_rectangle(upper, .020, raw_base + .54 / 2, .016, .54, "#857D98")
    counted_rectangle(upper, .365, mid_base + remaining / 2, .016, remaining, "#8678A3")
    counted_rectangle(upper, .748, rule_end + handled / 2, .012, handled, "#818C96")
    counted_rectangle(upper, .748, .08 + accepted / 2, .012, accepted, "#45345B")

    for x, value, label in ((.020, ledger["recorded"], "Recorded edges"),
                             (.365, ledger["remaining"], "After System 1")):
        upper.text(x, .922, f"{value:,}", fontsize=9.0, fontweight="bold")
        upper.text(x, .819, label, fontsize=7.15)
    upper.text(.774, rule_end + handled / 2, f"{ledger['handled']:,} handled by System 1", va="center", fontsize=7.15)
    upper.text(.774, .653, f"{ledger['blocked']:,} blocked by gate", fontsize=7.6, fontweight="bold")
    upper.text(.774, .557, f"{ledger['block_pct']:.1f}% of eligible edges", fontsize=7.15, color=SUBTLE)
    for j, ((name, count), color) in enumerate(zip(ledger["states"].items(), palette)):
        y = .442 - j * .099
        counted_rectangle(upper, .774, y, .011, .035, color)
        upper.text(.794, y, STATE_LABELS[name], va="center", fontsize=7.0)
        upper.text(.997, y, f"{count:,}", va="center", ha="right", fontsize=7.15)
    upper.text(.774, .08 + accepted / 2, f"{ledger['calls']:,} decision calls", va="center", fontsize=7.65,
               fontweight="bold")

    cmap = LinearSegmentedColormap.from_list(
        "orchid_to_ink", ("#F5EDF8", "#E1D3EC", "#BFA8D5", "#9472B2", "#5D4287", "#302044")
    )
    smallest = min(v.min() for v in runs.values())
    if smallest <= 0:
        raise ValueError("The heatmap log scale requires positive rates")
    norm = LogNorm(smallest, scheduled)
    start = 0.
    centers = []
    for policy in (DUAL, EVENT):
        values = runs[policy]
        stop = start + len(values)
        mesh = lower.pcolormesh(edges, np.arange(len(values) + 1) + start, values, cmap=cmap, norm=norm,
                                shading="flat", edgecolors="white", linewidth=.26)
        centers.append((start + stop) / 2)
        start = stop + .53
    schedule_height = 1.17
    centers.append(start + schedule_height / 2)
    counted_rectangle(lower, 0, centers[-1], 24, schedule_height, cmap(norm(scheduled)))
    lower.text(12, centers[-1], f"{scheduled:,} scheduled calls per hour", va="center", ha="center",
               fontsize=7.35, color="white")
    for name, center in zip((DUAL, EVENT, PURE), centers):
        lower.text(-.42, center, name, va="center", ha="right", fontsize=7.4)
    lower.set(ylim=(start + schedule_height, 0), xlim=(-6.05, 24), yticks=[], xticks=tuple(range(0, 25, 4)),
              xlabel="Simulated time (h)")
    lower.spines["left"].set_visible(False)
    lower.spines["bottom"].set_bounds(0, 24)
    lower.spines["bottom"].set_position(("outward", 1.8))
    lower.xaxis.set_label_coords(.60, -.18)

    colour = figure.colorbar(mesh, cax=colour_axis, orientation="horizontal", ticks=LOG_TICKS)
    colour.ax.xaxis.set_minor_locator(NullLocator())
    colour.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    colour.ax.tick_params(labelsize=7.0, length=1.8, width=.55, pad=2.05)
    colour.outline.set_visible(False)
    colour.solids.set_edgecolor("face")
    colour.solids.set_linewidth(.24)
    colour.solids.set_rasterized(False)
    colour_axis.set_title("Decision calls per hour (log scale)", loc="left", pad=3.1, fontsize=7.2)
    return figure, (upper, lower), ("a", "b")


def save_option(name, result):
    figure, axes, ids = result
    column_groups = [["a", "b"]] if len(ids) == 2 else [["b1", "b2", "b3"]]
    stem = f"Figure_8_{name}"
    require_matplotlib_panel_alignment(figure, axes=axes, panel_ids=ids, column_groups=column_groups,
                                       require_panel_labels=len(ids) == 2, strict=True,
                                       json_out=HERE / "qa" / f"{stem}.alignment.json")
    figure.savefig(HERE / f"{stem}.pdf")
    figure.savefig(HERE / f"{stem}.svg")
    figure.savefig(HERE / f"{stem}.png", dpi=600)
    plt.close(figure)


def contact_sheet():
    figure = plt.figure(figsize=(10.3, 8.5), facecolor="white")
    for index, (name, title) in enumerate(OPTIONS):
        row, column = divmod(index, 2)
        x = .019 + column * .493
        top = .975 - row * .492
        figure.text(x + .01, top, title, fontweight="bold", fontsize=9.2, va="top")
        axis = figure.add_axes((x, top - .452, .469, .417))
        axis.imshow(plt.imread(HERE / f"Figure_8_{name}.png"), interpolation="hanning")
        axis.set_anchor("N")
        axis.set_axis_off()
    for x, y in (([.500, .500], [.025, .98]), ([.028, .987], [.505, .505])):
        figure.add_artist(Line2D(x, y, transform=figure.transFigure, color="#D9DDE2", linewidth=.58))
    figure.savefig(HERE / "Figure_8_combined_preview.png", dpi=300)
    plt.close(figure)


def write_context(source, ledgers, seed):
    selected = ledgers[seed]
    low = min(row["block_pct"] for row in ledgers.values())
    high = max(row["block_pct"] for row in ledgers.values())
    common = (
        "Fig. 8. Two-stage invocation reduction and temporal decision workload. "
        f"(a) Within-run accounting of the dual system in the 37-node, 320-vehicle SUMO scenario (seed {seed}). "
        f"System 1 handled {selected['handled']:,} of {selected['recorded']:,} recorded candidate events. The "
        f"cognitive gate blocked {selected['blocked']:,} of the {selected['remaining']:,} remaining events "
        f"({selected['block_pct']:.1f}%), leaving {selected['calls']:,} logged LLM decision calls. The gate "
        f"blocked {low:.1f}–{high:.1f}% of post-System 1 events across the five dual-system runs. "
        "(b) Logged decision calls in independent full-day runs, grouped into right-closed 2-h bins and "
        "expressed as calls per hour. Pure-LLM represents the scheduled rate of one call per vehicle per minute. "
        "The full-run API totals in Table 5 also count reflection, schedule updates and retries."
    )
    a_notes = ("Bars show counts at each stage and the two reductions.",
               "Bar lengths share a linear event-count scale across the two stages.",
               "Bar lengths share a linear scale for the counts remaining at each stage.",
               "Ribbon thickness is proportional to event count.")
    b_notes = ("Step lines and shaded bands show the mean and ±1 sample standard deviation for five dual-system "
               "runs and four event-triggered LLM runs on the common logarithmic scale.",
               "Points and whiskers show the mean and ±1 sample standard deviation for five dual-system runs "
               "and four event-triggered LLM runs on the common logarithmic scale.",
               "Bars and whiskers show the mean and ±1 sample standard deviation for five dual-system runs and "
               "four event-triggered LLM runs, using separate linear scales.",
               "Each row in the first two groups is a complete simulation run. Colours use a common logarithmic scale.")
    text = "\n\n".join(f"{title}\n{common}\n(a) {note_a} (b) {note_b}"
                       for (_, title), note_a, note_b in zip(OPTIONS, a_notes, b_notes))
    (HERE / "Figure_8_combined_captions.txt").write_text(text + "\n", encoding="utf-8")
    keys = ("hour_edges", "bin_interval", "calls_per_hour_by_seed", "pure_llm_scheduled_calls_per_hour")
    data = dict(mechanism_example_seed=seed, mechanism_by_seed=ledgers, **{key: source[key] for key in keys})
    (HERE / "Figure_8_combined_source_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    (HERE / "qa").mkdir(exist_ok=True)
    set_style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    source, edges, runs, stats, scheduled, ledgers, seed = read_evidence()
    chosen = ledgers[seed]
    results = (waterfall(chosen, edges, stats, scheduled, seed), partitions(chosen, edges, stats, scheduled, seed),
               tracks(chosen, edges, stats, scheduled, seed), flow(chosen, edges, runs, scheduled, seed))
    for (name, _), result in zip(OPTIONS, results):
        save_option(name, result)
    contact_sheet()
    write_context(source, ledgers, seed)


if __name__ == "__main__":
    main()
