"""Plot absolute savings over one simulated day at each tested EV-agent count."""
import csv
from math import isclose

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter

from render_compute_scalability import PURE
from render_scalability import INK, RUST, TEAL, plt, require_matplotlib_panel_alignment, style, style_panel
from render_scalability_savings import paired_costs
from run_scaling import ROOT, SIZES


OUT = ROOT / "compute" / "daily_savings"
EVENT_FILL = "#dba48b"


def savings_by_size():
    pairs = {(r["assigned_evs"], r["baseline"]): r for r in paired_costs()}
    rows = []
    for n in SIZES:
        pure = pairs[n, "pure_llm"]
        event = pairs[n, "event_llm"]
        if (pure["dual_hours"] != event["dual_hours"] or pure["dual_tokens"] != event["dual_tokens"]
                or pure["dual_basis"] != event["dual_basis"]):
            raise ValueError(f"The two comparisons use different dual-system data at {n} EVs")
        event_saved_h = pure["baseline_hours"] - event["baseline_hours"]
        event_saved_tokens = pure["baseline_tokens"] - event["baseline_tokens"]
        if (not isclose(event_saved_h + event["saved_hours"], pure["saved_hours"], abs_tol=1e-10)
                or event_saved_tokens + event["saved_tokens"] != pure["saved_tokens"]):
            raise ValueError(f"The pairwise savings do not reconcile at {n} EVs")
        rows.append(dict(
            seed=42, assigned_evs=n,
            pure_time_basis=pure["baseline_time_basis"], pure_token_basis=pure["baseline_token_basis"],
            event_time_basis=event["baseline_time_basis"], event_token_basis=event["baseline_token_basis"],
            dual_basis=pure["dual_basis"],
            pure_wall_h=pure["baseline_hours"], event_wall_h=event["baseline_hours"], dual_wall_h=pure["dual_hours"],
            pure_tokens=pure["baseline_tokens"], event_tokens=event["baseline_tokens"], dual_tokens=pure["dual_tokens"],
            event_vs_pure_saved_h=event_saved_h, dual_vs_pure_saved_h=pure["saved_hours"],
            dual_vs_event_saved_h=event["saved_hours"],
            event_vs_pure_saved_tokens=event_saved_tokens, dual_vs_pure_saved_tokens=pure["saved_tokens"],
            dual_vs_event_saved_tokens=event["saved_tokens"],
            event_vs_pure_saved_m=event_saved_tokens / 1e6, dual_vs_pure_saved_m=pure["saved_tokens_m"],
            dual_vs_event_saved_m=event["saved_tokens_m"],
        ))
    return rows


def draw_panel(ax, rows, letter, title, metric, unit, ymax, ticks):
    style_panel(ax, letter, title)
    ax.set_xlabel("Number of EV agents")
    ax.set_ylabel(f"Savings vs Pure LLM ({unit})")
    ax.set_ylim(0, ymax)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.spines["bottom"].set_visible(False)
    x = np.asarray([row["assigned_evs"] for row in rows])
    reference_index = next(i for i, r in enumerate(rows) if r["event_time_basis"] == "full_day_measurement"
                           and r["event_token_basis"] == "full_day_measurement")

    # Give the two methods equal physical bar widths on the original log-scaled agent axis.
    for prefix, left_shift, right_shift, face, edge, align in (
            ("event", -.185, -.015, EVENT_FILL, RUST, "right"),
            ("dual",   .015,  .185, TEAL, TEAL, "left")):
        values = [r[f"{prefix}_vs_pure_saved_{metric}"] for r in rows]
        if min(values) < 0 or max(values) >= ymax:
            raise ValueError(f"The {unit} axis would clip a savings value")
        left, right = x * 2**left_shift, x * 2**right_shift
        ax.bar(left, values, width=right-left, align="edge", color=face, edgecolor=edge, linewidth=.55, zorder=3)
        i = reference_index
        center = (left[i] * right[i]) ** .5
        offset = -1 if align == "right" else 1
        ax.annotate(f"{values[i]:,.2f}", (center, values[i]), xytext=(offset, 3),
                    textcoords="offset points", ha=align, va="bottom", fontsize=6.7, color=edge)

    # Self-comparison makes Pure LLM zero at every size.
    ax.axhline(0, color=PURE, lw=.9, linestyle=(0, (2, 2.1)), zorder=4, clip_on=False)
    ax.text(0, -.275, f"Dual-system savings over event-triggered LLM ({unit})", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.8, color=INK)
    for r in rows:
        measured = (r["event_time_basis"] if metric == "h" else r["event_token_basis"]) == "full_day_measurement"
        value = r[f"dual_vs_event_saved_{metric}"]
        precision = 2 if metric == "h" else 3
        ax.text(r["assigned_evs"], -.393, f"{value:.{precision}f}", transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=INK, fontsize=7, fontweight="bold" if measured else "normal")


def main():
    rows = savings_by_size()
    qa = OUT / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    stem = OUT / "figure_daily_savings"
    style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 90 / 25.4))
    fig.subplots_adjust(left=.084, right=.978, bottom=.31, top=.786, wspace=.30)
    draw_panel(axes[0], rows, "a", "Wall time saved per simulated day", "h", "h", 520, (0, 100, 200, 300, 400, 500))
    draw_panel(axes[1], rows, "b", "Tokens saved per simulated day", "m", "M tokens", 2250, (0, 500, 1000, 1500, 2000))
    handles = [Line2D([], [], color=PURE, linestyle=(0, (2, 2.1)), lw=1.1),
               Patch(facecolor=EVENT_FILL, edgecolor=RUST, linewidth=.6), Patch(facecolor=TEAL, edgecolor=TEAL)]
    fig.legend(handles, ["Pure LLM (zero reference)", "Event-triggered LLM", "Dual-system"],
               loc="upper center", bbox_to_anchor=(.5, .975), ncols=3, handlelength=1.7,
               handletextpad=.55, columnspacing=1.9, borderpad=0, fontsize=7.2)
    fig.text(.084, .037, "All bars use a projected Pure LLM reference. Full-day measurements cover all dual-system "
             "runs and the 320-agent event-triggered run.",
             ha="left", va="bottom", fontsize=6.4, color="#4c5962")
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"], require_panel_labels=True,
                                       strict=True, tolerance_pt=1.5, json_out=qa / "alignment.json")
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=360)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    with stem.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
