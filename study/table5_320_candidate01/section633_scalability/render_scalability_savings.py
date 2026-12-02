"""Show the raw daily costs and the absolute savings for each baseline–dual-system pair."""
import csv
from math import isfinite

from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from render_compute_scalability import OUT, PURE, figure_data
from render_scalability import INK, RUST, TEAL, plt, require_matplotlib_panel_alignment, style
from run_scaling import SIZES


DESTINATION = OUT / "savings"
BASELINES = (("event_llm", "Event-triggered LLM", RUST), ("pure_llm", "Pure LLM", PURE))


def paired_costs():
    pure, event_projections, measured_event, dual = figure_data()
    # At the matched scale, use the full-day measurement for both time and tokens.
    events = [measured_event if r["assigned_evs"] == measured_event["assigned_evs"] else r
              for r in event_projections]
    rows = []
    for baselines in (events, pure):
        for base, own in zip(baselines, dual, strict=True):
            if base["assigned_evs"] != own["assigned_evs"]:
                raise ValueError("Savings require matched cohort sizes")
            base_h, own_h = base["wall_hours"], own["wall_hours"]
            base_tokens, own_tokens = base["total_tokens"], own["total_tokens"]
            if not all(isfinite(v) and v > 0 for v in (base_h, own_h, base_tokens, own_tokens)):
                raise ValueError("Savings ratios require positive, finite resource budgets")
            saved_h = base_h - own_h
            saved_tokens = base_tokens - own_tokens
            rows.append(dict(assigned_evs=own["assigned_evs"], baseline=base["policy"],
                             baseline_time_basis=base["basis"], baseline_token_basis=base["token_basis"],
                             dual_basis=own["basis"], baseline_hours=base_h, dual_hours=own_h,
                             saved_hours=saved_h, time_reduction_pct=100 * saved_h / base_h,
                             speedup=base_h / own_h, baseline_tokens=base_tokens, dual_tokens=own_tokens,
                             saved_tokens=saved_tokens, saved_tokens_m=saved_tokens / 1e6,
                             token_reduction_pct=100 * saved_tokens / base_tokens))
    return rows


def draw_pairs(ax, rows, cost, color):
    if cost == "hours":
        basis, divisor, unit = "baseline_time_basis", 1, "h"
    else:
        basis, divisor, unit = "baseline_token_basis", 1e6, "M"
    for row in rows:
        n = row["assigned_evs"]
        base = row[f"baseline_{cost}"] / divisor
        own = row[f"dual_{cost}"] / divisor
        measured = row[basis] == "full_day_measurement"
        ax.plot([n, n], [own, base], color=color, alpha=.79, linewidth=1.35,
                linestyle="-" if measured else (0, (2.1, 1.6)), zorder=2)
        ax.plot(n, base, color=color, marker="D", markersize=4.7, markeredgewidth=1.0,
                markerfacecolor=color if measured else "white", linestyle="none", zorder=3)
        ax.plot(n, own, color=TEAL, marker="o", markersize=4, markeredgewidth=.3,
                linestyle="none", zorder=4, clip_on=False)
        # Print one fully measured contrast and the upper end of the tested range.
        if n in (320, SIZES[-1]):
            offset = -4.5 if n == SIZES[-1] else 4.5
            saved = base - own
            ax.annotate(f"{saved:,.2f} {unit}", (n, (own + base) / 2), xytext=(offset, 0),
                        textcoords="offset points", ha="right" if offset < 0 else "left",
                        va="center", color=color, fontsize=6.8)


def build_figure(rows):
    style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(183 / 25.4, 112 / 25.4))
    fig.subplots_adjust(left=.085, right=.983, top=.843, bottom=.175, wspace=.32, hspace=.55)
    for ax, letter, title in zip(axes[0], ("a", "b"), ("Full-day wall time", "Full-day token use"), strict=True):
        ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, 21), textcoords="offset points",
                    ha="left", va="baseline", fontsize=10.1, fontweight="bold", annotation_clip=False)
        ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(12, 21), textcoords="offset points",
                    ha="left", va="baseline", fontsize=8.6, fontweight="bold", annotation_clip=False)

    scales = [
        ((10, (0, 2, 4, 6, 8, 10)), (32, (0, 10, 20, 30))),
        ((520, (0, 100, 200, 300, 400, 500)), (2250, (0, 500, 1000, 1500, 2000))),
    ]
    for i, (key, name, color) in enumerate(BASELINES):
        group = [row for row in rows if row["baseline"] == key]
        if tuple(r["assigned_evs"] for r in group) != SIZES:
            raise ValueError(f"Missing a tested scale for {name}")
        for j, (cost, ylabel) in enumerate((("hours", "Wall time (h)"), ("tokens", "Input + output tokens (M)"))):
            ax = axes[i, j]
            ax.set_title(f"{name} vs dual-system", loc="left", fontsize=7.2, color=color, pad=4.0)
            upper, ticks = scales[i][j]
            if any(max(r[f"baseline_{cost}"], r[f"dual_{cost}"]) > upper * (1e6 if cost == "tokens" else 1)
                   for r in group):
                raise ValueError(f"Panel range would clip {name} {cost}")
            ax.set_ylim(0, upper)
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, 1110)
            ax.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
            ax.tick_params(axis="x", labelbottom=True)
            if i == 1:
                ax.set_xlabel("EVs assigned to the policy")
            draw_pairs(ax, group, cost, color)

    handles = [
        Line2D([], [], marker="o", linestyle="none", color=TEAL, markersize=4.2),
        Line2D([], [], marker="D", linestyle="none", color=INK, markersize=4.2),
        Line2D([], [], marker="D", linestyle="none", color=INK, markerfacecolor="white", markersize=4.2),
        Line2D([], [], marker="|", linestyle="none", color=INK, markersize=7.0, markeredgewidth=1.3),
    ]
    fig.legend(handles, ["Dual-system, measured", "Baseline, measured", "Baseline, projected", "Span = absolute savings"],
               loc="lower center", bbox_to_anchor=(.5, .019), ncols=4, frameon=False,
               fontsize=6.9, handlelength=1.05, handletextpad=.52, columnspacing=1.6)
    return fig, axes


def main():
    rows = paired_costs()
    qa = DESTINATION / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    stem = DESTINATION / "figure_scalability_savings"
    fig, axes = build_figure(rows)
    fig.canvas.draw()
    # Letters label the two outcome columns. Each column has one facet per baseline.
    require_matplotlib_panel_alignment(fig, axes=list(axes.flat), panel_ids=["a-event", "b-event", "a-pure", "b-pure"],
                                       tolerance_pt=1.5, strict=True, json_out=qa / "alignment.json")
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=360)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    with stem.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
