"""Plot the wall time and total tokens required for one day at each EV-agent count."""
import csv
from math import isfinite

from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter

from render_compute_scalability import PURE, figure_data
from render_scalability import INK, RUST, TEAL, plt, require_matplotlib_panel_alignment, style, style_panel
from run_scaling import ROOT, SIZES


OUT = ROOT / "compute" / "daily_totals"
POLICIES = (
    ("pure_llm", "Pure LLM", PURE, (0, (1.25, 1.9))),
    ("event_llm", "Event-triggered LLM", RUST, (0, (4.2, 2.8))),
    ("full", "Dual-system", TEAL, "-"),
)


def daily_totals():
    pure, event_projections, measured_event, dual = figure_data()
    # Use the full-day event run for both metrics whenever it is available.
    event_by_size = {row["assigned_evs"]: row for row in event_projections}
    event_by_size[measured_event["assigned_evs"]] = measured_event
    events = [event_by_size[n] for n in SIZES]
    return [*pure, *events, *dual], measured_event["assigned_evs"]


def draw_panel(ax, rows, measured_event_size, *, field, divisor, basis, ticks, detail_ticks, detail_title):
    ax.set_xscale("linear")
    ax.set_xlim(0, 1088)
    ax.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Number of EV agents")
    ax.set_yscale("linear")
    ax.set_ylim(0, ticks[-1] * 1.055)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.grid(False)

    # Magnify the same raw values on a zero-based linear axis. The Pure LLM curve
    # sits above this range even at the smallest fleet size.
    detail = ax.inset_axes([.087, .66, .46, .295], facecolor="white")
    detail.set_xlim(ax.get_xlim())
    detail.set_ylim(0, detail_ticks[-1])
    detail.set_xticks([64, 320, 640, 1024], ["64", "320", "640", "1,024"])
    detail.set_yticks(detail_ticks)
    detail.tick_params(length=2, width=.5, labelsize=6.1, pad=1.5)
    detail.set_title(detail_title, loc="left", fontsize=6.8, color=INK, pad=3)
    detail.spines[["left", "bottom"]].set_linewidth(.5)

    for policy, label, color, linestyle in POLICIES:
        group = [row for row in rows if row["policy"] == policy]
        x = [row["assigned_evs"] for row in group]
        y = [row[field] / divisor for row in group]
        if tuple(x) != SIZES or not all(isfinite(v) and 0 <= v <= ax.get_ylim()[1] for v in y):
            raise ValueError(f"Missing fleet size or out-of-range {field} for {label}")
        if policy == "pure_llm" and min(y) <= detail_ticks[-1]:
            raise ValueError(f"The zoomed {field} axis must also include the Pure LLM curve")
        if policy != "pure_llm" and max(y) > detail_ticks[-1]:
            raise ValueError(f"The zoomed {field} axis would clip {label}")
        faces = [color if row[basis] == "full_day_measurement" else "white" for row in group]
        ax.plot(x, y, color=color, linestyle=linestyle, linewidth=1.65, label=label, zorder=2)
        ax.scatter(x, y, s=21, facecolors=faces, edgecolors=color, linewidths=1, zorder=3, clip_on=False)
        index = x.index(measured_event_size)
        point = y[index]
        if policy == "pure_llm":
            ax.annotate(f"{point:,.1f}", (x[index], point), xytext=(-3, 5), textcoords="offset points",
                        ha="right", va="bottom", fontsize=6.8, color=color)
        else:
            detail.plot(x, y, color=color, linestyle=linestyle, linewidth=1.15, label=label, zorder=2)
            detail.scatter(x, y, s=10, facecolors=faces, edgecolors=color, linewidths=.75,
                           zorder=3, clip_on=False)
            dx, ha = (-3, "right") if policy == "event_llm" else (3, "left")
            detail.annotate(f"{point:.3f}", (x[index], point), xytext=(dx, 3.5), textcoords="offset points",
                            ha=ha, va="bottom", fontsize=6.2, color=color)


def build_figure(rows, measured_event_size):
    style()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 95 / 25.4))
    fig.subplots_adjust(left=.081, right=.982, top=.795, bottom=.198, wspace=.29)
    style_panel(axes[0], "a", "Time to simulate one day")
    axes[0].set_ylabel("Wall-clock time (h)")
    draw_panel(axes[0], rows, measured_event_size, field="wall_hours", divisor=1, basis="basis",
               ticks=(0, 100, 200, 300, 400, 500), detail_ticks=(0, 5, 10), detail_title="Detail (0–10 h)")
    style_panel(axes[1], "b", "Token use per simulated day")
    axes[1].set_ylabel("Total tokens (M)")
    draw_panel(axes[1], rows, measured_event_size, field="total_tokens", divisor=1e6, basis="token_basis",
               ticks=(0, 500, 1000, 1500, 2000), detail_ticks=(0, 15, 30), detail_title="Detail (0–30 M tokens)")

    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.5, .982),
               ncols=3, handlelength=3.0, handletextpad=.6, columnspacing=2.5, fontsize=7.5)
    points = [Line2D([], [], linestyle="none", marker="o", markersize=4.5, markeredgewidth=1.0,
                     markeredgecolor=INK, markerfacecolor=face) for face in (INK, "white")]
    fig.legend(points, ["Full-day measurement", "Estimate"], loc="lower center", bbox_to_anchor=(.5, .015),
               ncols=2, handlelength=.9, handletextpad=.5, columnspacing=1.7, fontsize=7)
    return fig, axes


def main():
    rows, measured_event_size = daily_totals()
    fig, axes = build_figure(rows, measured_event_size)
    qa = OUT / "qa" / "linear"
    qa.mkdir(parents=True, exist_ok=True)
    stem = OUT / "figure_daily_totals_linear"
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"], require_panel_labels=True,
                                       strict=True, tolerance_pt=1.5, json_out=qa / "alignment.json")
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=360)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    fields = ["policy", "assigned_evs", "basis", "wall_seconds", "wall_hours", "token_basis",
              "prompt_tokens", "completion_tokens", "total_tokens", "total_tokens_m"]
    with (OUT / "figure_daily_totals.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(row, total_tokens_m=row["total_tokens"] / 1e6))


if __name__ == "__main__":
    main()
