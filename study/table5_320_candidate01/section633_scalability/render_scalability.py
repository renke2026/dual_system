"""Plot end-to-end workday timings and benchmark errors from audited simulation outputs."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator, ScalarFormatter
import numpy as np

from run_scaling import ROOT, SIZES, read

sys.path.insert(0, str(Path.home() / ".codex/skills/nature-figure/scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment


TEAL = "#086b79"
RUST = "#a24e2e"
INDIGO = "#6a5693"
INK = "#223038"


def style():
    mpl.rcParams.update({
        "font.family": ["Arial", "DejaVu Sans"], "font.size": 7.5,
        "axes.labelsize": 7.4, "xtick.labelsize": 7.1, "ytick.labelsize": 7.1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .55,
        "xtick.major.size": 2.7, "ytick.major.size": 2.7,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.major.pad": 2.4, "ytick.major.pad": 2.4, "axes.labelpad": 3.5,
        "axes.edgecolor": "#5c6870", "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": "#4c5962", "ytick.color": "#4c5962", "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 6.7, "lines.solid_capstyle": "round",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def style_panel(ax, letter, heading):
    ax.text(0, 1.10, letter, transform=ax.transAxes, ha="left", va="baseline",
            fontweight="bold", fontsize=10.1)
    ax.annotate(heading, (0, 1.10), xycoords="axes fraction", xytext=(12, 0),
                textcoords="offset points", ha="left", va="baseline", annotation_clip=False,
                fontweight="bold", fontsize=8.6)
    ax.set_xscale("log", base=2)
    ax.set_xlim(53, 1250)
    ax.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("EVs assigned to the decision policy")
    ax.yaxis.grid(True, color="#e3e8eb", linewidth=.55)


def legend(ax):
    ax.legend(loc="upper left", bbox_to_anchor=(-.015, -.292), borderaxespad=0,
              labelspacing=.45, handlelength=2.15, handletextpad=.6, borderpad=0)


def draw_timing(ax, runs, model, anchor, final):
    ax.set_yscale("log")
    ax.set_ylim(3, 750)
    ax.yaxis.set_major_locator(FixedLocator([3, 10, 30, 100, 300, 600]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Wall time per simulated day (min)")
    ax.plot([r["n"] for r in runs], [r["total_wall_s"] / 60 for r in runs],
            color=TEAL, linewidth=1.65, marker="o", markersize=4.2,
            label="Dual-system, measured", zorder=3)
    ax.plot([r["n"] for r in model["rows"]],
            [r["primary"]["total_wall_s"] / 60 for r in model["rows"]],
            color=RUST, linewidth=1.35, linestyle=(0, (3, 2)), zorder=2,
            label="Event-triggered LLM, estimated")
    ax.plot(anchor["n"], anchor["total_wall_s"] / 60, color=RUST, marker="D", linestyle="none",
            markersize=5, markerfacecolor="white", markeredgewidth=1.05, zorder=5,
            label="Event-triggered LLM, measured")
    if final:
        r = runs[-1]
        ax.annotate(f'{r["total_wall_s"] / 60:.1f} min', (r["n"], r["total_wall_s"] / 60),
                    xytext=(4, 6), textcoords="offset points", ha="right", va="bottom",
                    fontsize=7.0, fontweight="bold", color=TEAL)
    legend(ax)


def draw_errors(ax, runs):
    panels = [("fleet_energy_fit", "Fleet charging energy", TEAL, "o", "-"),
              ("private_starts_fit", "Private-car charging starts", INDIGO, "s", (0, (3, 1.7)))]
    maximum = 0
    for key, label, color, marker, dash in panels:
        y = [r["selected"][key]["mean_abs_hourly_error_pp"] for r in runs]
        maximum = max(maximum, max(y))
        ax.plot([r["n"] for r in runs], y, color=color, linewidth=1.55,
                linestyle=dash, marker=marker, markersize=4.1,
                markerfacecolor=color if marker == "o" else "white", markeredgewidth=.95,
                label=label, zorder=3)
    ax.set_ylim(0, max(4, np.ceil(maximum)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.set_ylabel("Hourly-share MAE ↓ (percentage points)")
    legend(ax)


def write_values(target, measured, event, model):
    fields = ["policy", "basis", "assigned_evs", "wall_minutes", "wall_s_per_assigned_ev",
              "world_init_s", "controller_s", "requests_attempted", "completed_replies", "daytime_decisions", "daytime_decision_drivers",
              "nightly_evolution", "nightly_schedule", "prompt_tokens", "completion_tokens", "total_tokens", "private_starts",
              "energy_mae_pp", "starts_mae_pp", "grid_solves"]
    with target.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in [*measured, event]:
            s, k = r["selected"], r["inference"]
            writer.writerow(dict(policy=(r["mode"] if r["n"] else "rule_only"), basis="measured",
                                 assigned_evs=r["n"], wall_minutes=round(r["total_wall_s"] / 60, 5),
                                 wall_s_per_assigned_ev=r["seconds_per_assigned_ev"], world_init_s=r["world_init_s"],
                                 controller_s=r["controller_wall_s"], requests_attempted=k["attempts"],
                                 completed_replies=k["captured_replies"], daytime_decisions=k["daytime_decisions"],
                                 daytime_decision_drivers=k["daytime_decision_drivers"],
                                 nightly_evolution=k["nightly_evolution"], nightly_schedule=k["nightly_schedule"],
                                 prompt_tokens=k["prompt_tokens"], completion_tokens=k["completion_tokens"],
                                 total_tokens=k["prompt_tokens"] + k["completion_tokens"],
                                 private_starts=s["private_starts"] if s else None,
                                 energy_mae_pp=s["fleet_energy_fit"]["mean_abs_hourly_error_pp"] if s else None,
                                 starts_mae_pp=s["private_starts_fit"]["mean_abs_hourly_error_pp"] if s else None,
                                 grid_solves=r["physical"]["grid_solves"]))
        for r in model["rows"]:
            writer.writerow(dict(policy="event_llm", basis="estimated", assigned_evs=r["n"],
                                 wall_minutes=round(r["primary"]["total_wall_s"] / 60, 5),
                                 wall_s_per_assigned_ev=r["primary"]["total_wall_s"] / r["n"],
                                 completed_replies=r["primary"]["estimated_completed_replies"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true", help="Render an internal preflight using completed runs")
    args = parser.parse_args()
    data = read(ROOT / ("available_results.json" if args.available else "scalability_results.json"))
    model = read(ROOT / ("available_event_estimates.json" if args.available else "event_estimates.json"))
    runs = [r for r in data["full"] if r["n"] > 0]
    if not args.available and ([r["n"] for r in runs] != list(SIZES)
                               or set(r["n"] for r in data["full"]) != {0, *SIZES}):
        raise ValueError("Final figure requires all six measured sizes, including the physical floor")
    if data["event_anchor"]["n"] != 320 or [r["n"] for r in model["rows"]] != list(SIZES):
        raise ValueError("Missing baseline timing or projection size")
    times = [r["total_wall_s"] for r in [*runs, data["event_anchor"]]]
    times.extend(r["primary"]["total_wall_s"] for r in model["rows"])
    if any(t <= 0 for t in times) or any(n <= 0 for n in SIZES):
        raise ValueError("Both timing axes require positive values")
    qa = ROOT / "qa"
    qa.mkdir(exist_ok=True)
    name = qa / "preflight_scaling" if args.available else ROOT / "figure_scalability"
    style()
    fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 86 / 25.4))
    fig.subplots_adjust(left=.084, right=.98, bottom=.335, top=.85, wspace=.32)
    style_panel(axes[0], "a", "Full-day simulation time")
    style_panel(axes[1], "b", "Agreement with charging observations")
    draw_timing(axes[0], runs, model, data["event_anchor"], not args.available)
    draw_errors(axes[1], runs)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=["a", "b"], strict=True,
                                       require_panel_labels=True, tolerance_pt=1.5,
                                       json_out=qa / (name.name + "_alignment.json"))
    fig.savefig(name.with_suffix(".pdf"))
    fig.savefig(name.with_suffix(".png"), dpi=360)
    if not args.available:
        fig.savefig(name.with_suffix(".svg"))
        fig.savefig(name.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
        write_values(ROOT / "figure_scalability_data.csv", data["full"], data["event_anchor"], model)
    plt.close(fig)


if __name__ == "__main__":
    main()
