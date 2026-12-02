"""Compare the temporal inference workload and daily costs of the Table 5 policies."""

from collections import Counter
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment
from scripts.paper_tables import read_rows, validate_reply_trace


DUAL = "Dual-system"
EVENT = "Event-triggered LLM"
PURE = "Pure-LLM"
POLICIES = (DUAL, EVENT, PURE)
COLORS = {DUAL: "#006A9C", EVENT: "#A05177", PURE: "#535860"}
MARKERS = {DUAL: "o", EVENT: "s", PURE: "D"}
LINE_STYLES = {DUAL: "-", EVENT: (0, (3.2, 1.2, 1, 1.2)), PURE: (0, (4.7, 2.6))}
INK = "#242830"
MUTED = "#535963"
BIN_HOURS = 2
EDGES = np.arange(0, 25, BIN_HOURS)
METRICS = ("API calls", "Total tokens", "Wall-clock time")
width_mm = 164.5  # Full text width of the manuscript.
height_mm = 100
STEM = "Figure_8_inference_workload"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decision_rates(entry, mode, cohort, input_fingerprints):
    path = Path(entry["manifest"])
    manifest = read_json(path)
    settings = manifest["scientific_settings"]
    simulation = settings["simulation"]
    observed_inputs = {name: item["sha256"] for name, item in manifest["inputs"].items()}
    if (manifest["status"] != "completed" or manifest["kind"] != "live_llm"
            or manifest["runtime"]["seed"] != entry["seed"] or manifest["reused_replies"]
            or manifest["completed_steps"] != 1440 or simulation["days"] != 1
            or (simulation["start_hour"], simulation["end_hour"], simulation["step_minutes"]) != (0, 24, 1)
            or settings["ablation"]["baseline_mode"] != mode
            or set(manifest["decision_population"]["selected_vehicle_ids"]) != cohort
            or observed_inputs != input_fingerprints):
        raise ValueError(f"Expected a matched live Table 5 run for seed {entry['seed']} and mode {mode}")

    validate_reply_trace(path.parent, manifest)
    usage = read_rows(path.parent, "llm_usage")
    if (Counter(row["Call_Type"] for row in usage) != entry["calls_by_type"]
            or len(usage) != entry["successful_calls"]
            or manifest["operations_by_day"]["1"]["api_attempts"] != entry["api_attempts"]
            or any(row["Day"] != "1" or row["Agent_ID"] not in cohort for row in usage)):
        raise ValueError(f"The recorded LLM calls do not reconcile for seed {entry['seed']} and mode {mode}")

    counts = np.zeros(len(EDGES) - 1, dtype=int)
    seen = set()
    for row in usage:
        if row["Call_Type"] != "decision":
            continue
        hour, minute = map(int, row["Time"].split(":"))
        # The controller timestamps the completed minute. Day 1 00:00 is 24:00.
        elapsed = hour * 60 + minute or 1440
        key = row["Agent_ID"], elapsed
        if not (0 <= hour < 24 and 0 <= minute < 60) or key in seen:
            raise ValueError(f"Unexpected decision timestamp for seed {entry['seed']} and mode {mode}")
        seen.add(key)
        counts[(elapsed - 1) // (60 * BIN_HOURS)] += 1
    return counts / BIN_HOURS


def load_data():
    table = read_json(ROOT / "table5_data.json")
    comparison = read_json(ROOT / "table5_event_four_seeds.json")
    runs = {DUAL: table["seeds"], EVENT: comparison["event_triggered"]}
    if ([row["seed"] for row in runs[DUAL]] != comparison["dual_system_seeds"]
            or [row["seed"] for row in runs[EVENT]] != comparison["seeds"]
            or len(runs[DUAL]) != 5 or len(runs[EVENT]) != 4):
        raise ValueError("Expected the five dual-system runs and four event-triggered runs in Table 5")

    first = read_json(Path(runs[DUAL][0]["manifest"]))
    cohort = set(first["decision_population"]["selected_vehicle_ids"])
    inputs = {name: item["sha256"] for name, item in first["inputs"].items()}
    pure = comparison["pure_llm_estimate"]
    scheduled_per_hour = 60 * len(cohort)
    if (len(cohort) != table["policy_vehicles"] or len(cohort) != 320
            or pure["mode"] != "extrapolation" or pure["estimated_daily_api_calls"] != 24 * scheduled_per_hour):
        raise ValueError("The Table 5 cohort and the fixed Pure-LLM cadence do not reconcile")

    profiles = {}
    totals = {}
    summaries = {DUAL: comparison["dual_system_mean_and_sample_sd"],
                 EVENT: comparison["event_triggered_mean_and_sample_sd"]}
    stat_keys = ("api_attempts", "total_tokens", "controller_wall_h")
    for policy, mode in ((DUAL, "full"), (EVENT, "event_llm")):
        profiles[policy] = {row["seed"]: decision_rates(row, mode, cohort, inputs).tolist()
                            for row in runs[policy]}
        daily = np.array([[row["api_attempts"], row["total_tokens"], row["controller_wall_s"] / 3600]
                          for row in runs[policy]])
        center, spread = daily.mean(axis=0), daily.std(axis=0, ddof=1)
        expected = summaries[policy]
        if (not np.allclose(center, [expected[key]["mean"] for key in stat_keys])
                or not np.allclose(spread, [expected[key]["sample_sd"] for key in stat_keys])):
            raise ValueError(f"Daily metrics differ from Table 5 for {policy}")
        totals[policy] = {"mean": center.tolist(), "spread": spread.tolist(), "kind": "sample SD"}

    totals[PURE] = {
        "mean": [pure["estimated_daily_api_calls"], pure["estimated_total_tokens"], pure["estimated_wall_s"] / 3600],
        # Projected spreads for total tokens and wall-clock time in the supplied Table 5.
        "spread": [None, 23_749_000, 3.4],
        "kind": "scheduled calls and short-probe projections",
    }
    return dict(hour_edges=EDGES.tolist(), bin_interval="(start, end]", calls_per_hour_by_seed=profiles,
                pure_llm_scheduled_calls_per_hour=scheduled_per_hour, daily_metrics=list(METRICS),
                daily_metric_units=["requests", "tokens", "hours"], daily_statistics=totals,
                normalization="Divide each daily metric by the corresponding Dual-system mean")


def heading(axis, label, title):
    scale = axis.figure.dpi_scale_trans
    label_position = axis.transAxes + ScaledTranslation(-15 / 72, 8.7 / 72, scale)
    title_position = axis.transAxes + ScaledTranslation(0, 8.7 / 72, scale)
    axis.text(0, 1, label, transform=label_position, fontsize=8.4, fontweight="bold", va="baseline")
    axis.text(0, 1, title, transform=title_position, fontsize=8.1, fontweight="bold", va="baseline")


def draw_timeline(axis, data):
    heading(axis, "a", "Decision calls over 24 h")
    for policy, width in ((DUAL, 1.38), (EVENT, 1.22)):
        rates = np.array(list(data["calls_per_hour_by_seed"][policy].values()))
        center, spread = rates.mean(axis=0), rates.std(axis=0, ddof=1)
        lower, upper = center - spread, center + spread
        if np.any(lower <= 0):
            raise ValueError(f"The ±1 SD envelope crosses zero on the logarithmic axis for {policy}")
        axis.fill_between(EDGES, np.r_[lower, lower[-1]], np.r_[upper, upper[-1]], step="post",
                          color=COLORS[policy], alpha=.17, linewidth=0, zorder=1)
        axis.stairs(center, EDGES, baseline=None, color=COLORS[policy], linestyle=LINE_STYLES[policy],
                    linewidth=width, zorder=2)

    scheduled = data["pure_llm_scheduled_calls_per_hour"]
    axis.hlines(scheduled, 0, 24, color=COLORS[PURE], linewidth=1.05, linestyle=LINE_STYLES[PURE])
    axis.annotate(f"{scheduled:,} scheduled calls per hour", (24, scheduled), xytext=(0, -6),
                  textcoords="offset points", va="top", ha="right", fontsize=7, color=MUTED)

    axis.set_yscale("log")
    axis.set(xlim=(0, 24), ylim=(.36, 31500), xticks=range(0, 25, 4), xlabel="Simulated time (h)",
             ylabel="Decision calls per hour")
    axis.set_yticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    axis.yaxis.set_minor_locator(NullLocator())

    handles = [Line2D([], [], color=COLORS[policy], marker=MARKERS[policy], label=policy,
                      linestyle=LINE_STYLES[policy], linewidth=1.08,
                      markerfacecolor="white" if policy == PURE else COLORS[policy],
                      markersize=4.2, markeredgewidth=.85) for policy in POLICIES]
    axis.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.06), frameon=False,
                ncol=3, fontsize=7.2, handlelength=1.7, handletextpad=.55, columnspacing=1.25,
                borderaxespad=0)


def draw_daily(axis, data):
    heading(axis, "b", "Relative daily workload")
    totals = data["daily_statistics"]
    reference = np.array(totals[DUAL]["mean"])
    if np.any(reference <= 0):
        raise ValueError("Daily reference metrics must be positive")

    rows = np.arange(len(METRICS))
    for policy in POLICIES:
        mean = np.array(totals[policy]["mean"]) / reference
        spread = np.array(totals[policy]["spread"], dtype=float) / reference
        has_spread = np.isfinite(spread)
        if np.any(mean <= 0) or np.any(mean[has_spread] - spread[has_spread] <= 0):
            raise ValueError(f"Cannot draw the daily metrics on a log axis for {policy}")
        color = COLORS[policy]
        axis.errorbar(mean[has_spread], rows[has_spread], xerr=spread[has_spread], fmt="none",
                      ecolor=color, elinewidth=.82, capthick=.68, capsize=2.85, zorder=2)
        axis.plot(mean, rows, color=color, linestyle="none", marker=MARKERS[policy],
                  markerfacecolor="white" if policy == PURE else color, markeredgewidth=.85,
                  markersize=4.15, zorder=3)
        if policy != DUAL:
            value = f"{mean[-1]:.0f}×" if policy == EVENT else f"≈{mean[-1]:.0f}×"
            axis.annotate(value, (mean[-1] + spread[-1], rows[-1]), xytext=(5.5, 0),
                          textcoords="offset points", ha="left", va="center", fontsize=7.5)

    axis.axvline(1, color="#CFD4DA", linewidth=.65, zorder=1)
    axis.set_xscale("log")
    axis.set(xlim=(.76, 1560), ylim=(2.57, -.57), yticks=rows, xlabel="Ratio to the dual-system mean")
    axis.set_yticklabels(METRICS)
    axis.set_xticks([1, 10, 100, 1000], ["1×", "10×", "100×", "1,000×"])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.tick_params(axis="y", length=0, pad=4.5)
    axis.spines["left"].set_visible(False)


def make_figure(data):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.6,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .62,
        "axes.spines.top": False, "axes.spines.right": False, "axes.labelpad": 4.6,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .62, "ytick.major.width": .62,
        "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.major.pad": 3.5, "ytick.major.pad": 3.4,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    figure = plt.figure(figsize=(width_mm / 25.4, height_mm / 25.4), facecolor="white")
    left, right = 26.5, width_mm - 5
    start = left / width_mm
    span = (right - left) / width_mm
    timeline = figure.add_axes((start, 50 / height_mm, span, 38.5 / height_mm), label="a")
    daily = figure.add_axes((start, 12 / height_mm, span, 22.0 / height_mm), label="b")
    draw_timeline(timeline, data)
    draw_daily(daily, data)
    return figure


CAPTION = (
    "Fig. 8. Temporal decision workload and daily computational cost in the 37-node SUMO simulation. "
    "(a) Logged decision calls for 320 policy-controlled vehicles in 2-h bins, expressed as calls per hour "
    "on a logarithmic axis. Step lines and shading show the mean ± one sample standard deviation across "
    "five dual-system runs and four event-triggered LLM runs. The dashed line shows the Pure-LLM schedule "
    "of one call per vehicle per minute. Each bin includes its final minute. "
    "(b) Daily values from Table 5 divided by the dual-system mean for each metric. Whiskers for the two "
    "full-run policies show ± one sample standard deviation on this scale. Open diamonds show the scheduled "
    "Pure-LLM call count and the short-probe projections for tokens and wall-clock time. Grey whiskers show "
    "the reported extrapolated spreads for the latter two metrics. Total API calls in (b) also include "
    "reflection, schedule updates and retries for the full-run policies.\n"
)


def main():
    data = load_data()
    figure = make_figure(data)
    require_matplotlib_panel_alignment(figure, column_groups=[["a", "b"]], panel_ids=["a", "b"],
                                       require_panel_labels=True, strict=True,
                                       json_out=HERE / f"{STEM}.alignment.json")
    figure.savefig(HERE / f"{STEM}.pdf")
    figure.savefig(HERE / f"{STEM}.svg")
    figure.savefig(HERE / f"{STEM}.png", dpi=600)
    plt.close(figure)
    (HERE / f"{STEM}.caption.txt").write_text(CAPTION, encoding="utf-8")
    (HERE / f"{STEM}.source_data.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
