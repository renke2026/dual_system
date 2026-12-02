"""Ten observed workdays: cross-day retrieval, preference updates and episode outcomes.

The same single-seed, 320-driver runs supply all panels. Each marker is a
daily census of eligible records. Days, drivers and the shared network are
repeated observations; the curves are descriptive and are not smoothed.
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import ARMS, past_memory_check, read_json
from figure import ARM, configure, require_matplotlib_panel_alignment
from figure6_multiday import DAYS, OUT, PARAMETERS, ROOT, source_data
from figure6_state_persistence import heading


STEM = "figure6_memory_preferences_regret"
LABELS = ("SUCCESS", "ACCEPTABLE", "REGRET", "FAILURE")


def day_counts(folder, ids, archived_recall):
    """Reconcile decisions with retrieval provenance, and episodes with their memory writes."""
    usage = pd.read_csv(folder / "llm_usage.csv", keep_default_na=False)
    calls = usage[usage.Agent_ID.isin(ids) & usage.Call_Type.eq("decision")]
    dates = pd.Index(DAYS, name="day")
    daily = calls.groupby("Day").agg(decisions=("Agent_ID", "size"),
                                     decision_drivers=("Agent_ID", "nunique"))
    daily.index = daily.index.rename("day")
    if not daily.index.equals(dates):
        raise ValueError("Missing a workday in the decision log")
    # The matcher keeps complete, same-owner fragments seen earlier and absent
    # throughout the current day. An ambiguous or truncated fragment earns no hit.
    matched = past_memory_check(folder, ids)
    if matched["by_day"] != archived_recall["by_day"]:
        raise ValueError("Decision-level recall differs from the archived comparison")
    prior = pd.DataFrame(matched["by_day"]).set_index("day")
    pd.testing.assert_series_equal(prior.decisions, daily.decisions.iloc[1:])
    daily["decisions_with_prior_memory"] = prior.confirmed_prior.reindex(dates, fill_value=0)
    daily["drivers_with_prior_memory"] = prior.drivers_with_confirmed_prior.reindex(dates, fill_value=0)
    daily["prior_memory_pct"] = 100 * daily.decisions_with_prior_memory / daily.decisions

    episodes = pd.read_csv(folder / "episode_logs.csv", keep_default_na=False)
    episodes = episodes.loc[episodes.Agent_ID.isin(ids), ["Day", "Agent_ID", "Evaluation"]]
    if not episodes.Evaluation.isin(LABELS).all():
        raise ValueError("Unrecognised episode outcome")
    writes = pd.read_csv(folder / "raw_memories.csv", keep_default_na=False)
    writes = writes[writes.Agent_ID.isin(ids) & writes.Type.eq("EPISODE")].copy()
    writes["Evaluation"] = writes.Content_Str.str.extract(r"\[([A-Z_]+)\]$", expand=False)
    keys = ["Day", "Agent_ID", "Evaluation"]
    pd.testing.assert_series_equal(episodes.groupby(keys, dropna=False).size(),
                                   writes.groupby(keys, dropna=False).size())
    counts = pd.crosstab(episodes.Day, episodes.Evaluation).reindex(columns=LABELS, fill_value=0)
    counts.index = counts.index.rename("day")
    if not counts.index.equals(dates):
        raise ValueError("Missing a workday in the episode ledger")
    daily["evaluated_drivers"] = episodes.groupby("Day").Agent_ID.nunique()
    daily["evaluated_episodes"] = counts.sum(axis=1)
    for label in LABELS:
        daily[label.lower() + "_episodes"] = counts[label]
    # The original Table 7 denominator is evaluated episodes, not all calls or all drivers.
    daily["regret_rate_pct"] = 100 * (counts.REGRET + counts.FAILURE) / daily.evaluated_episodes
    return daily


def daily_source():
    # source_data checks the matching run manifests, all 320 IDs, 14,400 steps,
    # the frozen daily inputs, and night-ten updates against the reflection journal.
    original = source_data()
    summary = read_json(ROOT / "results_scheduled/summary.json")
    if original["arm_manifests"] != summary["manifests"] or original["protocol_sha256"] != summary["protocol_sha256"]:
        raise ValueError("The preference and outcome series came from different runs")
    rows = {}
    for arm in ARMS:
        manifest = Path(original["arm_manifests"][arm]["path"])
        ids = read_json(manifest)["decision_population"]["selected_vehicle_ids"]
        rows[arm] = day_counts(manifest.parent, ids, summary["earlier_memory_in_decisions"][arm])
    pd.testing.assert_series_equal(rows["full"].loc[1], rows["daily_reset"].loc[1])
    for parameter in PARAMETERS:
        values = original["nightly_preferences"][parameter]["mean_absolute_update"]
        if len(values) != len(DAYS) or not np.isfinite(values).all():
            raise ValueError("Incomplete preference trajectory")
        rows["full"]["mean_abs_" + parameter] = values
    return pd.concat(rows, names=["arm", "day"])


def plot_series(ax, values, label, color, style, marker, number, *, hollow=False):
    ax.plot(DAYS, values, color=color, linestyle=style, marker=marker, markersize=3.65,
            markerfacecolor="white" if hollow else color, markeredgewidth=.85, linewidth=1.45)
    ax.annotate(f"{label}  {number}", (10, values[-1]), xytext=(10, 0), textcoords="offset points",
                fontsize=7.4, color=color, ha="left", va="center", annotation_clip=False)


def plot(frame):
    configure()
    mpl.rcParams.update({"font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(3, 1, figsize=(183 / 25.4, 162 / 25.4), sharex=True)
    fig.subplots_adjust(left=.117, right=.776, top=.914, bottom=.083, hspace=.76)
    a, b, c = axes
    heading(a, "a", "决策中检索到往日记忆的比例", "按同一驾驶员的日志核实，每次 System 2 行为决策最多计一次", height=1.23)
    heading(b, "b", "驾驶偏好的每夜调整幅度", "保留跨日经验组，全部 320 辆车（含零调整）", height=1.23)
    heading(c, "c", "决策经历的后悔率", "后悔或失败的经历数除以当天全部已评价经历数", height=1.23)
    a.set(ylabel="决策占比（%）", ylim=(-4, 103), yticks=[0, 25, 50, 75, 100])
    b.set(ylabel="平均绝对调整量", ylim=(-.0008, .025),
          yticks=[0, .005, .010, .015, .020, .025])
    c.set(ylabel="后悔率（%）", ylim=(-.6, 20), yticks=[0, 5, 10, 15, 20],
          xlabel="工作日（b 对应当晚的反思）")
    for ax in axes:
        ax.set(xlim=(.86, 10.14), xticks=DAYS)
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(axis="y", color="#DDE5E8", linewidth=.45)
    for arm in ARMS:
        daily = frame.xs(arm)
        label, color, style, marker = ARM[arm]
        for ax, column in [(a, "prior_memory_pct"), (c, "regret_rate_pct")]:
            values = daily[column].to_numpy()
            plot_series(ax, values, label, color, style, marker, f"{values[-1]:.1f}%",
                        hollow=arm == "daily_reset")
    for parameter, (label, color, marker, style) in PARAMETERS.items():
        values = frame.xs("full")["mean_abs_" + parameter].to_numpy()
        plot_series(b, values, label, color, style, marker, f"{values[-1]:.4f}")
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, axes=list(axes), panel_ids=["a", "b", "c"], strict=True,
        tolerance_pt=1.5, require_panel_labels=True, json_out=ROOT / "qa" / f"{STEM}_alignment.json")
    fig.savefig(OUT / f"{STEM}.pdf")
    fig.savefig(OUT / f"{STEM}.svg")
    fig.savefig(OUT / f"{STEM}.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    frame = daily_source()
    plot(frame)
    frame.to_csv(OUT / f"{STEM}.csv", encoding="utf-8-sig", float_format="%.10g")
