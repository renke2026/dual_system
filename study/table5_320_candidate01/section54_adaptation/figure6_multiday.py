"""Figure 6 from the ten-workday study of repeated charging and nightly reflection."""
from pathlib import Path
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import ARMS, checksum, read_json
from behavioral_stability import COHORTS, nightly_reflection_records, switch_percent
from figure import ARM, INK, configure, require_matplotlib_panel_alignment
from stability import TOL


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_stability"
DAYS = list(range(1, 11))
FIGURE = "figure6_ten_night_stability"
PARAMETERS = {
    "price_sensitivity": ("价格敏感度", "#346E91", "o", "-"),
    "anxiety": ("续航焦虑", "#B76C45", "^", "--"),
}


def cohort_changes(hours):
    """Count the same three day-to-day comparisons per vehicle in each window and arm."""
    if len(hours["early_days"]) != len(hours["late_days"]):
        raise ValueError("The windows must contain equal numbers of transitions")
    for arm in ARMS:
        groups = hours[arm]
        if groups["day1"]["vehicles"] != groups["COMMUTER"]["vehicles"] + groups["GIG_WORKER"]["vehicles"]:
            raise ValueError("Vehicle types do not partition the first-day chargers")
        np.testing.assert_array_equal(groups["day1"]["daily_switches"],
                                      np.add(groups["COMMUTER"]["daily_switches"], groups["GIG_WORKER"]["daily_switches"]))
    rows = []
    for key, label in COHORTS.items():
        vehicles = hours["full"][key]["vehicles"]
        comparisons = vehicles * len(hours["early_days"])
        row = {"group": key, "label": label, "vehicles": vehicles, "comparisons_per_window": comparisons}
        declines = {}
        for arm in ARMS:
            group = hours[arm][key]
            if group["vehicles"] != vehicles:
                raise ValueError("Unequal cohort sizes across arms")
            row[arm] = {}
            for period in ("early", "late"):
                daily = np.asarray(group["daily_switches"])[np.array(hours[period + "_days"]) - 2]
                summary = group[period]
                if summary["comparisons"] != comparisons or summary["switches"] != daily.sum():
                    raise ValueError("An aggregated switching count differs from its daily records")
                row[arm][period] = {"changed": summary["switches"], "pct": switch_percent(group, period)}
            declines[arm] = row[arm]["early"]["changed"] - row[arm]["late"]["changed"]
        # Compute the contrast from counts before rounding any printed percentages.
        row["extra_decline_pp"] = 100 * (declines["full"] - declines["daily_reset"]) / comparisons
        rows.append(row)
    return rows


def summarize_reflections(records):
    same = records.after.eq(records.closing).unstack()
    rules = records.rules.unstack()
    post = records.after.unstack()
    held_first_output = post.eq(post.iloc[0], axis="columns").all()
    changed_first = ~same.iloc[0]
    return {
        "nights": same.index.tolist(),
        "reflections": len(records),
        "kept_orientation": same.sum(axis=1).tolist(),
        "changed_orientation": (~same).sum(axis=1).tolist(),
        "kept_with_rule_write": (same & rules.gt(0)).sum(axis=1).tolist(),
        "kept_without_rule_write": (same & rules.eq(0)).sum(axis=1).tolist(),
        "any_rule_writers": rules.gt(0).sum(axis=1).tolist(),
        "rule_records_written": rules.sum(axis=1).tolist(),
        "held_first_output_through_night_10": int(held_first_output.sum()),
        "changed_on_first_night": int(changed_first.sum()),
        "changed_first_then_held_through_night_10": int((held_first_output & changed_first).sum()),
        "final_orientations": post.iloc[-1].value_counts().to_dict(),
    }


def ten_night_outcomes(folder, snapshot, ids, replies):
    """Count actual updates, including those recorded after the last workday."""
    journal = pd.read_csv(folder / "agent_evolution.csv")
    journal = journal.loc[journal.Agent_ID.isin(ids)].set_index(["Day", "Agent_ID"]).sort_index()
    before = (snapshot.loc[snapshot.phase.eq("closing")].set_index(["day", "driver"])
              .rename_axis(["Day", "Agent_ID"]).sort_index())
    if not journal.index.equals(replies.index) or not before.index.equals(replies.index):
        raise ValueError("Expected each selected driver's pre-reflection and post-reflection records on every night")
    changed = {"orientation": replies.closing.ne(replies.after).unstack()}
    preference = {}
    for key, column in (("anxiety", "Anxiety"), ("price_sensitivity", "PriceSens")):
        old = before[key]
        proposal = pd.to_numeric(replies["delta_" + key])
        if not old.between(0, 1).all() or not proposal.between(-.1, .1).all():
            raise ValueError("Out-of-range preference or proposed update")
        applied = (old + proposal).clip(0, 1)
        # The evolution journal records the implemented update at three decimals.
        # The next day's opening snapshot preserves full precision for nights 1–9.
        np.testing.assert_allclose(old, journal["Old_" + column], atol=.000501, rtol=0)
        np.testing.assert_allclose(proposal, journal["Delta_" + column], atol=.000501, rtol=0)
        np.testing.assert_allclose(applied, journal["New_" + column], atol=.000501, rtol=0)
        opening = (snapshot.loc[snapshot.phase.eq("opening")]
                   .pivot(index="day", columns="driver", values=key).loc[DAYS, ids])
        np.testing.assert_allclose(old.unstack(), opening, atol=1e-12, rtol=0)
        np.testing.assert_allclose(applied.unstack().iloc[:-1], opening.iloc[1:], atol=1e-12, rtol=0)
        steps = (applied - old).abs().unstack()
        changed[key] = steps.gt(TOL)
        observed_steps = (journal["New_" + column] - journal["Old_" + column]).abs().unstack()
        np.testing.assert_array_equal(changed[key], observed_steps.gt(TOL))
        boundary = applied.le(TOL) | applied.ge(1 - TOL)
        blocked = ((old.le(TOL) & proposal.lt(-TOL)) | (old.ge(1 - TOL) & proposal.gt(TOL))).unstack()
        adjusted_then_held = changed[key].loc[1:5].any() & ~changed[key].loc[6:10].any()
        preference[key] = {
            "mean_absolute_update": steps.mean(axis=1).tolist(),
            "early_mean_absolute_update": float(steps.loc[1:5].to_numpy().mean()),
            "late_mean_absolute_update": float(steps.loc[6:10].to_numpy().mean()),
            "opening_mean": float(opening.loc[1].mean()),
            "nightly_post_update_mean": applied.groupby(level="Day").mean().tolist(),
            "adjusted_then_held_at_boundary": int((adjusted_then_held & boundary.unstack().loc[10]).sum()),
            "adjusted_then_held_with_late_outward_step_blocked": int((adjusted_then_held & blocked.loc[6:10].any()).sum()),
        }
    changed["joint"] = changed["orientation"] | changed["anxiety"] | changed["price_sensitivity"]
    trajectories = {}
    for key, changes in changed.items():
        early = changes.loc[1:5].any()
        late = changes.loc[6:10].any()
        never = int((~early & ~late).sum())
        persisted = int((early & ~late).sum())
        still_adjusting = int(late.sum())
        if never + persisted + still_adjusting != len(ids):
            raise ValueError("Each driver must occur in exactly one trajectory group")
        trajectories[key] = {"never_changed": never, "early_change_then_held": persisted,
                             "any_late_change": still_adjusting, "any_early_change": int(early.sum())}
    return preference, trajectories


def source_data():
    protocol = ROOT / "protocol_scheduled.json"
    hours = read_json(ROOT / "results_behavioral_stability/behavioral_stability.json")
    archive = read_json(OUT / "stability_summary.json")
    if not (checksum(protocol) == archive["protocol_sha256"] == hours["protocol_sha256"]):
        raise ValueError("Inconsistent workday protocol")
    if archive["source_manifests"] != hours["source_manifests"]:
        raise ValueError("The panels refer to different runs")
    records = hours["source_manifests"]
    runs = {}
    for arm, record in records.items():
        path = Path(record["path"])
        if checksum(path) != record["sha256"]:
            raise ValueError("Run manifest differs from the validated file")
        run = read_json(path)
        if run["status"] != "completed" or run["runtime"]["seed"] != 42 or run["completed_steps"] != 14400:
            raise ValueError("Expected the two complete ten-workday simulations")
        runs[arm] = sorted(run["decision_population"]["selected_vehicle_ids"])
    ids = runs["full"]
    if len(set(ids)) != 320 or ids != runs["daily_reset"]:
        raise ValueError("Expected the same 320 vehicles in each arm")
    folder = Path(records["full"]["path"]).parent
    snapshot = pd.read_csv(folder / "repeated_driver_states.csv")
    opening = snapshot.loc[snapshot.phase.eq("opening")].copy()
    expected_index = pd.MultiIndex.from_product([DAYS, ids], names=["day", "driver"])
    if not opening.set_index(["day", "driver"]).sort_index().index.equals(expected_index):
        raise ValueError("Expected one opening record per day and driver")
    data = {
        "seed": 42, "days": DAYS, "vehicles": len(ids), "arm_manifests": records,
        "protocol_sha256": archive["protocol_sha256"], "early": hours["early_days"], "late": hours["late_days"],
        "cohort_changes": cohort_changes(hours), "preferences": {}, "charging": {},
        "panel_a_measure": "All 320 drivers. Nights 1–5 and 6–10 are equal retrospective observation windows. "
                           "Any applied change within a window counts, even if subsequently reversed. "
                           "Joint means at least one of the two preference coefficients or the orientation changed. "
                           "The three classes are mutually exclusive and exhaustive. Numeric equality uses "
                           "1e-10 only for floating-point noise and is verified against the actual evolution journal.",
        "panel_b_measure": "For each of ten nighttime reflections, mean absolute implemented change of each "
                           "coefficient across the same 320 drivers, including zero changes. The first nine "
                           "also equal the changes between consecutive morning snapshots.",
        "panel_c_measure": "Same selected vehicle's categorical charging orientation immediately before and "
                           "after each night's reflection. Both stack segments use all 320 assigned drivers "
                           "as denominator and distinguish whether a heuristic rule was written that night. "
                           "Rules count log entries, not distinct statements. The first nine outputs were "
                           "also matched to next-morning states. Night ten is the final recorded reflection.",
        "design": "All panels follow the same 320 drivers in the experience-retention arm over ten "
                  "repetitions of one fixed workday at seed 42. The daily initial SoC and trips are prescribed. "
                  "The five-night split and analyses of reflection outputs are retrospective. "
                  "No post-night-10 workday is observed.",
    }
    for field in PARAMETERS:
        values = opening.pivot(index="day", columns="driver", values=field).loc[DAYS, ids]
        if values.isna().any().any() or not values.ge(0).all().all() or not values.le(1).all().all():
            raise ValueError("Missing or invalid preference")
        steps = values.diff().iloc[1:].abs()
        expected = [row[field + "_applied"] for row in archive["full"]["daily"]]
        np.testing.assert_allclose(steps.mean(axis=1), expected, atol=1e-12, rtol=0)
        data["preferences"][field] = {
            "updated": steps.gt(TOL).sum(axis=1).tolist(),
            "mean_absolute_update": steps.mean(axis=1).tolist(),
            "mean_level": values.mean(axis=1).tolist(),
            "at_boundary": (values.le(TOL) | values.ge(1 - TOL)).sum(axis=1).tolist(),
        }
    common_size = hours["full"]["day1"]["vehicles"]
    for arm in ARMS:
        group = hours[arm]["day1"]
        if common_size != group["vehicles"]:
            raise ValueError("Different denominators for realized charging behaviour")
        counts = np.array(group["daily_switches"], dtype=int)
        expected = [row["active_hours_changed"] for row in archive[arm]["daily"]]
        np.testing.assert_array_equal(counts, expected)
        data["charging"][arm] = {
            "vehicles": common_size, "changed": counts.tolist(),
            "changed_early_pct": 100 * counts[np.array(data["early"]) - 2].mean() / common_size,
            "changed_late_pct": 100 * counts[np.array(data["late"]) - 2].mean() / common_size,
            "distinct_changed_late": common_size - group["late"]["fixed"] - group["late"]["no_charge"],
        }
    replies = nightly_reflection_records(folder, ids, snapshot)
    reflections = summarize_reflections(replies)
    np.testing.assert_array_equal(reflections["changed_orientation"][:-1], hours["nightly_categories"]["daily_switches"])
    np.testing.assert_array_equal(reflections["kept_orientation"],
                                  np.add(reflections["kept_with_rule_write"], reflections["kept_without_rule_write"]))
    data["reflections"] = reflections
    data["nightly_preferences"], data["trajectories"] = ten_night_outcomes(folder, snapshot, ids, replies)
    for key in PARAMETERS:
        np.testing.assert_allclose(data["nightly_preferences"][key]["mean_absolute_update"][:-1],
                                   data["preferences"][key]["mean_absolute_update"], atol=1e-12, rtol=0)
    return data


def plot_trajectories(ax, trajectories, n):
    rows = (("orientation", "充电取向"), ("anxiety", "续航焦虑"),
            ("price_sensitivity", "价格敏感度"), ("joint", "三项联合判断"))
    parts = (("never_changed", "十夜均未调整", "#D2DCE0", INK),
             ("early_change_then_held", "前五夜有调整，后五夜保持", ARM["full"][1], "white"),
             ("any_late_change", "后五夜仍有调整", "#ECD0B8", INK))
    ax.set(xlim=(-.19 * n, n), ylim=(-.55, 3.55), xticks=np.linspace(0, n, 5), yticks=[],
           xlabel="车辆数")
    ax.xaxis.set_label_coords((.5 + .19) / 1.19, -.22)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_bounds(0, n)
    ax.axhline(.52, lw=.55, color="#D5DEE2", zorder=0)
    ys = np.array([3.0, 2.1, 1.2, -.1])
    starts = np.zeros(len(rows), dtype=int)
    for key, label, color, text_color in parts:
        counts = np.array([trajectories[field][key] for field, _ in rows])
        ax.barh(ys, counts, left=starts, height=.57, color=color, label=label,
                edgecolor="white", linewidth=.55, zorder=1)
        for y, left, count in zip(ys, starts, counts, strict=True):
            if count:
                ax.text(left + count / 2, y, str(count), ha="center", va="center",
                        fontsize=7.6, color=text_color, zorder=3)
        starts += counts
    np.testing.assert_array_equal(starts, np.full(len(rows), n))
    for y, (field, label) in zip(ys, rows, strict=True):
        ax.text(-.188 * n, y, label, ha="left", va="center", fontsize=7.7,
                fontweight="bold" if field == "joint" else "normal", color=INK)
    ax.legend(loc="center right", bbox_to_anchor=(1, 1.095), ncol=3, fontsize=7.05,
              handlelength=1.1, handletextpad=.4, borderaxespad=0, columnspacing=1.2)


def figure(data, *, panel_a=None, filename=FIGURE):
    configure()
    mpl.rcParams.update({"font.family": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                         "pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 8,
                         "axes.labelsize": 7.7, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2})
    fig = plt.figure(figsize=(183 / 25.4, 135 / 25.4))
    left_margin = .102 if panel_a is None else .140
    grid = fig.add_gridspec(2, 2, left=left_margin, right=.976, top=.876, bottom=.133,
                            height_ratios=(1.17, 1), hspace=.80, wspace=.39)
    a = fig.add_subplot(grid[0, :])
    b = fig.add_subplot(grid[1, 0])
    c = fig.add_subplot(grid[1, 1])
    n = data["vehicles"]
    reflections = data["reflections"]
    first_night_followup = (f"首夜改选的 {reflections['changed_on_first_night']} 辆中，"
                            f"{reflections['changed_first_then_held_through_night_10']} 辆随后九夜均保持")
    a_heading, a_detail = (("十夜内逐车偏好与充电取向的变化", f"每行 {n} 辆 · 最后一行以任一项变化计为调整")
                           if panel_a is None else panel_a[:2])
    for ax, letter, heading, detail in (
        (a, "a", a_heading, a_detail),
        (b, "b", "驾驶偏好的跨日调整幅度", f"{n} 辆 · 保留跨日经验"),
        (c, "c", "夜间反思前后的充电取向保持率", first_night_followup),
    ):
        ax.text(0, 1.225, letter, transform=ax.transAxes, weight="bold", fontsize=10,
                ha="left", va="baseline")
        ax.annotate(heading, xy=(0, 1.225), xycoords="axes fraction", xytext=(12, 0),
                    textcoords="offset points", annotation_clip=False, ha="left", va="baseline",
                    fontsize=8.15, fontweight="bold")
        if detail:
            ax.text(0, 1.075, detail, transform=ax.transAxes, color="#536570", ha="left", fontsize=7.1)
    if panel_a is None:
        plot_trajectories(a, data["trajectories"], n)
    else:
        panel_a[2](a)
    for ax in (b, c):
        ax.grid(axis="y", color="#DAE2E6", linewidth=.48)
    b.set(xlim=(.71, 10.29), xticks=data["days"], xlabel="夜间反思轮次",
          ylim=(0, .025), yticks=[0, .005, .010, .015, .020, .025], ylabel="平均绝对调整量")
    days = np.array(data["days"])
    for field, (label, color, marker, style) in PARAMETERS.items():
        adjustments = data["nightly_preferences"][field]["mean_absolute_update"]
        b.plot(days, adjustments, color=color, label=label,
               ls=style, marker=marker, ms=3.5, lw=1.45)
        b.annotate(f"{adjustments[-1]:.4f}", xy=(days[-1], adjustments[-1]), xytext=(5, 0),
                   textcoords="offset points", ha="left", va="center", fontsize=7.1, color=color)
    nights = np.asarray(reflections["nights"])
    kept = np.asarray(reflections["kept_orientation"])
    with_write = np.asarray(reflections["kept_with_rule_write"]) * 100 / n
    without_write = np.asarray(reflections["kept_without_rule_write"]) * 100 / n
    c.set(xlim=(.38, 10.62), xticks=nights, xlabel="夜间反思轮次",
          ylim=(0, 117), yticks=[0, 25, 50, 75, 100], ylabel=f"占全部 {n} 辆车的比例（%）")
    c.bar(nights, with_write, width=.71, color=ARM["full"][1], label="写入经验规则", zorder=2)
    c.bar(nights, without_write, bottom=with_write, width=.71, color="#C1D4DB", label="未写入经验规则", zorder=2)
    c.text(nights[0] - .29, kept[0] * 100 / n + 3.1, f"{kept[0]} 辆", ha="left", va="bottom",
           color=INK, fontsize=6.7)
    trailing = int(np.cumprod((kept == n)[::-1]).sum())
    for night, count in zip(nights[1:len(nights) - trailing], kept[1:len(nights) - trailing], strict=True):
        c.text(night, count * 100 / n + 2, str(count), ha="center", va="bottom", color=INK, fontsize=6.7)
    if trailing >= 2:
        start, stop = nights[-trailing], nights[-1]
        c.plot([start, start, stop, stop], [102.3, 104.6, 104.6, 102.3], color=INK, lw=.65)
        c.text((start + stop) / 2, 107.1, f"连续 {trailing} 夜均为 {n}/{n}", ha="center", va="bottom",
               fontsize=6.8, color=INK)
    for ax in (b, c):
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.36),
                  borderaxespad=0, fontsize=6.9, handlelength=1.55,
                  columnspacing=.75, handletextpad=.36)

    fig.canvas.draw()
    audit_name = 'ten_night_stability' if filename == FIGURE else filename
    require_matplotlib_panel_alignment(fig, axes=[a, b, c], panel_ids=list("abc"), strict=True,
                                       tolerance_pt=1.5, require_panel_labels=True,
                                       json_out=ROOT / f"qa/{audit_name}_alignment.json")
    fig.savefig(OUT / f"{filename}.pdf")
    fig.savefig(OUT / f"{filename}.svg")
    fig.savefig(OUT / f"{filename}.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = source_data()
    figure(data)
    figure_keys = ("seed", "days", "vehicles", "arm_manifests", "protocol_sha256", "design",
                   "panel_a_measure", "panel_b_measure", "panel_c_measure",
                   "trajectories", "nightly_preferences", "reflections")
    (OUT / f"{FIGURE}_data.json").write_text(
        json.dumps({key: data[key] for key in figure_keys}, ensure_ascii=False, allow_nan=False, indent=2),
        encoding="utf8")
