"""Compare within-vehicle changes in charging hours across the ten repeated workdays."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import ARMS, checksum, read_json, vehicle_hours
from stability import repeated_hours


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_behavioral_stability"
COHORTS = {"day1": "全部首日充电车辆", "COMMUTER": "私家车", "GIG_WORKER": "营运车"}


def describe_hours(hours, early_days, late_days):
    """hours[day, driver, hour] says whether any positive charge was metered."""
    n = hours.shape[1]
    changes = np.any(hours[1:] != hours[:-1], axis=2)
    result = {"vehicles": n, "daily_switches": changes.sum(axis=1).tolist()}
    fixed = {}
    for name, days in (("early", early_days), ("late", late_days)):
        # E.g. the three transitions ending on days 2, 3, 4 use days 1 through 4.
        if len(days) != 3 or days != list(range(days[0], days[-1] + 1)):
            raise ValueError("Expected a registered window of three consecutive transitions")
        daily = changes[np.array(days) - 2]
        block = hours[days[0] - 2:days[-1]]
        fixed[name] = repeated_hours(block)
        nonempty = block.any(axis=(0, 2))
        np.testing.assert_array_equal(fixed[name], ~daily.any(axis=0) & nonempty)
        result[name] = {"switches": int(daily.sum()), "comparisons": daily.size,
                        "fixed": int(fixed[name].sum()), "no_charge": int((~nonempty).sum())}
    early, late = fixed["early"], fixed["late"]
    result["four_day_routines"] = {
        "both_windows": int((early & late).sum()),
        "early_only": int((early & ~late).sum()),
        "late_only": int((~early & late).sum()),
        "neither": int((~early & ~late).sum()),
    }
    return result


def nightly_reflection_records(folder, ids, snapshots):
    """Match every dated call to its complete reply, pre-reflection state and rule writes."""
    nights = range(1, 11)
    index = pd.MultiIndex.from_product([nights, ids], names=["Day", "Agent_ID"])
    usage = pd.read_csv(folder / "llm_usage.csv", usecols=["Day", "Agent_ID", "Call_Type", "Raw_JSON"])
    calls = (usage.loc[usage.Call_Type.eq("reflection_evolution")]
             .set_index(["Day", "Agent_ID"]).sort_index()["Raw_JSON"])
    if not calls.index.equals(index):
        raise ValueError("Expected one dated reflection per driver per night")

    ordinal = Counter()
    rows = []
    with (folder / "api_replies.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            message = json.loads(line)
            content = message["content"]
            if '"new_energy_strategy"' not in content:
                continue
            driver = message["agent_id"]
            ordinal[driver] += 1
            night = ordinal[driver]
            if content.replace("\n", " ").replace("\r", " ")[:500] != calls.at[(night, driver)]:
                raise ValueError(f"Raw reply differs from the dated call for {driver} on night {night}")
            payload = json.loads(content)
            rules = payload["learned_rules"]
            if not isinstance(rules, list) or not all(isinstance(r, str) and r.strip() for r in rules):
                raise ValueError("Invalid reflection rule list")
            rows.append((night, driver, payload["new_energy_strategy"], len(rules),
                         payload["delta_anxiety"], payload["delta_price_sensitivity"]))
    result = (pd.DataFrame(rows, columns=["Day", "Agent_ID", "after", "rules",
                                         "delta_anxiety", "delta_price_sensitivity"])
              .set_index(["Day", "Agent_ID"]).sort_index())
    if not result.index.equals(index):
        raise ValueError("Incomplete raw reflection replies")

    for phase in ("opening", "closing"):
        profile = (snapshots.loc[snapshots.phase.eq(phase)].set_index(["day", "driver"])
                   .rename_axis(["Day", "Agent_ID"]).sort_index()["strategy"])
        if not profile.index.equals(index) or profile.isna().any():
            raise ValueError(f"Unexpected {phase} strategy snapshots")
        result[phase] = profile
    if not result.loc[1, "opening"].eq("CONVENIENCE_FIRST").all():
        raise ValueError("Unexpected initial energy strategy")
    # The closing snapshot precedes reflection. There is no day-11 opening snapshot.
    np.testing.assert_array_equal(result.opening, result.closing)
    np.testing.assert_array_equal(result.after.unstack().iloc[:-1], result.opening.unstack().iloc[1:])
    memory = pd.read_csv(folder / "raw_memories.csv", usecols=["Day", "Agent_ID", "Type"])
    writes = (memory.loc[memory.Type.eq("HEURISTIC") & memory.Agent_ID.isin(ids)]
              .groupby(["Day", "Agent_ID"]).size())
    if not writes.index.isin(index).all():
        raise ValueError("Unexpected day on a driver's heuristic write")
    np.testing.assert_array_equal(result.rules, writes.reindex(index, fill_value=0))
    return result


def reflection_categories(folder, ids, roles):
    """Summarize reflections that can be matched to the next workday's opening state."""
    snapshots = pd.read_csv(folder / "repeated_driver_states.csv")
    records = nightly_reflection_records(folder, ids, snapshots)
    states = records.opening.unstack()
    switches = records.after.ne(records.closing).unstack().iloc[:-1]
    first_changed = switches.iloc[0]
    held = states.loc[2:10].nunique().eq(1)
    results = {"daily_switches": switches.sum(axis=1).tolist(),
               "end_categories": states.loc[10].value_counts().to_dict()}
    for role, mask in (("all", np.ones(len(ids), dtype=bool)),
                       ("COMMUTER", roles == "COMMUTER"),
                       ("GIG_WORKER", roles == "GIG_WORKER")):
        members = np.array(ids)[mask]
        results[role] = {"vehicles": int(mask.sum()), "changed_first_night": int(first_changed[members].sum()),
                         "changed_first_night_then_held": int((first_changed[members] & held[members]).sum()),
                         "same_from_day_2": int(held[members].sum())}
    return results


def switch_percent(cohort, period):
    count = cohort[period]
    return 100 * count["switches"] / count["comparisons"]


def main():
    archive = read_json(ROOT / "results_scheduled/summary.json")
    previous = read_json(ROOT / "results_stability/stability_summary.json")
    protocol_path = ROOT / "protocol_scheduled.json"
    if checksum(protocol_path) != archive["protocol_sha256"] or previous["protocol_sha256"] != archive["protocol_sha256"]:
        raise ValueError("Registered workday protocol does not match validated runs")
    protocol = read_json(protocol_path)
    early_days = protocol["early_adjacent_day_transitions"]
    late_days = protocol["late_adjacent_day_transitions"]
    days = pd.read_csv(ROOT / "results_scheduled/driver_days.csv")
    if len(days) != 6400 or days.duplicated(["arm", "day", "driver"]).any():
        raise ValueError("Expected all 6,400 unique driver-days")
    report = {"seed": 42, "early_days": early_days, "late_days": late_days,
              "protocol_sha256": archive["protocol_sha256"], "source_manifests": archive["manifests"],
              "design": "Single paired fleet and seed, ten repetitions of one prescribed workday. "
                        "Subgroup and comparison windows fixed before simulation. Exact-hour switch rates, "
                        "occupational comparisons and persistence of reflection categories are retrospective.",
              "measure": "Driver switches if its set of nonempty clock hours of metered charging differs "
                         "from yesterday, including going from or to no charge. Fixed cohort selected on "
                         "common day 1. Each vehicle contributes three paired days to each period."}
    first_meters = {}
    ever_charged = {}
    for arm in ARMS:
        path = Path(archive["manifests"][arm]["path"])
        if checksum(path) != archive["manifests"][arm]["sha256"]:
            raise ValueError("Completed run manifest changed")
        run = read_json(path)
        if run["status"] != "completed" or run["completed_steps"] != 14400 or run["runtime"]["seed"] != 42:
            raise ValueError("Expected a complete ten-workday simulation with the main seed")
        ids = sorted(run["decision_population"]["selected_vehicle_ids"])
        driver_table = days.loc[days.arm.eq(arm)].pivot(index="day", columns="driver", values="kwh")
        if len(ids) != 320 or driver_table.columns.tolist() != ids:
            raise ValueError("Unexpected policy population")
        agent_input = run["inputs"]["agents_file"]
        if checksum(Path(agent_input["path"])) != agent_input["sha256"]:
            raise ValueError("Input vehicle roster changed")
        fleet = sorted(read_json(Path(agent_input["path"])), key=lambda item: item["id"])
        fleet_ids = pd.Index([item["id"] for item in fleet])
        positions = fleet_ids.get_indexer(ids)
        if min(positions) < 0:
            raise ValueError("Missing metered policy vehicle")
        roles = np.array([fleet[i]["profile"]["role_type"] for i in positions])
        kwh = vehicle_hours(path.parent, fleet_ids, 10)[:, positions, :]
        np.testing.assert_allclose(kwh.sum(axis=2), driver_table.to_numpy(), atol=1e-8, rtol=0)
        first_meters[arm] = kwh[0]
        active = kwh[0].sum(axis=1) > 0
        occupied = kwh > 0
        ever_charged[arm] = set(np.array(ids)[occupied.any(axis=(0, 2))])
        if active.sum() != archive["shared_first_day_positive_drivers"]:
            raise ValueError("The pretreatment charging subgroup changed")
        cohorts = {"all320": np.ones(len(ids), dtype=bool), "day1": active,
                   "COMMUTER": active & (roles == "COMMUTER"), "GIG_WORKER": active & (roles == "GIG_WORKER")}
        if (cohorts["COMMUTER"] | cohorts["GIG_WORKER"]).sum() != active.sum():
            raise ValueError("Role groups do not partition the pretreatment subgroup")
        report[arm] = {key: describe_hours(occupied[:, mask, :], early_days, late_days)
                       for key, mask in cohorts.items()}
        arm_results = report[arm]
        np.testing.assert_array_equal(arm_results["all320"]["daily_switches"],
                                      archive["paired_charging_hours"]["within_arm"][arm]["per_day"])
        np.testing.assert_array_equal(arm_results["day1"]["daily_switches"],
                                      [row["active_hours_changed"] for row in previous[arm]["daily"]])
        for category, value in arm_results["day1"]["four_day_routines"].items():
            if value != previous[arm]["routines"][category]:
                raise ValueError("Discrepancy from independently verified four-day windows")
        if any(arm_results["day1"][period]["no_charge"] for period in ("early", "late")):
            raise ValueError("A four-day zero-charging run needs separate interpretation")
        if arm == "full":
            report["nightly_categories"] = reflection_categories(path.parent, ids, roles)
    np.testing.assert_array_equal(first_meters["full"], first_meters["daily_reset"])
    report["distinct_ever_charged"] = len(set.union(*ever_charged.values()))
    rows = []
    for cohort, label in COHORTS.items():
        row = {"车辆": label, "辆数": report["full"][cohort]["vehicles"]}
        declines = {}
        for arm, name in (("full", "保留经验"), ("daily_reset", "每日重置")):
            group = report[arm][cohort]
            early, late = [switch_percent(group, period) for period in ("early", "late")]
            row[f"{name}早期（%）"] = round(early, 2)
            row[f"{name}后期（%）"] = round(late, 2)
            declines[arm] = early - late
        row["保留经验的额外降幅（百分点）"] = round(declines["full"] - declines["daily_reset"], 2)
        rows.append(row)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "table8_switching.csv", encoding="utf-8-sig", index=False, float_format="%.2f")
    (OUT / "behavioral_stability.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
