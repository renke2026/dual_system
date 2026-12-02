"""Estimate event-LLM wall time from archived short windows, reserving its 24 h run for validation."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

from evaluate_scaling import CASE, ROOT, SIZES, read, roster, sha, single_manifest


def donor_weights(target, source, strata):
    """Use observed vehicles directly and balance the additional vehicles within the original eight strata."""
    available = defaultdict(list)
    for driver in source:
        available[strata[driver]].append(driver)
    for drivers in available.values():
        drivers.sort(key=lambda d: sha256(d.encode("utf8")).digest())
    missing = Counter(strata[d] for d in target if d not in source)
    weights = Counter(d for d in target if d in source)
    for group, count in missing.items():
        donors = available[group]
        if not donors:
            raise ValueError(f"No short-window observations for stratum {group}")
        repeats, extra = divmod(count, len(donors))
        for i, driver in enumerate(donors):
            weights[driver] += repeats + int(i < extra)
    if sum(weights.values()) != len(target):
        raise ValueError("Incorrect number of represented drivers")
    return weights


def four_slot_time(frame, weights):
    """List-schedule the measured service times on four slots within one synchronous round."""
    loads = [0.0] * 4
    count = 0
    for row in frame.itertuples(index=False):
        for _ in range(weights.get(row.Agent_ID, 0)):
            first_free = loads.index(min(loads))
            loads[first_free] += row.API_Latency_ms / 1000
            count += 1
    return max(loads), count


def samples():
    source_path = single_manifest(CASE / "event_figure_run/event_figure_seed42")
    dual_path = single_manifest(CASE / "runs/seed42")
    event, dual = read(source_path), read(dual_path)
    # The calibration run continues into the next morning and freezes night-time
    # learning. Use daytime decisions before its first midnight only.
    check = dict(dual["scientific_settings"])
    check["simulation"] = dict(check["simulation"], days=2, end_hour=9, day_boundary="continuous")
    check["ablation"] = dict(check["ablation"], baseline_mode="event_llm",
                             baseline_no_cognitive_state=True, freeze_nightly_learning=True)
    event_model = event["scientific_settings"]["local_llm"]["gguf_file"]
    if not Path(event_model).samefile(check["local_llm"]["gguf_file"]):
        raise ValueError("Different model for calibration")
    check["local_llm"] = dict(check["local_llm"], gguf_file=event_model)
    if (event["effective_local_server"] != dual["effective_local_server"]
            or event["scientific_settings"] != check
            or event["source_sha256"] != dual["source_sha256"] or event["inputs"] != dual["inputs"]
            or event["runtime"]["seed"] != dual["runtime"]["seed"] or event["runtime"]["seed"] != 42
            or event["runtime"]["concurrency"] != 4 or event["reused_replies"] or dual["reused_replies"]
            or event["decision_population"]["selected_vehicle_ids"] != dual["decision_population"]["selected_vehicle_ids"]
            or event["scientific_settings"]["ablation"]["baseline_mode"] != "event_llm"
            or event["completed_steps"] != 1980 or event["physical_days"][0]["start"] != dual["physical_days"][0]["start"]):
        raise ValueError("The calibration trace is not the matched independent first workday")
    columns = ["Day", "Time", "Agent_ID", "Call_Type", "API_Latency_ms"]
    x = pd.read_csv(source_path.parent / "llm_usage.csv", usecols=columns)
    x = x.loc[(x.Day == 1) & (x.Call_Type == "decision")].copy()
    fields = x.Time.str.split(":", expand=True).astype(int)
    minute = fields[0] * 60 + fields[1]
    if not x.API_Latency_ms.gt(0).all() or not minute.between(0, 1439).all():
        raise ValueError("Invalid serving times")
    # Every phase selects one minute in each 6-min block, including hours with zero events.
    # Phase 0 is the primary specification, the other five quantify clock-window sensitivity.
    x["phase"] = (fields[1] % 6 - fields[0] - fields[1] // 6) % 6
    x["minute"] = minute
    x = x.sort_values(["minute", "Agent_ID"], kind="stable")
    bins = [list(block.groupby("minute", sort=True)) for _, block in x.groupby("phase", sort=True)]
    strata, ordered = roster(read(Path(dual["inputs"]["agents_file"]["path"])))
    night_source = set(ordered[:64])
    night = pd.read_csv(dual_path.parent / "llm_usage.csv", usecols=columns)
    night = night.loc[night.Agent_ID.isin(night_source) & night.Call_Type.str.startswith("reflection_")]
    if night.loc[night.Call_Type == "reflection_evolution", "Agent_ID"].nunique() != len(night_source):
        raise ValueError("Incomplete night sample")
    return source_path, dual_path, strata, ordered, bins, night


def projections(floor_s):
    source_path, night_path, strata, ordered, bins, night = samples()
    if len(bins) != 6:
        raise ValueError("Missing complementary time strata")
    day_source = set(ordered[:320])
    night_source = set(ordered[:64])
    rows = []
    for n in SIZES:
        target = ordered[:n]
        day_weights = donor_weights(target, day_source, strata)
        night_weights = donor_weights(target, night_source, strata)
        night_t, night_k = 0, 0
        for _, stage in night.sort_values("Agent_ID").groupby("Call_Type"):
            elapsed, count = four_slot_time(stage, night_weights)
            night_t += elapsed
            night_k += count
        estimates = []
        for grouped in bins:
            total, replies = 0.0, 0
            for _, call_batch in grouped:
                elapsed, count = four_slot_time(call_batch, day_weights)
                total += elapsed
                replies += count
            estimates.append(dict(total_wall_s=floor_s + 6*total + night_t,
                                  estimated_completed_replies=6*replies + night_k))
        rows.append(dict(n=n, primary=estimates[0], clock_window_sensitivity=estimates,
                         day_minute_sample_n=240, source_day_calls_in_primary=sum(len(v) for _, v in bins[0]),
                         sampled_night_vehicles=64, estimated_night_replies=night_k))
    return {
        "source_day": str(source_path), "source_day_sha256": sha(source_path),
        "source_night": str(night_path), "source_night_sha256": sha(night_path),
        "floor_s": floor_s, "rows": rows,
        "method": "Archived decision-serving latencies for 240 systematically spaced workday minutes "
                  "from the separate Figure 5 event trace, expanded sixfold. One minute per six-minute "
                  "block with a rotating offset by hour and block. At each minute, distribute jobs "
                  "onto four slots; sum these barrier times and the measured all-rule fixed-fleet floor. "
                  "Approximate event nighttime work using two shared reflection routines from 64 matched "
                  "seed-42 Table 5 dual-system vehicles; retain both stages. At N<=320 use corresponding "
                  "observed IDs; above 320 replicate sampled vehicle traces within the eight input strata. "
                  "The rule-only floor includes world setup. Fixed service rates and event mix within each "
                  "stratum across scale are assumptions. The five alternate phases are sensitivity checks, "
                  "not confidence intervals. Independent seed-42 Table 5 event-day clock used only for validation.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available", action="store_true")
    args = parser.parse_args()
    evidence = read(ROOT / ("available_results.json" if args.available else "scalability_results.json"))
    floors = [r["total_wall_s"] for r in evidence["full"] if r["n"] == 0]
    if floors:
        floor = floors[0]
    elif args.available:
        # Preview only. The final estimate requires the contemporaneous N=0 experiment.
        rule = read(single_manifest(CASE / "table7_behavioral/rule_runs/system1_only_seed42"))
        floor = rule["world_init_s"] + rule["controller_wall_s"]
    else:
        raise ValueError("No measured fixed physical baseline")
    model = projections(floor)
    anchor = evidence["event_anchor"]
    if model["source_day_sha256"] == anchor["manifest_sha256"]:
        raise ValueError("Calibration and validation use the same run")
    pred, = [r["primary"] for r in model["rows"] if r["n"] == 320]
    T, R = anchor["total_wall_s"], anchor["inference"]["captured_replies"]
    model["validation"] = dict(n=320, manifest=anchor["manifest"], measured_wall_s=T,
                               measured_completed_replies=R, predicted_wall_s=pred["total_wall_s"],
                               predicted_completed_replies=pred["estimated_completed_replies"],
                               wall_relative_error=(pred["total_wall_s"] - T)/T,
                               replies_relative_error=(pred["estimated_completed_replies"] - R)/R)
    filename = "available_event_estimates.json" if args.available else "event_estimates.json"
    (ROOT / filename).write_text(json.dumps(model, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(json.dumps(model["validation"], ensure_ascii=False))


if __name__ == "__main__":
    main()
