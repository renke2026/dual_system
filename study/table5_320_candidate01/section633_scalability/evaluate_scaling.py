"""Reconcile full-day timers, model receipts, vehicle meters and external hourly profiles."""
import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
import json
import random
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from run_scaling import CASE, ROOT, SIZES, SOURCE, read, sha

PROJECT = CASE.parent / "dualfuxian" / "dualsystem-实验"
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(SOURCE))
from distribution_metrics import hourly_share_fit
from nanjing_foundation_evidence import charging_starts
from scripts.paper_tables import validate_reply_trace


def roster(fleet):
    strata = {v["id"]: tuple(v["profile"][k] for k in ("role_type", "price_trait", "anxiety_trait"))
              for v in fleet}
    groups = defaultdict(list)
    for vehicle, key in strata.items():
        groups[key].append(vehicle)
    rng = random.Random(42)
    pools = [sorted(groups[key]) for key in sorted(groups)]
    for pool in pools:
        rng.shuffle(pool)
    ordered = [v for row in zip_longest(*pools) for v in row if v is not None]
    return strata, ordered


def single_manifest(parent):
    path, = parent.glob("attempt_*/results/*/run_manifest.json")
    return path


def topology(manifest):
    day, = manifest["physical_days"]
    grid, = manifest["distribution_network"]["days"]
    bg, = manifest["background_traffic"]["days"]
    activities, = manifest["controlled_activities"]
    road, = manifest["sumo_road_use"]["days"]
    day_start, day_end = pd.to_datetime([day["start"]["time"], day["end"]["time"]])
    if (day_end - day_start != pd.Timedelta("1d") or day_start.hour or day_start.minute
            or grid["solver_steps"] != {"optimal": 1440}
            or max(abs(x) for x in day["balance_error_kwh"].values()) > 1e-4):
        raise ValueError("Incomplete day, power-flow coverage or energy balance")
    return dict(grid_solves=sum(grid["solver_steps"].values()), background_cars=manifest["background_traffic"]["vehicles"],
                available_evs=manifest["sumo_road_use"]["controlled_vehicles"],
                assigned_ev_legs=activities["scheduled_for_day"], assigned_road_only_legs=bg["scheduled_for_day"],
                arrived_ev_legs=activities["arrived_during_day"], arrived_road_only_legs=bg["arrived_during_day"],
                sumo_submitted_legs=road["submitted_legs"], start=str(day_start), end=str(day_end))


def validate(path, m, ref, n, ordered, mode):
    rt, sci = m["runtime"], m["scientific_settings"]
    expected = dict(ref["scientific_settings"])
    expected["simulation"] = dict(expected["simulation"], policy_vehicles=n)
    expected["ablation"] = dict(expected["ablation"], baseline_mode=mode, baseline_no_cognitive_state=mode == "event_llm")
    # Archived jobs use both the project cache junction and its actual Windows path.
    model_path = sci["local_llm"]["gguf_file"]
    if not Path(model_path).samefile(expected["local_llm"]["gguf_file"]):
        raise ValueError("Different inference weights on disk")
    expected["local_llm"] = dict(expected["local_llm"], gguf_file=model_path)
    if not (m["status"] == "completed" and m["error_type"] is None and m["completed_steps"] == m["expected_steps"] == 1440
            and rt == ref["runtime"] and sci == expected and m["protocol"] == ref["protocol"]
            and m["replay_source"] is None and m["reused_replies"] == m["new_remote_calls"] == 0
            and m["inputs"] == ref["inputs"] and m["source_sha256"] == ref["source_sha256"]
            and m["physical_days"][0]["start"] == ref["physical_days"][0]["start"]):
        raise ValueError(f"Workload, scientific settings or initial state differ in {path}")
    pop = m["decision_population"]
    expected_counts = {k: v for k, v in {"pure_rule": len(ordered) - n, mode: n}.items() if v}
    if pop["policies"] != expected_counts or pop["selected_vehicle_ids"] != sorted(ordered[:n]):
        raise ValueError(f"Unexpected policy allocation in {path}")
    if n and (m["effective_local_server"] != ref["effective_local_server"]
              or m["local_model_provenance"]["gguf_sha256"] != ref["local_model_provenance"]["gguf_sha256"]):
        raise ValueError("The model weights or serving configuration differ")


def model_work(folder, manifest, selected):
    folder = Path(folder)
    calls = pd.read_csv(folder / "llm_usage.csv")
    ops = manifest["operations_by_day"].get("1", {})
    attempts = ops.get("api_attempts", 0)
    if selected or (folder / "api_replies.jsonl").exists():
        validate_reply_trace(folder, manifest)
    if (len(calls) != manifest["new_local_calls"] or len(calls) > attempts
            or not set(calls.Agent_ID) <= set(selected) or not set(calls.Day) <= {1}
            or not (calls.Prompt_Tokens + calls.Completion_Tokens).eq(calls.Total_Tokens).all()):
        raise ValueError("Unreconciled model calls or token counts")
    if not selected and (attempts or len(calls)):
        raise ValueError("The rule-only floor used the LLM")
    freq = calls.Call_Type.value_counts().to_dict()
    nightly_drivers = calls.loc[calls.Call_Type.eq("reflection_evolution"), "Agent_ID"]
    if freq.get("reflection_evolution", 0) != len(selected) or set(nightly_drivers) != set(selected):
        raise ValueError("Daily reflection did not cover all assigned policy vehicles")
    return dict(attempts=attempts, captured_replies=len(calls), daytime_decisions=freq.get("decision", 0),
                daytime_decision_drivers=int(calls.loc[calls.Call_Type.eq("decision"), "Agent_ID"].nunique()),
                nightly_evolution=freq.get("reflection_evolution", 0), nightly_schedule=freq.get("reflection_schedule", 0),
                prompt_tokens=int(calls.Prompt_Tokens.sum()) + ops.get("discarded_prompt_tokens", 0),
                completion_tokens=int(calls.Completion_Tokens.sum()) + ops.get("discarded_completion_tokens", 0))


def hourly_meters(folder, vehicle_ids):
    meters = pd.read_csv(folder / "agent_loads.csv", usecols=["Day", "Time", "Agent_ID", "Load_kW"],
                         dtype={"Time": "category", "Agent_ID": "category"})
    n = len(vehicle_ids)
    if len(meters) != n * 1440 or not meters.Day.eq(1).all() or not np.isfinite(meters.Load_kW).all() or meters.Load_kW.min() < 0:
        raise ValueError("Invalid number, sign or coverage of vehicle meter intervals")
    times = meters.Time.cat
    parsed = pd.to_datetime(times.categories, format="%H:%M")
    minute = ((parsed.hour * 60 + parsed.minute - 1) % 1440).to_numpy()[times.codes]
    driver = pd.Categorical(meters.Agent_ID, categories=vehicle_ids).codes.astype(np.int64)
    if driver.min() < 0 or not (np.bincount(driver * 1440 + minute, minlength=n * 1440) == 1).all():
        raise ValueError("Missing or duplicate per-vehicle meter interval")
    hourly = np.bincount(driver * 24 + minute // 60, weights=meters.Load_kW.to_numpy() / 60,
                         minlength=n * 24).reshape(n, 24)
    grid = pd.read_csv(folder / "grid_intervals.csv")
    start, end = pd.to_datetime(grid.Start), pd.to_datetime(grid.End)
    if (len(grid) != 1440 or not grid.Day.eq(1).all()
            or not (end-start).eq(pd.Timedelta(minutes=1)).all()
            or not start.diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all() or start.iloc[0].hour != 0):
        raise ValueError("Non-contiguous grid ledger")
    grid_kwh = ((grid.Agent_Charging_MW + grid.Background_Charging_MW) * 1000 / 60).groupby(start.dt.hour).sum()
    # The vehicle log prints kW to two decimals. Check each hour independently.
    np.testing.assert_allclose(hourly.sum(axis=0), grid_kwh, rtol=0, atol=n*.005 + .001)
    return hourly, grid_kwh


def profiles(vehicles, vehicle_ids, strata, meters, events, refs):
    subset = set(vehicles)
    fleet_n = Counter(strata.values())
    cohort_n = Counter(strata[v] for v in subset)
    if set(cohort_n) != set(fleet_n):
        raise ValueError("An empirical comparison would omit a sampling stratum")
    weights = [fleet_n[strata[v]] / cohort_n[strata[v]] if v in subset else 0 for v in vehicle_ids]
    energy = np.asarray(weights) @ meters
    rows = [r for r in events if r["ID"] in subset]
    starts = charging_starts(rows)["COMMUTER"]
    count = np.add(starts["FCS"], starts["SCS"])
    energy_fit = hourly_share_fit(energy, refs["energy"]["percent_by_hour"])
    starts_fit = hourly_share_fit(count, refs["starts"]["percent_by_hour"])
    if energy_fit is None or starts_fit is None:
        raise ValueError("Missing metered energy or charging starts for an empirical curve")
    return dict(vehicles=len(subset), role_counts=dict(Counter(strata[v][0] for v in subset)),
                private_starts=int(count.sum()), private_starts_hourly=count.tolist(), energy_stratified_kwh=energy.tolist(),
                fleet_energy_fit=energy_fit, private_starts_fit=starts_fit)


def score(path, ref, n, ordered, strata, refs, mode="full"):
    m = read(path)
    validate(path, m, ref, n, ordered, mode)
    folder = path.parent
    physical = topology(m)
    if (physical["background_cars"], physical["available_evs"], physical["assigned_ev_legs"],
            physical["assigned_road_only_legs"]) != (8653, 1111, 2597, 17407):
        raise ValueError("Exogenous fleet or trip demand changed")
    selected = ordered[:n]
    work = model_work(folder, m, selected)
    t = m["world_init_s"] + m["controller_wall_s"]
    if abs(t - m["wall_s"]) > 1:
        raise ValueError("External and inner full-day timers disagree by more than one second")
    stats = ET.parse(folder / "sumo/statistics_day_01.xml").getroot()
    perf, road = stats.find("performance").attrib, stats.find("vehicles").attrib
    if (tuple(float(perf[key]) for key in ("begin", "end", "duration")) != (0., 86400., 86400.)
            or int(road["loaded"]) != physical["sumo_submitted_legs"]):
        raise ValueError("Native SUMO clock or submitted demand differs from the simulation ledger")
    physical.update(sumo_simulated_seconds=float(perf["duration"]),
                    sumo_session_wall_s=float(perf["clockDuration"]),
                    sumo_inserted=int(road["inserted"]), sumo_running_at_cutoff=int(road["running"]),
                    sumo_waiting_at_cutoff=int(road["waiting"]))
    result = dict(n=n, mode=mode, manifest=str(path), manifest_sha256=sha(path), world_init_s=m["world_init_s"],
                  controller_wall_s=m["controller_wall_s"], total_wall_s=t, manifest_wall_s=m["wall_s"],
                  seconds_per_assigned_ev=(t/n if n else None), physical=physical, inference=work)
    vehicle_ids = sorted(ordered)
    meters, grid_kwh = hourly_meters(folder, vehicle_ids)
    events = pd.read_csv(folder / "charging_events.csv", dtype=str, keep_default_na=False).to_dict("records")
    if not all(r["Day"] == "1" for r in events):
        raise ValueError("Found out-of-window charging sessions")
    if abs(sum(float(r["Energy_kWh"] or 0) for r in events) - grid_kwh.sum()) > len(events)*.005 + .001:
        raise ValueError("Session ledger does not reconcile with grid metering")
    result["selected"] = profiles(selected, vehicle_ids, strata, meters, events, refs) if n else None
    result["fixed64"] = profiles(ordered[:64], vehicle_ids, strata, meters, events, refs)
    result["all_evs"] = profiles(ordered, vehicle_ids, strata, meters, events, refs)
    result["physical"]["metered_daily_kwh"] = float(grid_kwh.sum())
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--available", action="store_true", help="Score only completed jobs during the batch")
    args = cli.parse_args()
    protocol = read(ROOT / "protocol.json")
    ref_path = Path(protocol["archived_full_320"])
    if sha(ref_path) != protocol["reference_sha256"]:
        raise ValueError("Reference manifest changed")
    reference = read(ref_path)
    figure = CASE / "figure5/comparison.json"
    fig5 = read(figure)["policies"]["full"]["figure_data"]
    refs = {"energy": fig5["figure_data"]["hourly_charging_energy_reference"],
            "starts": fig5["evidence"]["private_charge_start_reference"]}
    strata, ordered = roster(read(Path(reference["inputs"]["agents_file"]["path"])))
    state = read(ROOT / "runs/batch.json")["jobs"]
    runs = {}
    for n in (0, *SIZES):
        if n == 320:
            runs[n] = ref_path
        elif state[f"n{n:04d}"]["status"] == "completed":
            runs[n] = single_manifest(ROOT / "runs" / f"n{n:04d}")
        elif not args.available:
            raise ValueError(f"N={n} has not completed")
    rows = [score(p, reference, n, ordered, strata, refs) for n, p in runs.items()]
    event_path = single_manifest(CASE / "event_table_run/event_table_seed42")
    event = score(event_path, reference, 320, ordered, strata, refs, "event_llm")
    out = dict(seed=42, protocol_sha256=sha(ROOT / "protocol.json"), figure5_sha256=sha(figure),
               references=refs, full=rows, event_anchor=event)
    name = "available_results.json" if args.available else "scalability_results.json"
    (ROOT / name).write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    for r in [*rows, event]:
        print(r["mode"], r["n"], round(r["total_wall_s"], 2), r["inference"]["attempts"],
              r["selected"]["private_starts"] if r["selected"] else "–")


if __name__ == "__main__":
    main()
