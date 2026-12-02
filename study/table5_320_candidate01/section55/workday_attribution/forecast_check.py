"""Within-context information ablation on the original schedules (no shifted deadlines)."""
import asyncio
from collections import defaultdict
from hashlib import sha256
import json
import math

import numpy as np
from capture import HERE, read, sha
from model_choices import collect, signature
from branch_replay import write_json
from compare_station_choices import prompts, SEED

FOLDER = HERE / "forecast_check"
ARCHIVE = HERE.parent / "workday_station_benchmark_final"


def matched_requests(case, messages):
    basic = [dict(msg) for msg in messages]
    basic[1]['content'] = '\n'.join(line.split('; predicted charging ', 1)[0] + '.'
                                    if '; predicted charging ' in line else line
                                    for line in messages[1]['content'].splitlines())
    if basic == messages or '; predicted charging ' in basic[1]['content']:
        raise ValueError('The forecast fields were not removed')
    ids = [o['station'] for o in case['common_options']]
    case_id = case['case_id']
    return [dict(key=f'{case_id}/{condition}', ids=ids, messages=content, seed=SEED * 65537 + case_id)
            for condition, content in (('base_facts', basic), ('forecast_facts', messages))]


def design():
    FOLDER.mkdir(exist_ok=True)
    protocol = read(ARCHIVE / "protocol.json")
    if sha(ARCHIVE / "contexts.json") != protocol["contexts_sha256"]:
        raise ValueError("Archived workday context changed")
    summary = read(ARCHIVE / "summary.json")
    if sha(ARCHIVE / "replies.jsonl") != summary["replies_sha256"]:
        raise ValueError("Archived replies changed")
    cases = read(ARCHIVE / "contexts.json")
    specs = read(ARCHIVE / "inference_spec.json")
    requests = []
    for c in cases:
        messages = prompts(c, "original")
        case_id = c["case_id"]
        original_hash = sha256(json.dumps(messages).encode()).hexdigest()
        if original_hash != specs["prompt_sha256"][f"{case_id}/original"]:
            raise ValueError("The archived prompt changed")
        requests.extend(matched_requests(c, messages))
    write_json(FOLDER / "protocol.json", {
        "archive_contexts": str(ARCHIVE / "contexts.json"), "sha256": protocol["contexts_sha256"],
        "unit": "All eligible original deadlines in the archived equal-terminal-energy branches",
        "factor": "Only station-specific predicted charging time, total fee and activity arrival are removed or supplied",
        "reference": "Section 4 SC-MNL conditional on the same stations, no refitting",
        "no_model_control": "Read the same displayed forecast literally: on-time first, then lowest total fee; "
                            "earliest arrival breaks equal fees or applies when all options are late",
        "estimator": "Fraction on time in trace replay; SC-MNL exact expected fraction. Vehicles are bootstrap clusters.",
        "request_hash": signature(requests)})
    write_json(FOLDER / "requests.json", requests)
    return cases, requests


def deterministic(options, deadline):
    # Qwen sees the forecast rounded to a second and the fee rounded to a cent.
    times = {o["station"]: math.ceil(o["forecast"]["arrival_activity_s"]) for o in options}
    fees = {o["station"]: float(f'{o["forecast"]["fee_cny"]:.2f}') for o in options}
    feasible = [s for s, t in times.items() if t <= deadline]
    ranks = {s: (fees[s], times[s]) if feasible else (times[s],) for s in feasible or list(times)}
    winners = [s for s, val in ranks.items() if val == min(ranks.values())]
    return {s: 1/len(winners) for s in winners}


def cluster_ci(rows, first, second):
    values = defaultdict(list)
    for r in rows:
        values[r["vehicle"]].append(r[first] - r[second])
    if len(values) < 2:
        return None
    total = np.array([sum(v) for v in values.values()])
    size = np.array([len(v) for v in values.values()])
    draws = np.random.default_rng(42).integers(0, len(size), size=(10000, len(size)))
    return np.quantile(total[draws].sum(axis=1)/size[draws].sum(axis=1), [.025, .975]).tolist()


def assess(cases, folder=FOLDER):
    replies = {r["key"]:r for r in map(json.loads, (folder/"qwen.jsonl").read_text(encoding="utf-8").splitlines())}
    archived = {r["case_id"]:r["choice"] for r in map(json.loads, (ARCHIVE/"replies.jsonl").read_text(encoding="utf-8").splitlines()) if r["window"]=="original"}
    rows = []
    for c in cases:
        opts, due = c["common_options"], c["deadlines_s"]["original"]
        assert all(math.isclose(o["replay"]["terminal_soc"], c["terminal_soc"], abs_tol=1e-8) for o in opts)
        timely = {o["station"] for o in opts if o["replay"]["arrival_activity_s"] <= due}
        options = {o["station"] for o in opts}
        prob = c["sc_mnl"]
        if abs(sum(prob.values())-1) > 1e-10 or set(prob) != options:
            raise ValueError("Invalid native SC-MNL choice probabilities")
        manual = deterministic(opts, due)
        earliest = min(opts,key=lambda o:(math.ceil(o["forecast"]["arrival_activity_s"]),
                                          round(o["forecast"]["fee_cny"],2)))["station"]
        forecast_all = all(math.ceil(o["forecast"]["arrival_activity_s"])<=due for o in opts)
        full = replies[f"{c['case_id']}/forecast_facts"]["station"]
        brief = replies[f"{c['case_id']}/base_facts"]["station"]
        rows.append(dict(vehicle=c["vehicle_id"],seed=c["reference_seed"],source=c["reference"], id=c["case_id"],
                         subset="all" if timely==options else "partial" if timely else "none",
                         sc_mnl=sum(prob[s] for s in timely), basic=int(brief in timely), rich=int(full in timely),
                         control=sum(manual.get(s,0) for s in timely),control_agreement=int(full in manual),
                         earliest=int(earliest in timely),all_forecast_on_time=forecast_all,
                         basic_choice=brief,rich_choice=full,
                         repeated_full_matches=int(archived.get(c["case_id"]) == full),
                         archived_repeat_available=int(c['case_id'] in archived)))
    write_json(folder/"paired_scores.json", rows)
    report = {}
    for name, group in (("overall", rows),*((name,[r for r in rows if r["subset"]==name]) for name in ("all","partial","none"))):
        report[name] = dict(n=len(group), vehicles=len({r["vehicle"] for r in group}),
                            sums={k:sum(r[k] for r in group) for k in ("sc_mnl","basic","rich","control","earliest","all_forecast_on_time",
                                "control_agreement","repeated_full_matches","archived_repeat_available")},
                            rich_minus_basic_ci=cluster_ci(group,"rich","basic"),
                            improved=sum(r["rich"]>r["basic"] for r in group),
                            worse=sum(r["rich"]<r["basic"] for r in group),
                            improved_vehicles=len({r["vehicle"] for r in group if r["rich"]>r["basic"]}))
    report["token_counts"]={condition:sum(r["tokens"]["total_tokens"] for k,r in replies.items() if k.endswith("/"+condition))
                            for condition in ("base_facts","forecast_facts")}
    report["invalid"] = sum(r["station"] is None for r in replies.values())
    write_json(folder/"results.json",report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cases, requests = design()
    asyncio.run(collect(FOLDER, requests))
    assess(cases)
