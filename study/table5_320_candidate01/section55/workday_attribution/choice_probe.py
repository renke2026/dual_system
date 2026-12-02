"""Paired station choices at actual charging alerts in the fixed workday."""
import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import json
import math
import random
from types import SimpleNamespace

from capture import HERE, RUNS, original, read, sha
from model_choices import collect, signature
from branch_replay import load_runtime, write_json
from compare_station_choices import cdf_probabilities


PROTOCOL = {
    "frame": "Every call to either native decision interface during the eight 24-hour source runs. "
             "Eligible alerts: IDLE or DRIVING with non-NONE recharge urgency, before observing the chosen action.",
    "task": "Conditional choice of one public fast charger at the alert. A prior decision to actually charge "
            "is not required. Continuing or private charging remains part of the source day, not of this probe.",
    "alternatives": "The actual nearby public FCS list with the shared physical reachability check and a known "
                    "wait estimate. No option added. Report zero and one separately.",
    "preferences": "Identical numeric anxiety and price sensitivity; both receive the current SoC, distance, "
                   "nominal access time plus observed expected wait, posted price and remaining battery.",
    "estimator": "Each eligible recorded decision gets unit weight. Each unique input per vehicle and seed is "
                 "queried once and its response reused at identical inputs. Check estimates separately by "
                 "trajectory source and using the first alert in each vehicle/trip/state/run with multiple options.",
    "attribution": "Dominance when no worse on access time, tariff and road distance (equivalent to arrival SoC "
                   "within that vehicle) and strictly better on at least one. No ranking of genuine trade-offs.",
    "response": "When cheapest and fastest sets are disjoint, report choosing a fastest station by its "
                "time saving over the fastest among the cheapest and price premium. Bins (0,5), [5,15), [15,+inf) "
                "minutes and (0,0.10], (0.10,+inf) CNY/kWh. Empty groups are left empty.",
    "uncertainty": "Paired percentile bootstrap, 10000 replicates, resample vehicle IDs with all source runs and alerts.",
    "model": "The local System 2 model at its archived temperature, with a station-choice-only prompt. This is "
             "a matched module test, not a closed-loop replay of the complete dual-system policy.",
}
SYSTEM = ("You are selecting a public fast charging station for a driver. For this comparison, the driver "
          "will use a public fast charger, and all listed alternatives supply the same kind of service. "
          "Use only the given facts. The driver generally prefers shorter travel and queueing time, lower "
          "charging tariffs and less driving energy. Higher range anxiety increases the importance of time "
          "and a battery reserve; higher price sensitivity increases the importance of price. Select one station.")


def better(a, b):
    def dimensions(o):
        return (o["time_min"], o["price"], o["km"])
    pairs = list(zip(dimensions(a), dimensions(b)))
    return all(x <= y + 1e-9 for x,y in pairs) and any(x < y - 1e-9 for x,y in pairs)


def probabilities(row, options):
    from config import CONFIG
    from src.agent.core import SimulationAgent
    from src.agent.baselines import MNLStationSelector
    obj = SimulationAgent.__new__(SimulationAgent)
    obj.profile = SimpleNamespace(range_anxiety_level=row["range_anxiety"], price_sensitivity=row["price_sensitivity"])
    obj.metered_driving = True
    obj.avatar = SimpleNamespace(driving_soc_per_km=row["rate"])
    obj._mnl_selector = MNLStationSelector(seed=42)
    stations = [SimpleNamespace(station_id=o["station"], distance_km=o["km"],
                                price_per_kwh=o["price"], estimated_wait_time_min=o["wait"]) for o in options]
    obs = SimpleNamespace(nearby_stations=stations, soc=row["soc"], driving_soc_per_km=row["rate"],
                          charger_arrival_reserve_soc=0.0)
    values = cdf_probabilities(obj, obs)
    if min(values.values()) < -1e-10 or abs(sum(values.values())-1) > 1e-10:
        raise ValueError("Invalid mass in native selector")
    return values


def make_input(row, options, seed):
    # The displayed table uses arbitrary labels, with order independent of the selected action.
    facts = {
        "soc": row["soc"], "rate": row["rate"], "anxiety": row["range_anxiety"],
        "price_sensitivity": row["price_sensitivity"],
        "stations": sorted((o["station"], o["km"], o["price"], o["wait"]) for o in options),
    }
    key = signature([seed, row["agent"], facts])
    order = sorted(options, key=lambda o:o["station"])
    random.Random(int(key[:16],16)).shuffle(order)
    aliases = {chr(65+i): o["station"] for i,o in enumerate(order)}
    details = [f"Battery now {100*row['soc']:.7f}%. Range anxiety {row['range_anxiety']} and price "
               f"sensitivity {row['price_sensitivity']} (0 to 1). The fleet reserve used in station choice "
               f"is {100*row['reserve']:.4f}%. Nominal approach speed is {row['speed']} km/h.",
               "ID | road km | queue min | drive + queue min | CNY/kWh | battery on arrival (%)"]
    for (label, _), o in zip(aliases.items(), order):
        details.append(f"{label} | {o['km']:.7f} | {o['wait']} | {o['time_min']:.7f} | "
                       f"{o['price']:.6f} | {100*(row['soc']-o['km']*row['rate']):.7f}")
    req = dict(key=key, ids=list(aliases), messages=[dict(role="system",content=SYSTEM),
               dict(role="user",content="\n".join(details))],seed=int(key[16:24],16) % 2147483647)
    return req, aliases


def prepare(seed):
    folder = HERE / "paired_choices" / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    model = read(HERE.parent/"workday_station_benchmark_final/run_status.json")["model"]
    load_runtime(model)
    from config import CONFIG
    requests, cases, manifest, prob_cache = {}, [], {}, {}
    for label in ("full","sc_mnl"):
        verified, = (RUNS/f"{label}_{seed}").glob("attempt_*/verified.json")
        audit, original_run = read(verified), read(original(seed,label))
        ledger = verified.parent/"decisions.jsonl"
        if sha(ledger) != audit["ledger_sha256"] or asdict(CONFIG.mnl) != original_run["scientific_settings"]["mnl"]:
            raise ValueError("Run integrity or baseline mismatch")
        if not CONFIG.ablation.enforce_action_constraints or CONFIG.ablation.uniform_numeric_params:
            raise ValueError("The original choice restrictions and preferences are required")
        selected = set(original_run["decision_population"]["selected_vehicle_ids"])
        counts, states = Counter(), Counter()
        for line in ledger.read_text(encoding="utf-8").splitlines():
            r=json.loads(line)
            if r["agent"] not in selected:
                raise ValueError("Unexpected vehicle outside the paired cohort")
            counts["interface"] += 1
            states[r["state"]] += 1
            if r["state"] not in ("IDLE","DRIVING") or r["urgency"] in (None,"NONE"):
                continue
            counts["alerts"] += 1
            opts = [dict(o) for o in r["options"] if o["reachable"] and o["wait"] is not None]
            if not opts:
                counts["zero"] += 1
                continue
            if len(opts) == 1:
                counts["one"] += 1
                continue
            counts["multiple"] += 1
            r["reserve"]=CONFIG.agent.survival_buffer
            r["speed"]=CONFIG.mnl.avg_speed_kmh
            for o in opts:
                o["time_min"]=o["km"]*60/r["speed"] + o["wait"]
                assert all(math.isfinite(o[k]) and o[k]>=0 for k in ("km","price","wait","time_min"))
            req, labels=make_input(r,opts,seed)
            key=req["key"]
            if key not in requests:
                requests[key]=req
                prob_cache[key]=probabilities(r,opts)
            else:
                assert req==requests[key]
            cases.append(dict(seed=seed,source=label,agent=r["agent"],time=r["time"],state=r["state"],
                              trip=r["trip"],urgency=r["urgency"],options=opts, native_action=r["native_action"],
                              native_target=r["native_target"], probs=prob_cache[key], key=key, aliases=labels))
        if counts["alerts"] != counts["zero"]+counts["one"]+counts["multiple"]:
            raise ValueError("Invalid screening flow")
        manifest[label] = dict(archive=audit, counts=dict(counts), states=dict(states))
    reqs=list(requests.values())
    protocol=PROTOCOL | {"seed":seed, "sources":manifest, "new_model_inputs":len(reqs), "requests_hash":signature(reqs)}
    if (folder/"protocol.json").exists() and read(folder/"protocol.json") != protocol:
        raise ValueError("Matched design changed")
    write_json(folder/"protocol.json",protocol)
    write_json(folder/"opportunities.json",cases)
    write_json(folder/"requests.json",reqs)
    print(seed,{k:v["counts"] for k,v in manifest.items()}, "unique inputs",len(reqs),flush=True)
    return folder, reqs


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--seeds",nargs="+",type=int,required=True)
    for s in cli.parse_args().seeds:
        output, reqs=prepare(s)
        asyncio.run(collect(output,reqs))
