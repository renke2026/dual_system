"""Compare probability mass on the same physical options, with vehicle-cluster intervals."""
import argparse
from collections import Counter, defaultdict
import json
from statistics import mean, median

import numpy as np
from capture import HERE, ROOT, SEEDS, read
from model_choices import signature
from choice_probe import better
from branch_replay import write_json

TOL = 1e-9
MEASURES = ("q_efficient","mnl_efficient","mode_efficient","delta","same","equal","q_better",
            "mnl_better","tradeoff","invalid")


def score(c, reply):
    opts = {o["station"]: o for o in c["options"]}
    prob = c["probs"]
    q = c["aliases"].get(reply["station"])
    nondom = {s for s, o in opts.items() if not any(better(x, o) for x in opts.values())}
    out = {k:c[k] for k in ("source","seed","agent","trip","state","time","urgency","key")}
    out.update(q_efficient=int(q in nondom), mnl_efficient=sum(prob[s] for s in nondom),
               mode_efficient=int(max(prob,key=prob.get) in nondom), front=len(nondom), offered=len(opts),
               q_station=q,native_action=c["native_action"],native_target=c["native_target"])
    out.update({k:0.0 for k in ("same","equal","q_better","mnl_better","tradeoff","invalid")})
    if q is None:
        out["invalid"]=1
    else:
        for s, p in prob.items():
            if s == q:
                metric="same"
            elif better(opts[q],opts[s]):
                metric="q_better"
            elif better(opts[s],opts[q]):
                metric="mnl_better"
            elif all(abs(opts[s][k]-opts[q][k]) <= TOL for k in ("time_min","price","km")):
                metric="equal"
            else:
                metric="tradeoff"
            out[metric]+=p
    if abs(sum(out[k] for k in ("same","equal","q_better","mnl_better","tradeoff","invalid"))-1)>1e-9:
        raise ValueError("Incomplete pairwise partition")
    out["delta"]=out["q_efficient"]-out["mnl_efficient"]
    time=min(o["time_min"] for o in opts.values())
    price=min(o["price"] for o in opts.values())
    fastest={s for s,o in opts.items() if abs(o["time_min"]-time) <= TOL}
    cheapest={s for s,o in opts.items() if abs(o["price"]-price) <= TOL}
    saving=min(opts[s]["time_min"] for s in cheapest)-time
    premium=min(opts[s]["price"] for s in fastest)-price
    competing=not bool(fastest & cheapest)
    out.update(q_fast=int(q in fastest),mnl_fast=sum(prob[s] for s in fastest),
               tradeoff_available=competing, saved_min=saving, premium=premium,
               time_bin=0 if saving<5 else 1 if saving<15 else 2, price_bin=int(premium>0.1+TOL))
    out['fast_difference'] = out['q_fast'] - out['mnl_fast']
    return out


def summarize(rows, metrics, bootstrap=True):
    if not rows:
        return {"events":0, "vehicles":0}
    ids=sorted({r["agent"] for r in rows})
    result=dict(events=len(rows),vehicles=len(ids),
                mean={k:mean(r[k] for r in rows) for k in metrics})
    if not bootstrap or len(ids)<=1:
        return result
    idx={v:i for i,v in enumerate(ids)}
    totals=np.zeros((len(ids),len(metrics)+1))
    for r in rows:
        i=idx[r["agent"]]
        totals[i,:-1]+=[r[k] for k in metrics]
        totals[i,-1]+=1
    rng=np.random.default_rng(42)
    values=[]
    for _ in range(20):
        sample=rng.integers(0,len(ids),size=(500,len(ids)))
        sums=totals[sample].sum(axis=1)
        values.append(sums[:,:-1]/sums[:,[-1]])
    lo,hi=np.quantile(np.concatenate(values),[0.025,0.975],axis=0)
    result["ci95"]={k:[float(lo[i]),float(hi[i])] for i,k in enumerate(metrics)}
    return result


def report(seeds=SEEDS):
    rows, usage=[], []
    flow=defaultdict(Counter)
    for seed in seeds:
        folder=HERE/"paired_choices"/str(seed)
        proto=read(folder/"protocol.json")
        for layer, details in proto["sources"].items():
            flow[layer].update(details["counts"])
        case_list=read(folder/"opportunities.json")
        requests=read(folder/"requests.json")
        if read(folder/"run.json")["requests_sha256"]!=signature(requests):
            raise ValueError("Mismatched request list")
        replies={r["key"]:r for r in map(json.loads,(folder/"qwen.jsonl").read_text(encoding="utf-8").splitlines())}
        if set(replies)!={r["key"] for r in requests} or any(replies[r["key"]]["request_hash"]!=signature(r) for r in requests):
            raise ValueError("Invalid response coverage")
        usage.extend(replies.values())
        rows.extend(score(c,replies[c["key"]]) for c in case_list)
    roles = {v['id']: v['profile']['role_type'] for v in read(ROOT/'inputs/agents_file/fleet.json')}
    for row in rows:
        row['role'] = roles[row['agent']]
    first={}
    for r in sorted(rows,key=lambda r:r["time"]):
        first.setdefault((r["seed"],r["source"],r["agent"],r["trip"],r["state"]),r)
    eligible=[r for r in rows if r["tradeoff_available"]]
    informative = [r for r in rows if r['front'] < r['offered']]
    vehicle_rows = defaultdict(list)
    for r in rows:
        vehicle_rows[r['agent']].append(r)
    driver_means = [{'agent': vehicle, **{m: mean(r[m] for r in events) for m in MEASURES}}
                    for vehicle, events in vehicle_rows.items()]
    response_metrics = ('q_fast', 'mnl_fast', 'fast_difference')
    price_time={}
    for price in (0,1):
        for t in (0,1,2):
            cell=[r for r in eligible if r["price_bin"]==price and r["time_bin"]==t]
            price_time[f"{price}/{t}"]=summarize(cell,response_metrics)
    report={"seeds":list(seeds),"flow":dict(flow),"all":summarize(rows,MEASURES),
            "one_non_dominated":sum(r["front"]==1 for r in rows),
            "multiple_non_dominated":sum(r["front"]>1 for r in rows),
            "offers_with_dominated_option":summarize(informative,MEASURES),
            "offers_without_dominated_option":len(rows)-len(informative),
            "equal_weight_per_vehicle":summarize(driver_means,MEASURES),
            "genuine_time_price_tradeoffs":len(eligible),
            "by_source":{s:summarize([r for r in rows if r["source"]==s],MEASURES) for s in flow},
            "by_role":{role:summarize([r for r in rows if r['role']==role],MEASURES)
                       for role in sorted({r['role'] for r in rows})},
            "first_trip_state":summarize(list(first.values()),MEASURES),
            "by_seed":{str(s):summarize([r for r in rows if r["seed"]==s],MEASURES,False) for s in seeds},
            "by_price_time":price_time,
            "response_pooled_by_time":{str(t):summarize([r for r in eligible if r["time_bin"]==t],response_metrics) for t in (0,1,2)},
            "cost":{"unique_calls":len(usage),"total_tokens":sum(v["tokens"]["total_tokens"] for v in usage),
                    "median_latency_s":median(v["latency_s"] for v in usage),
                    "invalid_calls":sum(v["station"] is None for v in usage)}}
    if tuple(seeds)==SEEDS:
        write_json(HERE/"choice_scores.json",rows)
        write_json(HERE/"choice_results.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    result=report(p.parse_args().seeds)
    print(json.dumps({k:result[k] for k in ("flow","all","genuine_time_price_tradeoffs","response_pooled_by_time","cost")}))
