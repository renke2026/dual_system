"""Recalculate paper result cells from recorded replies, meters, schedules and action audits."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import json
from math import fsum
import re
from statistics import mean, stdev
import sys

import pandas as pd
from evidence import CASE, ROOT, SEEDS, csv_rows, digest, read, relative, require, save_json

ARMS = ("full_day2","no_retrieval","no_negative_bias","fixed_personality","no_distillation","system1_only")
MODELS = ("Qwen2.5-7B-Instruct","Qwen2.5-3B-Instruct","Llama-3.1-8B-Instruct")

def pair(vals):
    return [mean(vals),stdev(vals)]

def usage(e, mpath):
    m=read(e.path(mpath))
    rows=csv_rows(e.run_file(mpath,"llm_usage.csv"))
    replies=[json.loads(l) for l in e.run_file(mpath,"api_replies.jsonl").read_text(encoding="utf-8-sig").splitlines() if l]
    counts=Counter((r["Agent_ID"],int(r["Prompt_Tokens"]),int(r["Completion_Tokens"])) for r in rows)
    require(counts==Counter((r["agent_id"],r["usage"]["prompt_tokens"],r["usage"]["completion_tokens"]) for r in replies),
            f"Usage and reply ledgers disagree at {mpath}")
    require(m["new_local_calls"]+m["reused_replies"]==len(rows) and not m["new_remote_calls"],f"Call counts differ at {mpath}")
    discarded=[0,0]
    current=m
    seen={relative(mpath)}
    while True:
        for op in current["operations_by_day"].values():
            discarded[0]+=op.get("discarded_prompt_tokens",0)
            discarded[1]+=op.get("discarded_completion_tokens",0)
        if not current.get("replay_source"):
            break
        prev=relative(current["replay_source"])+"/run_manifest.json"
        require(prev not in seen,"Continuation cycle")
        seen.add(prev)
        previous=read(e.path(prev))
        require(previous["recorded_replies"]==current["reused_replies"],"Continuation prefix length differs")
        current=previous
    return [sum(int(r[key]) for r in rows)+extra for key,extra in zip(("Prompt_Tokens","Completion_Tokens"),discarded)]

def probe(e, model):
    if model==MODELS[0]:
        mpath=e.manifest("pure-7b-short-probe")
    else:
        mpath=e.manifest("appendix-d-"+model+"-pure-probe")
    m=read(e.path(mpath))
    logs=csv_rows(e.run_file(mpath,"llm_usage.csv"))
    sample=m["pure_llm_probe"]
    counts=Counter((r["Agent_ID"],r["Time"]) for r in logs)
    require(len(logs)==192 and counts==Counter((v,t) for v in sample["agent_ids"] for t in sample["minutes"]),
            "Pure-LLM sample coverage")
    factor=320*1440/len(logs)
    totals=[factor*n for n in usage(e,mpath)]
    return m,totals

def table6(e):
    result=[]
    seeds={}
    for strategy, run_seeds in [("dual",SEEDS),("event",SEEDS[:4])]:
        series=[]
        for s in run_seeds:
            name=f"main-seed{s}" if strategy=="dual" else ("event-42" if s==42 else f"event-event-table-seed{s}")
            path=e.manifest(name);m=read(e.path(path)); inp,out=usage(e,path)
            require(m["expected_steps"]==m["completed_steps"]==1440 and len(m["decision_population"]["selected_vehicle_ids"])==320,
                    "Incomplete full-day compute run")
            row=[m["operations_by_day"]["1"]["api_attempts"],inp/1e6,out/1e6,(inp+out)/1e6,m["controller_wall_s"]/3600]
            series.append(row)
            seeds[f"{strategy}/{s}"]=row
        result.append([pair(col) for col in zip(*series)])
    m,(a,b)=probe(e,MODELS[0])
    clocks=read(e.path(CASE+"pure_probe_retry1/probe_clock_measurements.json"))
    require(len(clocks)==8 and all(len(v)==24 for v in clocks.values()),"Missing short-probe wall times")
    durations={t:max(r[3] for r in batch)-min(r[2] for r in batch) for t,batch in clocks.items()}
    elapsed=sum(durations.values())
    hours=(m["controller_wall_s"]-elapsed+elapsed*2400)/3600
    # Each of the four sampled time windows contains two adjacent minutes and 48 calls.
    # Project each whole window to a day, then compute the sample SD between windows.
    log=csv_rows(e.run_file(e.manifest("pure-7b-short-probe"),"llm_usage.csv"))
    windows=defaultdict(list)
    for t in clocks: windows[t[:2]].append(t)
    require(len(windows)==4 and all(len(ts)==2 for ts in windows.values()),"Missing short-probe window")
    projections=[]
    for ts in windows.values():
        sample=[r for r in log if r["Time"] in ts]
        require(len(sample)==48,"Incomplete 48-call window")
        x,y=[sum(int(r[k]) for r in sample)*9600/1e6 for k in ("Prompt_Tokens","Completion_Tokens")]
        time_h=(m["controller_wall_s"]-elapsed+9600*sum(durations[t] for t in ts))/3600
        projections.append([x,y,x+y,time_h])
    estimates=[pair(col) for col in zip(*projections)]
    for (avg,_),point in zip(estimates,[a/1e6,b/1e6,(a+b)/1e6,hours],strict=True):
        require(abs(avg-point)<1e-9,"Short-probe point estimates differ")
    result.append([460800,*estimates])
    seeds["pure/windows"]=dict(zip(windows,projections))
    return result,seeds

def table7(e):
    case=ROOT/"study"/CASE
    sys.path[:0]=[str(case/"source"),str(case/"table6_seed42")]
    import table6_seeds as scoring
    formal=read(e.path(CASE+"table6_seed42/paired_contexts_192.json"))
    expanded=read(e.path(CASE+"table6_five_seeds/paired_contexts.json"))
    ledger=e.path(CASE+"table6_five_seeds/measurement/replies.jsonl")
    require(formal["contexts"]==expanded["contexts"][:192] and len(formal["contexts"])==192,"Changed main panel")
    original=read(e.path(CASE+"table6_five_seeds/table6_data.json"))
    require(digest(ledger)==original["reply_sha256"],"Changed action probe ledger")
    contexts={c["index"]:c for c in formal["contexts"]}
    require(set(Counter(c["state"] for c in contexts.values()).values())=={48},"Unbalanced state panel")
    records=[json.loads(l) for l in ledger.read_text("utf-8").splitlines()]
    expected={(s,c["index"],arm) for s in SEEDS for c in expanded["contexts"] for arm in ("raw","masked")}
    require(len(records)==len(expected) and expected=={(r["seed"],r["context"],r["prompt"]) for r in records},"Missing or duplicate replies")
    scores={s:scoring.score_seed([r for r in records if r["seed"]==s and r["context"] in contexts],
                                 contexts,set(formal["action_vocabulary"]),s) for s in SEEDS}
    rates=scoring.aggregate(scores)
    metrics=["Invalid JSON format","Invalid station ID","Physically infeasible action","Overall flawed output",
             "Auto-repaired by Pydantic","Intercepted by FSM","Final illegal or unusable output"]
    return [[None if x is None else [x["mean"],x["sd"]] for x in rates[k]] for k in metrics]

def table8(e):
    archived=read(e.path(CASE+"table7_deadline_seeds/table7_five_seeds.json"))
    values={}
    for seed in SEEDS:
        values[str(seed)]={}
        for arm in ARMS:
            row=archived["per_seed"][str(seed)][arm]
            path=row["manifest"];m=read(e.path(path))
            require(m["runtime"]["seed"]==seed and m["completed_steps"]==m["expected_steps"]==2880,"Incomplete paired ablation")
            ids=set(m["decision_population"]["selected_vehicle_ids"])
            fleet=read(e.input(m["inputs"]["agents_file"]))
            planned={(v["id"],t["trip_id"]):datetime.fromisoformat(t["depart_time"])+timedelta(days=1)
                     for v in fleet if v["id"] in ids for t in v["schedule"]["trips"]}
            arrival={}
            for r in csv_rows(e.run_file(path,"activity_outcomes.csv")):
                key=r["Agent_ID"],r["Trip_ID"]
                if key in planned and r["Day"]=="2" and r["Status"]=="arrived":
                    require(key not in arrival,"Duplicate trip outcome")
                    arrival[key]=(datetime.fromisoformat(r["Actual_Arrival"])-planned[key]).total_seconds()/60
            require(set(arrival)==set(planned) and len(ids)==26 and len(arrival)==84,"Ablation cohort or trip coverage differs")
            bills=m["reflection_billing"]["2"];stock=m["study_battery_kwh"]["2"]
            cost=fsum(bills[v]["paid_cny"] for v in ids)
            energy=fsum(bills[v]["energy_kwh"] for v in ids)
            events=csv_rows(e.run_file(path,"charging_events.csv"))
            spending=fsum(float(r["Cost"]) for r in events if r["ID"] in ids and r["Day"]=="2" and float(r["Energy_kWh"] or 0)>0)
            balance=fsum(stock[v]["opening"]-stock[v]["terminal"] for v in ids)
            values[str(seed)][arm]=[mean(arrival.values()),cost/energy,(spending+0.6706*balance)/len(ids)]
            for key,val in zip(("departure_to_arrival_min","avg_cost_cny_per_kwh","normalized_charging_cost_cny_per_driver"),values[str(seed)][arm]):
                require(abs(val-row[key])<1e-7,f"Different seed result: {seed}/{arm}/{key}")
    return [values["123"][arm] for arm in ARMS], values

def appendix(e):
    base=CASE+"appendix_cd/results/"
    c=defaultdict(list);d=defaultdict(list)
    for row in csv_rows(e.path(base+"table_c1_by_seed.csv")):
        path=row["manifest"];m=read(e.path(path))
        power=pd.read_csv(e.run_file(path,"grid_intervals.csv"))
        bus=pd.read_csv(e.run_file(path,"grid_bus_intervals.csv"))
        prices=pd.read_csv(e.run_file(path,"grid_stats.csv"))
        require(len(power)==len(prices)==1440 and len(bus)==1440*33,"Missing nodal meters")
        vals=[float(power.Total_Load_MW.max()),float(bus.Voltage_pu.min()),float(prices.Price_Multiplier.max()),m["operations_by_day"]["1"]["api_attempts"]]
        c[row["tier"]].append(vals)
    c1=[[pair(col) for col in zip(*c[t])] for t in ("reference","pricing_mild","pricing_extreme","energy_mild","energy_tight")]
    intervals=pd.read_csv(e.path(base+"table_c2_intervals.csv"))
    name="withheld_kwh"
    grouped=intervals.loc[intervals.sag].groupby(["limiter","slack_pu","seed"])
    require((grouped.size()==60).all(),"Missing low-voltage replay minutes")
    sums=grouped[name].sum()
    c2=[[pair(sums.loc[t,sag].tolist()) for sag in (0.94,0.93)] for t in ("off","mild","default","strong")]
    pure_totals={model:sum(probe(e,model)[1]) for model in MODELS}
    for row in csv_rows(e.path(base+"table_d3_by_seed.csv")):
        model=row["model"];path=row["manifest"]; audit=e.path(row["action_audit"])
        actions=[json.loads(l) for l in audit.read_text("utf-8-sig").splitlines()]
        m=read(e.path(path)); require(m["runtime"]["model"]==model and m["status"]=="completed","Wrong model lineage")
        decisions=Counter((r["Agent_ID"],r["Time"],r["Validated_Decision"]) for r in csv_rows(e.run_file(path,"llm_usage.csv")) if r["Call_Type"]=="decision")
        require(decisions==Counter((a["agent"],a["time"][11:16],a["final_decision"]) for a in actions),"Dispatch records differ")
        sent=[a for a in actions if a["issued"]]; ntokens=sum(usage(e,path))
        d[model].append([100*sum(a["malformed"] for a in actions)/len(actions),
                         100*sum(a["invalid_station"] for a in actions)/len(actions),
                         100*sum(bool(a["final_errors"]) for a in sent)/len(sent),ntokens/1e6,
                         100*(1-ntokens/pure_totals[model])])
    require(all(len(x)==5 for x in list(c.values())+list(d.values())),"Missing sensitivity or model seed")
    d3=[[pair([r[i] for r in d[model]]) for model in MODELS] for i in range(5)]
    return c1,c2,d3

def run(e):
    reported = read(ROOT / "metadata/reported-values.json")["results"]
    t6,seeds6=table6(e)
    t7=table7(e)
    t8,seeds8=table8(e)
    c1,c2,d3=appendix(e)
    computed = {"6": t6, "7": t7, "8": t8, "C.1": c1, "C.2": c2, "D.3": d3}
    require(computed.keys() == reported.keys(), "Unexpected set of comparison tables")
    results=[]
    for label, rows in computed.items():
        reference = reported[label]
        for row, values in zip(reference["rows"], rows, strict=True):
            for column, printed, value in zip(reference["columns"], row["values"], values, strict=True):
                nums=re.findall(r"(?<!\w)\d[\d,]*(?:\.\d+)?",printed)
                actual=value if isinstance(value,list) else ([] if value is None else [value])
                location = f"Table {label}, {row['label']}, {column}"
                require(len(nums)==len(actual),f"{location}: {printed!r} vs {value}")
                for num,x in zip(nums,actual):
                    precision=len(num.partition(".")[2]); target=float(num.replace(",",""))
                    require(abs(x-target)<=0.5*10**(-precision)+1e-10,
                            f"{location}: {printed} vs {value}")
                results.append(dict(table=label, row=row["label"], column=column,
                                    printed=printed, recalculated=value, status="matched"))
    save_json(e.work/"results/tables.json",dict(cells=results,table6_by_seed=seeds6,table8_by_seed=seeds8))
    print(f"Matched {len(results)} table cells to the reported values, including the four-window Pure-LLM spreads.")
