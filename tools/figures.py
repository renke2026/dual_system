"""Rebuild the data behind Figures 4–9 and draw numerical review plots."""
from collections import Counter, defaultdict
from importlib.util import module_from_spec, spec_from_file_location
import json
import sys
from xml.etree import ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evidence import CASE, PROJECT, ROOT, SEEDS, csv_rows, digest, read, require, save_json
from tables import MODELS, probe, usage

CASEDIR=ROOT/"study"/CASE
ANALYSIS=ROOT/"study"/PROJECT/"scripts"
sys.path[:0]=[str(CASEDIR/"source"),str(ANALYSIS)]
# The preparation project has an older package of the same name. Bind the frozen
# simulator package before loading its auxiliary observation-analysis modules.
import src

def module(name,path):
    spec=spec_from_file_location(name,path)
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def share(x):
    a=np.asarray(x,dtype=float)
    return 100*a/a.sum()

def output(e,number,frames,axes):
    dest=e.work/"results"
    dest.mkdir(parents=True,exist_ok=True)
    for key,frame in frames.items():
        frame.to_csv(dest/f"figure{number}_{key}.csv",index=False)
    fig=axes[0].figure
    fig.tight_layout()
    fig.savefig(dest/f"figure{number}.png",dpi=170,bbox_inches="tight")
    plt.close(fig)
    print(f"Figure {number}: verified source tables and rendered plot.",flush=True)

def observed(e,figure):
    from nanjing_foundation_evidence import load_pooled_profile
    ref=figure["hourly_charging_energy_reference"]
    f=e.path(PROJECT+"diagnostics/physical_foundation_20261122/observations/zhan_2025/charging_load.csv")
    require(digest(f)==ref["reference_sha256"],"Wrong public charging curve")
    by_role=load_pooled_profile(f)["by_role_hourly_kw"]
    weights=ref["original_role_day_kwh_weights"]
    refday=ref["archived_comparison_manifest"]
    fleet=read(e.input(read(e.path(refday))["inputs"]["agents_file"]))
    roles={v["id"]:v["profile"]["role_type"] for v in fleet}
    reference_meter=pd.read_csv(e.run_file(refday,"agent_loads.csv"),usecols=["Day","Agent_ID","Load_kW"])
    actual=reference_meter[reference_meter.Day.eq(1)].groupby(reference_meter.Agent_ID.map(roles)).Load_kW.sum()/60
    for role in weights:
        np.testing.assert_allclose(actual[role],weights[role],atol=1e-7)
    contribution={r:share(v)*weights[r]/sum(weights.values()) for r,v in by_role.items()}
    np.testing.assert_allclose(sum(contribution.values()),ref["percent_by_hour"],atol=1e-8)
    return contribution

def figure4(e):
    from nanjing_policy_charging import summarize
    from distribution_metrics import grouped_share_errors
    saved=read(e.path(CASE+"figure5/comparison.json"))["policies"]
    original=saved["full"]["figure_data"];data=original["figure_data"];base=original["evidence"]
    refs={"hourly_charging_energy":data["hourly_charging_energy_reference"],
          "taxi_arrival_soc":data["national_taxi_arrival_reference"],
          "taxi_departure_soc":data["national_taxi_departure_reference"]}
    observed_roles=observed(e,data)
    curves={"energy":{"Observed":sum(observed_roles.values())},"starts":{"Observed":base["private_charge_start_reference"]["percent_by_hour"]},
            "duration":{"Observed":share(data["duration_reference"]["duration_counts"])},
            "soc":{"Observed":share(refs["taxi_arrival_soc"]["fast_charge_percent_by_bin"])}}
    audit={}
    for label,arm in [("Dual-system","full"),("Event-triggered LLM","event"),("Rule","rule"),("SC-MNL","mnl")]:
        record=saved[arm]["manifest"]
        mp=e.path(record);run=read(mp)
        for name in ("agent_loads.csv","grid_intervals.csv","charging_events.csv","llm_usage.csv"):
            e.run_file(record,name)
        for item in run["inputs"].values():item["path"]=str(e.input(item))
        local=mp.with_name("analysis-manifest.json")
        save_json(local,run)
        rebuilt=summarize(local,refs,base,followup=True)
        f=rebuilt["figure_data"];hist=rebuilt["evidence"]["runs"][0]
        expected=saved[arm]["figure_data"]["figure_data"]
        vals=[f["hourly_stratified_energy_estimate_kwh"],hist["private_charge_start_time"]["simulated_counts_by_hour"],
              f["operating_fast_charge_duration"]["duration_counts"],f["paired_completed_fast_charge_arrival_soc"]["simulated_counts"]]
        archived=[expected["hourly_stratified_energy_estimate_kwh"],saved[arm]["figure_data"]["evidence"]["runs"][0]["private_charge_start_time"]["simulated_counts_by_hour"],
                  expected["operating_fast_charge_duration"]["duration_counts"],expected["paired_completed_fast_charge_arrival_soc"]["simulated_counts"]]
        for (metric,lines),x,y in zip(curves.items(),vals,archived,strict=True):
            np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)
            lines[label]=share(x)
        audit[label]={"energy_r":np.corrcoef(curves["energy"]["Observed"],curves["energy"][label])[0,1],
                      "starts_r":np.corrcoef(curves["starts"]["Observed"],curves["starts"][label])[0,1],
                      "duration_cdf_gap_pp":grouped_share_errors(vals[2],data["duration_reference"]["duration_counts"])["max_abs_cumulative_error_pp"],
                      "soc_cdf_gap_pp":float(np.abs(np.cumsum(curves["soc"]["Observed"])-np.cumsum(curves["soc"][label])).max())}
    save_json(e.work/"results/figure4_metrics.json",audit)
    _,ax=plt.subplots(2,2,figsize=(10,7));axes=ax.flatten()
    labels=[range(24),range(24),data["duration_reference"]["duration_min_bands"],range(10)]
    names=["Hour (charging energy)","Hour (private starts)","Fast-charge duration (min)","Arrival SoC decile, lowest first"]
    frames={}
    for (k,lines),axis,x,title in zip(curves.items(),axes,labels,names):
        frames[k]=pd.DataFrame({"bin":x,**lines})
        for lab,y in lines.items():axis.plot(list(x),y,label=lab,marker="." if k in ("duration","soc") else None)
        axis.set(xlabel=title,ylabel="Share (%)")
    axes[0].legend(fontsize=7)
    output(e,4,frames,axes)

def figure5(e):
    saved=read(e.path(CASE+"section55/workday_policy_swap/workday_results.json"))
    base=read(e.path(CASE+"figure5/comparison.json"))["policies"]["full"]["figure_data"]["figure_data"]
    ref=observed(e,base); report=[]
    names={"sc_mnl":"SC-MNL","qwen_shared":"Matched-condition LLM","dual":"Complete dual-system"}
    for arm,label in names.items():
        path=saved["arms"][arm]["manifest"];m=read(e.path(path));ids=set(m["decision_population"]["selected_vehicle_ids"])
        fleet=read(e.input(m["inputs"]["agents_file"]))
        keys={v["id"]:tuple(v["profile"][k] for k in ("role_type","price_trait","anxiety_trait")) for v in fleet}
        pop=Counter(keys.values());sel=Counter(keys[v] for v in ids)
        frame=pd.read_csv(e.run_file(path,"agent_loads.csv"),usecols=["Agent_ID","Time","Day","Load_kW"])
        frame=frame.loc[frame.Agent_ID.isin(ids)].copy()
        require(len(frame)==1440*320 and not frame.duplicated(["Agent_ID","Time"]).any(),"Incomplete panel")
        clock=frame.Time.str.split(":",expand=True).astype(int)
        frame["hour"]=((60*clock[0]+clock[1]-1)%1440)//60
        frame["role"]=frame.Agent_ID.map({v:keys[v][0] for v in ids})
        frame["weighted_kwh"]=frame.Load_kW*frame.Agent_ID.map({v:pop[keys[v]]/sel[keys[v]] for v in ids})/60
        power=frame.pivot_table(index="hour",columns="role",values="weighted_kwh",aggfunc="sum").fillna(0)
        shares=100*power/power.to_numpy().sum()
        for h in range(24):
            report.append(dict(strategy=label,hour_start=h,
                observed_private_fleet_share_pct=ref["COMMUTER"][h],simulated_private_fleet_share_pct=shares.at[h,"COMMUTER"],
                observed_operating_fleet_share_pct=ref["GIG_WORKER"][h],simulated_operating_fleet_share_pct=shares.at[h,"GIG_WORKER"]))
    actual=pd.DataFrame(report).set_index(["strategy","hour_start"]).sort_index()
    pre=CASE+"section55/workday_policy_swap/english/"
    source=pd.read_csv(e.path(pre+"Figure_6_workday_source.csv")).set_index(["strategy","hour_start"]).sort_index()
    np.testing.assert_allclose(actual,source[actual.columns],atol=1e-8)
    counts=Counter()
    decisions=0
    ledger=e.path(CASE+"section55/workday_policy_swap/qwen_42/choices.jsonl")
    require(digest(ledger)==saved["arms"]["qwen_shared"]["selector"]["ledger_sha256"],"Unmatched choice ledger")
    for line in ledger.read_text("utf-8").splitlines():
        r=json.loads(line);opts=r["options"]
        if len(opts)<2:continue
        top=[o["station"] for o in opts if o["utility"]==max(x["utility"] for x in opts)]
        require(len(top)==1 and r["chosen"] in [x["station"] for x in opts],"Ambiguous or infeasible choice")
        counts[(top[0] is not None,r["chosen"] is not None,r["role"])]+=1
        decisions+=top[0]==r["chosen"]
    pairs=csv_rows(e.path(pre+"Figure_6_decision_source.csv"))
    for r in pairs:
        a,b=r["sc_mnl_most_probable_action"]=="go_charge",r["matched_llm_executed_action"]=="go_charge"
        require(all(counts[a,b,k]==int(r[col]) for k,col in (("COMMUTER","private_decisions"),("GIG_WORKER","operating_decisions"))),"Choice counts differ")
    hourly=actual.reset_index()
    for k in ("private","operating"):
        hourly[k+"_error_pp"]=hourly["simulated_"+k+"_fleet_share_pct"]-hourly["observed_"+k+"_fleet_share_pct"]
    hourly["fleet_abs_error_pp"]=(hourly.private_error_pp+hourly.operating_error_pp).abs()
    peak=int(np.argmax(sum(ref.values()))); names2=list(names.values())
    err=hourly.pivot(index="hour_start",columns="strategy",values="fleet_abs_error_pp")
    gain=err[names2[0]].to_numpy()[:,None]-err[names2].to_numpy()
    percent=gain/err[names2[0]].sum()*100
    _,axes=plt.subplots(1,3,figsize=(12,4))
    hourly.groupby("strategy")[["private_error_pp","operating_error_pp"]].agg(lambda x:x.abs().mean()).reindex(names2).T.plot.bar(ax=axes[0],rot=0,fontsize=7)
    axes[0].set(ylabel="Mean absolute error (pp)");axes[0].legend(fontsize=6)
    pd.DataFrame({"Peak hour":percent[peak],"Other hours":percent.sum(axis=0)-percent[peak]},index=names2).plot.bar(stacked=True,ax=axes[1],fontsize=7,rot=15)
    axes[1].set_ylabel("Reduction in fleet MAE (%)")
    choice=pd.DataFrame(pairs); labels=["Keep / keep","Keep / charge","Charge / keep","Charge / charge"]
    axes[2].barh(labels,choice.total_decisions.astype(int));axes[2].set_xlabel("Paired decisions")
    output(e,5,{"hourly":hourly,"choices":choice},axes)
    save_json(e.work/"results/figure5_metrics.json",{"agree":decisions,"decisions":sum(counts.values()),"mae_reduction_pct":dict(zip(names2,percent.sum(axis=0)))})

def figure6(e):
    ref=read(e.path(CASE+"figure8/combined_options/Figure_8_combined_source_data.json"));hourly=[];gates=[]
    for strategy,seeds in ref["calls_per_hour_by_seed"].items():
        for seed,expected in seeds.items():
            dual=strategy=="Dual-system"
            archive=f"main-seed{seed}" if dual else ("event-42" if seed=="42" else f"event-event-table-seed{seed}")
            mp=e.manifest(archive);m=read(e.path(mp));logs=csv_rows(e.run_file(mp,"llm_usage.csv"))
            def interval(clock):
                hour,minute=map(int,clock.split(":"))
                return ((hour*60+minute-1)%1440)//120
            hrs=Counter(interval(r["Time"]) for r in logs if r["Call_Type"]=="decision")
            rates=[hrs[i]/2 for i in range(12)]
            np.testing.assert_allclose(rates,expected)
            hourly.extend(dict(strategy=strategy,seed=seed,hour=2*h,calls_per_hour=v) for h,v in enumerate(rates))
            if dual:
                op=m["operations_by_day"]["1"]
                states={s:op.get("edge_suppressed_in_"+s,0) for s in ("alert","committed","light_sleep","deep_focus")}
                gate=dict(recorded=op["decision_edges"],handled=op["edge_preempted_by_rule"],blocked=op["edge_suppressed_by_filter"],calls=sum(hrs.values()))
                gate["remaining"]=gate["recorded"]-gate["handled"]
                expect=ref["mechanism_by_seed"][seed]
                require(all(v==expect[k] for k,v in gate.items()) and states==expect["states"],"Different gate counts")
                gates.append(dict(seed=seed,**gate,**states))
    hourly=pd.DataFrame(hourly);gates=pd.DataFrame(gates)
    _,axes=plt.subplots(1,3,figsize=(12,4))
    hourly.groupby(["hour","strategy"]).calls_per_hour.mean().unstack().plot(ax=axes[0],logy=True)
    axes[0].axhline(320*60,ls=":",color="gray",label="Pure-LLM schedule");axes[0].legend(fontsize=7)
    axes[0].set(xlabel="Hour",ylabel="Decision calls per hour")
    example=gates.loc[gates.seed=="42"].iloc[0]
    axes[1].bar(["Checks","After rules","System 2"],[example.recorded,example.remaining,example.calls]);axes[1].set_ylabel("Events, seed 42")
    counts=gates[["alert","committed","light_sleep","deep_focus"]].sum()
    axes[2].barh(counts.index,share(counts));axes[2].set_xlabel("Share of blocked events (%)")
    output(e,6,{"calls":hourly,"gates":gates},axes)

def figure7(e):
    scal=CASEDIR/"section633_scalability";sys.path.insert(0,str(scal))
    from estimate_event import donor_weights,four_slot_time
    from evaluate_scaling import roster
    ref=read(e.path(CASE+"section633_scalability/scalability_results.json"))
    measurements={r["n"]:r["manifest"] for r in ref["full"]}
    def wall(path):
        m=read(e.path(path));return m["world_init_s"]+m["controller_wall_s"]
    floor=wall(measurements[0]);event=ref["event_anchor"]["manifest"]
    ev=read(e.path(event));strata,order=roster(read(e.input(ev["inputs"]["agents_file"])))
    tokens=pd.read_csv(e.run_file(event,"llm_usage.csv")).groupby("Agent_ID").agg(tokens=("Total_Tokens","sum"),n=("Total_Tokens","size"))
    ops=ev["operations_by_day"]["1"]
    lost=[ops.get("discarded_"+k+"_tokens",0) for k in ("prompt","completion")]
    def timings(path):return pd.read_csv(e.run_file(path,"llm_usage.csv"),usecols=["Day","Agent_ID","Call_Type","Time","API_Latency_ms"])
    day=timings(e.manifest("figure04-event-followup"));day=day.loc[day.Day.eq(1)&day.Call_Type.eq("decision")].copy()
    hm=day.Time.str.split(":",expand=True).astype(int)
    day["minute"]=hm[0]*60+hm[1]
    phase0=day.loc[((hm[1]%6-hm[0]-hm[1]//6)%6).eq(0)].sort_values(["minute","Agent_ID"],kind="stable")
    night=timings(measurements[320]);night=night.loc[night.Agent_ID.isin(order[:64])&night.Call_Type.str.startswith("reflection_")].sort_values("Agent_ID")
    clocks=read(e.path(CASE+"pure_probe_retry1/probe_clock_measurements.json"))
    rate=sum(max(r[3] for r in b)-min(r[2] for r in b) for b in clocks.values())/192
    _,pure=probe(e,MODELS[0]);rows=[]
    for n in sorted(measurements):
        if not n:continue
        target=order[:n]; wd=donor_weights(target,set(order[:320]),strata);wn=donor_weights(target,set(order[:64]),strata)
        if n==320:te=wall(event);ne=sum(usage(e,event))
        else:
            te=floor+6*sum(four_slot_time(batch,wd)[0] for _,batch in phase0.groupby("minute"))+sum(four_slot_time(batch,wn)[0] for _,batch in night.groupby("Call_Type"))
            nt=sum(w*tokens.loc[v,"n"] for v,w in wd.items())
            ne=sum(w*tokens.loc[v,"tokens"] for v,w in wd.items())+sum(round(v*nt/tokens.n.sum()) for v in lost)
        for label,s,t in [("full",wall(measurements[n]),sum(usage(e,measurements[n]))),("event_llm",te,ne),("pure_llm",floor+1440*n*rate,sum(round(x*n/320) for x in pure))]:
            rows.append(dict(policy=label,assigned_evs=n,wall_hours=s/3600,total_tokens=int(t),basis="measured" if label=="full" or (label=="event_llm" and n==320) else "projection"))
    result=pd.DataFrame(rows).sort_values(["policy","assigned_evs"])
    source=pd.read_csv(e.path(CASE+"section633_scalability/compute/daily_totals/figure_daily_totals.csv")).sort_values(["policy","assigned_evs"])
    np.testing.assert_allclose(result[["wall_hours","total_tokens"]],source[["wall_hours","total_tokens"]],rtol=1e-10)
    _,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,k,label in zip(axes,["wall_hours","total_tokens"],["Wall time (h)","Tokens"]):
        for name,g in result.groupby("policy"):
            ax.plot(g.assigned_evs,g[k],label=name)
            for basis,points in g.groupby("basis"): ax.scatter(points.assigned_evs,points[k],marker="o" if basis=="measured" else "x")
        ax.set(xlabel="Controlled EVs",ylabel=label,yscale="log");ax.legend(fontsize=7)
    output(e,7,{"scaling":result},axes)


def figure8(e):
    folder=CASEDIR/"section62_heterogeneity";sys.path.insert(0,str(folder))
    scoring=module("persona_action_scoring",folder/"analyze.py")
    protocol=read(e.path(CASE+"section62_heterogeneity/replay_protocol.json"))
    record=protocol["manifest"];m=read(e.path(record));ids=set(m["decision_population"]["selected_vehicle_ids"])
    source=e.path(record)
    require(digest(source)==protocol["manifest_sha256"],"Incorrect persona workday")
    fleet=read(e.input(m["inputs"]["agents_file"]))
    profiles={v["id"]:dict(role=v["profile"]["role_type"],price=v["profile"]["price_trait"],anxiety=v["profile"]["anxiety_trait"]) for v in fleet if v["id"] in ids}
    dist=Counter()
    for _,node in ET.iterparse(e.run_file(record,"sumo/tripinfo_day_01.xml"),events=("end",)):
        if node.tag=="tripinfo" and node.get("id") in ids:dist[node.get("id")]+=float(node.get("routeLength"))/1000
        node.clear()
    loads=pd.read_csv(e.run_file(record,"agent_loads.csv"),usecols=["Agent_ID","Load_kW"])
    meter=loads.loc[loads.Agent_ID.isin(ids)].groupby("Agent_ID").Load_kW
    require((meter.size()==1440).all() and set(dist)==ids,"Incomplete persona vehicle ledger")
    energy=meter.sum()/60
    agents=pd.DataFrame([dict(vehicle=v,distance_km=dist[v],energy_kwh=energy[v],**profiles[v]) for v in sorted(ids)])
    keys=["role","price","anxiety"]
    means=agents.groupby(keys).agg(cars=("vehicle","size"),distance_km=("distance_km","mean"),energy_kwh=("energy_kwh","mean"))
    source=CASE+"section62_heterogeneity/daily_profiles/"
    expected=pd.read_csv(e.path(source+"profile_daily_means.csv")).set_index(keys).sort_index()
    np.testing.assert_allclose(means,expected,atol=1e-7)
    capture=e.path(protocol["capture"]);require(digest(capture)==protocol["capture_sha256"],"Context fingerprint differs")
    contexts={c["index"]:c for c in read(capture)["contexts"]}
    actions=defaultdict(dict)
    for l in e.path(CASE+"section62_heterogeneity/persona_replies.jsonl").read_text("utf-8").splitlines():
        r=json.loads(l);i,arm=r["index"],r["arm"]
        require(arm not in actions[i] and r["input_hash"]==protocol["prompt_sha256"][f"{i}/{arm}"],"Unpaired persona reply")
        actions[i][arm]=scoring.validated_action(r,contexts[i])
    frozen=pd.read_csv(e.path(source+"matched_decisions.csv"))
    for row in frozen.to_dict("records"):
        require(all(actions[row["index"]][arm]==row[arm] for arm in (*scoring.CONDITIONS,"repeat")),"Persona action differs")
    require(len(actions)==len(frozen)==protocol["discretionary"],"Missing persona context")
    rows=[]
    for state,g in frozen.groupby("state"):
        valid=g.loc[g[scoring.CONDITIONS].ne("ERROR").all(axis=1)]
        for arm in scoring.CONDITIONS:
            price,anxiety=arm.split("_")
            selected=int(valid[arm].eq(scoring.CHARGE[state]).sum())
            rows.append(dict(state=state,price=price,anxiety=anxiety,selected=selected,opportunities=len(valid),percent=100*selected/len(valid)))
    choices=pd.DataFrame(rows).set_index(["state","price","anxiety"]).sort_index()
    expected=pd.read_csv(e.path(source+"choice_proportions.csv")).set_index(["state","price","anxiety"]).sort_index()
    np.testing.assert_allclose(choices,expected[choices.columns],atol=1e-7)
    _,axes=plt.subplots(1,2,figsize=(10,4))
    for role,g in means.reset_index().groupby("role"):
        axes[0].scatter(g.distance_km,g.energy_kwh,label=role)
    axes[0].set(xlabel="Mean distance per vehicle (km)",ylabel="Mean charging energy (kWh)");axes[0].legend(fontsize=7)
    choices.percent.unstack(["price","anxiety"]).plot.bar(ax=axes[1],rot=0)
    axes[1].set_ylabel("Drivers' target action (% of choices)");axes[1].legend(fontsize=6)
    output(e,8,{"vehicles":agents,"profiles":means.reset_index(),"choices":choices.reset_index()},axes)

def figure9(e):
    folder=CASEDIR/"section54_adaptation"
    scoring=module("longitudinal_scoring",folder/"analyze.py")
    archived=pd.read_csv(e.path(CASE+"section54_adaptation/results_stability/figure6_memory_preferences_regret.csv"))
    summary=read(e.path(CASE+"section54_adaptation/results_scheduled/summary.json"));rows=[]
    for arm in ("full","daily_reset"):
        record=summary["manifests"][arm]["path"];path=e.path(record);m=read(path)
        require(m["completed_steps"]==14400 and digest(path)==summary["manifests"][arm]["sha256"],"Different multiday trial")
        ids=set(m["decision_population"]["selected_vehicle_ids"])
        for f in ("raw_memories.csv","llm_usage.csv","episode_logs.csv","agent_evolution.csv"):e.run_file(record,f)
        recall=scoring.past_memory_check(path.parent,ids)["by_day"]
        require(recall==summary["earlier_memory_in_decisions"][arm]["by_day"],"Historical memory matches differ")
        prior={r["day"]:r["confirmed_prior"] for r in recall}
        events=pd.read_csv(path.with_name("episode_logs.csv"));events=events.loc[events.Agent_ID.isin(ids)]
        calls=pd.read_csv(path.with_name("llm_usage.csv"),usecols=["Day","Agent_ID","Call_Type"])
        decisions=calls.loc[calls.Agent_ID.isin(ids)&calls.Call_Type.eq("decision")].groupby("Day").size()
        journal=pd.read_csv(path.with_name("agent_evolution.csv"));journal=journal.loc[journal.Agent_ID.isin(ids)]
        for day,g in events.groupby("Day"):
            row=dict(arm=arm,day=int(day),prior_memory_pct=100*prior.get(day,0)/decisions[day],
                     regret_rate_pct=100*g.Evaluation.isin(["REGRET","FAILURE"]).mean())
            if arm=="full":
                daylog=journal.loc[journal.Day==day]
                require(set(daylog.Agent_ID)==ids and len(daylog)==320,"Incomplete overnight preference journal")
                for k,col in (("anxiety","Anxiety"),("price_sensitivity","PriceSens")):
                    row["mean_abs_"+k]=(daylog["New_"+col]-daylog["Old_"+col]).abs().mean()
            rows.append(row)
    frame=pd.DataFrame(rows).set_index(["arm","day"]).sort_index()
    expected=archived.set_index(["arm","day"]).sort_index()
    np.testing.assert_allclose(frame,expected[frame.columns],rtol=1e-8,equal_nan=True)
    path=e.manifest("figure09-no-retrieval","/attempt_2/")
    m=read(e.path(path));require(set(m["decision_population"]["selected_vehicle_ids"])==ids,"Different reference cohort")
    record=pd.read_csv(e.run_file(path,"episode_logs.csv"))
    ref=record.loc[record.Day.eq(2)&record.Agent_ID.isin(ids)].Evaluation
    count=int(ref.isin(["REGRET","FAILURE"]).sum());rate=100*count/len(ref)
    _,axes=plt.subplots(1,3,figsize=(12,4))
    frame.prior_memory_pct.unstack("arm").plot(ax=axes[0],marker="o");axes[0].set_ylabel("Decisions with prior-day recall (%)")
    frame.loc["full",["mean_abs_anxiety","mean_abs_price_sensitivity"]].plot(ax=axes[1],marker="o");axes[1].set_ylabel("Mean absolute preference update")
    frame.regret_rate_pct.unstack("arm").plot(ax=axes[2],marker="o")
    axes[2].axhline(rate,ls=":",color="gray",label="No retrieval, day 2");axes[2].set_ylabel("Regret or failure (%)")
    for ax in axes:ax.legend(fontsize=6);ax.set_xlabel("Workday")
    output(e,9,{"days":frame.reset_index(),"no_retrieval":pd.DataFrame([dict(adverse=count,episodes=len(ref),percent=rate)])},axes)

def run(e,numbers=range(4,10)):
    for n in numbers:
        {4:figure4,5:figure5,6:figure6,7:figure7,8:figure8,9:figure9}[n](e)
