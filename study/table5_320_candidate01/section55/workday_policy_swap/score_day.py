"""Compare full workdays against the same observed profiles and retain every time bin."""
from collections import Counter
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_day import HERE, ROOT, SEED, original, put, read, sha
from closed_loop_result import daily

PROJECT=ROOT.parent/"dualfuxian"/"dualsystem-实验"
sys.path.insert(0,str(PROJECT/"scripts"))
from distribution_metrics import distribution_comparison, hourly_share_fit, matching_shares
from nanjing_foundation_evidence import charging_starts, load_pooled_profile
from nanjing_taxi_activity import network_boundary


N_ROLES={"COMMUTER":"Private car","GIG_WORKER":"Taxi"}
MINUTE={f"{i//60:02d}:{i%60:02d}":(i-1)%1440 for i in range(1440)}
ENERGY_REF=ROOT/"figure5/comparison.json"
GPS_REF=PROJECT/"diagnostics/37nodes_seed42/parking_validation/quantitative_evidence.json"
STATES_FILE=HERE/"observed_workday_states.csv"
POWER_REFERENCE=PROJECT/"diagnostics/physical_foundation_20261122/observations/zhan_2025/charging_load.csv"


def observed_energy_by_role(reference):
    """Reconstruct each summand of the previously published seven-city fleet curve."""
    source = load_pooled_profile(POWER_REFERENCE)
    if source["reference_sha256"] != reference["reference_sha256"]:
        raise ValueError("The vehicle-class curves must come from the Table 8 reference file")
    weights = reference["original_role_day_kwh_weights"]
    curves = source["by_role_hourly_kw"]
    if set(weights) != set(curves) or any(weight <= 0 for weight in weights.values()):
        raise ValueError("The reference needs the original energy weights for both classes")
    fleet_weight = sum(weights.values())
    shares = {}
    for role, power in curves.items():
        profile = np.asarray(power)
        shares[role] = (100 * weights[role] / fleet_weight * profile / profile.sum()).tolist()
    if not np.allclose(np.sum(list(shares.values()), axis=0), reference["percent_by_hour"], rtol=0, atol=1e-9):
        raise ValueError("The type contributions do not reconstruct the original fleet curve")
    return shares


def read_state_reference():
    if hashlib.md5(STATES_FILE.read_bytes()).hexdigest() != "badb7f20660efcb04fb87b02b05a5d88":
        raise ValueError("Unexpected published working-day state data")
    with STATES_FILE.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.DictReader(stream))
    if [int(r[""]) for r in rows]!=list(range(97)):
        raise ValueError("Expected all quarter hours and a duplicate midnight")
    result={}
    for role, published in N_ROLES.items():
        states=np.array([[float(r[f"{published}_workday_{s}"]) for s in ("driving","charging","parked")] for r in rows])
        if not (np.allclose(states.sum(axis=1),1) and (states>=0).all() and np.allclose(states[0],states[-1])):
            raise ValueError("Published statuses do not exhaust the population or close at midnight")
        result[role]=100*states[:-1,1]
    return result


def minute_frame(folder,filename,value):
    frame=pd.read_csv(folder/filename,usecols=["Day","Time","Agent_ID",value],
                      dtype={"Day":"uint8","Time":"category","Agent_ID":"category"})
    return frame.rename(columns={"Agent_ID":"driver"}).assign(slot=frame["Time"].astype(object).map(MINUTE).astype("int16"))


def vehicle_check(sel,events,ids,roles,strata,pop,sample,energy,starts,obs_e,obs_s):
    """Remove the same driver from each stored day, holding the rest of its trace fixed."""
    drivers=sorted(ids)
    by_driver=(sel.assign(hour=sel.slot//60)
               .groupby(["driver","hour"],observed=True).Load_kW.sum().unstack(fill_value=0)
               .reindex(index=drivers,columns=range(24),fill_value=0))
    charge=by_driver.to_numpy()/60
    private={v:np.zeros(24,dtype=int) for v in drivers if roles[v]=="COMMUTER"}
    for row in events:
        if row["ID"] in private and row["Started_Before_Window"]!="1" and row["First_Positive_Power"]:
            private[row["ID"]][datetime.fromisoformat(row["First_Positive_Power"]).hour]+=1
    if not np.array_equal(sum(private.values()),starts):
        raise ValueError("Private starts do not reconcile")
    weighted={v:charge[i]*pop[strata[v]]/sample[strata[v]] for i,v in enumerate(drivers)}
    totals={s:sum(weighted[v] for v in drivers if strata[v]==s) for s in sample}
    if not np.allclose(sum(totals.values()),energy):
        raise ValueError("Stratum energies do not reconcile")
    # Restore the full stratum expansion after omitting one car (N_h/(n_h-1)).
    energy_r={}
    for v,contribution in weighted.items():
        s=strata[v]
        n=sample[s]
        omitted=energy+(totals[s]-n*contribution)/(n-1)
        energy_r[v]=float(np.corrcoef(omitted,obs_e)[0,1])
    return {"energy_r":energy_r, "private_r":{v:float(np.corrcoef(starts-p,obs_s)[0,1]) for v,p in private.items()},
            "private_counts":{v:p.tolist() for v,p in private.items()}}


def paired_influence(left,right):
    summary={}
    for key in ("energy_r","private_r"):
        drivers=left[key].keys()
        if drivers!=right[key].keys():
            raise ValueError("Leave-one pairs have different drivers")
        delta=np.array([right[key][v]-left[key][v] for v in drivers])
        summary[key]={"drivers":len(delta),"min_delta":float(delta.min()),"max_delta":float(delta.max()),
                      "positive":int((delta>0).sum()),"negative":int((delta<0).sum())}
    summary["drivers_with_different_hourly_private_starts"]=sum(
        row!=right["private_counts"][v] for v,row in left["private_counts"].items())
    return summary


def evaluate(path,job,bench,fleet,gps,observed_states):
    m=read(path)
    folder=path.parent
    ids=set(m["decision_population"]["selected_vehicle_ids"])
    roles={v:fleet[v]["profile"]["role_type"] for v in fleet}
    selected_roles=Counter(roles[v] for v in ids)
    strata={v:tuple(fleet[v]["profile"][k] for k in ("role_type","price_trait","anxiety_trait")) for v in fleet}
    pop=Counter(strata.values())
    sample=Counter(strata[v] for v in ids)
    if set(pop)!=set(sample) or len(sample)!=8 or len(ids)!=320:
        raise ValueError("Unexpected policy cohort or analysis weights")
    expansion={v:pop[strata[v]]/sample[strata[v]] for v in ids}
    loads=minute_frame(folder,"agent_loads.csv","Load_kW")
    if (len(loads)!=1440*len(roles) or set(loads.driver)!=set(roles) or not loads.Day.eq(1).all()
            or loads.duplicated(["driver","slot"]).any() or loads.Load_kW.min()<0):
        raise ValueError("Metering is incomplete")
    grid=pd.read_csv(folder/"grid_intervals.csv")
    grid_kwh=(grid.Agent_Charging_MW+grid.Background_Charging_MW).sum()*1000/60
    if abs(grid_kwh-m["physical_days"][0]["charging_kwh"]["controlled"])>0.0001:
        raise ValueError("Grid interval energy mismatch")
    if abs(loads.Load_kW.sum()/60-grid_kwh) > len(loads)*.005/60:
        raise ValueError("Vehicle meters do not reconcile with the grid")
    sel=loads.loc[loads.driver.isin(ids)].copy()
    sel["role"]=sel.driver.astype(object).map(roles)
    sel["expansion"]=sel.driver.astype(object).map(expansion)
    hour=sel.slot.to_numpy()//60
    e=np.bincount(hour,sel.Load_kW*sel.expansion/60,minlength=24)
    e_unweighted=np.bincount(hour,sel.Load_kW/60,minlength=24)
    obs_e=bench["figure_data"]["hourly_charging_energy_reference"]["percent_by_hour"]
    obs_s=bench["evidence"]["private_charge_start_reference"]["percent_by_hour"]
    with (folder/"charging_events.csv").open(encoding="utf-8-sig",newline="") as stream:
        events=[r for r in csv.DictReader(stream) if r["ID"] in ids and r["Day"]=="1"]
    by_role=charging_starts(events)
    ns={role:np.asarray(v["FCS"])+np.asarray(v["SCS"]) for role,v in by_role.items()}
    occupancy={}
    peak_hour=int(np.argmax(obs_e))
    peak_by_role={}
    energy_by_role={}
    for role,n in selected_roles.items():
        rr=sel[sel.role.eq(role)]
        quarter=rr.slot.to_numpy()//15
        total=np.bincount(quarter,minlength=96)
        if not np.equal(total,15*n).all():
            raise ValueError("Quarter-hour exposure is incomplete")
        pred=100*np.bincount(quarter,(rr.Load_kW>0).astype(int),minlength=96)/total
        observed=observed_states[role]
        hourly_kwh = np.bincount(rr.slot.to_numpy() // 60, rr.Load_kW * rr.expansion / 60, minlength=24)
        energy_by_role[role] = (100 * hourly_kwh / e.sum()).tolist()
        peak_by_role[role] = dict(expanded_kwh_in_observed_peak_hour=float(hourly_kwh[peak_hour]),
                                  expanded_daily_kwh=float(hourly_kwh.sum()),
                                  share_of_daily_energy_pct=energy_by_role[role][peak_hour])
        occupancy[role]={"n_drivers":n,"simulated_percent":pred.tolist(),
                         "observed_mean_percent":float(observed.mean()),"simulated_mean_percent":float(pred.mean()),
                         "mae_pp":float(np.abs(pred-observed).mean())}
    if not np.allclose(np.sum(list(energy_by_role.values()), axis=0), 100*e/e.sum(), rtol=0, atol=1e-9):
        raise ValueError("Vehicle classes do not reconstruct the 24 fleet energy shares")
    trace=minute_frame(folder,"agent_trajectories.csv","Status")
    moving=trace[trace.driver.isin({v for v in ids if roles[v]=="GIG_WORKER"})
                 & trace.Status.isin({"DRIVING","DRIVING_TO_CHARGE"})]
    counts=np.bincount(moving.slot.to_numpy()//60,minlength=24)
    roads=distribution_comparison(counts,gps["moving_vehicle_minutes_by_hour"])
    results=daily(path,fleet)
    if results["completed"]!=results["planned"] or results["planned"]!=1015:
        raise ValueError("A trip was censored, revise the denominator before reporting")
    q=job.get("model_calls",results["decisions"])
    tokens=job.get("tokens",results["decision_tokens"])
    detail=vehicle_check(sel,events,ids,roles,strata,pop,sample,e,ns["COMMUTER"],obs_e,obs_s)
    return dict(manifest=str(path),manifest_sha256=sha(path),vehicles=len(ids),cohort_roles=dict(selected_roles),
                sample_expansion=[dict(stratum=list(s),fleet=pop[s],sample=n) for s,n in sorted(sample.items())],
                hourly_energy=hourly_share_fit(e,obs_e),hourly_energy_pp=matching_shares(e,obs_e)[0].tolist(),
                unweighted_energy=hourly_share_fit(e_unweighted,obs_e),cohort_kwh=float(e_unweighted.sum()),
                estimated_daily_fleet_kwh=float(e.sum()),peak_hour_by_role=peak_by_role,
                hourly_energy_share_by_role=energy_by_role,
                private_starts=hourly_share_fit(ns["COMMUTER"],obs_s),
                private_start_counts=ns["COMMUTER"].tolist(),starts_by_role={s:int(cnt.sum()) for s,cnt in ns.items()},
                occupancy=occupancy,traffic_cpc=roads["common_part"],operating_road_minutes=counts.tolist(),
                model_calls=q,decision_tokens=tokens,simulation=results,selector=job), detail


def choice_diagnostics(arm):
    path=HERE/(arm+"_42")
    check=read(path/"verified.json")
    if (sha(path/"choices.jsonl")!=check["ledger_sha256"] or sha(path/"protocol.json")!=check["protocol_sha256"] or
            sha(Path(check["manifest"]))!=check["manifest_sha256"]):
        raise ValueError("Choice evidence changed")
    rows=[json.loads(l) for l in (path/"choices.jsonl").read_text(encoding="utf-8").splitlines()]
    rows=[r for r in rows if len(r["options"])>1]
    decisions=Counter()
    unique=Counter({role:len({r["agent"] for r in rows if r["role"]==role}) for role in N_ROLES})
    modal_probs=[]
    changed_drivers=set()
    first={}
    for r in rows:
        values=np.array([v["utility"] for v in r["options"]])
        modal_probs.append(1/np.exp(values-values.max()).sum())
        selected,=[o for o in r["options"] if o["station"]==r["chosen"]]
        modal=abs(selected["utility"]-values.max())<1e-10
        decisions["chosen_modal" if modal else "chosen_other"]+=1
        first.setdefault(r["agent"],modal)
        if not modal:
            changed_drivers.add(r["agent"])
        has_continue=any(o["station"] is None for o in r["options"])
        key="go_charge" if r["chosen"] is not None else "continue"
        decisions[("with_continue_" if has_continue else "station_only_")+key]+=1
        if has_continue and r["chosen"] is not None and any(o["station"] is None and o["utility"]==values.max() for o in r["options"]):
            decisions["chose_station_when_continue_modal"]+=1
        if has_continue and r["chosen"] is None and not modal:
            decisions["continued_when_station_modal"]+=1
        if r["chosen"] is not None:
            best_station=max(o["utility"] for o in r["options"] if o["station"] is not None)
            decisions["stations_chosen"]+=1
            decisions["station_was_best_among_stations"]+=int(abs(selected["utility"]-best_station)<1e-10)
    timing={}
    if arm=="permuted_timing":
        used={}
        for row in rows:
            if "deck" in row:
                used.setdefault(row["agent"],[]).append(row["deck"])
        for v,decks in used.items():
            for j,deck in enumerate(decks):
                if (deck["block"],deck["index"])!=divmod(j,deck["length"]):
                    raise ValueError("Time-shuffled stream is not a sequential consumption of its source")
        source=[json.loads(l) for l in (HERE/"qwen_timing_42/choices.jsonl").read_text(encoding="utf-8").splitlines()]
        original_by_driver=Counter(r["agent"] for r in source if r["tokens"] and r["chosen"] is not None)
        for v,decks in used.items():
            if decks[0]["source"]=="driver" and decks[0]["positives"]!=original_by_driver[v]:
                raise ValueError("Individual charging tendency changed in the shuffle deck")
        timing=dict(drivers_using_role_fallback=sum(ds[0]["source"]=="role" for ds in used.values()),
                    drivers_with_renewed_blocks=sum(ds[-1]["block"]>0 for ds in used.values()),
                    drivers_consuming_exactly_one_block=sum(len(ds)==ds[0]["length"] for ds in used.values()),
                    drivers_consuming_incomplete_first_block=sum(len(ds)<ds[0]["length"] for ds in used.values()),
                    decision_count_per_source=dict(Counter(d["source"] for ds in used.values() for d in ds)))
    replies=[r for r in rows if r["tokens"]]
    fresh=[r for r in replies if not r.get("exact_reply_reused",False)]
    inference=dict(qwen_choices=len(replies),reused_identical_choices=len(replies)-len(fresh),
                   fresh_local_calls=len(fresh),tokens_for_fresh_calls=sum(r["tokens"] for r in fresh),
                   tokens_for_all_qwen_choices=sum(r["tokens"] for r in replies))
    return check | dict(driver_roles=dict(unique),choices=dict(decisions),shuffle=timing,inference=inference,drivers_ever_nonmodal=len(changed_drivers),
                        first_choices_modal=int(sum(first.values())),mean_mode_probability=float(np.mean(modal_probs)))


def main(with_timing):
    single=HERE.parent/"workday_attribution/main_day_42/results.json"
    past=read(single)
    archives={"sc_mnl":original(SEED,"sc_mnl"), "dual":original(SEED,"full"),
              "dual_without_forecast":Path(past["new_closed_loop_run"]["manifest"])}
    experiments={k:choice_diagnostics(a) for k,a in (("sc_mnl","native"),("qwen_shared","qwen"),("sc_mode","mode"))}
    if with_timing:
        experiments.update({arm:choice_diagnostics(arm) for arm in ("qwen_timing","permuted_timing")})
    archives.update({k:Path(info["manifest"]) for k,info in experiments.items() if k!="sc_mnl"})
    baseline=read(archives["sc_mnl"])
    earlier_validation=read(ENERGY_REF)
    bench=earlier_validation["policies"]["full"]["figure_data"]
    gps=read(GPS_REF)["runs"][0]["traffic"]["reference"]
    if list(network_boundary(Path(baseline["inputs"]["net_file"]["path"])))!=gps["case_bounding_box"]:
        raise ValueError("Taxi observation does not match the network domain")
    gps_file=PROJECT/"diagnostics/nanjing_experiments_20261122/37nodes/foundation_validation/observations/nanjing_taxis_2019-10-18.csv"
    if sha(gps_file)!=gps["gps_sha256"]:
        raise ValueError("Taxi observation provenance mismatch")
    fleet={r["id"]:r for r in read(Path(baseline["inputs"]["agents_file"]["path"]))}
    states=read_state_reference()
    metadata={k:baseline[k] for k in ("inputs","source_sha256")}
    by_arm={}
    details={}
    for name,path in archives.items():
        m=read(path)
        if (m["runtime"]["seed"]!=SEED or {k:m[k] for k in metadata}!=metadata or
                m["decision_population"]["selected_vehicle_ids"]!=baseline["decision_population"]["selected_vehicle_ids"]
                or m["completed_steps"]!=1440 or m["runtime"]["day_boundary"]!="reset"
                or m["distribution_network"]["days"][0]["solver_steps"]!={"optimal":1440}):
            raise ValueError("Noncomparable workday")
        by_arm[name],details[name]=evaluate(path,experiments.get(name,{}),bench,fleet,gps,states)
        print(name,by_arm[name]["hourly_energy"]["pearson_r"],by_arm[name]["private_starts"]["pearson_r"],flush=True)
    mode=experiments["sc_mode"]
    mode_outputs={f:sha(Path(mode["manifest"]).parent/f)==sha(archives["sc_mnl"].parent/f)
                  for f in ("charging_events.csv","activity_outcomes.csv","agent_trajectories.csv","grid_stats.csv")}
    compare=read(original(SEED,"full"))["scientific_settings"]["ablation"]
    assert compare | {"baseline_mode":"mnl","baseline_no_cognitive_state":True} == baseline["scientific_settings"]["ablation"]
    earlier_match={}
    for policy,name in (("mnl","sc_mnl"),("full","dual")):
        earlier=earlier_validation["policies"][policy]
        old_manifest=read(Path(earlier["manifest"]))
        now=by_arm[name]
        earlier_match[name]=dict(earlier_manifest=earlier["manifest"],earlier_steps=old_manifest["completed_steps"],
            same_vehicles=old_manifest["decision_population"]["selected_vehicle_ids"]==baseline["decision_population"]["selected_vehicle_ids"],
            same_source=old_manifest["source_sha256"]==baseline["source_sha256"],
            earlier_energy_r=earlier["metrics"]["A_hourly_energy_stratified"]["pearson_r"],current_energy_r=now["hourly_energy"]["pearson_r"],
            earlier_starts_r=earlier["metrics"]["B_private_start"]["pearson_r"],current_starts_r=now["private_starts"]["pearson_r"])
    if any(not a["same_vehicles"] or not a["same_source"] for a in earlier_match.values()):
        raise ValueError("The main workday and the 5.1 follow-up do not share vehicles and simulation source")
    result=dict(seed=SEED,case="37-node SUMO, prescribed initial SoC, single 24-hour workday",
       primary_comparison="SC-MNL vs Qwen on identical Chapter 4 choice interface; subsequent states are endogenous.",
       other_comparison="Intact dual vs dual with immediate station forecasts omitted; both retain the future-plan facility.",
       tariff_and_fleet="Original parameters; no policy or calibration parameter was fitted in this analysis.",
       energy_aggregation="Same Figure 4a convention. Simulations use 8 fixed fleet/sample expansion ratios. "
                          "Published seven-city role curves were combined using the earlier scenario's fixed class-energy mix. "
                          "The runner's initial protocol used imprecise wording for these distinct weights.",
       observations={"energy_source":bench["figure_data"]["hourly_charging_energy_reference"],
                     "hourly_energy_share_by_role":observed_energy_by_role(bench["figure_data"]["hourly_charging_energy_reference"]),
                     "private_start_source":bench["evidence"]["private_charge_start_reference"], "traffic":gps,
                     "quantity_check_source":"https://zenodo.org/records/13852045 (Fig 2a weekday charging by class); "
                          "separate outcome in the same seven-city study. Simulation uses positive metered power per driver-minute.",
                     "observed_quarter_hour_percent":{k:v.tolist() for k,v in states.items()},
                     "quantity_source_sha256":sha(STATES_FILE)},
       leave_one_driver_out={"method":"Same-day recorded trajectories, stratum weights re-expanded. "
                                      "One driver omitted jointly from both arms, without rerunning the physical network.",
                             "shared_selector":paired_influence(details["sc_mnl"],details["qwen_shared"]),
                             "whole_architecture":paired_influence(details["sc_mnl"],details["dual"]),
                             "immediate_forecasts":paired_influence(details["dual_without_forecast"],details["dual"])},
       earlier_validation_alignment=earlier_match,auxiliary_mode_matches_native=mode_outputs, arms=by_arm)
    if with_timing:
        result["timing_control_design"]="For both conditions, the destination if charging is the highest-utility feasible station. " \
            "Qwen timing uses current state. Shuffled timing draws from the same driver's Qwen day in shuffled blocks " \
            "with the main seed, only where both actions are feasible; repeated or truncated decks are audited. " \
            "This is a within-day mechanism control given observed Qwen advice, not a separately estimated behavioral baseline."
        result["leave_one_driver_out"]["timing_context_minus_shuffle"]=paired_influence(
            details["permuted_timing"],details["qwen_timing"])
    put(HERE/"workday_results.json",result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--with-timing",action="store_true")
    main(cli.parse_args().with_timing)
