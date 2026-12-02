"""Score whole-day outcomes and blind paired native Qwen proposals at changed prompts."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev
from types import SimpleNamespace

from capture import HERE, ROOT, SEEDS, original, read, sha
import model_choices
from branch_replay import csv_rows, load_runtime, write_json


def compact(parse, raw):
    try:
        action=parse(raw,allow_repairs=True)
    except (ValueError, TypeError):
        return None
    label=action.decision
    station=action.target_station_id if label in ("FIND_CHARGER","CHANGE_STATION","REROUTE_TO_CHARGER") else None
    return (label,station,bool(action.accept_recharge_window) if label=="STAY_AND_WAIT" else False)


async def same_state_proposals(seed, run):
    profile=read(HERE.parent/"workday_station_benchmark_final/run_status.json")["model"]
    load_runtime(profile)
    os.environ["DUALSYS_SEED"]=str(seed)
    os.environ["DUALSYS_SEED_LOCAL_INFERENCE"]="1"
    from config import CONFIG
    from src.agent.planner import ActionOutput, Planner
    from src.utils.local_llm import make_async_client
    from src.utils.local_server import ensure_local_server
    if ensure_local_server()!=profile or CONFIG.generation.agents_seed!=seed or not CONFIG.ablation.seed_local_inference:
        raise ValueError("Paired production sampling profile is not available")
    settings = read(original(seed, 'full'))['scientific_settings']
    sampling_keys = ('top_p', 'top_k', 'max_new_tokens', 'repeat_penalty')
    if (any(getattr(CONFIG.local_llm, k) != settings['local_llm'][k] for k in sampling_keys)
            or CONFIG.llm.deepseek_temperature != settings['llm']['deepseek_temperature']):
        raise ValueError('The paired requests need the original generation settings')
    records=[json.loads(line) for line in (run/"native_paired_inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    ledger=run/"native_paired_responses.jsonl"
    old={r["index"]:r for r in map(json.loads,ledger.read_text(encoding="utf-8").splitlines())} if ledger.exists() else {}
    gate=asyncio.Semaphore(profile["server_slots"])
    async with make_async_client() as client:
        async def fresh_answer(row):
            agent = SimpleNamespace(profile=SimpleNamespace(agent_id=row['owner']), USE_MOCK_LLM=False,
                                    model_name=profile['model'], client=client)
            async with gate:
                raw, usage, _ = await Planner._safe_api_call_impl(agent, row['system'], row['user'],
                                                                 CONFIG.llm.deepseek_retries, True, None)
            return raw, usage

        with ledger.open("a",encoding="utf-8",buffering=1) as stream:
            async def run_one(index, r):
                if index in old:
                    if old[index]["original"]!=r["original"]:
                        raise ValueError("Native pair has changed")
                    return
                salt=f"{seed}\0{r['owner']}\0{r['system']}\0{r['user']}"
                if int.from_bytes(hashlib.sha256(salt.encode()).digest()[:4],"big") % (2**31-1)!=r["seed"]:
                    raise ValueError("Paired Qwen numerical seeds do not match")
                if r["archived"] is not None:
                    raw, usage=r["archived"],r["archive_tokens"]
                    from_archive=True
                else:
                    raw,usage = await fresh_answer(r)
                    from_archive=False
                output=dict(index=index,owner=r["owner"],original=r["original"],from_archive=from_archive,
                            raw=raw,tokens=usage,visible=compact(ActionOutput.parse_response,raw),
                            omitted=compact(ActionOutput.parse_response,r["without"]))
                if int(r['original'][:8], 16) % 4 == 0:
                    repeated, repeated_usage = await fresh_answer(r)
                    output['identical_input_repeat'] = compact(ActionOutput.parse_response, repeated)
                    output['repeat_raw'] = repeated
                    output['repeat_tokens'] = repeated_usage
                stream.write(json.dumps(output,ensure_ascii=False)+"\n")
            await asyncio.gather(*(run_one(i,r) for i,r in enumerate(records)))
    result=list(map(json.loads,ledger.read_text(encoding="utf-8").splitlines()))
    if sorted(r["index"] for r in result)!=list(range(len(records))):
        raise ValueError("Incomplete paired responses")
    return result


def daily(path, fleet):
    manifest=read(path)
    ids=set(manifest["decision_population"]["selected_vehicle_ids"])
    schedule={t["trip_id"]:(v,datetime.fromisoformat(t["latest_arrival_time"])) for v in ids
              for t in fleet[v]["schedule"]["trips"]}
    trips={r["Trip_ID"]:r for r in csv_rows(path.parent/"activity_outcomes.csv") if r["Day"]=="1" and r["Agent_ID"] in ids}
    assert set(trips)==set(schedule)
    late=[(datetime.fromisoformat(r["Actual_Arrival"])-schedule[t][1]).total_seconds()/60
          for t,r in trips.items() if r["Status"]=="arrived" and r["Actual_Arrival"]]
    events=[r for r in csv_rows(path.parent/"charging_events.csv") if r["Day"]=="1" and r["ID"] in ids]
    starts=[r for r in events if r["Station_Type"]=="FCS" and r["Station_Arrival"] and
            r["Started_Before_Window"]=="0" and r["Station_Arrival"].startswith("2025-05-20")]
    calls=[r for r in csv_rows(path.parent/"llm_usage.csv") if r["Day"]=="1" and r["Call_Type"]=="decision" and r["Agent_ID"] in ids]
    from importlib.util import module_from_spec, spec_from_file_location
    helper_spec=spec_from_file_location("paired_days_helpers",HERE.parent/"shared_baseline/compare_days.py")
    helper=module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    role_groups = {role: sorted(v for v in ids if fleet[v]['profile']['role_type'] == role)
                   for role in {fleet[v]['profile']['role_type'] for v in ids}}
    groups = helper.measure(path,manifest,fleet,{"cohort":sorted(ids), **role_groups},0.6706)['per_group']
    metered = groups['cohort']
    execution = manifest['execution_stats']
    return dict(vehicles=len(ids),planned=len(trips),completed=len(late),on_time=sum(v<=0 for v in late),
                fcs_visits=len(starts),agents_with_fcs_visits=len({r["ID"] for r in starts}),
                decisions=len(calls), decision_tokens=sum(int(r["Total_Tokens"]) for r in calls),
                deferred_accepted=execution.get('deferred_recharge_choices', 0),
                deferred_dispatched=execution.get('deferred_recharge_dispatches', 0),
                mean_lateness_min=sum(max(0,v) for v in late)/len(late),
                energy_adjusted_cny_per_car=metered["energy_adjusted_cny_per_car"],
                paid_cny_per_car=metered["paid_cny_per_car"],
                by_role={role: groups[role] for role in role_groups})


def aggregate(seeds):
    fleet={r["id"]:r for r in read(ROOT/"inputs/agents_file/fleet.json")}
    by_seed={}
    transitions=Counter()
    total=Counter()
    retest_rows = []
    select_offers = []
    exposed_drivers = set()
    for s in seeds:
        check,=(HERE/"closed_loop"/f"full_{s}").glob("attempt_*/verified.json")
        metadata=read(check);run=check.parent
        native=[json.loads(line) for line in (run/"native_paired_responses.jsonl").read_text(encoding="utf-8").splitlines()]
        if sorted(r['index'] for r in native) != list(range(metadata['changed_prompts'])):
            raise ValueError("Forecast count mismatch")
        paired=Counter()
        source_inputs = [json.loads(line) for line in (run/'native_paired_inputs.jsonl').read_text(encoding='utf-8').splitlines()]
        for r in native:
            if (r['original'] != source_inputs[r['index']]['original']
                    or r['owner'] != source_inputs[r['index']]['owner']):
                raise ValueError('Paired action does not belong to the recorded native prompt')
            a,b=r["visible"],r["omitted"]
            paired["exposed"]+=1
            paired["archived_restored"]+=int(r["from_archive"])
            exposed_drivers.add(r['owner'])
            if 'identical_input_repeat' in r:
                repeat = r['identical_input_repeat']
                paired['exposed_retest'] += 1
                if a is not None and b is not None and repeat is not None:
                    paired['exposed_retest_valid'] += 1
                    paired['exposed_retest_differ'] += int(a != repeat)
                    paired['exposed_retest_treatment_differ'] += int(a != b)
                    retest_rows.append({'vehicle': r['owner'], 'treatment': int(a != b), 'repetition': int(a != repeat)})
            if a is None or b is None:
                paired["incomplete"]+=1
                continue
            paired["valid"]+=1
            if '[Scheduled later charge] After' in source_inputs[r['index']]['user']:
                select_offers.append({'vehicle': r['owner'], 'visible': int(a[0]=='STAY_AND_WAIT' and a[2]),
                                      'omitted': int(b[0]=='STAY_AND_WAIT' and b[2])})
            paired["same"]+=int(a==b)
            paired["changed"]+=int(a!=b)
            paired["verb_changed"]+=int(a[0]!=b[0])
            paired["station_only"]+=int(a[0]==b[0] and a[1]!=b[1])
            paired["window_only"]+=int(a[:2]==b[:2] and a[2]!=b[2])
            transitions[(a[0],b[0])]+=1
        exposed=[json.loads(line) for line in (run/"forecast_exposure.jsonl").read_text(encoding="utf-8").splitlines()]
        paired['exposed_with_later_plan'] = sum('[Scheduled later charge] After' in r['user'] for r in source_inputs)
        paired['exposed_vehicles'] = len({r['owner'] for r in source_inputs})
        for event in exposed:
            a,b=event["original_action"],event["live_action"]
            if event["forecast_lines"]==0 and event["archived_match"] and a and b:
                paired["unchanged_prompt_controls"]+=1
                def norm(obj):
                    label=obj["decision"]
                    return label,obj["target_station_id"] if label in ("FIND_CHARGER","CHANGE_STATION","REROUTE_TO_CHARGER") else None,bool(obj["accept_recharge_window"]) if label=="STAY_AND_WAIT" else False
                paired["unchanged_prompt_controls_differ"]+=int(norm(a)!=norm(b))
        total.update({k: v for k, v in paired.items() if k != 'exposed_vehicles'})
        by_seed[str(s)]={"reference":daily(original(s,"full"),fleet),
                         "omit_forecast":daily(Path(metadata["manifest"]),fleet),
                         "sc_mnl":daily(original(s,"sc_mnl"),fleet),"paired":dict(paired)}
    metrics=("fcs_visits","agents_with_fcs_visits","on_time","completed","decisions","decision_tokens",
             "mean_lateness_min","energy_adjusted_cny_per_car","paid_cny_per_car", 'deferred_accepted', 'deferred_dispatched')
    summary={}
    for key in metrics:
        d={}
        for arm in ("reference","omit_forecast","sc_mnl"):
            numbers=[r[arm][key] for r in by_seed.values()]
            d[arm]={"mean":mean(numbers),"sd":stdev(numbers) if len(numbers)>1 else None}
        delta=[r["reference"][key]-r["omit_forecast"][key] for r in by_seed.values()]
        d["paired_difference_visible_minus_omitted"]={"mean":mean(delta),"per_seed":delta,
                                                       "sd":stdev(delta) if len(delta)>1 else None}
        summary[key]=d
    from forecast_check import cluster_ci
    extra = {'unique_exposed_drivers': len(exposed_drivers),
             'exposed_drivers_by_role': dict(Counter(fleet[v]['profile']['role_type'] for v in exposed_drivers)),
             'retest_treatment_minus_repetition_ci95': cluster_ci(retest_rows, 'treatment', 'repetition'),
             'later_plan_offers_with_valid_pairs': len(select_offers),
             'later_plan_acceptances': {arm: sum(row[arm] for row in select_offers) for arm in ('visible','omitted')},
             'later_plan_visible_minus_omitted_ci95': cluster_ci(select_offers, 'visible', 'omitted')}
    report=dict(seeds=list(seeds),per_seed=by_seed,metrics=summary,native_proposals=dict(total),native_controls=extra,
                transition_counts={a+" -> "+b:n for (a,b),n in transitions.items()})
    if tuple(seeds)==SEEDS:
        write_json(HERE/"closed_loop_results.json",report)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--native-seed",type=int)
    p.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=p.parse_args()
    if args.native_seed is not None:
        target,=(HERE/"closed_loop"/f"full_{args.native_seed}").glob("attempt_*/verified.json")
        result=asyncio.run(same_state_proposals(args.native_seed,target.parent))
        print(args.native_seed,len(result),"paired native forecast decisions",flush=True)
    else:
        result=aggregate(args.seeds)
        print(json.dumps(result,ensure_ascii=False))
