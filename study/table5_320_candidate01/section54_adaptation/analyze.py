"""Verify and score the two complete ten-workday simulations at the vehicle level."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
DAYS = 10
HOURS = np.arange(24)
ARMS = ("full", "daily_reset")
MINUTES = {f"{n//60:02d}:{n%60:02d}": (n-1) % 1440 for n in range(1440)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checksum(path):
    with path.open("rb") as source:
        return sha256_stream(source)


def sha256_stream(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(2**20), b""):
        digest.update(block)
    return digest.hexdigest()


def verify_runs(paths, plan):
    reference = read_json(SOURCE / "runs/seed42/attempt_1/results/20261124_232332_438609/run_manifest.json")
    manifests = {arm: read_json(path / "run_manifest.json") for arm, path in paths.items()}
    full, reset = (manifests[key] for key in ARMS)
    base = reference["scientific_settings"]
    for name, entry in full['inputs'].items():
        if checksum(Path(entry['path'])) != entry['sha256']:
            raise ValueError(f'Frozen input file changed: {name}')
    for name, digest in full['source_sha256'].items():
        if checksum(HERE/'scheduled_source'/name) != digest:
            raise ValueError(f'Simulator source changed since launch: {name}')
    for arm, m in manifests.items():
        settings = m["scientific_settings"]
        # The archive reaches these same weights through its .cache junction.
        model_file=settings['local_llm']['gguf_file']
        if not Path(model_file).samefile(base['local_llm']['gguf_file']):
            raise ValueError(f'{arm}: the archived model file was replaced')
        expected = {**base, "simulation": {**base["simulation"], "days": DAYS, "workday_departures":"fixed"},
                    'local_llm':{**base['local_llm'],'gguf_file':model_file},
                    "ablation": {**base["ablation"], "reset_cross_day_cognition": arm == "daily_reset"}}
        if settings != expected:
            changed = [key for key in expected if expected[key] != settings.get(key)]
            raise ValueError(f"{arm}: changed original operating conditions {changed}")
        if (not m["kind"].startswith("live_llm") or m["status"] != "completed" or m.get("error_type")
                or m["expected_steps"] != m["completed_steps"] or m["completed_steps"] != DAYS*1440
                or m["runtime"]["seed"] != 42 or m["runtime"]["traffic_engine"] != "sumo"
                or m["decision_population"] != reference["decision_population"]
                or m["inputs"] != reference["inputs"] or m.get("new_remote_calls", 0)
                or m['local_model_provenance']['gguf_sha256'] != reference['local_model_provenance']['gguf_sha256']
                or m['new_local_calls'] <= 0 or m['new_local_calls']+m['reused_replies'] != m['recorded_replies']):
            raise ValueError(f"{arm}: run, cohort, seed, input or model check failed")
        if len(m["physical_days"]) != DAYS or len(m["distribution_network"]["days"]) != DAYS or len(m['charging_bill_days'])!=DAYS:
            raise ValueError(f"{arm}: missing recorded physical days")
        for day, (phy, power) in enumerate(zip(m["physical_days"], m["distribution_network"]["days"]), 1):
            if (phy["day"] != day or power["day"] != day or power["solver_steps"] != {"optimal":1440}
                    or max(map(abs,phy["balance_error_kwh"].values())) > 1e-4):
                raise ValueError(f"{arm}: energy balance or power-flow failure on day {day}")
            bill=m['charging_bill_days'][day-1]
            if (bill['day']!=day or not np.isclose(sum(phy['charging_kwh'].values()),
                    bill['bought_kwh']-bill['sold_kwh'],rtol=0,atol=1e-6) or bill['bought_kwh']<=0 or
                    not np.isclose(bill['bought_cny']/bill['bought_kwh'],bill['mean_purchase_price_cny_per_kwh'])):
                raise ValueError(f'{arm}: daily market ledger or denominator mismatch on day {day}')
            for field in ("battery_kwh", "on_road", "awaiting_road_insertion"):
                if phy["start"][field] != m["physical_days"][0]["start"][field]:
                    raise ValueError(f"{arm}: prescribed physical opening changed on day {day}: {field}")
        bg = m['background_traffic']
        ref_bg = reference['background_traffic']
        if (bg['planned_departures_by_hour']!=ref_bg['planned_departures_by_hour'] or len(bg['days'])!=DAYS or
                len(m['controlled_activities'])!=DAYS or any(row['scheduled_for_day']!=sum(ref_bg['planned_departures_by_hour'])
                for row in bg['days']) or any(row['scheduled_for_day']!=reference['controlled_activities'][0]['scheduled_for_day']
                for row in m['controlled_activities'])):
            raise ValueError(f'{arm}: exogenous vehicle demand changed during the trial')
    if (full["source_sha256"] != reset["source_sha256"] or full["effective_local_server"] != reset["effective_local_server"]
            or not reset.get("shared_day_one") or Path(reset["shared_day_one"]["source"]).resolve() != paths["full"].resolve()
            or reset["first_day_warmup"] != full["first_day_warmup"] or full['reused_replies'] != 0
            or reset['reused_replies'] != full['first_day_warmup']['replies']):
        raise ValueError("The two workdays do not have a verified shared pre-reflection first day")
    if checksum(HERE / "jobs_scheduled.json") != plan["jobs_sha256"]:
        raise ValueError("Jobs differ from the registered comparison")
    # Verify the whole simulated first day, including the other 791 EVs.
    shared_ledgers={}
    for filename in ('activity_outcomes.csv','charging_events.csv','grid_intervals.csv',
                     'network_traffic.csv','agent_loads.csv'):
        full_ledger=first_day_ledger(paths['full']/filename)
        if full_ledger != first_day_ledger(paths['daily_reset']/filename):
            raise ValueError(f'The full first-day ledger differs: {filename}')
        shared_ledgers[filename]=full_ledger
    return manifests,shared_ledgers


def first_day_ledger(path):
    with path.open('rb') as stream:
        digest=sha256(stream.readline())
        rows=0
        for line in stream:
            if not line.startswith(b'1,'):
                break
            digest.update(line)
            rows+=1
    return dict(records=rows,sha256=digest.hexdigest())


def vehicle_hours(folder, fleet_ids, days):
    """Integrate minute-end kW in its preceding minute, including 00:00 in hour 23."""
    vehicle_index = {name: i for i, name in enumerate(fleet_ids)}
    visits = np.zeros((days,1440,len(fleet_ids)),dtype=np.uint16)
    power = np.zeros((days,len(fleet_ids),24))
    file = folder / "agent_loads.csv"
    for chunk in pd.read_csv(file,usecols=["Day","Time","Agent_ID","Load_kW"],chunksize=250_000):
        dd = chunk["Day"].to_numpy(dtype=int)-1
        ii = chunk["Agent_ID"].map(vehicle_index)
        mm = chunk["Time"].map(MINUTES)
        kw = chunk["Load_kW"].to_numpy()
        if (ii.isna().any() or mm.isna().any() or dd.min()<0 or dd.max()>=days or
                not np.isfinite(kw).all() or (kw<0).any()):
            raise ValueError(f"Invalid vehicle, timestamp or power in {file}")
        ii, mm = ii.to_numpy(dtype=int), mm.to_numpy(dtype=int)
        np.add.at(visits, (dd,mm,ii), 1)
        np.add.at(power, (dd,ii,mm//60), kw/60)
    if not np.all(visits==1):
        raise ValueError(f"Missing or duplicate driver-minute in {file}")
    return power


def score_arm(folder, manifest, fleet, reference_price, days=DAYS):
    all_ids = sorted(fleet)
    selected = sorted(manifest["decision_population"]["selected_vehicle_ids"])
    ix = [all_ids.index(v) for v in selected]
    index = pd.MultiIndex.from_product([range(1,days+1),selected],names=["day","driver"])
    all_kwh = vehicle_hours(folder, all_ids, days)
    data = all_kwh[:,ix,:]
    day_index = np.arange(1,days+1)
    grid = pd.read_csv(folder / "grid_intervals.csv")
    g = grid.groupby("Day")
    native_energy = np.array([x["charging_kwh"]["controlled"]+x["charging_kwh"]["background"]
                              for x in manifest["physical_days"]])
    grid_kwh = (g.Agent_Charging_MW.sum()+g.Background_Charging_MW.sum()).to_numpy()*1000/60
    if (not g.size().index.equals(pd.Index(day_index)) or not g.size().eq(1440).all() or
            not np.allclose(grid_kwh,native_energy,rtol=0,atol=1e-4) or
            np.max(abs(grid_kwh-all_kwh.sum(axis=(1,2))))>len(all_ids)*1440*.005/60):
        raise ValueError("Meter and grid integration mismatch")
    states = pd.read_csv(folder / "repeated_driver_states.csv")
    if len(states)!=2*len(index) or states.duplicated(["day","phase","driver"]).any():
        raise ValueError("Incomplete driver boundary census")
    opening = states.query("phase=='opening'").set_index(["day","driver"]).loc[index]
    closing = states.query("phase=='closing'").set_index(["day","driver"]).loc[index]
    if not opening.capacity_kwh.equals(closing.capacity_kwh):
        raise ValueError("Vehicle capacities changed")
    if opening.changed_departures.any() or closing.changed_departures.any():
        raise ValueError("A driver changed an exogenous appointment in a fixed-timetable run")
    bill_columns=['bought_cny','bought_kwh','sold_cny','sold_kwh']
    if opening[bill_columns].abs().to_numpy().max()>1e-12:
        raise ValueError('Previous financial day was charged a second time')
    expected_soc = np.array([fleet[i]["schedule"]["initial_soc"] for i in selected])
    if not np.allclose(opening.soc.to_numpy().reshape(days,-1),expected_soc,rtol=0,atol=1e-12):
        raise ValueError("An opening SoC differs from the assigned car's preset")
    if manifest["scientific_settings"]["ablation"]["reset_cross_day_cognition"]:
        if (opening.changed_departures.any() or opening.older_buffer_entries.any()
                or opening.groupby(level="day").memory_partition.first().nunique() != days
                or opening.reset_index().groupby("driver")[["anxiety","price_sensitivity","price_anchor","strategy"]]
                   .nunique().max().max()!=1):
            raise ValueError("Evidence of previous-day cognition in the daily-reset arm")

    df = pd.DataFrame(index=index)
    df["role"] = [fleet[v]["profile"]["role_type"] for d,v in index]
    df["kwh"] = data.sum(axis=2).ravel()
    df["battery_open_kwh"] = opening.soc*opening.capacity_kwh
    df["battery_close_kwh"] = closing.soc*closing.capacity_kwh
    for col in ("anxiety","price_sensitivity","changed_departures","older_buffer_entries"):
        df["opening_"+col]=opening[col]
    sessions = pd.read_csv(folder / "charging_events.csv", keep_default_na=False)
    for column in ('Energy_kWh','Cost'):
        sessions[column]=pd.to_numeric(sessions[column])
    totals=sessions.groupby('Day').agg(kwh=('Energy_kWh','sum'),cny=('Cost','sum'),segments=('Day','size'))
    for bill in manifest['charging_bill_days'][:days]:
        total=totals.loc[bill['day']]
        budget=(total.segments+1)*.0051
        if (abs(total.kwh-(bill['bought_kwh']-bill['sold_kwh']))>budget or
                abs(total.cny-(bill['bought_cny']-bill['sold_cny']))>budget):
            raise ValueError(f"All-vehicle session invoices disagree with the market ledger on day {bill['day']}")
    paid = sessions.loc[sessions.ID.isin(selected) & sessions.Energy_kWh.gt(0)].copy()
    session_groups=paid.groupby(["Day","ID"])
    df["paid_cny"]=session_groups.Cost.sum().reindex(index,fill_value=0)
    df["positive_sessions"]=session_groups.size().reindex(index,fill_value=0)
    df['meter_bought_cny']=closing.bought_cny
    df['meter_bought_kwh']=closing.bought_kwh
    df['observed_unit_price_cny_per_kwh'] = closing.bought_cny.div(closing.bought_kwh.where(closing.bought_kwh.gt(0)))
    df['overnight_open_cost_cny']=paid[paid.Session_End_Status.isin(['open_at_reset','open_at_horizon'])].groupby(
        ['Day','ID']).Cost.sum().reindex(index,fill_value=0)
    if (closing[['sold_cny','sold_kwh']].abs().to_numpy().max()>1e-9 or
            (df.paid_cny.sub(df.meter_bought_cny).abs()>.0051*(df.positive_sessions+1)).any()):
        raise ValueError('Daily settled purchase costs disagree with observed sessions')
    session_kwh=session_groups.Energy_kWh.sum().reindex(index,fill_value=0)
    if ((df.kwh-session_kwh).abs() > .005*1440/60 + .0051*(df.positive_sessions+1)).any():
        raise ValueError("Vehicle session energy and minute metering disagree")
    if ((df.kwh-df.meter_bought_kwh).abs()>.005*1440/60+1e-8).any():
        raise ValueError('Hourly meter and actual nightly purchased energy disagree')
    df["adjusted_cost_cny"]=df.paid_cny + reference_price*(df.battery_open_kwh-df.battery_close_kwh)
    adjacent=np.full((days,len(selected)),np.nan)
    adjacent[1:] = np.abs(data[1:]-data[:-1]).mean(axis=2)
    df["adjacent_hourly_mae_kwh"]=adjacent.ravel()
    schedules = {(v,t["trip_id"]):t for v in selected for t in fleet[v]["schedule"]["trips"]}
    activities = pd.read_csv(folder / "activity_outcomes.csv", keep_default_na=False)
    activities=activities.loc[activities.Agent_ID.isin(selected)].copy()
    if len(activities)!=len(schedules)*days or activities.duplicated(["Day","Agent_ID","Trip_ID"]).any():
        raise ValueError("Activity census does not match the fixed demand")
    activities["completed"]=activities.Status.eq("arrived")
    # Reconstruct actual lateness from the external timetable, independently of the nightly narrative.
    due = [datetime.fromisoformat(schedules[(r.Agent_ID,r.Trip_ID)]["latest_arrival_time"])
           + timedelta(days=r.Day-1) for r in activities.itertuples()]
    arrival = pd.to_datetime(activities.Actual_Arrival.where(activities.completed))
    if not arrival.notna().equals(activities.completed):
        raise ValueError("An arrived trip is missing its physical arrival time")
    lateness = (arrival - pd.DatetimeIndex(due)).dt.total_seconds() / 60
    activities["on_time"] = activities.completed & lateness.le(0)
    activities["arrived_late_minutes"] = np.trunc(lateness.clip(lower=0).fillna(0)).astype(int)
    original_departures = [datetime.fromisoformat(schedules[(r.Agent_ID,r.Trip_ID)]['depart_time'])
                           + timedelta(days=r.Day-1) for r in activities.itertuples()]
    activities['planned_shift_min'] = ((pd.to_datetime(activities.Planned_Departure) - pd.to_datetime(original_departures))
                                       .dt.total_seconds()/60)
    activities['abs_shift'] = activities.planned_shift_min.abs()
    activities['earlier'] = activities.planned_shift_min.lt(0)
    activities['later'] = activities.planned_shift_min.gt(0)
    ag=activities.groupby(["Day","Agent_ID"])
    df["planned"]=ag.size().reindex(index,fill_value=0)
    df["on_time"]=ag.on_time.sum().reindex(index,fill_value=0)
    df["completed"]=ag.completed.sum().reindex(index,fill_value=0)
    df["arrived_late_minutes"]=ag.arrived_late_minutes.sum().reindex(index,fill_value=0)
    df['departure_advanced'] = ag.earlier.sum().reindex(index,fill_value=0)
    df['departure_delayed'] = ag.later.sum().reindex(index,fill_value=0)
    df['sum_departure_shift_min'] = ag.planned_shift_min.sum().reindex(index,fill_value=0)
    df['sum_abs_departure_shift_min'] = ag.abs_shift.sum().reindex(index,fill_value=0)
    df['max_abs_departure_shift_min'] = ag.abs_shift.max().reindex(index,fill_value=0)
    assigned=np.array([len(fleet[v]["schedule"]["trips"]) for v in selected])
    if not np.all(df.planned.to_numpy().reshape(days,-1)==assigned):
        raise ValueError("Per-vehicle daily demand changed")
    if not (df.departure_advanced+df.departure_delayed).equals(df.opening_changed_departures):
        raise ValueError('Realized timetable ledger disagrees with recorded morning schedule changes')
    return df.reset_index(), data


def summarize(driver, hourly, protocol):
    df=driver.set_index(["arm","day","driver"]).sort_index()
    full, control = (df.xs(arm,level="arm") for arm in ARMS)
    d1=(1,slice(None))
    numeric=["kwh","paid_cny","battery_open_kwh","battery_close_kwh","adjusted_cost_cny","on_time","completed"]
    if (not np.array_equal(hourly["full"][0],hourly["daily_reset"][0]) or
            not np.allclose(full.loc[d1,numeric],control.loc[d1,numeric],rtol=0,atol=1e-10)):
        raise ValueError("Per-driver first-day outcomes differ")
    initial_chargers=full.xs(1).query("kwh>0").index
    delta=(full.adjusted_cost_cny-control.adjusted_cost_cny).rename("full_minus_reset_cny").reset_index()
    late=delta[delta.day.isin(protocol["late_adjacent_day_transitions"])].groupby("driver").full_minus_reset_cny.mean().to_frame()
    late["role"]=full.xs(1).role
    values=late.full_minus_reset_cny.to_numpy()
    cents=np.sign(values)*np.floor(np.abs(values)*100+.5+1e-10)
    late["cost_direction"]=np.select([cents<0,cents>0],["lower","higher"],default="same")
    rows=[]; outcomes={}
    for arm in ARMS:
        part=df.xs(arm,level="arm").reset_index()
        evaluation=part[part.day.isin(protocol["primary_evaluation_days"])]
        outcomes[arm]=dict(vehicle_days=len(evaluation),scheduled=int(evaluation.planned.sum()),
                           completed=int(evaluation.completed.sum()),on_time=int(evaluation.on_time.sum()),
                           on_time_pct=100*evaluation.on_time.sum()/evaluation.planned.sum(),
                           adjusted_cost=evaluation.adjusted_cost_cny.mean(),paid=evaluation.paid_cny.mean(),
                           mean_energy_kwh=evaluation.kwh.mean(),active_vehicle_days=int((evaluation.kwh>0).sum()),
                           distinct_charging_drivers=int(evaluation.loc[evaluation.kwh.gt(0),'driver'].nunique()))
        for d,g in part.groupby("day"):
            for group,gg in (("all",g),("day1_chargers",g[g.driver.isin(initial_chargers)])):
                dayshift=gg.adjacent_hourly_mae_kwh.dropna()
                quant=dayshift.quantile([.25,.5,.75]).to_numpy() if len(dayshift) else (np.nan,)*3
                rows.append(dict(arm=arm,day=d,cohort=group,n=len(gg),active=int(gg.kwh.gt(0).sum()),
                                 daily_kwh=gg.kwh.sum(),adjusted_cost=gg.adjusted_cost_cny.mean(),
                                 paid=gg.paid_cny.mean(),on_time_pct=100*gg.on_time.sum()/gg.planned.sum(),
                                 q25=quant[0],median=quant[1],q75=quant[2],
                                 mean=dayshift.mean() if len(dayshift) else np.nan))
    late_groups={}
    for key,group in [("all",late),*late.groupby("role")]:
        late_groups[key]=dict(n=len(group),mean=group.full_minus_reset_cny.mean(),median=group.full_minus_reset_cny.median(),
                              q25=group.full_minus_reset_cny.quantile(.25),q75=group.full_minus_reset_cny.quantile(.75),
                              counts={k:int(group.cost_direction.eq(k).sum()) for k in ("lower","same","higher")})
    stability={}
    for arm in ARMS:
        for name,ids in (("all",full.xs(1).index),("day1_chargers",initial_chargers)):
            p=df.xs(arm,level="arm").reset_index()
            p=p[p.driver.isin(ids)]
            early=p[p.day.isin(protocol["early_adjacent_day_transitions"])].groupby("driver").adjacent_hourly_mae_kwh.mean()
            end=p[p.day.isin(protocol["late_adjacent_day_transitions"])].groupby("driver").adjacent_hourly_mae_kwh.mean()
            # Counts use a numeric tolerance only to distinguish identical meter readings.
            diff=end-early
            stability[f"{arm}_{name}"]=dict(n=len(early),early_mean=early.mean(),late_mean=end.mean(),
                                            early_median=early.median(),late_median=end.median(),
                                            lower=int((diff < -1e-10).sum()),higher=int((diff > 1e-10).sum()),
                                            equal=int((diff.abs()<=1e-10).sum()))
    mean_difference=(hourly['full']-hourly['daily_reset']).mean(axis=1)
    post=mean_difference[np.asarray(protocol['primary_evaluation_days'])-1]
    windows={f'{start:02d}–{start+6:02d}':float(post[:,start:start+6].sum(axis=1).mean())
             for start in (0,6,12,18)}
    # Describe the reach of changes without selecting successful drivers or thresholds for kWh loss.
    # Each cell says whether this driver actually received energy in this hour of the fixed workday.
    evaluation_days = np.asarray(protocol['primary_evaluation_days']) - 1
    full_hours, reset_hours = (hourly[arm][evaluation_days] > 0 for arm in ARMS)
    full_active, reset_active = (hours.any(axis=2) for hours in (full_hours, reset_hours))
    changed = (full_hours != reset_hours).any(axis=2)
    both = full_active & reset_active
    different_hours = {
        'all_vehicle_days': int(changed.size),
        'both_inactive': int((~(full_active | reset_active)).sum()),
        'full_only': int((full_active & ~reset_active).sum()),
        'reset_only': int((reset_active & ~full_active).sum()),
        'both_active_same_hours': int((both & ~changed).sum()),
        'both_active_different_hours': int((both & changed).sum()),
        'any_changed_vehicle_days': int(changed.sum()),
        'distinct_drivers_with_any_changed_hours': int(changed.any(axis=0).sum()),
        'distinct_drivers_ever_charging_in_either_arm': int((full_active | reset_active).any(axis=0).sum()),
        'per_day_changed': changed.sum(axis=1).tolist(),
        'daily_counts': [dict(day=int(day + 1), both_active_different_hours=int((both[i] & changed[i]).sum()),
                              full_only=int((full_active[i] & ~reset_active[i]).sum()),
                              reset_only=int((reset_active[i] & ~full_active[i]).sum()))
                         for i,day in enumerate(evaluation_days)],
    }
    # A car can move across hours even with a fresh memory every morning.
    # Apply the same hourly-presence definition to adjacent workdays in each arm.
    different_hours["within_arm"] = {}
    for arm in ARMS:
        occupied = hourly[arm] > 0
        adjacent_change = (occupied[evaluation_days] != occupied[evaluation_days - 1]).any(axis=2)
        different_hours["within_arm"][arm] = {
            "vehicle_days_with_different_hours": int(adjacent_change.sum()),
            "distinct_drivers": int(adjacent_change.any(axis=0).sum()),
            "per_day": adjacent_change.sum(axis=1).tolist(),
        }
    # Mechanism diagnostics distinguish schedule changes or bounded parameters from uniform improvement.
    mechanisms={}
    for arm in ARMS:
        dd=df.xs(arm,level='arm').reset_index()
        markers=[]
        for day,g in dd.groupby('day'):
            at_limit = (g[['opening_anxiety','opening_price_sensitivity']].le(1e-9)
                        | g[['opening_anxiety','opening_price_sensitivity']].ge(1-1e-9)).any(axis=1)
            markers.append(dict(day=int(day),drivers_with_shift=int(g.opening_changed_departures.gt(0).sum()),
                                trips_earlier=int(g.departure_advanced.sum()),trips_later=int(g.departure_delayed.sum()),
                                avg_signed_shift_per_planned_trip=g.sum_departure_shift_min.sum()/g.planned.sum(),
                                avg_abs_shift_per_planned_trip=g.sum_abs_departure_shift_min.sum()/g.planned.sum(),
                                max_abs_shift_min=g.max_abs_departure_shift_min.max(),
                                drivers_at_either_parameter_bound=int(at_limit.sum()),
                                drivers_with_older_entries_in_buffer=int(g.opening_older_buffer_entries.gt(0).sum())))
        mechanisms[arm]=markers
    return pd.DataFrame(rows),late.reset_index(),dict(outcomes=outcomes,late_cost=late_groups,stability=stability,
                    shared_first_day_positive_drivers=len(initial_chargers),mechanism_diagnostics=mechanisms,
                    average_energy_difference_by_six_hour_window=windows,paired_charging_hours=different_hours)


def past_memory_check(folder, ids, quiet_nights=frozenset()):
    """Exact, untruncated matching to text present on a previous day and absent throughout today."""
    mem=pd.read_csv(folder / "raw_memories.csv",keep_default_na=False)
    mem=mem[mem.Agent_ID.isin(ids)]
    by_person_day=defaultdict(set)
    normalize=lambda s: " ".join(str(s).split())
    for row in mem.itertuples():
        by_person_day[row.Agent_ID,row.Day].add(normalize(row.Content_Str))
    logs=pd.read_csv(folder / "llm_usage.csv",keep_default_na=False)
    dec=logs[logs.Agent_ID.isin(ids) & logs.Call_Type.eq("decision") & logs.Day.gt(1)]
    found=[]
    matched_types=defaultdict(list)
    previous=defaultdict(dict)
    rules_from_quiet=defaultdict(set)
    rules_from_other_nights=defaultdict(set)
    retrieved_quiet_rules=set()
    charging_visit_ages=[]
    for day in range(2,DAYS+1):
        for v in ids:
            previous_day=by_person_day[v,day-1]
            previous[v].update(dict.fromkeys(previous_day, day-1))
            origin=rules_from_quiet if (v,day-1) in quiet_nights else rules_from_other_nights
            origin[v].update(item for item in previous_day if item.startswith('[RULE]'))
        for r in dec[dec.Day.eq(day)].itertuples():
            text=r.Retrieved_Memories
            chunks=text.split(" || ")
            if len(text)>=300:
                chunks=chunks[:-1]  # The logger truncates the last item at 300 characters.
            earlier=previous[r.Agent_ID]
            same_day_texts=by_person_day[r.Agent_ID,day]
            matched={item for item in map(normalize,chunks) if item and item in earlier and item not in same_day_texts}
            if matched:
                # A repeated text is credited only with its youngest possible prior age.
                found.append((r.Agent_ID,day,max(day-earlier[item] for item in matched)))
                categories=set()
                visit_ages=[]
                for item in matched:
                    if item.startswith('Epi:'):
                        categories.add('recorded_episode')
                        if item.endswith(('[REGRET]','[FAILURE]')):
                            categories.add('recorded_adverse_episode')
                        delivery=re.search(r'\b(?:Received|Charged)\s+(\d+(?:\.\d+)?)\s*kWh\b',item)
                        if delivery and float(delivery[1])>0:
                            categories.update(('recorded_charging_visit_with_delivery','recorded_charging_visit'))
                            visit_ages.append(day-earlier[item])
                        if 'Fast-charge visit at ' in item and 'No metered energy delivered' in item:
                            categories.update(('recorded_charging_visit_without_delivery','recorded_charging_visit'))
                            visit_ages.append(day-earlier[item])
                    elif item.startswith('[RULE]'):
                        categories.add('distilled_rule')
                        if item in rules_from_quiet[r.Agent_ID] and item not in rules_from_other_nights[r.Agent_ID]:
                            categories.add('rule_recorded_only_on_quiet_prior_nights')
                            retrieved_quiet_rules.add((r.Agent_ID,item))
                    elif item.startswith('Snap: Day ') and ' Summary: Cost CNY ' in item:
                        if float(item.split(' Summary: Cost CNY ',1)[1].split(',',1)[0])>0:
                            categories.add('summary_with_positive_personal_bill')
                for label in categories:
                    matched_types[label].append(r.Agent_ID)
                if visit_ages:
                    charging_visit_ages.append(max(visit_ages))
    by_day=[]
    for day, decisions in dec.groupby('Day'):
        owners=[driver for driver, retrieval_day, _ in found if retrieval_day == day]
        by_day.append(dict(day=int(day), decisions=len(decisions), confirmed_prior=len(owners),
                           drivers_with_confirmed_prior=len(set(owners))))
    return dict(decisions=len(dec),unambiguously_prior=len(found),drivers=len({r[0] for r in found}),
                decisions_with_memory_at_least_two_days_old=sum(age>=2 for _,_,age in found),
                max_confirmed_age_days=max((age for _,_,age in found),default=0),
                matched_prior_types={key:dict(decisions=len(owners),drivers=len(set(owners)))
                                     for key,owners in sorted(matched_types.items())},
                distinct_person_rule_pairs_from_quiet_nights_retrieved=len(retrieved_quiet_rules),
                confirmed_charging_visit_max_age_days=max(charging_visit_ages,default=0),
                decisions_with_charging_visit_at_least_two_days_old=sum(age>=2 for age in charging_visit_ages),
                days=sorted({r[1] for r in found}),by_day=by_day)


def audit_nightly_experience(folder, drivers, days=DAYS):
    """Describe whether learning records have a personally observed outcome, without classifying advice as false."""
    keys = ['day', 'driver']
    main = drivers.set_index(keys).sort_index()
    nighttime = main.loc[main.index.get_level_values('day') < days].copy()
    following = main.reset_index()
    following['day'] -= 1
    following = following.set_index(keys)
    nighttime['realized_price_change'] = nighttime.opening_price_sensitivity.sub(
        following.opening_price_sensitivity.reindex(nighttime.index)).abs().gt(1e-10)
    memories = pd.read_csv(folder/'raw_memories.csv',keep_default_na=False).rename(
        columns={'Day':'day','Agent_ID':'driver'})
    memories = memories[memories.driver.isin(drivers.driver.unique())]
    for name, mask in [('episode_count',memories.Type.eq('EPISODE')),
                       ('rule_count',memories.Type.eq('HEURISTIC')),
                       ('recorded_grid_alerts',memories.Content_Str.str.contains('Received Broadcast',regex=False))]:
        nighttime[name] = memories[mask].groupby(keys).size().reindex(nighttime.index,fill_value=0)
    # Verify the episodic journal rather than relying solely on type labels in the memory store.
    episodes = pd.read_csv(folder/'episode_logs.csv',keep_default_na=False).rename(
        columns={'Day':'day','Agent_ID':'driver'})
    counts = episodes.groupby(keys).size().reindex(nighttime.index,fill_value=0)
    if not nighttime.episode_count.eq(counts).all():
        raise ValueError('Raw memories and recorded personal episodes disagree')
    no_purchase = nighttime.meter_bought_kwh.eq(0)
    no_personal_episode = no_purchase & nighttime.episode_count.eq(0)
    quiet = (no_personal_episode & nighttime.recorded_grid_alerts.eq(0)
             & nighttime.on_time.eq(nighttime.planned) & nighttime.planned.gt(0))
    never_bought = main.groupby(level='driver').meter_bought_kwh.max().eq(0)
    owner_never_bought = nighttime.index.get_level_values('driver').isin(never_bought[never_bought].index)
    definitions = [('all_interday_nights',np.ones(len(nighttime),dtype=bool)),
                   ('night_without_purchase',no_purchase),
                   ('night_without_purchase_or_recorded_episode',no_personal_episode),
                   ('also_all_activities_on_time_and_no_recorded_grid_alert',quiet),
                   ('ten_day_non_purchasers',owner_never_bought)]
    def describe(part):
        with_rule=part.rule_count.gt(0)
        return dict(driver_nights=len(part),drivers=part.index.get_level_values('driver').nunique(),
                    recorded_episodes=int(part.episode_count.sum()),recorded_alerts=int(part.recorded_grid_alerts.sum()),
                    new_rules=int(part.rule_count.sum()),nights_with_new_rule=int(with_rule.sum()),
                    drivers_with_new_rule=part.index.get_level_values('driver')[with_rule].nunique(),
                    nights_with_actual_price_sensitivity_change=int(part.realized_price_change.sum()),
                    drivers_with_actual_price_sensitivity_change=part.index.get_level_values('driver')[
                        part.realized_price_change].nunique())
    quiet_slots={(v,int(d)) for d,v in nighttime.index[quiet]}
    return {name:describe(nighttime.loc[mask]) for name,mask in definitions},quiet_slots


def verify_nightly_costs(folder, drivers, manifest):
    mem=pd.read_csv(folder/'raw_memories.csv', keep_default_na=False)
    mem=mem[mem.Agent_ID.isin(drivers.driver.unique()) & mem.Type.eq('SNAPSHOT')].copy()
    parsed=mem.Content_Str.str.extract(r'Day (\d+) Summary: Cost CNY (-?\d+\.\d+), Delay (\d+)m\.')
    mem=mem.loc[parsed[0].notna(),['Day','Agent_ID']].copy()
    mem['text_day']=parsed.loc[mem.index,0].astype(int)
    mem['reflected_cny']=parsed.loc[mem.index,1].astype(float)
    mem['reflected_delay_min']=parsed.loc[mem.index,2].astype(int)
    if len(mem)!=len(drivers) or not mem.Day.eq(mem.text_day).all():
        raise ValueError('Missing or duplicate nightly cost summaries')
    merged=drivers.merge(mem,left_on=['day','driver'],right_on=['Day','Agent_ID'],validate='one_to_one')
    error=merged.reflected_cny.sub(merged.meter_bought_cny).abs()
    if len(merged)!=len(drivers) or error.max()>.0050001:
        raise ValueError('The nightly stored amount differs from actual metered purchases')
    if not merged.reflected_delay_min.eq(merged.arrived_late_minutes).all():
        raise ValueError('Nightly lateness differs from the original deadlines and realized trip arrivals')
    prices=[b['mean_purchase_price_cny_per_kwh'] for b in manifest['charging_bill_days']]
    return dict(verified_driver_nights=len(merged), verified_lateness_minutes=int(merged.arrived_late_minutes.sum()),
                rounding_error_max_cny=float(error.max()),
                with_positive_open_cost=int(merged.overnight_open_cost_cny.gt(0).sum()),
                open_session_cost_cny=float(merged.overnight_open_cost_cny.sum()),market_cny_per_kwh=prices)


def write_results_table(report, output):
    rows=[]
    for arm in ARMS:
        measured=report['outcomes'][arm]
        memory=report['earlier_memory_in_decisions'][arm]
        records=memory['matched_prior_types'].get('recorded_charging_visit',{}).get('decisions',0)
        values={'含往日充电站记录的决策数':records, '日间 LLM 决策总数':memory['decisions']}
        for cohort,label in [('all','全部车辆'),('day1_chargers','首日充电车辆')]:
            stability=report['stability'][f'{arm}_{cohort}']
            values[f'{label}第2–4天相邻日逐时电量绝对差（kWh）']=stability['early_mean']
            values[f'{label}第8–10天相邻日逐时电量绝对差（kWh）']=stability['late_mean']
        values.update({'日均充电电量（kWh/车）':measured['mean_energy_kwh'],
                       '日均折算成本（元/车）':measured['adjusted_cost'],
                       '按期到达行程数':measured['on_time'],'原计划行程数':measured['scheduled'],
                       '准时到达率（%）':measured['on_time_pct']})
        rows.append(values)
    table=pd.DataFrame(rows,index=['保留跨日经验','每日重置经验']).T
    table.to_csv(output/'adaptation_table.csv',encoding='utf-8-sig',index_label='指标')


def main():
    batch=read_json(HERE / "runs_scheduled/batch.json")["jobs"]
    if not all(batch[a]["status"]=="completed" for a in ARMS):
        raise RuntimeError("Both ten-day runs must be completed before final analysis")
    paths={}
    for arm in ARMS:
        path,=Path(batch[arm]["output"]).glob("results/*/run_manifest.json")
        paths[arm]=path.parent
    protocol=read_json(HERE/"protocol_scheduled.json")
    manifests,shared_ledgers=verify_runs(paths,protocol)
    file=Path(manifests["full"]["inputs"]["agents_file"]["path"])
    fleet={v["id"]:v for v in read_json(file)}
    tables={}; cubes={}
    for arm in ARMS:
        df,cubes[arm]=score_arm(paths[arm],manifests[arm],fleet,protocol["closing_battery_cny_per_kwh"])
        tables[arm]=df.assign(arm=arm)
    drivers=pd.concat(tables.values(),ignore_index=True)
    daily,late,results=summarize(drivers,cubes,protocol)
    ids=manifests["full"]["decision_population"]["selected_vehicle_ids"]
    results['nightly_billing']={k:verify_nightly_costs(p,tables[k],manifests[k]) for k,p in paths.items()}
    results['exploratory_nightly_evidence']={}
    results['earlier_memory_in_decisions']={}
    results['evidence_audit_notes']={
        'scope':'The first nine nights can influence a subsequent observed workday. This is a descriptive audit added after inspecting the first five nights.',
        'quiet_night':'No personal metered purchase, no recorded CASE episode, all assigned trips arrived on time and no recorded grid alert that day.',
        'price_change':'Difference in the actual opening price-sensitivity coefficient on consecutive days.',
        'prompt_match':'Exact same-owner prior text absent throughout the current day. The last fragment of a truncated 300-character retrieval log is discarded. Counts are lower bounds.',
        'quiet_rule_match':'Every prior occurrence of this same rule text for its owner was on a quiet night. This identifies the recording context, not the truth value or causal effect of the text.'
    }
    for arm,path in paths.items():
        audit,quiet_nights=audit_nightly_experience(path,tables[arm])
        results['exploratory_nightly_evidence'][arm]=audit
        results['earlier_memory_in_decisions'][arm]=past_memory_check(path,ids,quiet_nights)
    for arm, folder in paths.items():
        bad = Counter()
        with (folder/'api_replies.jsonl').open(encoding='utf8') as stream:
            for line in stream:
                reply = json.loads(line)
                if (reply['usage'] or {}).get('unfinished_action'):
                    raw = reply['content'].replace('\n',' ').replace('\r',' ')[:500]
                    bad[reply['agent_id'], raw] += 1
        usage = pd.read_csv(folder/'llm_usage.csv', keep_default_na=False)
        blocked = usage.loc[usage.Call_Type.eq('decision') & usage.Validated_Decision.eq('ERROR')
                            & usage.Is_Illegal.eq(1) & usage.FSM_Intercepted.eq(1)]
        recorded = Counter(zip(blocked.Agent_ID, blocked.Raw_JSON))
        if bad - recorded or sum(bad.values()) != manifests[arm]['decision_validation_errors'].get('truncated_action',0):
            raise ValueError(f'{arm}: an unfinished reply lacks a matching recorded rejection')
        results.setdefault('guarded_generation', {})[arm] = dict(
            unfinished_actions_blocked=sum(bad.values()),
            length_limited_inference_attempts=sum(x.get('length_limited_replies',0)
                                                    for x in manifests[arm]['operations_by_day'].values()))
    if results["earlier_memory_in_decisions"]["daily_reset"]["unambiguously_prior"]:
        raise ValueError("A reset driver demonstrably accessed a previous-day text")
    output=HERE/"results_scheduled"
    output.mkdir(exist_ok=True)
    drivers.to_csv(output/"driver_days.csv",index=False)
    daily.to_csv(output/"daily_summary.csv",index=False)
    late.to_csv(output/"late_paired_cost.csv",index=False)
    rows=[]
    for arm,cube in cubes.items():
        for role in ("all","COMMUTER","GIG_WORKER"):
            ii=[i for i,v in enumerate(sorted(ids)) if role=="all" or fleet[v]["profile"]["role_type"]==role]
            means=cube[:,ii,:].mean(axis=1)
            for day,hours in enumerate(means,1):
                rows.extend((arm,role,day,hour,value) for hour,value in enumerate(hours))
    pd.DataFrame(rows,columns=["arm","role","day","hour_start","mean_kwh_per_driver"]).to_csv(
        output/"hourly_profiles.csv",index=False)
    results["protocol_sha256"]=checksum(HERE/"protocol_scheduled.json")
    results["previous_unanchored_diagnostic_sha256"]=protocol["diagnostic"]["summary_sha256"]
    results['billing_correction_sha256']=checksum(HERE/'metering_correction.json')
    results['run_recovery_sha256']=checksum(HERE/'run_recovery.json')
    results['shared_first_day']=dict(daytime_checkpoint=manifests['full']['first_day_warmup'],ledgers=shared_ledgers)
    results["sample"]=dict(drivers=len(ids),days=DAYS,seed=42,roles=tables["full"].query("day==1").role.value_counts().to_dict())
    results["manifests"]={key:dict(path=str(p/"run_manifest.json"),sha256=checksum(p/"run_manifest.json"),
                                   wall_seconds=manifests[key]["controller_wall_s"],local_replies=manifests[key]['new_local_calls'],
                                   shared_replies=manifests[key]['reused_replies'],
                                   outcomes_of_raw_validation=manifests[key]['decision_validation_errors'],
                                   solver_steps=manifests[key]['completed_steps']) for key,p in paths.items()}
    (output/"summary.json").write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    write_results_table(results,output)
    print(json.dumps(results,indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()
