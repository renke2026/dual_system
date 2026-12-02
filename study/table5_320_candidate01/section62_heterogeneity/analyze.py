"""Score vehicle-days, the external class comparison, and the matched text experiment."""
from collections import Counter
import csv
from pathlib import Path
import json

import numpy as np
import pandas as pd

from persona_replay import ARMS, CAPTURE, CHARGE, CONTROL, OUT, WORKDAY, digest, prepare, read


ROLE_COLUMNS = {"COMMUTER": "Private car", "GIG_WORKER": "Taxi"}
CONDITIONS = [p + "_" + a for p, a in ARMS]
BOOTSTRAPS = 10000


def vehicle_days():
    work = read(WORKDAY)
    states_path = WORKDAY.parent / "observed_workday_states.csv"
    if digest(states_path) != work["observations"]["quantity_source_sha256"]:
        raise ValueError("The empirical source has changed")
    obs = pd.read_csv(states_path)
    if len(obs) != 97 or not np.array_equal(obs.iloc[:, 0], np.arange(97)):
        raise ValueError("Unexpected time base for observed charging status")
    observed = {}
    for role, col in ROLE_COLUMNS.items():
        ratios = obs[[f"{col}_workday_{s}" for s in ("driving", "charging", "parked")]].to_numpy()
        if not (np.allclose(ratios[0], ratios[-1]) and (ratios >= 0).all() and np.allclose(ratios.sum(axis=1), 1)):
            raise ValueError("Invalid observed state shares")
        observed[role] = 100 * ratios[:-1, 1]
    drivers = []
    quarters = []
    fingerprints = []
    strata = ["role_type", "price_trait", "anxiety_trait"]
    for policy in ("dual", "sc_mnl"):
        ref = work["arms"][policy]
        path = Path(ref["manifest"])
        m = read(path)
        ids = m["decision_population"]["selected_vehicle_ids"]
        fleet_path = Path(m["inputs"]["agents_file"]["path"])
        if not (digest(path) == ref["manifest_sha256"] and digest(fleet_path) == m["inputs"]["agents_file"]["sha256"]
                and m["runtime"]["seed"] == 42 and m["completed_steps"] == m["expected_steps"] == 1440
                and m["status"] == "completed" and len(set(ids)) == len(ids) == 320):
            raise ValueError("Unexpected cohort, manifest or completion status")
        fingerprints.append((set(ids), m["inputs"], m["physical_days"][0]["start"]))
        summaries = pd.DataFrame([dict(agent=v["id"], **{k: v["profile"][k] for k in strata})
                                  for v in read(fleet_path) if v["id"] in ids]).set_index("agent")
        loads = pd.read_csv(path.parent / "agent_loads.csv", dtype={"Time": "category", "Agent_ID": "category"},
                            usecols=["Day", "Time", "Agent_ID", "Load_kW"])
        meters = loads[loads.Agent_ID.isin(ids)].copy()
        end_slot = {f"{i//60:02}:{i%60:02}": (i - 1) % 1440 for i in range(1440)}
        slot = meters.Time.astype(object).map(end_slot)
        if not (len(meters) == 320 * 1440 and meters.Day.eq(1).all() and meters.Load_kW.ge(0).all()
                and slot.notna().all() and not meters.duplicated(["Agent_ID", "Time"]).any()
                and set(meters.Agent_ID) == set(ids)):
            raise ValueError("Missing, duplicate or invalid minute meters")
        meters["quarter"] = slot // 15
        meters["role"] = meters.Agent_ID.astype(object).map(summaries.role_type)
        meters["charging"] = meters.Load_kW.gt(0)
        per_driver = meters.groupby("Agent_ID", observed=True)
        summaries["charging_min"] = per_driver.charging.sum().astype(int)
        summaries["energy_kwh"] = per_driver.Load_kW.sum() / 60
        np.testing.assert_allclose(summaries.energy_kwh.sum(), ref["cohort_kwh"], atol=1e-7)
        sessions = pd.read_csv(path.parent / "charging_events.csv", keep_default_na=False)
        sessions = sessions[sessions.ID.isin(ids)]
        if (not sessions.Day.eq(1).all() or not sessions.Station_Type.isin(["FCS", "SCS"]).all()
                or not sessions.Energy_kWh.ge(0).all()
                or not sessions.Energy_kWh.gt(0).eq(sessions.First_Positive_Power.ne("")).all()):
            raise ValueError("Unexpected scope or inconsistent charging session records")
        positive = sessions[sessions.Energy_kWh.gt(0)]
        energy = positive.groupby("ID").Energy_kWh.sum().reindex(summaries.index, fill_value=0)
        np.testing.assert_array_equal(energy.gt(0), summaries.charging_min.gt(0))
        counts = sessions.groupby("ID").size().reindex(summaries.index, fill_value=0)
        tolerance = summaries.charging_min * .005 / 60 + counts * .005 + 1e-8
        if (energy.sub(summaries.energy_kwh).abs() > tolerance).any():
            raise ValueError("Session and minute energy do not reconcile by driver")
        summaries["fast_charged"] = summaries.index.isin(positive.loc[positive.Station_Type.eq("FCS"), "ID"])
        summaries["policy"] = policy
        drivers.append(summaries.reset_index())
        for role in ROLE_COLUMNS:
            role_meters = meters[meters.role.eq(role)]
            n_role = int(summaries.role_type.eq(role).sum())
            q = role_meters.groupby("quarter").charging
            if not q.size().eq(n_role * 15).all() or len(q) != 96:
                raise ValueError("Incomplete class exposure")
            fractions = 100 * q.mean().to_numpy()
            np.testing.assert_allclose(fractions, ref["occupancy"][role]["simulated_percent"])
            np.testing.assert_allclose(observed[role], work["observations"]["observed_quarter_hour_percent"][role])
            for quarter, (simulated, obs_share) in enumerate(zip(fractions, observed[role])):
                quarters.append(dict(role=role, quarter=quarter, policy=policy, n_vehicles=n_role,
                                     simulated_pct=simulated, observed_pct=obs_share))
    if fingerprints[0] != fingerprints[1]:
        raise ValueError("Different initial populations, inputs or physical initial states")
    vehicles = pd.concat(drivers, ignore_index=True)
    intervals = pd.DataFrame(quarters)
    vehicles.to_csv(OUT / "vehicle_days.csv", index=False)
    intervals.to_csv(OUT / "charging_status_quarter_hour.csv", index=False)
    groups = []
    for (policy, role), records in vehicles.groupby(["policy", "role_type"]):
        sub = intervals[intervals.role.eq(role) & intervals.policy.eq(policy)]
        groups.append(dict(policy=policy, role=role, vehicles=len(records), any_charge=int(records.charging_min.gt(0).sum()),
                           any_fast=int(records.fast_charged.sum()), mean_charge_pct=float(sub.simulated_pct.mean()),
                           observed_mean_charge_pct=float(sub.observed_pct.mean())))
    groups2 = (vehicles[vehicles.policy.eq("dual")].groupby(strata)
               .agg(vehicles=("agent", "size"),any_fast=("fast_charged", "sum"),
                    any_charge=("charging_min", lambda s: int(s.gt(0).sum()))).reset_index())
    paired_fast = vehicles.pivot(index="agent", columns="policy", values="fast_charged")
    pairs = {f"dual_{int(d)}_sc_mnl_{int(s)}":int(((paired_fast.dual == d) & (paired_fast.sc_mnl == s)).sum())
             for d in (True, False) for s in (True, False)}
    return dict(seed=42, workdays=1, selected_vehicles=320, by_role=groups, by_assigned_profile=groups2.to_dict("records"),
                paired_fast_charge_vehicles=pairs, manifests={k:work["arms"][k]["manifest_sha256"] for k in ("dual","sc_mnl")},
                external_source="https://zenodo.org/records/13852045 (Zhan et al., Fig. 2a, pooled workdays)",
                source_sha256=digest(states_path), metadata="Unweighted assigned cohort. Charging status is positive metered kW. "
                "Full simulation day includes energy delivered to sessions already connected or still open at the day boundary. "
                "The published 96 unique quarter-hour shares are equally weighted; the duplicate midnight row is omitted.")


def validated_action(reply, row):
    from pydantic import ValidationError
    from src.agent.planner import ActionOutput, Planner
    from src.common import EnvironmentObservation

    if reply["finish"] != "stop" or not reply["content"]:
        return "ERROR"
    try:
        parsed = ActionOutput.parse_response(reply["content"], allow_repairs=True)
    except (ValidationError, ValueError, TypeError):
        return "ERROR"
    action = parsed.model_dump()
    if "accept_recharge_window" not in parsed.model_fields_set:
        action.pop("accept_recharge_window")
    obs = EnvironmentObservation.model_validate(row["observation"])
    return Planner.enforce_action_feasibility(action, row["allowed"], obs)["decision"]


def summarize_group(data):
    # Event-level contrast, with each opportunity evaluated in every condition. Resample full driver clusters.
    targets = data[CONDITIONS].eq(data.target, axis=0).astype(float)
    errors = data[CONDITIONS].eq("ERROR")
    valid = ~errors.any(axis=1)
    changed = data[CONDITIONS].where(~errors).nunique(axis=1).gt(1)
    labels = data.repeat_of.to_numpy()
    matched = pd.Series([row[label] for (_, row),label in zip(data.iterrows(),labels)],index=data.index)
    repeat_valid = matched.ne("ERROR") & data[CONTROL].ne("ERROR")
    alternative = targets.copy()
    repeated_target = data[CONTROL].eq(data.target)
    for condition in CONDITIONS:
        replace = data.repeat_of.eq(condition)
        alternative.loc[replace,condition] = repeated_target.loc[replace].astype(float)
    changes = {}
    # Ordered conditions are high-price/high-anxiety, high/low, low/high, low/low.
    for name, weights in (("anxiety", [.5,-.5,.5,-.5]), ("price", [.5,.5,-.5,-.5])):
        weights = np.asarray(weights)
        unit = targets.to_numpy() @ weights
        changes_by_vehicle = pd.DataFrame({"d": unit, "agent": data.agent.to_numpy()}).groupby("agent").d.agg(["sum","size"])
        rng = np.random.default_rng(42)
        sample = rng.integers(0, len(changes_by_vehicle), (BOOTSTRAPS, len(changes_by_vehicle)))
        b = changes_by_vehicle["sum"].to_numpy()[sample].sum(axis=1) / changes_by_vehicle["size"].to_numpy()[sample].sum(axis=1)
        interval = np.quantile(b * 100,[.025,.975])
        # If an invalid output had selected either valid action, bound the rate contrast.
        e = errors.to_numpy().astype(float)
        driver_means = changes_by_vehicle["sum"] / changes_by_vehicle["size"]
        changes[name] = dict(pp=100*unit.mean(), cluster95=interval.tolist(),
            equal_driver_weight_pp=100*float(driver_means.mean()),
            repeated_cell_substitution_pp=float(100*(alternative.to_numpy() @ weights).mean()),
            complete_case_pp=float(100*unit[valid].mean()) if valid.any() else None,
            invalid_bounds_pp=[100*(unit + e @ np.minimum(weights,0)).mean(),100*(unit + e @ np.maximum(weights,0)).mean()])
    return dict(n=len(data), drivers=data.agent.nunique(), complete_four=int(valid.sum()),
                valid_action_changed=int(changed.sum()), complete_changed=int((changed & valid).sum()),
                changed_drivers=int(data.loc[changed,"agent"].nunique()), repeat_both_valid=int(repeat_valid.sum()),
                repeat_action_different=int(((matched != data[CONTROL]) & repeat_valid).sum()),
                repeat_disposition_different=int((matched != data[CONTROL]).sum()),
                repeat_positive_to_negative=int((repeat_valid & matched.eq(data.target) & ~repeated_target).sum()),
                repeat_negative_to_positive=int((repeat_valid & matched.ne(data.target) & repeated_target).sum()),
                validated_positive={c:int(targets[c].sum()) for c in CONDITIONS},
                errors={c:int(errors[c].sum()) for c in CONDITIONS}, contrasts=changes)


def replay_summary():
    spec, prompts = prepare()
    from src.agent.planner import Planner
    from src.common import EnvironmentObservation
    from src.utils.run_record import prompt_digest
    from persona_replay import user_text

    frozen = read(OUT / "replay_protocol.json")
    if any(spec[key] != frozen[key] for key in spec):
        raise ValueError("Frozen input protocol does not match regenerated contexts")
    source_rows = {r["index"]:r for r in read(CAPTURE)["contexts"]}
    run = Path(spec["manifest"]).parent
    receipts = { (r["agent_id"],r["prompt_sha256"]):r["content"]
                 for r in map(json.loads,(run / "api_replies.jsonl").read_text(encoding="utf-8").splitlines()) }
    original_actions = Counter()
    for row in source_rows.values():
        obs = EnvironmentObservation.model_validate(row["observation"])
        key = row["agent"], prompt_digest(row["system_prompt"],user_text(row))
        original = validated_action({"finish":"stop","content":receipts[key]},row)
        original_actions[row["agent"],obs.current_time.strftime("%H:%M"),original] += 1
        for action in row["allowed"]:
            targets = [s.station_id for s in obs.nearby_stations] if action in Planner.NEED_TARGET_DECISIONS else [None]
            if not any(not Planner.action_feasibility_errors({"decision": action, "target_station_id": target},
                                                             row["allowed"], obs) for target in targets):
                raise ValueError("A listed action has no physically feasible realization")
    with (run / "llm_usage.csv").open(encoding="utf-8-sig",newline="") as f:
        logged = Counter((r["Agent_ID"],r["Time"],r["Validated_Decision"]) for r in csv.DictReader(f)
                         if r["Call_Type"]=="decision")
    if original_actions != logged:
        raise ValueError("The scorer does not reproduce the actions in the original workday")
    metadata = {r["index"]:r for r in spec["records"]}
    responses = {}
    for raw in (OUT / "persona_replies.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(raw)
        key = r["index"], r["arm"]
        if (key in responses or key not in prompts or r["model"] != frozen["effective_local_server"]["model"]
                or r["seed"] != metadata[key[0]]["seed"] or r["input_hash"] != frozen["prompt_sha256"][f"{key[0]}/{key[1]}"]):
            raise ValueError("Duplicated, foreign or mispaired receipt")
        responses[key] = validated_action(r,source_rows[key[0]])
    if set(responses) != set(prompts):
        raise ValueError(f"Incomplete replay: {len(responses)}/{len(prompts)}")
    contexts = pd.DataFrame([dict(**m, target=CHARGE[m["state"]],
        **{c:responses[idx,c] for c in CONDITIONS + [CONTROL]}) for idx,m in metadata.items()])
    contexts.to_csv(OUT / "matched_actions.csv",index=False)
    groups = {"seek_charge":contexts.state.isin(["IDLE","DRIVING"]),"stay_charging":contexts.state.eq("CHARGING")}
    return dict(decisions=spec["total_decisions"],native_actions_verified=sum(original_actions.values()),
                decision_vehicles=spec["all_deciding_vehicles"],requests=len(responses),
                discretionary=len(contexts),discretionary_vehicles=spec["discretionary_vehicles"],
                states=dict(Counter(contexts.state)), by_state={k:summarize_group(contexts[keep]) for k,keep in groups.items()},
                overall=summarize_group(contexts), bootstrap_draws=BOOTSTRAPS,
                detail="Validated primary action only. Target = go to a charger when parked/driving, or continue when already charging. "
                "All opportunities denominators include rejected replies; rejections are recorded separately. A switch counts two distinct valid actions, "
                "never rejection vs an action. The bootstrap samples drivers with all their opportunities within each decision family, conditional on this day.")


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--day-only", action="store_true")
    args=cli.parse_args()
    day = vehicle_days()
    if args.day_only:
        print(json.dumps(day, ensure_ascii=False, indent=2))
    else:
        results = dict(workday=day, replay=replay_summary())
        (OUT / "results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(results["replay"],ensure_ascii=False,indent=2))
