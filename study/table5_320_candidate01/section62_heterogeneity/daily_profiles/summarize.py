"""Build Fig. 9 from vehicle-day records and matched charging decisions.

Run with --from-run in the simulation project to authenticate and extract the
archived experiment. Without arguments, regenerate the summaries from the two
source-data tables that accompany the figure.
"""
import argparse
from pathlib import Path
from xml.etree import ElementTree
import json
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PRICE = ("INSENSITIVE", "SENSITIVE")
ANXIETY = ("CALM", "ANXIOUS")
ARMS = [f"{p}_{a}" for p in PRICE for a in ANXIETY]
ACTIONS = {"IDLE": "FIND_CHARGER", "DRIVING": "REROUTE_TO_CHARGER", "CHARGING": "CONTINUE_CHARGING"}
ALTERNATIVES = {"IDLE": "STAY_AND_WAIT", "DRIVING": "KEEP_ROUTE", "CHARGING": "UNPLUG_AND_LEAVE"}
PROFILES = ["role", "price", "anxiety"]


def extract():
    sys.path.insert(0, str(HERE.parent))
    from analyze import replay_summary
    from persona_replay import WORKDAY, digest, read

    protocol = read(HERE.parent / "replay_protocol.json")
    path = Path(protocol["manifest"])
    manifest = read(path)
    fleet_path = Path(manifest["inputs"]["agents_file"]["path"])
    source_day = read(WORKDAY)["arms"]["dual"]
    ids = set(manifest["decision_population"]["selected_vehicle_ids"])
    if not (protocol["manifest_sha256"] == digest(path) == source_day["manifest_sha256"]
            and digest(fleet_path) == manifest["inputs"]["agents_file"]["sha256"]
            and manifest["runtime"]["seed"] == 42 and manifest["status"] == "completed"
            and manifest["expected_steps"] == manifest["completed_steps"] == 1440
            and len(ids) == manifest["decision_population"]["policies"]["full"] == 320):
        raise ValueError("Unexpected full-day run or evaluated fleet")
    vehicles = pd.DataFrame([
        dict(vehicle=v["id"], role=v["profile"]["role_type"], price=v["profile"]["price_trait"],
             anxiety=v["profile"]["anxiety_trait"])
        for v in read(fleet_path) if v["id"] in ids
    ]).set_index("vehicle").sort_index()

    # SUMO routeLength is distance actually driven. The unfinished leg at the
    # day boundary records only its distance driven up to the end of the run.
    trip_file = path.parent / "sumo" / "tripinfo_day_01.xml"
    legs = []
    for _, node in ElementTree.iterparse(trip_file, events=("end",)):
        if node.tag == "tripinfo" and node.get("id") in ids:
            legs.append((node.get("id"), float(node.get("depart")), float(node.get("arrival")),
                         float(node.get("routeLength")), node.get("vaporized", "")))
        node.clear()
    trips = pd.DataFrame(legs, columns=["vehicle", "depart_s", "arrival_s", "metres", "termination"])
    unfinished = trips.arrival_s.eq(-1)
    physical_day = manifest["physical_days"][0]
    if (set(trips.vehicle) != ids or trips.duplicated(["vehicle", "depart_s"]).any()
            or not trips.depart_s.between(0, 86400, inclusive="left").all()
            or not (trips.loc[~unfinished, "arrival_s"] >= trips.loc[~unfinished, "depart_s"]).all()
            or trips.arrival_s.max() > 86400 or trips.metres.lt(0).any()
            or not unfinished.eq(trips.termination.eq("end")).all()
            or unfinished.sum() > physical_day["end"]["on_road"]):
        raise ValueError("Inconsistent SUMO road-distance ledger")
    vehicles["distance_km"] = trips.groupby("vehicle").metres.sum() / 1000

    meter_file = path.parent / "agent_loads.csv"
    meter = pd.read_csv(meter_file, usecols=["Day", "Time", "Agent_ID", "Load_kW"],
                        dtype={"Time": "category", "Agent_ID": "category"})
    meter = meter[meter.Agent_ID.isin(ids)]
    by_driver = meter.groupby("Agent_ID", observed=True)
    if (len(meter) != len(ids)*1440 or not meter.Day.eq(1).all() or not by_driver.size().eq(1440).all()
            or meter.duplicated(["Agent_ID", "Time"]).any() or not meter.Load_kW.ge(0).all()):
        raise ValueError("Invalid minute meter ledger")
    vehicles["energy_kwh"] = by_driver.Load_kW.sum() / 60
    np.testing.assert_allclose(vehicles.energy_kwh.sum(), source_day["cohort_kwh"], rtol=1e-8)
    if vehicles.isna().any().any() or vehicles.index.has_duplicates:
        raise ValueError("Incomplete vehicle-day record")
    verified = replay_summary()  # Validates archived prompts and replies; reads existing inference.
    decisions = pd.read_csv(HERE.parent / "matched_actions.csv")
    if len(decisions) != verified["discretionary"] or not set(decisions.agent) <= ids:
        raise ValueError("Mismatched fleet in the decision replay")
    if not decisions.state.map(ACTIONS).eq(decisions.target).all():
        raise ValueError("Invalid decision endpoint")
    vehicles.to_csv(HERE / "vehicle_days.csv", float_format="%.9f")
    decisions.to_csv(HERE / "matched_decisions.csv", index=False)
    provenance = {
        "source_workday": str(path), "workday_sha256": digest(path), "seed": manifest["runtime"]["seed"],
        "tripinfo_sha256": digest(trip_file), "minute_meter_sha256": digest(meter_file),
        "context_sha256": protocol["capture_sha256"],
        "replay_receipts_sha256": digest(HERE.parent / "persona_replies.jsonl"),
        "vehicles": len(vehicles), "sumo_movement_legs": len(trips),
        "movement_legs_open_at_midnight": int(unfinished.sum()),
        "minute_meter_records": len(meter),
        "native_decision_opportunities": verified["decisions"],
        "two_feasible_actions": verified["discretionary"],
    }
    (HERE / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def summarize():
    vehicles = pd.read_csv(HERE / "vehicle_days.csv")
    matched = pd.read_csv(HERE / "matched_decisions.csv")
    if vehicles.vehicle.nunique() != len(vehicles) or vehicles.groupby(PROFILES).ngroups != 8:
        raise ValueError("Missing or repeated vehicle-day records")
    means = vehicles.groupby(PROFILES, as_index=False).agg(
        cars=("vehicle", "size"), distance_km=("distance_km", "mean"), energy_kwh=("energy_kwh", "mean"))
    means.to_csv(HERE / "profile_daily_means.csv", index=False, float_format="%.8f")
    if matched["index"].duplicated().any() or not matched.state.isin(ACTIONS).all():
        raise ValueError("Unexpected decision context")
    choices = []
    for state, endpoint in ACTIONS.items():
        rows = matched[matched.state.eq(state)]
        valid = rows[rows[ARMS].ne("ERROR").all(axis=1)]
        if not valid[ARMS].isin([endpoint, ALTERNATIVES[state]]).all().all():
            raise ValueError(f"Unknown action in {state}")
        for p in PRICE:
            for a in ANXIETY:
                chosen = valid[f"{p}_{a}"].eq(endpoint)
                choices.append(dict(state=state, price=p, anxiety=a, eligible=len(rows), opportunities=len(valid),
                                    cars=valid.agent.nunique(), selected=int(chosen.sum()), percent=100*chosen.mean()))
    pd.DataFrame(choices).to_csv(HERE / "choice_proportions.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-run", action="store_true")
    if parser.parse_args().from_run:
        extract()
    summarize()
