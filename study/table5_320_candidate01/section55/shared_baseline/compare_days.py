"""Compare complete workdays using the existing safety-constrained choice policy."""

import csv
from datetime import datetime
import json
from math import fsum, isclose
from pathlib import Path
from statistics import mean, stdev
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "source"))
from config import CONFIG

SEEDS = (42, 123, 456, 789)
METRICS = (
    "completion_pct", "on_time_pct", "late_minutes_per_completed_trip",
    "metered_kwh_per_car", "paid_cny_per_car", "energy_adjusted_cny_per_car", "decision_calls_per_car",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def compare_inputs(full, mnl, seed):
    for run in (full, mnl):
        assert run["status"] == "completed" and run["runtime"]["seed"] == seed
        assert run["completed_steps"] == run["expected_steps"] == 1440
        assert run["distribution_network"]["days"][0]["solver_steps"] == {"optimal": 1440}
        assert len(run["physical_days"]) == 1
        assert max(abs(error) for error in run["physical_days"][0]["balance_error_kwh"].values()) < 1e-5
    assert full["source_sha256"] == mnl["source_sha256"]
    assert {name: item["sha256"] for name, item in full["inputs"].items()} == {
        name: item["sha256"] for name, item in mnl["inputs"].items()
    }
    assert full["physical_days"][0]["start"] == mnl["physical_days"][0]["start"]
    assert full["distribution_network"]["slack_voltage_pu"] == mnl["distribution_network"]["slack_voltage_pu"]
    assert full["distribution_network"]["base_kv"] == mnl["distribution_network"]["base_kv"]
    assert full["decision_population"]["selected_vehicle_ids"] == mnl["decision_population"]["selected_vehicle_ids"]
    assert full["decision_population"]["policies"] == {"pure_rule": 791, "full": 320}
    assert mnl["decision_population"]["policies"] == {"pure_rule": 791, "mnl": 320}
    for key in ("simulation", "station"):
        assert full["scientific_settings"][key] == mnl["scientific_settings"][key]
    expected = full["scientific_settings"]["ablation"] | {"baseline_mode": "mnl", "baseline_no_cognitive_state": True}
    assert mnl["scientific_settings"]["ablation"] == expected
    assert mnl["new_local_calls"] == mnl["new_remote_calls"] == mnl["reused_replies"] == 0


def end_soc(path):
    """Read the logged final interval without loading all vehicle trajectories."""
    with path.open("rb") as stream:
        header = stream.readline().decode("utf-8-sig").strip()
        end = stream.seek(0, 2)
        stream.seek(max(len(header) + 1, end - 262144), 0)
        stream.readline()
        lines = list(csv.DictReader([header, *stream.read().decode("utf-8").splitlines()]))
    assert lines[-1]["Time"] == "00:00" and lines[-1]["Day"] == "1", lines[-1]["Time"]
    return {row["Agent_ID"]: float(row["SoC"]) for row in lines if row["Time"] == "00:00" and row["Day"] == "1"}


def measure(path, manifest, fleet, groups, reference_price):
    folder = path.parent
    schedules = {agent: vehicle["schedule"] for agent, vehicle in fleet.items()}
    capacities = {agent: vehicle["profile"]["vehicle"]["capacity_kwh"] for agent, vehicle in fleet.items()}
    starts = {agent: schedule["initial_soc"] for agent, schedule in schedules.items()}
    ends = end_soc(folder / "agent_trajectories.csv")
    assert set(starts) == set(ends)
    meter = manifest["physical_days"][0]
    total_start = fsum(starts[agent] * cap for agent, cap in capacities.items())
    total_end = fsum(ends[agent] * cap for agent, cap in capacities.items())
    assert isclose(total_start, meter["start"]["battery_kwh"]["controlled"], abs_tol=1e-5)
    # Vehicle-level SoC snapshots are rounded to four decimal places.
    assert isclose(total_end, meter["end"]["battery_kwh"]["controlled"], abs_tol=0.00005001 * fsum(capacities.values()))
    observations = {row["Trip_ID"]: row for row in csv_rows(folder / "activity_outcomes.csv") if row["Day"] == "1"}
    charges = {agent: {"energy": 0.0, "cost": 0.0} for agent in schedules}
    sessions = 0
    for row in csv_rows(folder / "charging_events.csv"):
        if row["Day"] == "1" and row["ID"] in charges:
            charges[row["ID"]]["energy"] += float(row["Energy_kWh"] or 0)
            charges[row["ID"]]["cost"] += float(row["Cost"] or 0)
            sessions += 1
    assert isclose(fsum(value["energy"] for value in charges.values()), meter["charging_kwh"]["controlled"],
                   abs_tol=0.005001 * sessions)
    daytime = {agent: 0 for agent in schedules}
    for row in csv_rows(folder / "llm_usage.csv"):
        if row["Day"] == "1" and row["Call_Type"] == "decision":
            daytime[row["Agent_ID"]] += 1

    result = {}
    for name, group in groups.items():
        planned = [(agent, trip) for agent in group for trip in schedules[agent]["trips"]]
        late = []
        for driver, trip in planned:
            row = observations[trip["trip_id"]]
            assert row["Agent_ID"] == driver
            if row["Status"] == "arrived":
                due = datetime.fromisoformat(trip["latest_arrival_time"])
                arrived = datetime.fromisoformat(row["Actual_Arrival"])
                late.append(max(0.0, (arrived - due).total_seconds() / 60))
        total_cost = fsum(charges[v]["cost"] for v in group)
        reserve_value = reference_price * fsum((starts[v] - ends[v]) * capacities[v] for v in group)
        result[name] = {
            "vehicles": len(group), "planned_trips": len(planned), "completed_trips": len(late),
            "on_time_trips": late.count(0.0), "at_least_60_min_late": sum(value >= 60 for value in late),
            "completion_pct": len(late) * 100 / len(planned),
            "on_time_pct": late.count(0.0) * 100 / len(planned),
            "late_minutes_per_completed_trip": mean(late),
            "metered_kwh_per_car": fsum(charges[v]["energy"] for v in group) / len(group),
            "paid_cny_per_car": total_cost / len(group),
            "energy_adjusted_cny_per_car": (total_cost + reserve_value) / len(group),
            "decision_calls_per_car": fsum(daytime[v] for v in group) / len(group),
        }
    return {"manifest": str(path), "per_group": result, "controller_wall_s": manifest["controller_wall_s"],
            "decision_attempts": manifest.get("operations_by_day", {}).get("1", {}).get("api_attempts", 0),
            "recorded_survival_overrides": manifest.get("operations_by_day", {}).get("1", {}).get("survival_overrides", 0)}


def stats(values):
    return {"mean": mean(values), "sample_sd": stdev(values), "min": min(values), "max": max(values)}


def main():
    batch = read_json(HERE / "workdays/batch.json")
    fleet = {row["id"]: row for row in read_json(ROOT / "inputs/agents_file/fleet.json")}
    root = ET.parse(ROOT / "inputs/station_file/37nodes.cs.price.xml").getroot()
    fast_offpeak = min(float(node.get("price")) for node in root.findall("./fcs/pbuy/item"))
    group_short = set()
    for agent, vehicle in fleet.items():
        schedule = vehicle["schedule"]
        available_soc = schedule["initial_soc"] - schedule["recharge_cycle"]["reserve_soc"]
        capacity = vehicle["profile"]["vehicle"]["capacity_kwh"]
        planned_kwh = fsum(trip["distance_km"] for trip in schedule["trips"]) * CONFIG.vehicle.driving_kwh_per_100km / 100
        if available_soc * capacity + 1e-9 < planned_kwh:
            group_short.add(agent)

    measures = {}
    groups = None
    for seed in SEEDS:
        job = batch["jobs"][f"sc_mnl_seed{seed}"]
        assert job["status"] == "completed" and job["exit_code"] == 0, f"Seed {seed} is incomplete"
        full_path, = (ROOT / "runs" / f"seed{seed}").glob("attempt_1/results/*/run_manifest.json")
        mnl_path, = Path(job["output"]).glob("results/*/run_manifest.json")
        full, mnl = read_json(full_path), read_json(mnl_path)
        compare_inputs(full, mnl, seed)
        cohort = set(full["decision_population"]["selected_vehicle_ids"])
        candidate_groups = {
            "all": sorted(cohort), "reserve_sufficient": sorted(cohort - group_short),
            "reserve_shortfall": sorted(cohort & group_short),
        }
        assert groups is None or groups == candidate_groups
        groups = candidate_groups
        measures[seed] = {
            "full": measure(full_path, full, fleet, groups, fast_offpeak),
            "sc_mnl": measure(mnl_path, mnl, fleet, groups, fast_offpeak),
        }

    summary = {}
    for group in groups:
        summaries = {}
        for metric in METRICS:
            values = {
                arm: [measures[seed][arm]["per_group"][group][metric] for seed in SEEDS]
                for arm in ("full", "sc_mnl")
            }
            summaries[metric] = {name: stats(vals) for name, vals in values.items()} | {
                "paired_delta_full_minus_sc_mnl": stats([a - b for a, b in zip(values["full"], values["sc_mnl"])])
            }
        summary[group] = {"n_vehicles": len(groups[group]), "metrics": summaries}
    evidence = {"seeds": SEEDS, "reference_tariff_cny_per_kwh": fast_offpeak,
                "summary": summary, "runs": measures}
    (HERE / "results.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    for group, detail in summary.items():
        print(group, detail["n_vehicles"])
        for metric, row in detail["metrics"].items():
            print(metric, " | ".join(f"{name}={stat['mean']:.4f} +/- {stat['sample_sd']:.4f}"
                                     for name, stat in row.items()))


if __name__ == "__main__":
    main()
