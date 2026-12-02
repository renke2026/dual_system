"""Observe the existing decision interface without changing any simulation action."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
import hashlib
import importlib.abc
import importlib.machinery
import json
import math
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "source"
PYTHON = SOURCE / ".venv/Scripts/python.exe"
RUNS = HERE / "captures"
SEEDS = (42, 123, 456, 789)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def original(seed, policy):
    index = read(HERE.parent / "shared_baseline/results.json")
    return Path(index["runs"][str(seed)][policy]["manifest"])


def install(simulation, ledger):
    cls = simulation.SimulationAgent
    planner = simulation.Planner
    agents = {}
    sensed = {}
    initialize = cls.__init__

    @wraps(initialize)
    def initialize_with_index(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        if self.baseline_mode in ("full", "mnl"):
            agents[self.id] = self

    cls.__init__ = initialize_with_index
    interpret = cls._interpret_sensory_input

    @wraps(interpret)
    def remember_triggers(self, obs, triggers):
        if self.id in agents:
            sensed[self.id] = (obs, triggers)
        return interpret(self, obs, triggers)

    cls._interpret_sensory_input = remember_triggers

    def record(agent, state, obs, triggers, action):
        if state == "CHARGING":
            # An occupied vehicle has a different choice (unplug or continue).
            ledger.write(json.dumps(dict(agent=agent.id, state=state, time=obs.current_time.isoformat())) + "\n")
            return
        options = []
        for station in obs.nearby_stations:
            if station.station_type != "FCS":
                continue
            choice = {"decision": "FIND_CHARGER", "target_station_id": station.station_id}
            feasible = not planner.action_feasibility_errors(choice, ["FIND_CHARGER"], obs)
            options.append(dict(station=station.station_id, km=station.distance_km, price=station.price_per_kwh,
                                wait=station.estimated_wait_time_min, reachable=feasible))
        required = triggers.get("required_recovery_soc")
        trip = triggers.get("trip")
        ledger.write(json.dumps(dict(
            agent=agent.id, state=state, time=obs.current_time.isoformat(), urgency=triggers.get("urgency"),
            role=agent.profile.role_type, price_sensitivity=agent._eff_price_sensitivity(),
            range_anxiety=agent._eff_anxiety(), soc=obs.soc, rate=agent.driving_soc_per_km,
            capacity=agent.avatar.capacity, edge=obs.location,
            required_soc=required if required is not None and math.isfinite(required) else None,
            reserve_warning=triggers.get("below_operating_reserve"), trip=trip.trip_id if trip else None,
            due=trip.latest_arrival_time.isoformat() if trip else None, options=options,
            native_action=action.get("decision"), native_target=action.get("target_station_id"),
        ), allow_nan=False) + "\n")

    def wrap_plan(name, state):
        native = getattr(planner, name)

        @wraps(native)
        async def logged(self, obs, *args, **kwargs):
            result = await native(self, obs, *args, **kwargs)
            agent = agents[self.profile.agent_id]
            if state == "CHARGING":
                record(agent, state, obs, {}, result)
            else:
                stored_obs, triggers = sensed[agent.id]
                if stored_obs is not obs:
                    raise ValueError("Decision does not match the observed state")
                record(agent, state, obs, triggers, result)
            return result

        setattr(planner, name, logged)

    for name, state in (("plan_idle_action", "IDLE"), ("plan_driving_action", "DRIVING"),
                        ("plan_hunting_action", "DRIVING_TO_CHARGE"), ("plan_charging_action", "CHARGING")):
        wrap_plan(name, state)
    native_mnl = cls._non_llm_decision

    @wraps(native_mnl)
    def log_mnl(self, state, triggers, obs, **kwargs):
        result = native_mnl(self, state, triggers, obs, **kwargs)
        if self.baseline_mode == "mnl":
            record(self, state, obs, triggers, result)
        return result

    cls._non_llm_decision = log_mnl


def worker(seed, policy, run, intervene=False):
    # Install the observer after run_local has applied every scientific setting.
    sys.path.insert(0, str(SOURCE))
    from scripts.run_batch import BATCH_ABLATION_FLAGS, JOB_VALUE_OPTIONS
    from runtime_support import ABLATION_OVERRIDES
    from scripts import run_local

    archive = original(seed, policy)
    ref = read(archive)
    jobs = read(ROOT / "jobs.json" if policy == "full" else HERE.parent / "shared_baseline/jobs.json")
    job, = [item for item in jobs if item["seed"] == seed]
    for key in ("DUALSYS_REPLAY_FROM", "DUALSYS_RESUME_FROM", "DUALSYS_WARMUP_FROM"):
        os.environ.pop(key, None)
    if policy == "full" and not intervene:
        os.environ["DUALSYS_REPLAY_FROM"] = str(archive.parent)
    for key in BATCH_ABLATION_FLAGS:
        if key in job:
            os.environ[ABLATION_OVERRIDES[key]] = str(int(job[key]))
    os.environ["DUALSYS_BATCH_API_BUDGET"] = "4"
    os.environ["DUALSYS_REPLAY_DELAY_SCALE"] = "0"
    sys.argv = ["run_local.py", "--concurrency", "4", "--torch-threads", "4", "--precision", "Q4_K_M",
                "--output", str(run)]
    for key in JOB_VALUE_OPTIONS:
        if key in job:
            sys.argv.extend(["--" + key.replace("_", "-"), str(job[key])])
    sys.argv.extend(["--memory" if job["memory"] else "--no-memory",
                     "--compact-replies" if job["compact_replies"] else "--no-compact-replies"])
    with (run / "decisions.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != "scripts.main":
                    return None
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
                execute = spec.loader.exec_module

                def execute_with_observer(module):
                    execute(module)
                    install(module, ledger)
                    if intervene:
                        from detour_intervention import install as omit_forecasts
                        omit_forecasts(module, run, archive, seed)

                spec.loader.exec_module = execute_with_observer
                return spec

        sys.meta_path.insert(0, Finder())
        if run_local.main():
            raise RuntimeError("Simulation run failed")
    fresh_path, = (run / "results").glob("*/run_manifest.json")
    fresh = read(fresh_path)
    if fresh["status"] != "completed" or fresh["completed_steps"] != 1440:
        raise ValueError("Incomplete workday or unexpected inference")
    if fresh["decision_population"] != ref["decision_population"] or fresh["scientific_settings"] != ref["scientific_settings"]:
        raise ValueError("Cohort or scientific conditions changed")
    if intervene:
        exposure = run/"forecast_exposure.jsonl"
        events = [json.loads(line) for line in exposure.read_text(encoding="utf-8").splitlines()]
        if (not any(e["forecast_lines"] for e in events) or fresh["new_local_calls"] != len(events)
                or fresh["reused_replies"] or fresh["new_remote_calls"]
                or fresh["source_sha256"] != ref["source_sha256"]
                or fresh["inputs"] != ref["inputs"]
                or fresh["distribution_network"]["days"][0]["solver_steps"] != {"optimal":1440}):
            raise ValueError("Intervention or configuration verification failed")
        audit = dict(seed=seed, source=str(archive), manifest=str(fresh_path), trajectory_steps=1440,
                     changed_prompts=sum(bool(e["forecast_lines"]) for e in events), local_calls=len(events),
                     exposure_sha256=sha(exposure), observer_sha256=sha(Path(__file__)),
                     intervention_sha256=sha(HERE/"detour_intervention.py"))
        (run/"verified.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
        return
    if fresh["new_local_calls"] != 0:
        raise ValueError("Pure capture must not generate new replies")
    if policy == "full" and fresh["reused_replies"] != ref["recorded_replies"]:
        raise ValueError("Qwen replay is incomplete")
    outputs = ("activity_outcomes.csv", "charging_events.csv", "agent_trajectories.csv", "grid_stats.csv")
    verified = {name: sha(fresh_path.parent / name) == sha(archive.parent / name) for name in outputs}
    if not all(verified.values()):
        raise ValueError(f"Physical trajectory mismatch: {verified}")
    audit = dict(seed=seed, policy=policy, steps=fresh["completed_steps"], matched=verified,
                 archive=str(archive), archived_manifest_sha256=sha(archive), replies=fresh["reused_replies"],
                 ledger_sha256=sha(run / "decisions.jsonl"))
    (run / "verified.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


def launch(key, intervene=False):
    seed, policy = key
    base = (HERE/"closed_loop" if intervene else RUNS) / f"{policy}_{seed}"
    if any(base.glob("attempt_*/verified.json")):
        return
    run = base / f"attempt_{len(list(base.glob('attempt_*'))) + 1}"
    run.mkdir(parents=True)
    env = os.environ | dict(PYTHONHASHSEED=str(seed), PYTHONIOENCODING="utf-8",
                            OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print(f"Starting {policy} {seed} ({run.name})", flush=True)
    with (run / "stdout.log").open("wb") as out, (run / "stderr.log").open("wb") as err:
        cmd = [str(PYTHON), str(Path(__file__).resolve()), "--worker", str(seed), policy, str(run)]
        if intervene:
            cmd.append("--without-detour-forecast")
        p = subprocess.run(cmd, cwd=SOURCE, env=env, stdout=out, stderr=err)
    print(f"{policy} {seed}: exit {p.returncode}", flush=True)
    return p.returncode


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--worker", nargs=3)
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--without-detour-forecast", action="store_true")
    args = cli.parse_args()
    if args.worker:
        worker(int(args.worker[0]), args.worker[1], Path(args.worker[2]), args.without_detour_forecast)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            arms = ("full",) if args.without_detour_forecast else ("full","sc_mnl")
            status = list(pool.map(lambda k:launch(k,args.without_detour_forecast),
                                   [(s,p) for s in args.seeds for p in arms]))
        raise SystemExit(1 if any(status) else 0)
