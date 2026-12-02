"""Execute the full SUMO scene with a recurring external station interruption."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import sys

from filelock import FileLock

from observations import install


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "source"
for folder in (SOURCE, BASE / "table7_components", BASE / "table7_behavioral"):
    sys.path.insert(0, str(folder))

from report import ARMS, load_json, unique_manifest
from run_components import apply_component_intervention
from run_variant import configure_shared_first_day


def run(arm, output):
    from scripts.paper_action_validity import configure_capture_replay
    from scripts import run_local

    protocol_path = HERE / "protocol.json"
    protocol = load_json(protocol_path)
    for filename, digest_value in protocol["archive_sha256"].items():
        if sha256(Path(filename).read_bytes()).hexdigest() != digest_value:
            raise ValueError(f"The frozen data source changed: {filename}")
    base_archive = Path(protocol["reference"])
    training = arm == "training"
    pure = arm == "system1_only"
    anchor = base_archive if pure or training else unique_manifest(HERE / "runs/training")
    configuration = load_json(anchor)
    configure_capture_replay(anchor.parent, output)
    os.environ.pop("DUALSYS_REPLAY_FROM")
    os.environ.update(DUALSYS_DAYS="1" if training else "2",
                      DUALSYS_POLICY_VEHICLES=str(len(protocol["policy_vehicles"])),
                      DUALSYS_BASELINE="pure_rule" if pure else "full",
                      DUALSYS_FREEZE_NIGHTLY_LEARNING="1" if pure else "0",
                      DUALSYS_LLM_BASE_URL=load_json(base_archive)["runtime"]["local_endpoint"],
                      DUALSYS_BATCH_API_BUDGET=str(configuration["runtime"]["server_slots"]),
                      DUALSYS_BATCH_SLOT_DIR=str(HERE / "llm_slots"))
    if not (training or pure):
        os.environ["DUALSYS_RESUME_FROM"] = str(anchor.parent)

    from config import CONFIG
    from scripts import main as simulation
    from src.agent.core import SimulationAgent
    from src.agent.memory import MemoryStream
    from src.agent.planner import Planner
    from src.env.grid_manager import GridManager
    from src.utils.run_record import ReplySource, RunRecorder, digest, source_fingerprints

    if source_fingerprints(SOURCE) != configuration["source_sha256"]:
        raise ValueError("The underlying 37-node simulation source changed")

    cohort = set(protocol["policy_vehicles"])

    def select(agents, count, seed):
        if count != len(cohort) or not cohort <= {profile.agent_id for profile, _ in agents}:
            raise ValueError("Could not find all frozen policy vehicles")
        return cohort.copy()

    simulation.select_decision_cohort = select

    async def fixed_schedule(planner, trip_logs, strategic_intent, current_time=None):
        return {"trip_adjustments": []}

    Planner._plan_schedule_async = fixed_schedule
    install(SimulationAgent, Planner, CONFIG)

    if not (training or pure):
        configure_shared_first_day("full_day2", CONFIG, SimulationAgent, RunRecorder, ReplySource, anchor.parent)
        if arm != "full_day2":
            apply_component_intervention(arm, CONFIG, MemoryStream, RunRecorder, anchor.parent, digest)

    active_sites = [[] for _ in range(1440)]
    for interruption in protocol["interruptions"]:
        for minute in range(interruption["start_minute"], interruption["end_minute"]):
            active_sites[minute].append(interruption["station"])
    original_flow = GridManager.update_power_flow
    original_limits = GridManager.apply_smart_charging

    def update(grid, now, *, interval_minutes=None):
        grid.study_clock_minute = now.hour * 60 + now.minute
        return original_flow(grid, now, interval_minutes=interval_minutes)

    def limit(grid):
        original_limits(grid)
        for station_id in active_sites[grid.study_clock_minute]:
            station = grid.cs_manager.get_station(station_id)
            station.set_grid_limit(min(station._grid_limit_factor, protocol["power_fraction"]))
            Planner._run_recorder.count_operation(Planner._current_day, "study_interrupted_station_minutes")

    GridManager.update_power_flow = update
    GridManager.apply_smart_charging = limit

    original_activity = simulation.MultiAgentSimulation._record_activity_day

    def record_activity(world, date, day):
        original_activity(world, date, day)
        world.recorder.manifest.setdefault("study_battery_kwh", {})[str(day)] = {
            agent.id: dict(opening=agent.schedule.initial_soc * agent.avatar.capacity,
                           terminal=agent.avatar.soc * agent.avatar.capacity)
            for agent in world.agents if agent.id in cohort
        }

    simulation.MultiAgentSimulation._record_activity_day = record_activity
    original_init = RunRecorder.__init__

    def initialize(recorder, directory, config, root):
        original_init(recorder, directory, config, root)
        recorder.manifest["table7_recurrent"] = dict(
            arm=arm, protocol_sha256=sha256(protocol_path.read_bytes()).hexdigest(),
            adapter_sha256={name: sha256((HERE / name).read_bytes()).hexdigest()
                            for name in ("run.py", "observations.py")})
        recorder.save()

    RunRecorder.__init__ = initialize
    sys.argv = [str(SOURCE / "scripts/run_local.py")]
    return run_local.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["training", *ARMS])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    destination = HERE / "runs" / args.arm / f"attempt_{args.attempt}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock", timeout=0):
        if destination.exists():
            raise FileExistsError("Use a new attempt folder")
        raise SystemExit(run(args.arm, destination))
