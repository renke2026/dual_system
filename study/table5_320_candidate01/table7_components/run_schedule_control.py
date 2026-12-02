"""Measure the pure-rule branch on the archived Full model's day-two timetable."""

from datetime import datetime
from hashlib import sha256
import os
from pathlib import Path
import sys

from report import BASE, HERE, fixed_trip_plan, load_json, scheduled_starts, verify_run


def main():
    output = HERE / "schedule_control"
    if output.exists():
        raise FileExistsError(f"The diagnostic already has an output directory: {output}")

    results = load_json(HERE / "table7_data.json")["whole_fleet"]
    full, rule = (Path(results[arm]["manifest"]) for arm in ("full_day2", "system1_only"))
    reference = load_json(full)
    original = verify_run(reference, rule, "system1_only", 2)
    selected = set(reference["decision_population"]["selected_vehicle_ids"])
    plan = fixed_trip_plan(reference, selected)
    departures = {key: datetime.fromisoformat(value) for key, value in scheduled_starts(full, plan).items()}
    if departures.keys() != plan.keys():
        raise ValueError("The saved Full timetable does not cover the planned cohort")

    source = BASE / "source"
    sys.path.insert(0, str(source))
    from scripts.paper_action_validity import configure_capture_replay
    from scripts import run_local

    configure_capture_replay(rule.parent, output)
    os.environ.pop("DUALSYS_REPLAY_FROM")
    os.environ["DUALSYS_BATCH_API_BUDGET"] = str(original["runtime"]["batch_api_budget"])

    from src.agent.core import SimulationAgent
    from src.utils.run_record import RunRecorder, source_fingerprints

    if source_fingerprints(source) != original["source_sha256"]:
        raise ValueError("The simulator no longer matches the archived pure-rule run")

    native_reflection = SimulationAgent.perform_daily_reflection_async

    async def reflect(agent, current_time, cs_manager, city_map, day_index, logger=None, avg_price=1.0):
        result = await native_reflection(agent, current_time, cs_manager, city_map, day_index, logger, avg_price)
        if day_index == 1 and agent.id in selected:
            for trip in agent.schedule.trips:
                trip.depart_time = departures[(agent.id, trip.trip_id)]
        return result

    native_init = RunRecorder.__init__

    def initialize(recorder, directory, config, root):
        native_init(recorder, directory, config, root)
        recorder.manifest["table7_schedule_control"] = dict(
            rule_reference=str(rule), day2_timetable_source=str(full),
            trips=len(departures), diagnostic_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        recorder.save()

    SimulationAgent.perform_daily_reflection_async = reflect
    RunRecorder.__init__ = initialize
    sys.argv = [str(source / "scripts/run_local.py")]
    return run_local.main()


if __name__ == "__main__":
    raise SystemExit(main())
