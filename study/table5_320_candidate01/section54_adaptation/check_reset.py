"""Exercise the daily reset with a real driver, the local vector store and no language-model calls."""
import json
from datetime import datetime, timedelta
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scheduled_source"))

from config import CONFIG
from src.agent.core import SimulationAgent
from src.agent.memory import MemoryStream
from src.common import AgentProfile
from src.env.map import DailySchedule
from src.utils.repeated_workday import RepeatedWorkday


def documents(driver):
    collection = driver.memory.store.collection
    return collection.get(where={"agent_id": driver.id}, include=["documents"])["documents"]


def main():
    CONFIG.ablation.baseline_mode = "full"
    CONFIG.simulation.workday_departures = "fixed"
    CONFIG.ablation.disable_memory = False
    sample = json.loads((HERE.parent / "inputs/agents_file/fleet.json").read_text(encoding="utf-8"))[0]
    # Each invocation has its own directory. The experiment runs use other partitions.
    directory = Path(tempfile.mkdtemp(prefix="dual_workday_reset_check_"))
    now = datetime.combine(CONFIG.simulation.base_date, datetime.min.time())
    MemoryStream.set_log_path(directory / "raw_memories.csv")
    MemoryStream.set_db_path(directory / "day_one")
    MemoryStream.set_current_day(1)
    a = SimulationAgent(AgentProfile.model_validate(sample["profile"]),
                        DailySchedule.model_validate(sample["schedule"]), now)
    cold = RepeatedWorkday([a], directory, reset_cognition=True)
    full = RepeatedWorkday([a], directory, reset_cognition=False)
    a.memory.add_heuristic("CHECK_FIRST_DAY_ONLY", 1, current_time=now + timedelta(hours=11))
    old = documents(a)
    assert any("CHECK_FIRST_DAY_ONLY" in row for row in old)
    a.profile.range_anxiety_level = .12345
    a.history_avg_price = 2.17
    a.schedule.trips[0].depart_time += timedelta(minutes=5)
    MemoryStream.set_current_day(2)
    full.prepare(2, now + timedelta(days=1))
    assert a.profile.range_anxiety_level == .12345 and documents(a) == old
    cold.prepare(2, now + timedelta(days=1))
    cold.record(2, "opening")
    fresh = documents(a)
    assert not any("CHECK_FIRST_DAY_ONLY" in row for row in fresh)
    assert all("CHECK_FIRST_DAY_ONLY" not in m.get_semantic_content() for m in a.memory.recent_memories_buffer)
    assert a.profile == cold.templates[a.id][0]
    assert a.schedule.trips[0].depart_time == cold.templates[a.id][1].trips[0].depart_time + timedelta(days=1)
    assert a.planner.profile is a.profile and a.planner.memory_stream is a.memory
    a.memory.add_heuristic("CHECK_SECOND_DAY_ONLY", 2, current_time=now + timedelta(days=1,hours=11))
    after = documents(a)
    assert any("CHECK_SECOND_DAY_ONLY" in row for row in after)
    assert all("CHECK_FIRST_DAY_ONLY" not in row for row in after)
    report = dict(full_retains_prior_rule=True, cold_reads_prior_rule=False, cold_records_current_day_rule=True,
                  original_profile_and_itinerary_recovered=True, previous_documents=len(old),
                  fresh_documents=len(fresh), current_documents=len(after))
    output = HERE / "qa"
    output.mkdir(exist_ok=True)
    (output / "scheduled_reset_contract.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
