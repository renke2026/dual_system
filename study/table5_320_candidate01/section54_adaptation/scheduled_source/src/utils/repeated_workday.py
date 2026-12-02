"""Measure opening and closing states for the prescribed repeated-workday experiment."""
import csv
from datetime import timedelta

from config import CONFIG
from src.agent.memory import MemoryStream


class RepeatedWorkday:
    def __init__(self, agents, directory, reset_cognition):
        self.drivers = [a for a in agents if a.baseline_mode == "full"]
        self.templates = {a.id: (a.profile.model_copy(deep=True), a.schedule.model_copy(deep=True))
                          for a in self.drivers}
        self.directory = directory
        self.reset_cognition = reset_cognition

    def prepare(self, day, midnight):
        if day == 1 or not self.reset_cognition:
            return
        # A distinct persistent database and a new in-memory stream exclude every previous day.
        partition = self.directory / f"chroma_day_{day:02d}"
        if partition.exists():
            raise ValueError(f"Daily cognition control requires an unused database: {partition}")
        MemoryStream.set_db_path(partition)
        for agent in self.drivers:
            profile, schedule = self.templates[agent.id]
            agent.restore_opening_cognition(profile, schedule, midnight, timedelta(days=day - 1))

    def record(self, day, phase):
        path = self.directory / "repeated_driver_states.csv"
        new = not path.exists()
        offset = timedelta(days=day - 1)
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(("day", "phase", "driver", "role", "soc", "capacity_kwh", "anxiety",
                                 "price_sensitivity", "price_anchor", "strategy", "changed_departures",
                                 "memory_partition", "buffer_entries", "older_buffer_entries",
                                 "bought_kwh", "bought_cny", "sold_kwh", "sold_cny"))
            for agent in self.drivers:
                template, schedule = self.templates[agent.id]
                orig, active = schedule.trips, agent.schedule.trips
                if len(orig) != len(active) or any(
                    (a.trip_id, a.origin_loc.edge_id, a.dest_loc.edge_id, a.latest_arrival_time + offset)
                    != (b.trip_id, b.origin_loc.edge_id, b.dest_loc.edge_id, b.latest_arrival_time)
                    for a, b in zip(orig, active)
                ):
                    raise ValueError(f"Exogenous trip or arrival deadline changed: {agent.id}, day {day}")
                shifts = sum(a.depart_time + offset != b.depart_time for a, b in zip(orig, active))
                if CONFIG.simulation.workday_departures == "fixed" and shifts:
                    raise ValueError(f"Fixed workday appointment changed: {agent.id}, day {day}")
                memories = agent.memory.recent_memories_buffer
                date = CONFIG.simulation.base_date + offset
                older = sum(m.created_at.date() < date for m in memories)
                if phase == "opening":
                    if abs(agent.avatar.soc - schedule.initial_soc) > 1e-10:
                        raise ValueError(f"Opening SoC mismatch: {agent.id} on day {day}")
                    if self.reset_cognition and (agent.profile != template or shifts or older
                            or agent.history_avg_price != CONFIG.agent.initial_history_avg_price
                            or agent.memory is not agent.planner.memory_stream or not agent.memory.enabled):
                        raise ValueError(f"Cognitive reset failed: {agent.id} on day {day}")
                writer.writerow((day, phase, agent.id, agent.profile.role_type, agent.avatar.soc,
                                 agent.avatar.capacity, agent.profile.range_anxiety_level,
                                 agent.profile.price_sensitivity, agent.history_avg_price, agent.profile.energy_strategy,
                                 shifts, str(agent.memory._db_path), len(memories), older,
                                 agent.avatar.daily_bill.bought_kwh, agent.avatar.daily_bill.bought_cny,
                                 agent.avatar.daily_bill.sold_kwh, agent.avatar.daily_bill.sold_cny))
