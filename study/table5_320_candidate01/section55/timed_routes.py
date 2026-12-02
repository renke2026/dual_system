"""Route timing with time-resolved SUMO edge mean speeds."""

from functools import lru_cache
import math
import xml.etree.ElementTree as ET

from branch_replay import RouteForecast
from compare_station_choices import TRAFFIC_INTERVAL, WORKDAY_SECONDS


def mean_speeds(path):
    intervals = {}
    for _, node in ET.iterparse(path, events=("end",)):
        if node.tag != "interval":
            continue
        end = float(node.get("end"))
        if end <= WORKDAY_SECONDS:
            if end - float(node.get("begin")) != TRAFFIC_INTERVAL:
                raise ValueError(f"Expected 15-minute edge data: {path}")
            intervals[end] = {edge.get("id"): float(edge.get("speed"))
                              for edge in node.findall("edge")
                              if edge.get("speed") is not None and float(edge.get("sampledSeconds", "0")) > 0}
        node.clear()
    return intervals


class TimedRouteReplay(RouteForecast):
    def __init__(self, traci, vehicle_length, speeds):
        super().__init__(traci, vehicle_length, {})
        self.speeds = speeds

    @lru_cache(maxsize=None)
    def edge_geometry(self, edge):
        lane = f"{edge}_0"
        return self.traci.lane.getLength(lane), self.traci.lane.getMaxSpeed(lane)

    @lru_cache(maxsize=None)
    def parts(self, origin, destination):
        distance, base_seconds, edges = self.route(origin, destination)
        segments = []
        for index, edge in enumerate(edges):
            length, limit = self.edge_geometry(edge)
            if index == 0:
                length = max(0.0, length - self.vehicle_length)
            elif index == len(edges) - 1:
                length = min(length, self.vehicle_length)
            if length > 0:
                segments.append((edge, length, limit))
        free_flow = math.fsum(length / limit for _, length, limit in segments)
        return distance, max(0.0, base_seconds - free_flow), segments

    def forecast_leg(self, origin, destination, now):
        distance, travel, segments = self.parts(origin, destination)
        available = self.speeds.get(math.floor(now / TRAFFIC_INTERVAL) * TRAFFIC_INTERVAL, {})
        for edge, length, limit in segments:
            speed = min(limit, available.get(edge, limit))
            if speed <= 0:
                return distance, math.inf
            travel += length / speed
        return distance, travel

    def replay_leg(self, origin, destination, departure):
        distance, junctions, segments = self.parts(origin, destination)
        if not math.isfinite(distance):
            return distance, math.inf
        clock = departure
        for edge, remaining, limit in segments:
            while remaining > 1e-8:
                end = (math.floor(clock / TRAFFIC_INTERVAL) + 1) * TRAFFIC_INTERVAL
                speed = max(0.0, min(limit, self.speeds.get(end, {}).get(edge, limit)))
                width = end - clock
                covered = speed * width
                if speed > 0 and covered >= remaining:
                    clock += remaining / speed
                    break
                remaining -= covered
                clock = end
        return distance, clock - departure + junctions
