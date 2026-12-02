import json
import math
import random
import datetime
from uuid import uuid4
from pathlib import Path
from typing import List, Tuple
from pydantic import ValidationError

from src.common import AgentProfile
from src.env.map import CityMap, DailySchedule

class AgentFactory:
    def __init__(self, city_map: CityMap):
        """
        工厂现在依赖外部传入的 CityMap 实例
        这样保证所有人用的是同一张地图
        """
        self.city_map = city_map

    def load_agents_from_file(self, filename: str, *, route_length_km=None) -> List[Tuple[AgentProfile, DailySchedule]]:
        """
        从 JSON 文件加载 Agent 数据，并还原为对象。
        支持新的 AgentProfile 结构 (含定性标签)。
        """
        path = Path(filename)
        if not path.exists():
            raise FileNotFoundError(f"❌ 找不到 Agent 配置文件: {path}")

        print(f"📂 正在从 {path} 加载 Agent...")
        
        with open(path, 'r', encoding='utf-8') as f:
            data_list = json.load(f)

        loaded_agents = []
        seen_ids = set()

        for item in data_list:
            agent_id = item.get('id', 'Unknown')
            
            try:
                # 检查 ID 是否重复
                if agent_id in seen_ids:
                    if route_length_km is not None:
                        raise ValueError(f"Duplicate vehicle ID: {agent_id}")
                    print(f"⚠️ 跳过重复的 Agent ID: {agent_id}")
                    continue
                
                # 1. 还原 Profile (Pydantic 自动验证新字段 role_type, price_trait 等)
                # 如果 JSON 缺少字段，这里会抛出 ValidationError
                profile = AgentProfile(**item['profile'])
                
                # 2. 还原 Schedule
                schedule = DailySchedule(**item['schedule'])
                
                # 3. 验证 Edge ID 是否在当前地图中存在
                if route_length_km is None:
                    self._validate_schedule_edges(schedule)
                else:
                    if agent_id != profile.agent_id or agent_id != schedule.agent_id:
                        raise ValueError(f"Vehicle ID differs between profile and schedule: {agent_id}")
                    self._set_planned_distances(schedule, route_length_km)

                loaded_agents.append((profile, schedule))
                seen_ids.add(agent_id)
                
            except ValidationError as e:
                if route_length_km is not None:
                    raise
                print(f"❌ [数据校验失败] Agent {agent_id} 格式错误: {e}")
                print("💡 提示: 请重新运行 generate_agents_file.py 以生成符合新 Schema 的数据。")
            except Exception as e:
                if route_length_km is not None:
                    raise
                print(f"⚠️ 跳过损坏的数据项 ({agent_id}): {e}")

        print(f"✅ 成功加载 {len(loaded_agents)} 个 Agent。")
        return loaded_agents

    def _set_planned_distances(self, schedule, route_length_km):
        for trip in schedule.trips:
            origin, destination = trip.origin_loc.edge_id, trip.dest_loc.edge_id
            if not (self.city_map.net.hasEdge(origin) and self.city_map.net.hasEdge(destination)):
                raise ValueError(f"{trip.trip_id}: unknown road edge")
            if origin.startswith(":") or destination.startswith(":"):
                raise ValueError(f"{trip.trip_id}: activity cannot start or end inside a junction")
            trip.distance_km = route_length_km(origin, destination)
            if not math.isfinite(trip.distance_km):
                raise ValueError(f"{trip.trip_id}: no passenger route {origin} -> {destination}")

    def _validate_schedule_edges(self, schedule: DailySchedule):
        """验证行程中的 Edge ID 是否在当前加载的路网中有效"""
        if hasattr(self.city_map, 'net'): 
            for trip in schedule.trips:
                # 检查起点
                if not self.city_map.net.hasEdge(trip.origin_loc.edge_id):
                    print(f"⚠️ 警告: Agent {schedule.agent_id} 的起点 Edge {trip.origin_loc.edge_id} 在地图中不存在！")
                # 检查终点
                if not self.city_map.net.hasEdge(trip.dest_loc.edge_id):
                    print(f"⚠️ 警告: Agent {schedule.agent_id} 的终点 Edge {trip.dest_loc.edge_id} 在地图中不存在！")