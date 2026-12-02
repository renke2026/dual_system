# 原 traffic_lib.py (地图相关)
import random
import datetime
import math
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple, Literal
from pathlib import Path
from pydantic import BaseModel, Field, model_validator
import sumolib
import os

# 定义区域类型
ZoneType = Literal["Home", "Work", "Commercial", "Relax", "Other"]

class Location(BaseModel):
    id: str             # 逻辑ID，例如 "Home_TAZ1_0"
    type: ZoneType      # 功能类型
    x: float            # 坐标 X
    y: float            # 坐标 Y
    edge_id: str        # ★关键：对应 SUMO 里的 Edge ID (如 "gneE1")
    taz_id: str         # 所属的交通小区 ID (如 "TAZ1")


class Trip(BaseModel):
    """单次行程定义"""
    trip_id: str
    origin_loc: Location
    dest_loc: Location
    depart_time: datetime.datetime
    latest_arrival_time: datetime.datetime  # ★ 新增字段 (Constraint)
    # expected_duration_min: int            # ★ 删除旧字段 (因为不严谨)
    distance_km: float


class RechargeCycle(BaseModel):
    reserve_soc: float = Field(ge=0.0, lt=1.0)
    top_soc: float = Field(gt=0.0, le=1.0)
    preferred_refill_kwh: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    refill_drawdown_gain: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    refill_reference_soc: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    minimum_refill_kwh: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_bounds(self):
        if self.top_soc <= self.reserve_soc:
            raise ValueError("Recharge-cycle upper bound must exceed the operating reserve")
        return self


class OpeningSlowCharge(BaseModel):
    station_id: str
    target_soc: float = Field(gt=0.0, le=1.0, allow_inf_nan=False)
    # A missing start minute describes a connection already charging at midnight.
    start_minute: int | None = Field(default=None, ge=0, lt=1440)


class DailySchedule(BaseModel):
    """一天的完整行程链"""
    agent_id: str
    trips: List[Trip]
    initial_soc: float = 0.8 # 初始电量
    recharge_cycle: RechargeCycle | None = None
    opening_slow_charge: OpeningSlowCharge | None = None

# ==========================================
# 核心：基于 Sumolib 的地图加载器
# ==========================================
class CityMap:
    def __init__(self, 
                 net_file: str = "case/nanjing_nodes/37nodes.net.xml", 
                 taz_file: str = "case/nanjing_nodes/37nodes.taz.xml", 
                 type_file: str = "case/nanjing_nodes/37nodes_taz_type.txt", *,
                 deterministic_locations: bool = True, read_signal_programs: bool = False):
        
        self.locations: List[Location] = []
        self.taz_type_map: Dict[str, str] = {}
        self.deterministic_locations = deterministic_locations
        self.native_route_length_km = None
        
        print(f"🌍 [Sumolib] 正在加载路网: {net_file} ...")
        
        # 1. 使用 sumolib 读取路网
        # 这会构建一个完整的内存图结构 (Node, Edge, Lane)
        self._route_distance_cache = {}
        self.net = sumolib.net.readNet(net_file, withPrograms=read_signal_programs)
        
        # 2. 解析类型定义
        self._load_taz_types(type_file)
        
        # 3. 解析 TAZ 并生成地点
        self._load_taz_xml(taz_file)
        
        print(f"✅ 地图加载完成，生成了 {len(self.locations)} 个有效地点。")

    def _load_taz_types(self, filename):
        """解析 taz_type.txt (业务逻辑，非 SUMO 标准，所以还要手写)"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or ':' not in line: continue
                    type_name, taz_ids = line.split(':')
                    for taz_id in taz_ids.split(','):
                        self.taz_type_map[taz_id.strip()] = type_name.strip()
        except FileNotFoundError:
            print(f"⚠️ 警告: 找不到 {filename}，所有 TAZ 将默认为 'Other'")

    def _load_taz_xml(self, filename):
        """解析 .taz.xml 并结合 sumolib 获取坐标"""
        tree = ET.parse(filename)
        root = tree.getroot()
        
        for taz in root.findall('taz'):
            taz_id = taz.get('id')
            zone_type = self.taz_type_map.get(taz_id, "Other")
            
            # 收集该 TAZ 下的所有 Edge ID
            edge_ids = set()
            for src in taz.findall('tazSource'):
                edge_ids.add(src.get('id'))
            for sink in taz.findall('tazSink'):
                edge_ids.add(sink.get('id'))
            
            # 为每个 Edge 生成 Location
            if self.deterministic_locations:
                edge_ids = sorted(edge_ids)
            for i, edge_id in enumerate(edge_ids):
                # ★ 核心优势：直接问 sumolib 要这个 Edge 对象
                if self.net.hasEdge(edge_id):
                    # edge = self.net.getEdge(edge_id)

                    # ==========================================
                    # ★★★ 核心修复：源头过滤非法路段 ★★★
                    # ==========================================
                    # 1. 过滤内部路段
                    if edge_id.startswith(":"): continue
                    
                    # 2. 过滤充电站反向连接线 (根据报错日志特征)
                    if "rev" in edge_id or "CS" in edge_id:
                        # 检查是否真的是充电站专用道
                        # 通常建议只保留 'gneE' 开头的普通道路，或者排除特定后缀
                        # 假设你的主干道都是 gneE 开头，或者不包含 'rev'
                        if edge_id.endswith("rev"): continue
                    
                    # 3. 过滤过短的路段 (可选，防止在那转圈)
                    edge_obj = self.net.getEdge(edge_id)
                    if edge_obj.getLength() < 5.0: continue

                    # ★ 核心优势：自动获取形状和坐标
                    # getShape() 返回 [(x1,y1), (x2,y2)...]
                    # 我们取起点作为 Location 坐标
                    shape = edge_obj.getShape()
                    start_x, start_y = shape[0]
                    
                    # 也可以用 getFromNode().getCoord() 获取起始路口坐标
                    # start_x, start_y = edge.getFromNode().getCoord()
                    
                    loc = Location(
                        id=f"{zone_type}_{taz_id}_{i}",
                        type=zone_type,
                        x=start_x,
                        y=start_y,
                        edge_id=edge_id,
                        taz_id=taz_id
                    )
                    self.locations.append(loc)
                else:
                    # 只有路网文件里真的有这条路，我们才加进去
                    # 这能过滤掉 taz 文件里可能存在的错误 ID
                    pass

    def get_random_location(self, zone_type: ZoneType = None) -> Location:
        """随机获取一个地点"""
        if zone_type:
            candidates = [l for l in self.locations if l.type == zone_type]
            if not candidates:
                fallback = random.choice(self.locations).model_copy()
                fallback.type = zone_type
                return fallback
            return random.choice(candidates)
        else:
            return random.choice(self.locations)

    def calculate_distance(self, loc1: Location, loc2: Location) -> float:
        """
        计算路网距离 (km)
        ★ 核心优势：使用 sumolib 的 Dijkstra 算法计算真实路网最短路径
        """
        try:
            # 获取起始边和终点边对象
            edge_from = self.net.getEdge(loc1.edge_id)
            edge_to = self.net.getEdge(loc2.edge_id)
            
            # 使用 sumolib 寻找最短路径
            # getShortestPath 返回 (path, cost)，这里 cost 就是距离(米)
            path, distance_m = self.net.getShortestPath(edge_from, edge_to)
            
            return distance_m / 1000.0
        except Exception:
            # 如果找不到路径（比如路网不连通），回退到直线距离
            dist_m = math.sqrt((loc1.x - loc2.x)**2 + (loc1.y - loc2.y)**2)
            return (dist_m * 1.4) / 1000.0

    def get_route_distance(self, edge_id1: str, edge_id2: str) -> float:
        """
        [新增] 根据 Edge ID 计算真实路网距离 (km)
        被 Agent 和 NPC 用于计算去充电站的距离
        """
        if edge_id1 == edge_id2:
            return 0.0
        if self.native_route_length_km is not None:
            if not self.net.hasEdge(edge_id1) or not self.net.hasEdge(edge_id2):
                return math.inf
            return self.native_route_length_km(edge_id1, edge_id2)

        key = (edge_id1, edge_id2)
        use_cache = os.environ.get("DUALSYS_OPTIMIZE", "1") != "0"
        if use_cache and key in self._route_distance_cache:
            return self._route_distance_cache[key]

        try:
            # sumolib 的 net 对象可以直接获取 edge
            if not self.net.hasEdge(edge_id1) or not self.net.hasEdge(edge_id2):
                return float('inf') # 如果 ID 不存在，视为不可达

            edge_from = self.net.getEdge(edge_id1)
            edge_to = self.net.getEdge(edge_id2)
            
            # 使用 sumolib 的 Dijkstra 算法
            path, distance_m = self.net.getShortestPath(edge_from, edge_to)
            
            distance_km = distance_m / 1000.0
            if use_cache:
                self._route_distance_cache[key] = distance_km
            return distance_km
        except Exception as e:
            # 如果路网不连通，sumolib 可能会报错
            # print(f"⚠️ [Map] Path not found: {edge_id1} -> {edge_id2}")
            return float('inf')

# --- 测试代码 ---
if __name__ == "__main__":
    city = CityMap()
    
    home = city.get_random_location("Home")
    print(f"🏠 家: {home.id} @ {home.edge_id} ({home.x:.1f}, {home.y:.1f})")
    
    work = city.get_random_location("Work")
    print(f"🏢 司: {work.id} @ {work.edge_id}")
    
    # 这一步现在非常强：它算出的是真实的开车距离！
    dist = city.calculate_distance(home, work)
    print(f"🚗 真实路网距离: {dist:.2f} km")
