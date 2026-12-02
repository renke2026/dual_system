# station_lib.py
import collections
import bisect
from typing import List, Optional, Deque, Tuple

# 定义一个简单的车辆接口，只要你的 Agent 包装成这样，就能进站充电
class ChargeableVehicle:
    def __init__(self, vehicle_id: str, soc: float, capacity_kwh: float, max_charge_power_kw: float = 120.0):
        self.id = vehicle_id
        self.soc = soc
        self.capacity = capacity_kwh
        self.max_charge_power_kw = max_charge_power_kw 
        self.status = "Waiting" # Waiting, Charging, Done

class BaseStation:
    """充电站基类"""
    def __init__(self, station_id: str, edge_id: str, capacity: int, max_power_kw: float, 
                 price_table: List[Tuple[int, float]] = None):
        self.id = station_id
        self.edge_id = edge_id # 对应 SUMO 的 Edge ID
        self.capacity = capacity      # 充电桩数量 (Slots)
        self.max_power_kw = max_power_kw

         # 价格表: [(开始时间秒, 价格), (3600, 1.2), ...]
        # 如果没提供，默认为固定 1.0 元
        self.price_table = price_table if price_table else [(0, 1.0)]
        # 提取时间点列表，用于二分查找
        self.price_times = [p[0] for p in self.price_table]
        
        # 核心数据结构：排队队列 和 正在充电的列表
        self.queue: Deque[ChargeableVehicle] = collections.deque()
        self.charging_vehicles: List[ChargeableVehicle] = []

    def get_wait_count(self) -> int:
        return len(self.queue)

    def get_price(self, current_time_sec: int) -> float:
        """
        根据当前仿真时间(秒)查询电价
        使用 bisect 算法快速查找时间区间
        """
        # 找到 current_time_sec 应该插入的位置右侧
        idx = bisect.bisect_right(self.price_times, current_time_sec)
        # 如果时间小于第一个时间点，取第一个；否则取前一个时间点的价格
        if idx == 0:
            return self.price_table[0][1]
        return self.price_table[idx-1][1]

    def has_vehicle(self, veh_id: str) -> bool:
        # 检查车是否在站内（无论是在排队还是在充电）
        all_vehs = list(self.queue) + self.charging_vehicles
        return any(v.id == veh_id for v in all_vehs)

    def add_vehicle(self, vehicle: ChargeableVehicle) -> bool:
        """车辆进站逻辑"""
        if self.has_vehicle(vehicle.id):
            return False
        
        # 如果有空位，直接充电
        if len(self.charging_vehicles) < self.capacity:
            vehicle.status = "Charging"
            self.charging_vehicles.append(vehicle)
        else:
            # 没空位，进入排队队列
            vehicle.status = "Waiting"
            self.queue.append(vehicle)
        return True

    def remove_vehicle(self, veh_id: str) -> Optional[ChargeableVehicle]:
        """车辆离站逻辑"""
        # 1. 检查是否在充电区
        for i, veh in enumerate(self.charging_vehicles):
            if veh.id == veh_id:
                removed_veh = self.charging_vehicles.pop(i)
                self._fill_vacancy() # 有人走了，叫号
                return removed_veh
        
        # 2. 检查是否在排队区（可能还没充就走了）
        # deque 移除中间元素略麻烦，但为了逻辑严谨必须做
        try:
            target = next(v for v in self.queue if v.id == veh_id)
            self.queue.remove(target)
            return target
        except StopIteration:
            return None

    def _fill_vacancy(self):
        """内部逻辑：空位填补（叫号）"""
        if self.queue and len(self.charging_vehicles) < self.capacity:
            next_veh = self.queue.popleft() # 先进先出 FIFO
            next_veh.status = "Charging"
            self.charging_vehicles.append(next_veh)

    def update(self, dt_minutes: int):
        """
        物理引擎：计算充电量
        V2Sim 的核心逻辑：Energy = Power * Time
        """
        dt_hours = dt_minutes / 60.0
        
        # 只对正在充电的车进行计算
        for veh in self.charging_vehicles:
            if veh.status == "Charging" and veh.soc < 1.0:
                # ★ 修改充电逻辑：取 桩功率 和 车功率 的较小值# 比如 Tesla 能受 250kW，但慢充桩只有 7kW，那就按 7kW 充
                actual_power = min(self.max_power_kw, veh.max_charge_power_kw)
                # 计算充入的能量 (kWh)
                energy_added = actual_power * dt_hours
                # 转化为 SoC 增量
                soc_delta = energy_added / veh.capacity
                
                veh.soc += soc_delta
                veh.soc = min(1.0, veh.soc) # 封顶

# 快充站：功率大，不可 V2G
class FCS(BaseStation):
    def __init__(self, station_id, edge_id, capacity, price_table):
        super().__init__(station_id, edge_id, capacity, max_power_kw=120.0, price_table=price_table)

# 慢充站：功率小，可 V2G (后续在这里扩展 V2G 逻辑)
class SCS(BaseStation):
    def __init__(self, station_id, edge_id, capacity, price_table):
        super().__init__(station_id, edge_id, capacity, max_power_kw=7.0, price_table=price_table)