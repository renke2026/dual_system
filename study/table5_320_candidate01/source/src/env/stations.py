import bisect
import collections
from functools import cached_property
import heapq
from itertools import accumulate
import math
import random
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple, Optional, Deque
from abc import ABC, abstractmethod
import datetime
# 引入同包下的 Vehicle 定义
from src.env.vehicle import ChargeableVehicle
from config import CONFIG

# ==========================================
# Part 1: 站点物理模型
# ==========================================

class BaseStation(ABC):
    """
    充电站物理基类 (Abstract Base Class)
    负责通用的队列管理和计费查询，但不负责具体的能量推演。
    """
    def __init__(self, 
                 station_id: str, 
                 edge_id: str, 
                 bus_id: str,
                 capacity: int, 
                 max_power_kw: float, 
                 station_type: str,
                 price_table: List[Tuple[int, float]] = None):
        
        self.id = station_id
        self.edge_id = edge_id        # 对应 SUMO 的 Edge ID
        self.bus_id = bus_id          # 对应 PDN 的 Bus ID
        self.capacity = capacity      # 充电桩数量 (Slots)
        self.max_power_kw = max_power_kw # 桩的硬件最大功率
        self.station_type = station_type # "FCS" or "SCS"
        
        # 价格表: [(开始时间秒, 价格), (3600, 1.2), ...]
        self.price_table = price_table if price_table else [(0, 1.0)]
        self.price_times = [p[0] for p in self.price_table]
        
        # 动态控制参数 (Smart Charging & Dynamic Pricing)
        self._grid_limit_factor: float = 1.0 # 功率限制系数 (0~1)
        self._price_multiplier: float = 1.0  # 电价倍率 (>1表示拥堵)

        # 物理容器
        self.queue: Deque[ChargeableVehicle] = collections.deque()
        self.charging_vehicles: List[ChargeableVehicle] = []
        self.interval_agent_kwh = 0.0
        self.interval_background_kwh = 0.0
        self.interval_curtailed_kwh = 0.0
        self.physical_protocol = False
        self.regulated_tariff = False

    # --- 通用管理接口 (Management Interface) ---

    def get_wait_count(self) -> int:
        return len(self.queue)

    def set_grid_limit(self, factor: float):
        """接收电网限流指令"""
        self._grid_limit_factor = max(0.0, min(1.0, factor))

    def set_price_multiplier(self, mult: float):
        """接收动态电价指令"""
        self._price_multiplier = mult

    @property
    def tariff_multiplier(self) -> float:
        return 1.0 if self.regulated_tariff else self._price_multiplier

    def get_price(self, current_time_sec: int) -> float:
        """
        查询当前时刻的最终电价
        ★ 修改：增加对 86400 取模，支持多天仿真循环读取 24h 价格表
        """
        # 1. 将绝对仿真时间映射到 24小时周期内 (0 - 86400)
        time_in_day = current_time_sec % 86400
        
        # 2. 二分查找
        idx = bisect.bisect_right(self.price_times, time_in_day)
        
        # 3. 获取基准价
        if idx == 0:
            base_price = self.price_table[0][1]
        else:
            base_price = self.price_table[idx-1][1]
            
        if self.regulated_tariff:
            return base_price
        # 4. 叠加动态倍率 (Grid Multiplier)
        return round(base_price * self._price_multiplier, 2)

    def has_vehicle(self, veh_id: str) -> bool:
        all_vehs = list(self.queue) + self.charging_vehicles
        return any(v.id == veh_id for v in all_vehs)

    def allows(self, vehicle: ChargeableVehicle) -> bool:
        return (not self.physical_protocol or self.station_type == "FCS"
                or self.id in vehicle.destination_charging)

    def requested_power_kw(self, vehicle: ChargeableVehicle) -> float:
        vehicle_limit = vehicle.max_charge_power_kw
        if self.physical_protocol and self.station_type == "SCS":
            vehicle_limit = vehicle.max_slow_power_kw
        return min(self.max_power_kw, vehicle_limit)

    def available_power_kw(self, vehicle: ChargeableVehicle) -> float:
        return self.requested_power_kw(vehicle) * self._grid_limit_factor

    def estimate_charge_minutes(self, vehicle: ChargeableVehicle, from_soc: float, target: float) -> float:
        if target <= from_soc:
            return 0.0
        power_kw = self.available_power_kw(vehicle)
        return 60.0 * vehicle.capacity * (target - from_soc) / power_kw if power_kw > 0 else math.inf

    def estimate_reachable_soc(self, vehicle: ChargeableVehicle, target: float, minutes: float, *,
                               from_soc: Optional[float] = None) -> float:
        """Invert the station's charge-time forecast at its current power limit."""
        start = vehicle.soc if from_soc is None else from_soc
        if target <= start or minutes <= 0 or self.available_power_kw(vehicle) <= 0:
            return start
        if self.estimate_charge_minutes(vehicle, start, target) <= minutes:
            return target
        lower, upper = start, target
        for _ in range(24):
            middle = (lower + upper) / 2
            if self.estimate_charge_minutes(vehicle, start, middle) <= minutes:
                lower = middle
            else:
                upper = middle
        return lower

    def estimate_charge_cost(self, vehicle: ChargeableVehicle, from_soc: float, target: float,
                             starts_at: datetime.datetime) -> float:
        """Forecast charging fees using the tariff for each part of the refill."""
        if target <= from_soc:
            return 0.0
        minutes = self.estimate_charge_minutes(vehicle, from_soc, target)
        if not math.isfinite(minutes):
            return math.inf

        start_sec = starts_at.hour * 3600 + starts_at.minute * 60 + starts_at.second
        end_sec = start_sec + 60 * minutes
        cost = 0.0
        previous_soc = from_soc
        current_sec = start_sec
        while current_sec < end_sec:
            time_in_day = current_sec % 86400
            next_index = bisect.bisect_right(self.price_times, time_in_day)
            change = self.price_times[next_index] if next_index < len(self.price_times) else 86400
            segment_end = min(end_sec, current_sec + change - time_in_day)
            reached = target if segment_end == end_sec else self.estimate_reachable_soc(
                vehicle, target, (segment_end - start_sec) / 60, from_soc=from_soc,
            )
            cost += (reached - previous_soc) * vehicle.capacity * self.get_price(current_sec)
            previous_soc = reached
            current_sec = segment_end
        return cost

    def add_vehicle(self, vehicle: ChargeableVehicle) -> bool:
        """车辆进站：有空位进充电区，没空位进排队区"""
        if self.has_vehicle(vehicle.id):
            return False
        
        if len(self.charging_vehicles) < self.capacity:
            vehicle.status = "Charging"
            self.charging_vehicles.append(vehicle)
        else:
            vehicle.status = "Waiting"
            self.queue.append(vehicle)
        return True

    def remove_vehicle(self, veh_id: str) -> Optional[ChargeableVehicle]:
        """车辆离站：移除并自动替补"""
        # 1. 检查充电区
        for i, veh in enumerate(self.charging_vehicles):
            if veh.id == veh_id:
                removed_veh = self.charging_vehicles.pop(i)
                # ==========================================
                # ★★★ 核心修复：物理断开，功率立刻归零 ★★★
                # ==========================================
                removed_veh.last_charging_power_kw = 0.0
                removed_veh.requested_charge_soc = None
                self._fill_vacancy()
                return removed_veh
        
        # 2. 检查排队区
        try:
            target = next(v for v in self.queue if v.id == veh_id)
            self.queue.remove(target)
            # 虽然排队时理论上功率为0，但为了数据绝对干净，同样重置
            target.last_charging_power_kw = 0.0 
            target.requested_charge_soc = None
            return target
        except StopIteration:
            return None

    def _fill_vacancy(self):
        """内部逻辑：空位填补（FIFO）"""
        if self.queue and len(self.charging_vehicles) < self.capacity:
            next_veh = self.queue.popleft()
            next_veh.status = "Charging"
            self.charging_vehicles.append(next_veh)
    
    def _meter_energy(self, vehicle: ChargeableVehicle, energy_kwh: float):
        if vehicle.background:
            self.interval_background_kwh += energy_kwh
        else:
            self.interval_agent_kwh += energy_kwh

    def _charge_vehicle(self, vehicle, requested_kw, dt_hours, price, metered):
        limit_kw = requested_kw * self._grid_limit_factor
        energy_kwh = limit_kw * dt_hours
        if metered:
            target = vehicle.requested_charge_soc if self.physical_protocol else None
            remaining_kwh = max(0.0, (1.0 if target is None else target) - vehicle.soc) * vehicle.capacity
            energy_kwh = min(energy_kwh, remaining_kwh)
            self.interval_curtailed_kwh += min(requested_kw * dt_hours, remaining_kwh) - energy_kwh
            self._meter_energy(vehicle, energy_kwh)

        vehicle.last_charging_power_kw = energy_kwh / dt_hours if metered else limit_kw
        vehicle.soc = min(1.0, vehicle.soc + energy_kwh / vehicle.capacity)
        vehicle.added_energy_kwh += energy_kwh
        vehicle.incurred_cost += energy_kwh * price

    def get_current_load_kw(self) -> float:
        """获取当前总有功功率 (给电网计算用)"""
        total_load = 0.0
        for veh in self.charging_vehicles:
            # 只有处于充电状态才消耗功率，"Done"状态不消耗
            if veh.status == "Charging":
                # 考虑电网限制、桩限制、车限制
                total_load += self.available_power_kw(veh)
            # TODO: 如果是 V2G 放电，这里应该是负值，后续扩展
            elif veh.status == "Discharging":
                 # 简单模拟放电：假设放电功率等于充电桩最大功率（或者另设参数）
                 limit = min(self.max_power_kw, veh.max_charge_power_kw) # 放电也受限
                 # 放电对电网来说是负负载
                 total_load -= limit 

        return total_load
    def get_role_counts(self):
        """
        [新增] 统计站内不同角色的数量
        返回: (commuter_queue, commuter_occ, gig_queue, gig_occ)
        """
        c_q = 0
        g_q = 0
        c_occ = 0
        g_occ = 0
        
        # 统计排队
        for v in self.queue:
            if v.role == "COMMUTER": c_q += 1
            elif v.role == "GIG_WORKER": g_q += 1
            
        # 统计占用 (包括 Charging 和 Done)
        for v in self.charging_vehicles:
            if v.role == "COMMUTER": c_occ += 1
            elif v.role == "GIG_WORKER": g_occ += 1
            
        return c_q, c_occ, g_q, g_occ
    def reset(self):
        """
        [每日重置] 暴力清空站点内的所有车辆。
        用于确保第二天仿真的初始状态是干净的。
        """
        self.queue.clear()
        self.charging_vehicles.clear()
        if self.physical_protocol:
            self.set_grid_limit(1.0)
            self.set_price_multiplier(1.0)
            self.interval_agent_kwh = self.interval_background_kwh = self.interval_curtailed_kwh = 0.0
        # 如果是 SCS，还要清空 parking_list
        if hasattr(self, 'parking_list'):
            self.parking_list.clear()
        
        # 重置动态参数 (可选，如果你希望电价策略也重置)
        # self._grid_limit_factor = 1.0
        # self._price_multiplier = 1.0
        
        # print(f"🧹 站点 {self.id} 已清空。")
    # --- 抽象核心逻辑 (必须由子类实现) ---
    @abstractmethod
    def update(self, dt_minutes: int, current_time_sec: int, *, metered: bool = False):
        """物理推演"""
        pass


class FCS(BaseStation):
    """
    快充站 (Fast Charging Station)
    逻辑：类似加油站，目标是快速补能。
    特性：不支持 V2G，充满即被视为完成。
    """
    def __init__(self, station_id, edge_id, bus_id, capacity, price_table):
        # 快充功率大 (默认 120kW)
        super().__init__(station_id, edge_id, bus_id, capacity, CONFIG.station.fcs_max_power_kw, "FCS", price_table)

    def estimated_wait_minutes(self, now: datetime.datetime) -> Optional[int]:
        if self.max_power_kw * self._grid_limit_factor <= 0:
            return None
        release_minutes = [self._remaining_minutes(vehicle) for vehicle in self.charging_vehicles]
        release_minutes.extend([0.0] * (self.capacity - len(release_minutes)))
        heapq.heapify(release_minutes)
        for vehicle in self.queue:
            heapq.heapreplace(release_minutes, release_minutes[0] + self._remaining_minutes(vehicle))
        return math.ceil(release_minutes[0]) if math.isfinite(release_minutes[0]) else None

    def _remaining_minutes(self, vehicle: ChargeableVehicle) -> float:
        target = vehicle.requested_charge_soc
        if target is None:
            target = CONFIG.station.fcs_full_soc
        return self.estimate_charge_minutes(vehicle, vehicle.soc, target)

    def estimate_charge_minutes(self, vehicle: ChargeableVehicle, from_soc: float, target: float) -> float:
        if target <= from_soc:
            return CONFIG.simulation.step_minutes
        power_kw = self.available_power_kw(vehicle)
        if power_kw <= 0:
            return math.inf
        # Integrate the same linear taper used when delivering energy beyond 80% SoC.
        equivalent_soc = max(0.0, min(target, 0.8) - from_soc)
        if target > 0.8:
            start_taper = 1.0 - 4.0 * (max(0.8, from_soc) - 0.8)
            end_taper = 1.0 - 4.0 * (target - 0.8)
            equivalent_soc += math.log(start_taper / end_taper) / 4.0
        return max(CONFIG.simulation.step_minutes, 60.0 * vehicle.capacity * equivalent_soc / power_kw)

    def update(self, dt_minutes: int, current_time_sec: int, *, metered: bool = False):
        dt_hours = dt_minutes / 60.0
        current_price = self.get_price(current_time_sec)
        self.interval_agent_kwh = self.interval_background_kwh = self.interval_curtailed_kwh = 0.0
        
        for veh in self.charging_vehicles:
            if metered:
                veh.last_charging_power_kw = 0.0
            # 简单的物理模拟
            charging_efficiency = 1.0
            if veh.soc > 0.8:
                # 模拟恒压阶段，功率线性下降
                charging_efficiency = 1.0 - (veh.soc - 0.8) * 4  # 80%->1.0, 90%->0.6, 95%->0.4
            # 快充站只处理充电状态
            if veh.status == "Charging":
                if veh.soc < 1.0:
                    # 1. 计算功率 (受电网限制)
                    requested = self.requested_power_kw(veh) * charging_efficiency
                    self._charge_vehicle(veh, requested, dt_hours, current_price, metered)
                else:
                    # 如果满了，在 FCS 中保持 Charging 状态或设为 Done 均可
                    # 等待 Agent 下一次 update 发现满了并主动离开
                    pass


class SCS(BaseStation):
    """
    慢充站 (Slow Charging Station)
    逻辑：类似停车场，目标是停车+顺便补能。
    特性：支持 V2G，充满后进入 Done (占位) 状态。
    """
    def __init__(self, station_id, edge_id, bus_id, capacity, price_table):
        # 额定功率由当前场景配置提供。
        super().__init__(station_id, edge_id, bus_id, capacity, CONFIG.station.scs_max_power_kw, "SCS", price_table)
        self.parking_list: List[ChargeableVehicle] = []

    def estimated_wait_minutes(self, now: datetime.datetime) -> Optional[int]:
        if self.max_power_kw * self._grid_limit_factor <= 0:
            return None
        if len(self.charging_vehicles) < self.capacity:
            return 0
        if self.queue:
            return None
        releases = [v.expected_disconnect_at for v in self.charging_vehicles
                    if v.expected_disconnect_at is not None and v.expected_disconnect_at > now]
        return math.ceil((min(releases) - now).total_seconds() / 60) if releases else None

    def _plan_destination_start(self, vehicle, now, departure, step, slots_needed, minutes,
                                hourly_weights, prefer_low_tariff, price_sensitivity):
        available = (departure - now) // step
        if available <= slots_needed:
            return now
        tariff_factor = self._price_multiplier if prefer_low_tariff and not self.regulated_tariff else 1.0
        key = self.id, departure, step, minutes, hourly_weights, prefer_low_tariff, price_sensitivity, tariff_factor
        previous = getattr(vehicle, "destination_charge_plan", None)
        if previous is not None and previous[0] == key:
            return previous[1]

        slots = [now + index * step for index in range(available)]
        candidates = list(range(available - slots_needed + 1))
        weights = [hourly_weights[slots[index].hour] for index in candidates]
        if prefer_low_tariff:
            prices = [self.get_price(slot.hour * 3600 + slot.minute * 60 + slot.second) for slot in slots]
            totals = list(accumulate(prices, initial=0.0))
            final_fraction = minutes / (step.total_seconds() / 60) - (slots_needed - 1)
            costs = [totals[index + slots_needed - 1] - totals[index]
                     + final_fraction * prices[index + slots_needed - 1] for index in candidates]
            least_cost = min(costs)
            if price_sensitivity is None:
                candidates = [i for i, cost in enumerate(costs) if math.isclose(cost, least_cost, abs_tol=1e-10)]
                weights = [weights[index] for index in candidates]
            else:
                # Combine empirical timing with a relative cost penalty. A feasible
                # higher-price window remains available to a price-sensitive driver.
                scale = math.fsum(abs(cost) for cost in costs) / len(costs)
                if scale > 0:
                    timing = weights if any(weights) else [1.0] * len(candidates)
                    weights = [weight * math.exp(-price_sensitivity * (cost - least_cost) / scale)
                               for weight, cost in zip(timing, costs)]
        rng = random.Random(f"destination-charge:{CONFIG.generation.agents_seed}:{vehicle.id}:{self.id}:{departure.time()}")
        chosen = rng.choices(candidates, weights=weights, k=1)[0] if sum(weights) else rng.choice(candidates)
        start = slots[chosen]
        vehicle.destination_charge_plan = key, start
        return start

    def start_for_trip(self, vehicle: ChargeableVehicle, now: datetime.datetime,
                       departure: datetime.datetime, target_soc: float, step_minutes: int, *,
                       hourly_weights: tuple[float, ...] | None = None, prefer_low_tariff: bool = True,
                       price_sensitivity: float | None = None, opening: bool = False,
                       minimum_soc: float | None = None, scheduled_start: bool = False,
                       dwell_target_soc: float | None = None) -> bool:
        """Use an eligible free connector to cover the upcoming leg's energy deficit."""
        if (not self.allows(vehicle) or self.has_vehicle(vehicle.id)
                or len(self.charging_vehicles) >= self.capacity or not vehicle.soc < target_soc <= 1.0):
            return False
        minutes = self.estimate_charge_minutes(vehicle, vehicle.soc, target_soc)
        if not math.isfinite(minutes):
            return False
        step = datetime.timedelta(minutes=step_minutes)
        slots_needed = math.ceil(minutes / step_minutes)
        if opening:
            if now + step > departure:
                return False
        elif scheduled_start:
            if now + slots_needed * step > departure:
                return False
        elif hourly_weights is not None:
            # Align the start with the required energy when the preferred fill cannot
            # fit. Any spare time before departure can still go toward the full target.
            if minimum_soc is not None and slots_needed > (departure - now) // step:
                minutes = self.estimate_charge_minutes(vehicle, vehicle.soc, minimum_soc)
                slots_needed = math.ceil(minutes / step_minutes)
            start = self._plan_destination_start(vehicle, now, departure, step, slots_needed, minutes,
                                                 hourly_weights, prefer_low_tariff, price_sensitivity)
            if start > now:
                return False
        else:
            # The legacy scenario defers only when cheaper intervals can cover the energy deficit.
            current_price = self.get_price(now.hour * 3600 + now.minute * 60)
            timestamp = now + step
            cheaper_slots = 0
            while timestamp + step <= departure and cheaper_slots < slots_needed:
                if self.get_price(timestamp.hour * 3600 + timestamp.minute * 60) < current_price:
                    cheaper_slots += 1
                timestamp += step
            if cheaper_slots >= slots_needed:
                return False
        if dwell_target_soc is not None and dwell_target_soc > target_soc:
            # Use the original start plan. Extend the refill only once the
            # vehicle is ready to connect, within its remaining parking window.
            slots_available = (departure - now) // step
            if prefer_low_tariff:
                start_price = self.get_price(now.hour * 3600 + now.minute * 60 + now.second)
                for index in range(slots_needed, slots_available):
                    slot = now + index * step
                    if self.get_price(slot.hour * 3600 + slot.minute * 60 + slot.second) > start_price:
                        slots_available = index
                        break
            reachable = self.estimate_reachable_soc(vehicle, dwell_target_soc, slots_available * step_minutes)
            target_soc = max(target_soc, reachable)
        if not self.add_vehicle(vehicle):
            return False
        vehicle.begin_charging_session(self.id, now, started_before_window=opening)
        vehicle.requested_charge_soc = target_soc
        vehicle.expected_disconnect_at = max(departure, now + step)
        return True

    def update(self, dt_minutes: int, current_time_sec: int, *, metered: bool = False):
        dt_hours = dt_minutes / 60.0
        current_price = self.get_price(current_time_sec)
        self.interval_agent_kwh = self.interval_background_kwh = self.interval_curtailed_kwh = 0.0
        
        for veh in self.charging_vehicles:
            if metered:
                veh.last_charging_power_kw = 0.0

            # --- 状态 A: 充电 (Charging) ---
            if veh.status == "Charging":
                if veh.soc < 1.0:
                    # 正常充电逻辑
                    requested = self.requested_power_kw(veh)
                    self._charge_vehicle(veh, requested, dt_hours, current_price, metered)
                    if self.physical_protocol and veh.requested_charge_soc is not None and veh.soc >= veh.requested_charge_soc - 1e-12:
                        veh.status = "Done"
                else:
                    # ★ V2Sim 核心逻辑：满了以后，自动转为 Done (占位) 状态
                    # 此时它还在占用桩，但不消耗功率，等待车主下班
                    veh.status = "Done"

            # --- 状态 B: 放电 (Discharging - V2G) ---
            elif veh.status == "Discharging":
                # 只有 SoC > 20% 才允许放电 (保护电池)
                if veh.soc > 0.2:
                    # 放电功率通常不受 SmartCharging 限制，或者另有调度
                    # 这里简单假设全速放电
                    discharge_power = min(self.max_power_kw, veh.max_charge_power_kw)
                    
                    energy_removed = discharge_power * dt_hours
                    if metered:
                        energy_removed = min(energy_removed, (veh.soc - 0.2) * veh.capacity)
                        veh.last_charging_power_kw = -energy_removed / dt_hours
                        self._meter_energy(veh, -energy_removed)
                    # 放电收益 (假设按当前电价卖出，或者有特定 V2G 价格)
                    step_earn = energy_removed * current_price 
                    
                    veh.soc -= energy_removed / veh.capacity
                    # 记录负的花费 (即赚钱)
                    veh.incurred_cost -= step_earn 
                    # 记录负的能耗 (可选)
                    veh.added_energy_kwh -= energy_removed
                else:
                    # 电放光了，转为 Waiting/Done 或自动转为 Charging (取决于策略)
                    # 这里简单转为 Done
                    veh.status = "Done"

            # --- 状态 C: 完成/闲置 (Done) ---
            elif veh.status == "Done":
                # 纯占位，不耗电，不花钱
                # 等待 Agent 的 Schedule 触发离开
                pass
    # ★★★ 修复 2: 重写 has_vehicle，涵盖 parking_list ★★★
    def has_vehicle(self, veh_id: str) -> bool:
        # 检查 队列 + 充电区 + 停车区
        if super().has_vehicle(veh_id):
            return True
        return any(v.id == veh_id for v in self.parking_list)

    def remove_vehicle(self, veh_id: str) -> Optional[ChargeableVehicle]:
        """
        [强力修复版] 必须扫描并清理所有可能的容器：
        1. 充电位 (charging_vehicles)
        2. 排队位 (queue)
        3. 停车位 (parking_list)
        """
        found_veh = None

        # 1. 扫描充电位 (charging_vehicles)
        for i, veh in enumerate(self.charging_vehicles):
            if veh.id == veh_id:
                found_veh = self.charging_vehicles.pop(i)
                self._fill_vacancy() # 补位
                break
        
        # 2. 扫描排队位 (queue) - deque 移除
        try:
            # 注意：如果车既在 queue 又在 parking_list，这里移除 queue 中的引用
            target = next(v for v in self.queue if v.id == veh_id)
            self.queue.remove(target)
            if not found_veh: found_veh = target
        except StopIteration:
            pass # queue 里没有，继续找

        # 3. 扫描停车位 (parking_list)
        for i, veh in enumerate(self.parking_list):
            if veh.id == veh_id:
                self.parking_list.pop(i)
                if not found_veh: found_veh = veh
                break
            # ==========================================
        # ★★★ 核心修复：只要找到了车，离站前必须功率归零 ★★★
        # ==========================================
        if found_veh:
            found_veh.last_charging_power_kw = 0.0
            found_veh.expected_disconnect_at = None
            found_veh.requested_charge_soc = None
        return found_veh
    def add_vehicle(self, vehicle: ChargeableVehicle) -> bool:
        """
        SCS 的特殊进站逻辑：
        如果满了，车辆依然可以停在这里（进入 parking_only 列表），
        但是状态是 'ParkingWithoutCharging'，而不是 'Waiting'。
        """
        if not self.allows(vehicle) or self.has_vehicle(vehicle.id):
            return False
            
        if len(self.charging_vehicles) < self.capacity:
            # 有桩：正常充电
            vehicle.status = "Charging"
            self.charging_vehicles.append(vehicle)
            return True
        else:
            # ★ 没桩：停在普通车位 (现实逻辑)
            # 我们不把它放进 self.queue (那代表在排队等)，
            # 而是放进一个 "parking_only" 列表，或者直接拒绝充电请求，但允许停车。
            
            # 在 V2Sim 简化逻辑里，可以直接视为：add_vehicle 返回 False (没充上)
            # 但 Agent 依然会停在 current_location 直到行程结束。
            
            # 为了数据追踪，我们可以加一个 parking_list
            vehicle.status = "ParkingWithoutCharging"
            self.parking_list.append(vehicle) # 需要在 __init__ 初始化这个列表
            self.queue.append(vehicle) # 把它当做“在排队等待充电插头”
            return True

# ==========================================
# Part 2: 站点管理器 (更新了实例化逻辑)
# ==========================================

class CSManager:
    def __init__(self, station_file: str = "case/12nodes.cs.price.xml", *, physical_protocol: bool = False):
        """
        充电站管理器
        :param station_file: 由脚本生成的包含所有站点和科研级电价的单一 XML 文件
        """
        self.stations: Dict[str, BaseStation] = {}
        self.physical_protocol = physical_protocol
        print(f"🔌 [Env] 正在加载充电站数据: {station_file} ...")
        self._load_stations(station_file)
        self.fast_stations = tuple(s for s in self.stations.values() if s.station_type == "FCS")
        print(f"✅ 充电站加载完成，共 {len(self.stations)} 个站点。")

    def _load_stations(self, filename: str):
        try:
            tree = ET.parse(filename)
            root = tree.getroot()
            
            # 遍历 root 下的所有子节点 (无论是 fcs 还是 scs)
            for elem in root:
                tag = elem.tag.lower()
                
                # 跳过非站点节点 (如 metadata 或注释)
                if tag not in ['fcs', 'scs']:
                    continue
                
                # 1. 提取共有属性
                s_id = elem.get('name')
                edge_id = elem.get('edge')
                bus_id = elem.get('bus', None) # 有些可能没配 bus，要注意容错
                
                # slots 默认值取自配置，也可以从 xml 读取
                slots = int(elem.get('slots', CONFIG.station.default_slots))
                
                # 2. 提取价格表 (pbuy)
                price_table = self._parse_price_table(elem.find('pbuy'))
                
                # 3. 根据标签实例化不同对象
                if tag == 'fcs':
                    station = FCS(s_id, edge_id, bus_id, slots, price_table)
                elif tag == 'scs':
                    station = SCS(s_id, edge_id, bus_id, slots, price_table)
                else:
                    continue
                
                # 4. 存入字典
                if self.physical_protocol:
                    if s_id in self.stations or not s_id or not edge_id or slots < 1:
                        raise ValueError(f"Invalid charging station {s_id!r} on edge {edge_id!r} with {slots} slots")
                    if (elem.find("pbuy") is None or not price_table or price_table[0][0] != 0
                            or any(not 0 <= t < 86400 or not math.isfinite(p) or p < 0 for t, p in price_table)):
                        raise ValueError(f"{s_id}: invalid 24-hour charging tariff")
                    station.physical_protocol = True
                    station.regulated_tariff = elem.get("tariff") == "jiangsu_direct_metered_residential_ev"
                self.stations[s_id] = station
                
        except FileNotFoundError:
            if self.physical_protocol:
                raise
            print(f"❌ 错误: 找不到文件 {filename}。请先运行 'python scripts/overwrite_prices.py' 生成文件。")
        except Exception as e:
            if self.physical_protocol:
                raise
            print(f"❌ 解析错误 {filename}: {e}")

    def _parse_price_table(self, pbuy_elem) -> List[Tuple[int, float]]:
        """
        解析 <pbuy><item btime="0" price="1.0" />...</pbuy>
        """
        table = []
        if pbuy_elem is None:
            # 兜底：如果没配价格，默认 1.0
            return [(0, 1.0)] 
            
        for item in pbuy_elem.findall('item'):
            time = int(item.get('btime'))
            price = float(item.get('price'))
            table.append((time, price))
            
        # 确保按时间排序，方便二分查找
        table.sort(key=lambda x: x[0])
        return table

    def get_station(self, station_id: str) -> Optional[BaseStation]:
        return self.stations.get(station_id)

    @cached_property
    def _stations_by_edge(self) -> dict[str, list[BaseStation]]:
        # Station locations are fixed for the lifetime of a scenario.
        by_edge = {}
        for station in self.stations.values():
            by_edge.setdefault(station.edge_id, []).append(station)
        return by_edge

    def validate_destination_access(self, vehicle: ChargeableVehicle):
        for station_id in vehicle.destination_charging:
            station = self.stations.get(station_id)
            if station is None or station.station_type != "SCS":
                raise ValueError(f"{vehicle.id}: unknown destination charging station {station_id}")

    def destination_station(self, edge_id: str, vehicle: ChargeableVehicle) -> Optional[SCS]:
        if self.physical_protocol and not vehicle.destination_charging:
            return None
        return next((s for s in self._stations_by_edge.get(edge_id, ())
                     if s.station_type == "SCS" and s.allows(vehicle)), None)

    def recharge_distance_km(self, edge_id, vehicle, route_distance_km):
        destination = self.destination_station(edge_id, vehicle)
        if destination is not None and destination.available_power_kw(vehicle) > 0:
            return 0.0
        return min((route_distance_km(edge_id, s.edge_id) for s in self.fast_stations
                    if s.available_power_kw(vehicle) > 0), default=math.inf)

    def trip_required_soc(self, vehicle, origin, destination, route_distance_km):
        if origin == destination:
            return 0.0
        trip_distance = route_distance_km(origin, destination)
        recharge_distance = self.recharge_distance_km(destination, vehicle, route_distance_km)
        return (trip_distance + recharge_distance) * vehicle.driving_soc_per_km + CONFIG.agent.survival_buffer

    def planned_charge_target_soc(self, vehicle, origin, destinations, route_distance_km, *, arrival_reserve_soc=None):
        """Cover the longest feasible part of the itinerary up to the next charging opportunity."""
        reserve = CONFIG.agent.survival_buffer
        if arrival_reserve_soc is not None:
            reserve = max(reserve, arrival_reserve_soc)
        distance = 0.0
        target = None
        edge = origin
        for destination in destinations:
            distance += route_distance_km(edge, destination)
            onward = self.recharge_distance_km(destination, vehicle, route_distance_km)
            needed = (distance + onward) * vehicle.driving_soc_per_km + reserve
            if needed > 1.0:
                break
            target = max(needed, target or 0.0)
            parked = self.destination_station(destination, vehicle)
            if parked is not None and parked.available_power_kw(vehicle) > 0:
                break
            edge = destination
        return target

    def find_station_on_edge(self, edge_id: str) -> Optional[BaseStation]:
        stations = self._stations_by_edge.get(edge_id)
        return stations[0] if stations else None

    def update_all(self, dt_minutes: int, current_time: datetime.datetime, *, metered: bool = False):
        day_seconds = current_time.hour * 3600 + current_time.minute * 60 + current_time.second
        for station in self.stations.values():
            station.update(dt_minutes, day_seconds, metered=metered)
            if metered and self.physical_protocol:
                for vehicle in station.charging_vehicles:
                    if vehicle.background and vehicle.charge_start_time is None:
                        vehicle.charge_start_time = current_time
                    if vehicle.last_charging_power_kw > 0:
                        if vehicle.first_power_time is None:
                            vehicle.first_power_time = current_time
                        vehicle.active_charge_minutes += dt_minutes

    def get_observation_data(self, current_time: datetime.datetime) -> List[dict]:
        infos = []
        day_seconds = current_time.hour * 3600 + current_time.minute * 60
        
        for s in self.stations.values():
            current_price = s.get_price(day_seconds)
            if self.physical_protocol:
                wait_min = s.estimated_wait_minutes(current_time)
            else:
                wait_min = int(s.get_wait_count() / s.capacity * CONFIG.station.wait_time_factor)
            infos.append({
                "station_id": s.id,
                "station_type": s.station_type,
                "distance_km": 0.0, # 由外部 map 计算
                "price_per_kwh": current_price,
                "queue_length": s.get_wait_count(),
                "estimated_wait_time_min": wait_min
            })
        return infos
     # ★★★ 新增：全局重置方法 ★★★
    def reset_all(self):
        print("⚡ [System] 正在执行充电站全网硬重置...")
        for station in self.stations.values():
            station.reset()
        print("✅ 所有站点已清空。")
    
