import math
import random
import datetime
from src.env.traci_backend import traci, active_vehicle_ids, pending_vehicle_ids
from typing import Optional

from config import CONFIG

from src.env.stations import CSManager
from src.env.map import CityMap
from src.env.vehicle import ChargeableVehicle, can_reach_station

class NPCAgent:
    """
    [科研级 NPC] 
    1. COMMUTER: 钟摆式通勤 (Home <-> Work)。
    2. GIG_WORKER: 随机游走式接单 (Home -> Trip 1 -> ... -> Home)。
    """
    def __init__(self, npc_id: str, role_type: str, strategy: str, initial_soc: float,
                 initial_edge_id: str, work_edge_id: str = None, 
                 max_daily_trips: int = 2, consumption_rate: float = 0.01, seed: int = 42, capacity: float = 60.0,
                 first_trip_time: str = "08:00", 
                 return_trip_time: Optional[str] = None, *, is_electric: bool = True, planned_trips=None,
                 continuous_days: bool = False, destination_charging: list[str] | None = None,
                 max_slow_power_kw: float = CONFIG.vehicle.max_slow_power_kw, physical_protocol: bool = False,
                 road=None):
        
        self.id = npc_id
        self.road = road
        self.role_type = role_type
        if not isinstance(is_electric, bool):
            raise ValueError(f"{npc_id}: is_electric must be a JSON boolean")
        self.is_electric = is_electric
        self.avatar = ChargeableVehicle(
            npc_id, initial_soc, capacity, role=role_type, background=True,
            max_slow_power_kw=max_slow_power_kw, destination_charging=destination_charging,
        )
        self.unconfirmed_arrivals = 0
        self.charge_target_soc = None
        self.stranded_trips = 0
        self.strategy = strategy
        self.seed_value = seed # 保存种子
        self.rng = random.Random(seed)
        self.initial_soc_backup = initial_soc
        # 物理锚点
        self.home_edge = initial_edge_id
        self.work_edge = work_edge_id
        self.current_edge_id = initial_edge_id
        
        self.max_daily_trips = max_daily_trips
        self.planned_trips = None
        if planned_trips is not None:
            times = [datetime.time.fromisoformat(trip["depart_time"]) for trip in planned_trips]
            if times != sorted(times):
                raise ValueError(f"{npc_id}: planned trip times must be in order")
            self.planned_trips = [((time.hour, time.minute), trip["destination_edge"])
                                  for time, trip in zip(times, planned_trips)]
        self.completed_trips = 0
        # ★★★ 解析时间字符串为 (hour, minute) 元组，方便比较 ★★★
        # 格式 "HH:MM"
        try:
            h, m = map(int, first_trip_time.split(':'))
            self.start_time_tuple = (h, m)
        except:
            self.start_time_tuple = (8, 0) # 默认兜底

        self.return_time_tuple = None
        if return_trip_time:
            try:
                h, m = map(int, return_trip_time.split(':'))
                self.return_time_tuple = (h, m)
            except:
                pass
        self.continuous_days = continuous_days
        self.itinerary_date = CONFIG.simulation.base_date
        if (continuous_days or physical_protocol) and self.planned_trips is None and self.role_type == "COMMUTER":
            self.planned_trips = [(self.start_time_tuple, self.work_edge)]
            if self.return_time_tuple is not None:
                self.planned_trips.append((self.return_time_tuple, self.home_edge))
        # 状态
        self.state = "IDLE"
        self.target_station_id = None
        self.is_in_sumo = False
        
        # 停车标记 (关键修复)
        self.parked_station_id = None 
        self.current_trip_destination = None
        # ★★★ 新增：堵车计数器 ★★★
        self.stuck_counter = 0
    def reset_daily_state(self, sumo_manager, cs_manager, *, confirmed_arrivals: bool = False,
                          keep_sumo_vehicles: bool = False):
        """
        [每日重置] 强制恢复到初始状态。
        """
        # 1. ★★★ 核心修复：清理站点占用 (Ghost Occupancy Fix) ★★★
        # 如果当前状态是充电中，或者有目标站点（可能在排队），必须先从站里退出来
        if self.target_station_id:
            station = cs_manager.get_station(self.target_station_id)
            if station:
                # 尝试移除（无论是在排队还是在充电，还是在 SCS 的停车区）
                # 我们之前在 station.py 里修复了 remove_vehicle，这里可以直接用
                station.remove_vehicle(self.id)
                # print(f"🧹 {self.id} 从站点 {self.target_station_id} 强制移除 (每日重置)")
        # ★★★ 补漏：也要清理停车位 ★★★
        if self.parked_station_id:
            station = cs_manager.get_station(self.parked_station_id)
            if station: station.remove_vehicle(self.id)

        # 2. 如果还在 SUMO 里跑，强制移除
        if self.is_in_sumo and not keep_sumo_vehicles:
            try:
                sumo_manager.remove_vehicle_from_sumo(self.id)
            except:
                pass
        self.is_in_sumo = False

        # 3. 物理状态回滚
        self.state = "IDLE"
        self.is_in_sumo = False
        self.target_station_id = None
        self.charge_target_soc = None
        self.current_edge_id = self.home_edge  # 瞬移回家
        self.avatar.soc = self.initial_soc_backup # 电量回满
        self.avatar.status = "Waiting" # 车辆物理状态重置
        if getattr(cs_manager, "physical_protocol", False):
            self.avatar.reset_physical_state(self.initial_soc_backup)
            self.arrival_time = None
        # ★★★ 修复 1: 重置初始化标记，确保第二天早上会重新执行入站逻辑 ★★★
        self._has_initialized_parking = False
        if confirmed_arrivals:
            self.current_trip_destination = None
            self.parked_station_id = None
            self.stuck_counter = 0
        # 4. 计数器清零
        self.completed_trips = 0
        
        # print(f"🔄 {self.id} 已重置: Loc={self.home_edge}, SoC={self.avatar.soc:.2f}")

        # ★★★ 新增：重置随机数种子 ★★★
        # 确保每天的随机行为序列是一模一样的
        # self.id 通常包含数字，可以用作种子的基础，或者用传入的 seed 属性
        # 这里假设 init 时保存了 self.seed_value
        if hasattr(self, 'seed_value'): 
             self.rng = random.Random(self.seed_value)
        else:
             # 如果没有保存，就用一个固定的 hash
             self.rng = random.Random(hash(self.id))

    def _update_physics_consumption(self, dt_minutes: int, active_ids=None):
        """物理代谢计算"""
        if not self.is_electric:
            return
        base_consumption = 0.0001 * dt_minutes
        drive_consumption = 0.0
        
        if self.state in ["DRIVING", "TRANSIT_TO_CHARGE"] and self.is_in_sumo:
            try:
                road = getattr(self, "road", None)
                if active_ids is None:
                    active_ids = road.active_ids() if road else active_vehicle_ids()
                if self.id in active_ids:
                    speed_mps = road.vehicle_speed(self.id) if road else traci.vehicle.getSpeed(self.id)
                    if speed_mps > 0:
                        dist_km = (speed_mps * (dt_minutes * 60)) / 1000.0
                        speed_kmh = speed_mps * 3.6
                        rate_kwh_100km = 15.0 
                        if speed_kmh < 10: rate_kwh_100km = 20.0 
                        elif speed_kmh > 100: rate_kwh_100km = 18.0 + (speed_kmh - 100) * 0.2
                        energy_kwh = dist_km * (rate_kwh_100km / 100.0)
                        drive_consumption = energy_kwh / self.avatar.capacity
                        drive_consumption = drive_consumption*1.3
            except Exception:
                pass

        total_drop = base_consumption + drive_consumption
        self.avatar.soc -= total_drop
        self.avatar.soc = max(0.0, min(1.0, self.avatar.soc))

     # ★★★ 辅助函数：判断当前时间是否已经过了设定时间 ★★★
    def _is_time_to_act(self, current_time: datetime.datetime, target_tuple):
        if not target_tuple: return False
        curr_tuple = (current_time.hour, current_time.minute)
        # 只要当前时分 >= 目标时分，就返回 True
        # 这种比较方式 (8, 15) >= (8, 0) 是合法的 Python 元组比较
        return curr_tuple >= target_tuple
    
    def update(self, cs_manager, city_map, sumo_manager, 
               dt_minutes, current_time, logger=None, *,
               arrived_ids=None, active_ids=None, pending_ids=None):
        confirmed_arrivals = arrived_ids is not None
        
        # ==========================================
        # 1. 初始入库逻辑 (强制夜间停车)
        # ==========================================
        if (not confirmed_arrivals and self.is_electric and self.state == "IDLE"
                and self.completed_trips == 0 and not self.is_in_sumo):
            if not getattr(self, '_has_initialized_parking', False):
                self._has_initialized_parking = True
                
                station = cs_manager.find_station_on_edge(self.current_edge_id)
                # 只有 SCS 允许初始停放 (FCS 不能过夜)
                if station and station.station_type == "SCS":
                    if station.add_vehicle(self.avatar):
                        # ★★★ 关键修复：进了 SCS 依然是 IDLE，只是被标记了 ★★★
                        self.state = "IDLE" 
                        self.parked_station_id = station.id
                        # 如果需要充电，重置会话，物理层(Station)会自动充
                        if self.avatar.soc < 0.95:
                            self.arrival_time = current_time
                            self.avatar.reset_charging_session()
                    else:
                        # 极其罕见：连排队都排不进去？保持 IDLE
                        pass
        
        hour = current_time.hour
        if self.road is not None:
            metered_driving = self.road.track_distance
        else:
            metered_driving = getattr(sumo_manager, "track_distance", False)
        if not metered_driving:
            self._update_physics_consumption(dt_minutes, active_ids)
        # =========================================================
        # ★★★ DEBUG PROBE (探针) ★★★
        # =========================================================
        # 我们只盯着第 0 号 NPC 看，防止刷屏
        # if self.id == "NPC_0_COMMUTER" and current_time.minute == 0:
        #     print(f"🕵️ [NPC_0 DEBUG] Time: {current_time.strftime('%H:%M')}")
        #     print(f"   State: {self.state} | In Sumo: {self.is_in_sumo}")
        #     print(f"   Completed Trips: {self.completed_trips} | Role: {self.role_type}")
            
        #     # 检查调度条件
        #     is_interruptible = False
        #     if self.state == "IDLE": is_interruptible = True
        #     elif self.state == "CHARGING":
        #         st = cs_manager.get_station(self.target_station_id)
        #         if st and st.station_type == "SCS": is_interruptible = True
        #         print(f"   Station Type: {st.station_type if st else 'None'} | Target Station: {self.target_station_id}")
            
        #     print(f"   Interruptible: {is_interruptible}")
            
        #     if self.role_type == "COMMUTER":
        #         time_ok = self._is_time_to_act(current_time, self.start_time_tuple)
        #         print(f"   Time to Act (Start): {time_ok} (Target: {self.start_time_tuple})")
        #         print(f"   Current Edge: {self.current_edge_id} | Work Edge: {self.work_edge}")
        #         if self.current_edge_id == self.work_edge:
        #             print("   ⚠️ PROBLEM: Home == Work!")
        # =========================================================
        # 2. 核心调度逻辑 (Schedule Override)
        # =========================================================
        # ★★★ 核心修复：允许调度逻辑打断 SCS 充电 ★★★
        # 只有当车辆处于 "静止且可打断" 的状态时，才允许调度
        # 可打断状态 = IDLE, 或者 在 SCS 充电 (CHARGING + SCS)
        
        is_interruptible = False
        if self.state == "IDLE":
            is_interruptible = True
        elif self.state == "CHARGING":
            # 检查当前所在的站点类型
            station = cs_manager.get_station(self.target_station_id)
            if station and station.station_type == "SCS":
                is_interruptible = True # 在慢充站可以随时拔枪走人
                
        # 如果还在排队进初始化 (WAITING_INIT)，也视为可以打断（直接放弃排队去上班）
        if self.state == "WAITING_INIT":
            is_interruptible = True

        if is_interruptible and not self.is_in_sumo:
            foundation_ev = self.is_electric and getattr(cs_manager, "physical_protocol", False)
            if foundation_ev and self.state == "IDLE":
                self._schedule_destination_charging(cs_manager, sumo_manager, current_time, dt_minutes)
            if (self.continuous_days and self.planned_trips is None and self.current_edge_id == self.home_edge
                    and current_time.date() > self.itinerary_date):
                self.itinerary_date = current_time.date()
                self.completed_trips = 0
            target_dest = self.current_trip_destination if confirmed_arrivals else None
            
            # --- 分支 A: 通勤者 ---
            if target_dest is None and metered_driving and self.planned_trips is not None:
                if (self.continuous_days and self.completed_trips == len(self.planned_trips)
                        and current_time.date() > self.itinerary_date):
                    self.itinerary_date += datetime.timedelta(days=1)
                    self.completed_trips = 0
                if self.completed_trips < len(self.planned_trips):
                    depart_time, dest_edge = self.planned_trips[self.completed_trips]
                    if self.continuous_days:
                        due = datetime.datetime.combine(self.itinerary_date, datetime.time(*depart_time))
                        if current_time >= due:
                            target_dest = dest_edge
                    elif self._is_time_to_act(current_time, depart_time):
                        target_dest = dest_edge
            elif target_dest is None and self.role_type == "COMMUTER":
                # 1. 上班逻辑
                # 条件：时间到了设定出发点，且还没出发过，且没到下午
                # (hour < 16 是为了防止晚上一觉醒来误判为第二天早上，虽然 sim time 是连续的)
                if self.completed_trips == 0 and hour < 16:
                    if self._is_time_to_act(current_time, self.start_time_tuple):
                        target_dest = self.work_edge
                
                # 2. 下班逻辑
                # 条件：时间到了设定下班点，且已经完成了去程
                elif self.completed_trips >= 1 and (not metered_driving or self.completed_trips == 1):
                    if self._is_time_to_act(current_time, self.return_time_tuple):
                        target_dest = self.home_edge
            
            # --- 分支 B: 网约车 ---
            elif target_dest is None:
                # The scenario can stagger the end of the ride-hailing shift.
                if self._is_time_to_act(current_time, self.return_time_tuple or (22, 0)):
                    if self.current_edge_id != self.home_edge:
                        target_dest = self.home_edge
                elif self.completed_trips == 0 and hour < 16:
                    if self._is_time_to_act(current_time, self.start_time_tuple):
                        # 第一次出发，随机选个点
                        candidate_edges = [loc.edge_id for loc in city_map.locations]
                        if candidate_edges:
                            rng = self.rng if confirmed_arrivals else random
                            dest = rng.choice(candidate_edges)
                            if dest != self.current_edge_id:
                                target_dest = dest
                elif hour >= 6 and self.completed_trips < self.max_daily_trips:
                    # 随机接单概率
                    if self.rng.random() < 0.1: 
                        # 寻找随机目的地
                        candidate_edges = [loc.edge_id for loc in city_map.locations]
                        if candidate_edges:
                            dest = self.current_edge_id
                            for _ in range(20):
                                possible_dest = self.rng.choice(candidate_edges)
                                if possible_dest == self.current_edge_id: continue
                                if "rev" in possible_dest: continue
                                if possible_dest.startswith(":"): continue
                                dest = possible_dest
                                break
                            if dest != self.current_edge_id:
                                target_dest = dest
                
           # ★★★ 统一发车 (修复版：防死锁 + 安全顺序) ★★★
            if target_dest:
                if foundation_ev:
                    required = cs_manager.trip_required_soc(
                        self.avatar, self.current_edge_id, target_dest, sumo_manager.route_length_km)
                    if self.avatar.soc + 1e-12 < required:
                        if self.parked_station_id is None:
                            self._request_reachable_fcs(cs_manager, sumo_manager, current_time, destination=target_dest)
                        return
                # 1. 尝试请求 SUMO 上路
                is_started = self._start_trip(sumo_manager, target_dest)
                
                # 2. 更新堵车计数器
                if not is_started:
                    self.stuck_counter += 1
                else:
                    self.stuck_counter = 0 # 成功上路，清零

                # 3. ★★★ 防死锁：超时强制瞬移 (Teleport) ★★★
                force_leave = False
                # 如果连续 30 分钟 (30帧) 都上不去路，就强制瞬移
                if not confirmed_arrivals and self.stuck_counter > 30:
                    force_leave = True
                    # 伪造上路状态
                    self.state = "DRIVING"
                    self.is_in_sumo = False # 标记不在 SUMO 里，走 check_arrival 的瞬移逻辑
                    self.current_trip_destination = target_dest
                    self.stuck_counter = 0
                    # print(f"🚀 {self.id} 拥堵超时，执行强制瞬移离站！")

                # 4. ★★★ 只有 (上路成功 OR 强制瞬移) 才执行物理移除 ★★★
                # 这保证了车如果没走掉，就依然占着坑 (排队不消散)，直到触发瞬移
                if is_started or force_leave:
                    # ★★★ 强力修复：不要依赖 state 判断，把所有可能的站点记录都清理一遍 ★★★
                    
                    # 1. 清理停车记录
                    if self.parked_station_id:
                        station = cs_manager.get_station(self.parked_station_id)
                        if station:
                            if foundation_ev and logger is not None and self.avatar.charge_start_time is not None:
                                logger.log_metered_charging_event(current_time, station, self.avatar, "NPC_RULE")
                            station.remove_vehicle(self.id)
                        self.parked_station_id = None
                    
                    # 2. 清理目标/充电记录
                    # 注意：如果 target_station_id 和 parked_station_id 是同一个，
                    # 上面的 remove_vehicle 已经把它清掉了，这里再调一次也没关系（station会返回None）
                    if self.target_station_id:
                        station = cs_manager.get_station(self.target_station_id)
                        if station: station.remove_vehicle(self.id)
                        self.target_station_id = None
                        
                    # 3. 强制重置状态，防止残留
                    if confirmed_arrivals:
                        # SUMO will attempt to insert this vehicle on a later tick.
                        return

        # ==========================================
        # 3. 物理与充电状态机
        # ==========================================
        if self.state in ["DRIVING", "TRANSIT_TO_CHARGE"]:
            if confirmed_arrivals:
                self._check_confirmed_arrival(arrived_ids, active_ids, pending_ids, cs_manager, current_time)
                if self.is_electric and self.is_in_sumo and self.avatar.soc <= 0:
                    sumo_manager.remove_vehicle_from_sumo(self.id)
                    self.is_in_sumo = False
                    self.state = "STRANDED"
                    self.target_station_id = None
                    self.stranded_trips += 1
            else:
                self._check_physical_arrival(sumo_manager, cs_manager, city_map, current_time)

            if self.is_electric and self.state == "DRIVING":
                if metered_driving:
                    if self.id in active_ids and self._needs_public_charge(sumo_manager, cs_manager):
                        self._request_reachable_fcs(cs_manager, sumo_manager, current_time)
                elif self.avatar.soc < 0.15 and (not confirmed_arrivals or self.id in active_ids):
                    self._make_charging_decision(cs_manager, city_map, current_time, sumo_manager,
                                                 en_route_only=confirmed_arrivals)

        elif self.state == "CHARGING":
            # ★ 注意：只有 FCS 才会进入 CHARGING 状态
            # SCS 停车时状态是 IDLE (见下方 _enter_charging_station)
            station = cs_manager.get_station(self.target_station_id)
            if station:
                # FCS 逻辑：充满了必须滚蛋
                if station.station_type == "FCS":
                    target_soc = (self.charge_target_soc if self.charge_target_soc is not None else 0.95)
                    if self.avatar.soc + 1e-12 >= target_soc:
                        if confirmed_arrivals:
                            self._leave_charging_station(cs_manager, current_time, sumo_manager, logger)
                        else:
                            station.remove_vehicle(self.id)
                            self.state = "IDLE"
                        self.target_station_id = None
            else:
                self.state = "IDLE"

        self.avatar.soc = max(0.0, min(1.0, self.avatar.soc))

    def _start_trip(self, sumo_manager, dest_edge) -> bool:
        if dest_edge == self.current_edge_id: 
            return False 
        
        # 尝试加入 SUMO
        if sumo_manager.add_vehicle_to_sumo(self.id, self.current_edge_id, dest_edge):
            self.state = "DRIVING"
            self.is_in_sumo = True
            self.current_trip_destination = dest_edge
            return True # 成功上路
        else:
            # 上路失败 (拥堵等)
            return False

    def _next_planned_trip(self, current_time):
        if not self.planned_trips:
            return None, None
        date = self.itinerary_date if self.continuous_days else current_time.date()
        index = self.completed_trips
        if index == len(self.planned_trips):
            if not self.continuous_days:
                return None, None
            date += datetime.timedelta(days=1)
            index = 0
        depart_time, destination = self.planned_trips[index]
        return datetime.datetime.combine(date, datetime.time(*depart_time)), destination

    def _schedule_destination_charging(self, cs_manager, sumo_manager, current_time, step_minutes):
        if self.parked_station_id or not self.avatar.destination_charging:
            return
        station = cs_manager.destination_station(self.current_edge_id, self.avatar)
        if station is None:
            return
        depart, destination = self._next_planned_trip(current_time)
        if destination is None or destination == self.current_edge_id:
            return
        target_soc = cs_manager.trip_required_soc(
            self.avatar, self.current_edge_id, destination, sumo_manager.route_length_km)
        if station.start_for_trip(self.avatar, current_time, depart, target_soc, step_minutes):
            self.parked_station_id = station.id

    def _check_confirmed_arrival(self, arrived_ids, active_ids, pending_ids, cs_manager, current_time):
        if self.id in arrived_ids:
            self.is_in_sumo = False
            station = cs_manager.get_station(self.target_station_id) if self.state == "TRANSIT_TO_CHARGE" else None
            if station is not None:
                self.current_edge_id = station.edge_id
            else:
                self.current_edge_id = self.current_trip_destination
            if station is None or station.edge_id == self.current_trip_destination:
                self.current_trip_destination = None
                self.completed_trips += 1
            self.state = "IDLE"
            if station is not None and station.add_vehicle(self.avatar):
                if getattr(cs_manager, "physical_protocol", False):
                    self.avatar.begin_charging_session(station.id, current_time)
                    self.avatar.requested_charge_soc = self.charge_target_soc
                else:
                    self.avatar.reset_charging_session()
                self.arrival_time = current_time
                self.state = "CHARGING"
        elif self.id in active_ids:
            edge_id = self.road.vehicle_edge(self.id) if self.road else traci.vehicle.getRoadID(self.id)
            if edge_id and not edge_id.startswith(":"):
                self.current_edge_id = edge_id
        elif self.id not in pending_ids:
            self.is_in_sumo = False
            self.state = "INCOMPLETE"
            self.target_station_id = None
            self.unconfirmed_arrivals += 1

    def _check_physical_arrival(self, sumo_manager, cs_manager, city_map, current_time):
        road = getattr(self, "road", None)
        active_ids = road.active_ids() if road else traci.vehicle.getIDList()
        pending_ids = road.pending_trip_ids() if road else traci.simulation.getPendingVehicles()
        
        if self.id not in active_ids and self.id not in pending_ids:
            if self.is_in_sumo or self.current_trip_destination: # ★ 增加对 destination 的检查
                self.is_in_sumo = False
                
                # 如果是去充电路上消失了，尝试进站
                if self.state == "TRANSIT_TO_CHARGE":
                    station = cs_manager.get_station(self.target_station_id)
                    if station: self._enter_charging_station(station, current_time, sumo_manager)
                else:
                    # 正常行程结束
                    self.state = "IDLE"
                    self.completed_trips += 1
                    
                     # ==========================================
                    # ★★★ 核心修复：瞬移到目的地！★★★
                    # ==========================================
                    # SUMO 里车没了，没办法 getRoadID，所以必须手动更新
                    if self.current_trip_destination:
                        self.current_edge_id = self.current_trip_destination
                        self.current_trip_destination = None # 清空

                   # 到达目的地后，自动尝试进入 SCS 停车
                    station = cs_manager.find_station_on_edge(self.current_edge_id)
                    if station and station.station_type == "SCS" and self.role_type == "COMMUTER":
                        if station.add_vehicle(self.avatar):
                            # ★★★ 修复：无论充电与否，都记录 parked_station_id ★★★
                            self.parked_station_id = station.id
                            
                            if self.avatar.soc >= 0.95:
                                self.state = "IDLE"
                            else:
                                self.target_station_id = station.id
                                self.state = "CHARGING" 
                                self.arrival_time = current_time
                                self.avatar.reset_charging_session()
            return

        # 位置更新
        if self.id in active_ids:
            try:
                curr_edge = road.vehicle_edge(self.id) if road else traci.vehicle.getRoadID(self.id)
                if curr_edge and not curr_edge.startswith(":"):
                    self.current_edge_id = curr_edge
                    
                    if self.state == "TRANSIT_TO_CHARGE":
                        station = cs_manager.get_station(self.target_station_id)
                        if station and curr_edge == station.edge_id:
                            self._enter_charging_station(station, current_time, sumo_manager)
            except (traci.exceptions.TraCIException, KeyError):
                pass

    def _needs_public_charge(self, sumo_manager, cs_manager=None):
        remaining_km = sumo_manager.remaining_distance_km(self.id, self.current_trip_destination)
        if not math.isfinite(remaining_km):
            return False
        if getattr(cs_manager, "physical_protocol", False):
            onward = cs_manager.recharge_distance_km(
                self.current_trip_destination, self.avatar, sumo_manager.route_length_km)
            return self.avatar.soc + 1e-12 < (remaining_km + onward) * self.avatar.driving_soc_per_km
        return self.avatar.soc < remaining_km * self.avatar.driving_soc_per_km + CONFIG.agent.survival_buffer

    def _request_reachable_fcs(self, cs_manager, sumo_manager, current_time, *, destination=None):
        on_road = destination is None
        physical = getattr(cs_manager, "physical_protocol", False)
        progress_km = 0.0
        if on_road:
            # Route lengths start at the origin edge. Deduct the distance already driven on it.
            road = getattr(self, "road", None)
            road_id = road.vehicle_edge(self.id) if road else traci.vehicle.getRoadID(self.id)
            if road_id != self.current_edge_id:
                return False
            position = road.edge_progress_m(self.id) if road else traci.vehicle.getLanePosition(self.id)
            progress_km = max(0.0, position - CONFIG.vehicle.length_m) / 1000.0
            destination = self.current_trip_destination
        candidates = []
        charge_rate = self.avatar.driving_soc_per_km
        reserve = CONFIG.agent.survival_buffer
        time_s = current_time.hour * 3600 + current_time.minute * 60
        for station in cs_manager.stations.values():
            if station.station_type != "FCS":
                continue
            route = sumo_manager.route_from_vehicle(self.id, station.edge_id) if on_road and physical else None
            if on_road and physical:
                to_station = route.length / 1000 if route is not None else math.inf
            else:
                to_station = max(0.0, sumo_manager.route_length_km(self.current_edge_id, station.edge_id) - progress_km)
            if not can_reach_station(self.avatar.soc, to_station, charge_rate, 0.0):
                continue
            if physical:
                if station.available_power_kw(self.avatar) <= 0:
                    continue
                later = [edge for _, edge in (self.planned_trips or ())[self.completed_trips + 1:]]
                target_soc = cs_manager.planned_charge_target_soc(
                    self.avatar, station.edge_id, [destination, *later], sumo_manager.route_length_km)
                if target_soc is None:
                    continue
            else:
                onward = sumo_manager.route_length_km(station.edge_id, destination)
                target_soc = onward * charge_rate + reserve
                if target_soc > CONFIG.station.fcs_full_soc:
                    continue
            score = station.get_price(time_s) if self.strategy == "CHEAPEST" else to_station
            candidates.append((score, to_station, station.id, station, target_soc, route))
        for _, _, _, station, target_soc, route in sorted(candidates):
            at_station = not on_road and station.edge_id == self.current_edge_id
            if on_road:
                accepted = (sumo_manager.change_target(self.id, station.edge_id, route=route)
                            if route is not None else sumo_manager.change_target(self.id, station.edge_id))
            elif at_station:
                accepted = station.add_vehicle(self.avatar)
                if accepted:
                    self.avatar.begin_charging_session(station.id, current_time)
                    self.avatar.requested_charge_soc = target_soc
                    self.arrival_time = current_time
            else:
                accepted = sumo_manager.add_vehicle_to_sumo(self.id, self.current_edge_id, station.edge_id)
            if accepted:
                self.current_trip_destination = destination
                self.state = "CHARGING" if at_station else "TRANSIT_TO_CHARGE"
                self.is_in_sumo = not at_station
                self.target_station_id = station.id
                self.charge_target_soc = target_soc
                return True
        return False

    def _make_charging_decision(self, cs_manager, city_map, current_time, sumo_manager, *, en_route_only=False):
        all_stations = list(cs_manager.stations.values())
        best_station = None
        min_score = float('inf')
        seconds = current_time.hour * 3600 + current_time.minute * 60

        for station in all_stations:
            if en_route_only and station.station_type != "FCS":
                continue
            if self.strategy == "NEAREST":
                dist = city_map.get_route_distance(self.current_edge_id, station.edge_id)
                if dist < min_score:
                    min_score, best_station = dist, station
            elif self.strategy == "CHEAPEST":
                price = station.get_price(seconds)
                if price < min_score:
                    min_score, best_station = price, station
        
        if best_station:
            if sumo_manager.change_target(self.id, best_station.edge_id):
                self.state = "TRANSIT_TO_CHARGE"
                self.target_station_id = best_station.id

    def _enter_charging_station(self, station, current_time, sumo_manager):
        if station.add_vehicle(self.avatar):
            self.arrival_time = current_time
            self.avatar.reset_charging_session()
            sumo_manager.remove_vehicle_from_sumo(self.id)
            self.is_in_sumo = False

             #★★★ 核心修复：如果这是行程的目的地，增加计数器 ★★★
            # 逻辑：如果之前是在 DRIVING 状态（正常通勤），且进站了，说明到达了。
            # 如果是 TRANSIT_TO_CHARGE，说明是中途补电，不算行程结束。
            # ★★★ 修复：包含 TRANSIT_TO_CHARGE 状态 ★★★
            # 只要之前是在开车（无论是正常开还是去充电），进站了都算一段行程结束
            if self.state in ["DRIVING", "TRANSIT_TO_CHARGE"]:
                # 只有当这是一个“有效行程”的终点时才计数
                # 简单判定：如果当前所在的 Edge 是我原本要去的地方，就算到达
                # 注意：Commuter 去 Work 途中没电了进 Work SCS，也算到达
                if self.role_type == "COMMUTER":
                    # 如果进的站就在 Work 或 Home，这单就算跑完了
                    if station.edge_id == self.work_edge or station.edge_id == self.home_edge:
                         self.completed_trips += 1
                else:
                     # Gig Worker 简单处理，进站就算一单
                     self.completed_trips += 1

            # ★★★ 状态区分 ★★★
            if station.station_type == "FCS":
                self.state = "CHARGING" # FCS 是任务，必须等
                self.target_station_id = station.id
            else:
                self.state = "IDLE" # SCS 是停车，随时可走
                self.parked_station_id = station.id
        else:
            # 进站失败 (排队满了或其他原因)
            self.state = "IDLE"

    def _leave_charging_station(self, cs_manager, current_time, sumo_manager, logger):
        station = cs_manager.get_station(self.target_station_id)
        if station:
            # ★★★ 新增日志记录 ★★★
            if logger and getattr(cs_manager, "physical_protocol", False):
                logger.log_metered_charging_event(current_time, station, self.avatar, "NPC_RULE")
            elif logger:
                # 计算时长
                duration = 0
                if hasattr(self, 'arrival_time'):
                    duration = (current_time - self.arrival_time).total_seconds() / 60
                
                # 记录日志
                time_str = current_time.strftime("%H:%M")
                logger.log_charging_session(
                    time_str, self.id, self.role_type, 
                    station, 
                    self.avatar.added_energy_kwh, 
                    duration
                )

            # 物理移除
            station.remove_vehicle(self.id)
        
        self.state = "IDLE"
