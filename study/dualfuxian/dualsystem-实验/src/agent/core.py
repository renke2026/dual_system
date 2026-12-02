# 原 simulation_agent.py (Agent主体)
from collections import Counter
from hashlib import sha256
from typing import Dict, Any, Optional, List, Tuple
import datetime
import math
from src.env.traci_backend import traci, active_vehicle_ids, pending_vehicle_ids
import asyncio
# ★ 修正后的引用路径
from src.common import EnvironmentObservation, ChargingStationInfo, AgentProfile, NewsMessage
from src.agent.memory import MemoryStream
from src.agent.planner import ActionOutput, Planner
from src.agent.baselines import MNLStationSelector
from src.agent.public_recharge import (
    ParkingWindow, accepted_parking_recharge, choose_parking_recharge, distance_to_recharge_opportunity,
    forecast_later_recharge, quote_parking_recharge_choices, routine_recharge_departure,
)
from src.agent.ablation_policy import decision_edge, describe_upcoming_schedule, rule_action
from src.env.vehicle import ChargeableVehicle, can_reach_station, refill_target_soc
from src.env.map import DailySchedule, CityMap, Trip
from src.env.stations import CSManager
from src.env.sumo_interface import SumoManager
from datetime import timedelta
from src.common import PerceptionContext
from config import CONFIG
from runtime_support import NON_LLM_MODES


PHYSICAL_TRANSITIONS = {
    "IDLE": {"AUTO_DEPART": "DRIVING", "FORCE_DEPART": "DRIVING",
             "FIND_CHARGER": "DRIVING_TO_CHARGE", "STAY": "IDLE", "STAY_AND_WAIT": "IDLE"},
    "DRIVING": {"KEEP_DRIVING": "DRIVING", "CHANGE_STATION": "DRIVING_TO_CHARGE"},
    "DRIVING_TO_CHARGE": {"KEEP_DRIVING": "DRIVING_TO_CHARGE", "CHANGE_STATION": "DRIVING_TO_CHARGE",
                          "ABORT_CHARGE": "DRIVING"},
    "CHARGING": {"KEEP_CHARGING": "CHARGING", "AUTO_UNPLUG": None, "COGNITIVE_DEPART": None, "RESET": "INCOMPLETE"},
}

class SimulationAgent:
    def __init__(self, profile: AgentProfile, schedule: DailySchedule, current_time: datetime.datetime,
                 *, guarded_execution: bool = True, charge_departure_commitment: bool = True,
                 use_remaining_route: bool = True, timed_charge_recheck: bool = True,
                 metered_driving: bool = False, continuous_days: bool = False,
                 physical_stations: CSManager | None = None, physical_sumo: SumoManager | None = None,
                 baseline_mode: str | None = None, road=None):
        self.id = profile.agent_id
        self.profile = profile
        self.schedule = schedule
        self._nominal_departures = {trip.trip_id: trip.depart_time for trip in schedule.trips}
        self.continuous_days = continuous_days
        self._baseline_mode_override = baseline_mode
        self._physical_stations = physical_stations
        self._physical_sumo = physical_sumo
        self.road = road
        self.trip_block_reason = None
        self.daily_itinerary = list(schedule.trips) if continuous_days else None
        self.guarded_execution = guarded_execution
        self.charge_departure_commitment = charge_departure_commitment
        self.use_remaining_route = use_remaining_route
        self.timed_charge_recheck = timed_charge_recheck
        self.metered_driving = metered_driving
        self.road_trip_distance_m = 0.0
        self.execution_stats = Counter()
        self.public_recharge_plan = None
        self.public_recharge_check = None
        self.public_recharge_return = None
        self.deferred_recharge_trip_index = None
        self.routine_recharge_plan = None
        
        # ★★★ 新增：新闻收件箱 ★★★
        self.news_inbox: List[NewsMessage] = []

        # 1. 大脑初始化
        self.memory = self._initial_memory(current_time)
        self.planner = Planner(profile, self.memory)

        # Derive a reproducible MNL stream from the run seed and full vehicle ID.
        mnl_seed_material = f"mnl\0{CONFIG.generation.agents_seed}\0{self.id}".encode("utf-8")
        mnl_seed = int.from_bytes(sha256(mnl_seed_material).digest(), "big")
        self._mnl_selector = MNLStationSelector(seed=mnl_seed)
        
        # 2. 身体初始化
        self.avatar = ChargeableVehicle(
            vehicle_id=profile.agent_id, 
            soc=schedule.initial_soc, 
            capacity_kwh=profile.vehicle.capacity_kwh,
            role=profile.role_type, # ★ 传入 Role
            max_charge_power_kw=profile.vehicle.max_charge_power_kw,
            max_slow_power_kw=profile.vehicle.max_slow_power_kw,
            destination_charging=profile.destination_charging,
        )
        
        # 3. 状态初始化
        self.state = "IDLE" # IDLE, DRIVING, DRIVING_TO_CHARGE, CHARGING, STRANDED
        self.current_trip_idx = 0
        self.current_location = schedule.trips[0].origin_loc.edge_id if schedule.trips else "Home"
        self.target_station_id = None
        self.last_decision = None
        self.is_thinking = False
        # ★★★ 新增：上次思考的时间戳 ★★★
        self.last_thought_time = None

        # ★★★ 新增：认知状态与唤醒时间 ★★★
        self.current_mental_state = "ALERT" # 默认警觉
        self.next_wake_up_time = None
        self.news_inbox: List[NewsMessage] = []
        self.daily_news_archive: List[NewsMessage] = []
        self.latest_urgency = "NONE" # ★ 新增：缓存最近一次的充电需求判定

        # ★★★ 新增：每日行程执行日志 ★★★
        # 格式: [{"trip_idx": 0, "planned_arrival": "09:00", "actual_arrival": "09:15", "delay": 15}]
        self.daily_trip_logs = []
        # ★★★ 新增：明天的能源策略 ★★★
        self.daily_energy_strategy = "STANDARD" 
        self.daily_expense = 0.0

        self.feedback_buffer = None # 用于存储上一帧的执行结果反馈

         # ★★★ 新增：预期管理容器 ★★★
        self.expected_price = None  # 决策时看到的单价
        self.expected_queue = None  # 决策时看到的排队数

        self.target_soc_trigger = None # 用于存储充电时的目标电量

        # ★★★ 新增：每日能耗追踪 (用于计算 Step 1 的平均单价) ★★★
        self.daily_expense = 0.0
        self.daily_energy = 0.0 
        # ★★★ Phase 3 新增：价格心理锚点 ★★★
        # 初始默认值为 1.0 (作为先验知识)，后续会随每天的经历快速迭代
        self.history_avg_price = CONFIG.agent.initial_history_avg_price

        # ★★★ 新增：暂存正在进行的决策闭环 (Pending Context) ★★★
        # 结构: {"trigger": str, "mental": str, "decision": str, "start_time": datetime}
        self.pending_decision_context: Optional[Dict] = None 
        self._fast_charge_intent: tuple[str, dict] | None = None
        self._opening_charge_due_at: datetime.datetime | None = None
        # ★★★ 新增：思考锁存器 (Latch) ★★★
        # 只要这一帧内动过脑子，就置为 True，直到 Log 记下来为止
        self.has_thought_this_step = False
        self.current_position_xy = (0.0, 0.0) # 初始化

    # ==========================================
    # ★ [消融 C] 有效特征访问器 (参数统一开关的单一入口) ★
    # ==========================================
    def _initial_memory(self, current_time):
        memory = MemoryStream(self.id, self.profile, enabled=self.baseline_mode not in NON_LLM_MODES)
        trips = [f"{t.depart_time.strftime('%H:%M')} go to {t.dest_loc.id}" for t in self.schedule.trips]
        memory.add_snapshot(description=f"Initial Plan: {'; '.join(trips)}", importance=5,
                            tags={"type": "daily_plan"}, current_time=current_time)
        return memory

    def restore_opening_cognition(self, profile, schedule, midnight, day_offset):
        """Use the original driver and itinerary in a fresh daily memory partition."""
        self.profile = profile.model_copy(deep=True)
        self.schedule = schedule.model_copy(deep=True)
        for trip in self.schedule.trips:
            trip.depart_time += day_offset
            trip.latest_arrival_time += day_offset
        self.memory = self._initial_memory(midnight)
        self.planner.profile = self.profile
        self.planner.memory_stream = self.memory
        self.daily_energy_strategy = "STANDARD"
        self.history_avg_price = CONFIG.agent.initial_history_avg_price
        self.last_thought_time = None
        self.latest_urgency = "NONE"

    @property
    def baseline_mode(self):
        return getattr(self, "_baseline_mode_override", None) or CONFIG.ablation.baseline_mode

    @property
    def bypasses_cognitive_filter(self):
        return self.baseline_mode != "full" or CONFIG.ablation.baseline_no_cognitive_state

    def _eff_anxiety(self) -> float:
        """uniform_numeric_params=True 时返回固定焦虑值，否则返回个体真实焦虑水平。"""
        if CONFIG.ablation.uniform_numeric_params:
            return CONFIG.ablation.uniform_anxiety_level
        return self.profile.range_anxiety_level

    def _eff_price_sensitivity(self) -> float:
        """uniform_numeric_params=True 时返回固定价格敏感度，否则返回个体真实敏感度。"""
        if CONFIG.ablation.uniform_numeric_params:
            return CONFIG.ablation.uniform_price_sensitivity
        return self.profile.price_sensitivity

    # ==========================================
    # ★ [Baseline B] 传统 MNL 决策 (完全非 LLM) ★
    # ==========================================
    def _mnl_select_station(self, obs: EnvironmentObservation, *, remaining_km=None, required_soc=None):
        stations = obs.nearby_stations if obs is not None else []
        beta_time = CONFIG.mnl.beta_time * (1.0 + self._eff_anxiety() * CONFIG.mnl.anxiety_time_scale)
        beta_price = CONFIG.mnl.beta_price * (1.0 + self._eff_price_sensitivity() * CONFIG.mnl.price_sensitivity_scale)
        decision_settings = {}
        if self.metered_driving and CONFIG.ablation.enforce_action_constraints:
            stations = [station for station in stations if not Planner.action_feasibility_errors(
                {"decision": "FIND_CHARGER", "target_station_id": station.station_id}, None, obs,
            )]
            # A charge stop must itself be reachable. Remaining trip energy then
            # determines whether continuing is also a feasible alternative.
            reserve = CONFIG.agent.survival_buffer
            penalty = CONFIG.mnl.low_energy_penalty
            decision_settings.update(soc=obs.soc, driving_soc_per_km=self.driving_soc_per_km,
                                     reserve_soc=reserve, low_energy_penalty=penalty)
            if required_soc is not None and obs.soc + 1e-12 >= required_soc:
                arrival_soc = obs.soc - remaining_km * self.driving_soc_per_km
                travel_min = 60 * remaining_km / CONFIG.mnl.avg_speed_kmh
                decision_settings["continue_utility"] = (
                    -beta_time * travel_min
                    - penalty * max(0.0, reserve - arrival_soc) ** 2
                )
        if not stations:
            return None
        return self._mnl_selector.select(
            stations, beta_time, beta_price, CONFIG.mnl.beta_distance,
            CONFIG.mnl.avg_speed_kmh, CONFIG.mnl.temperature, **decision_settings,
        )

    def _mnl_conventional_decision(self, state: str, triggers: Dict[str, Any],
                                   obs: EnvironmentObservation) -> Dict[str, Any]:
        urgency = triggers.get("urgency", "NONE")
        trip = triggers.get("trip")
        remaining_km = triggers.get("remaining_dist") if trip is not None else None
        required_soc = triggers.get("required_recovery_soc")
        if required_soc is None and remaining_km is not None:
            required_soc = remaining_km * self.driving_soc_per_km
        target_id = None

        if state == "IDLE":
            if urgency != "NONE":
                target_id = self._mnl_select_station(obs, remaining_km=remaining_km, required_soc=required_soc)
            if target_id:
                decision = "FIND_CHARGER"
            elif (trip is not None and obs.current_time >= trip.depart_time
                  and required_soc is not None and obs.soc + 1e-12 >= required_soc):
                decision = "START_TRIP"
            else:
                decision = "STAY_AND_WAIT"
        elif state == "DRIVING":
            if urgency != "NONE":
                target_id = self._mnl_select_station(obs, remaining_km=remaining_km, required_soc=required_soc)
            decision = "REROUTE_TO_CHARGER" if target_id else "KEEP_ROUTE"
        elif state == "DRIVING_TO_CHARGE":
            if self.feedback_buffer:
                target_id = self._mnl_select_station(obs)
            decision = "CHANGE_STATION" if target_id else "CONTINUE_TO_STATION"
        else:
            decision = "UNPLUG_AND_LEAVE" if triggers.get("is_late") else "CONTINUE_CHARGING"

        return dict(decision=decision, target_station_id=target_id, mental_state="ALERT",
                    recheck_delay_min=15, target_soc=None,
                    reasoning_summary="Constrained multinomial logit")

    def _interpret_sensory_input(self, obs: EnvironmentObservation, triggers) -> PerceptionContext:
        """
        [Step 5 Refined v2] 模糊感知解释器
        修复了价格字段不存在的 Bug，并精细化了电量感知的三个层级。
        """
        # =====================================================
        # 1. 价格感知 (基于 Surge Multiplier)
        # =====================================================
        # 逻辑：倍率代表了全网的稀缺程度。
        # 1.0 = 平价; 1.5 = 拥堵; 3.0 = 熔断
        surge = obs.grid_surge_multiplier
        
        # 价格敏感度修正：敏感的人对倍率更敏感
        # 敏感者(0.9): 1.2倍就开始叫苦
        # 迟钝者(0.1): 1.5倍才觉得贵
        tolerance = CONFIG.agent.price_tolerance_base - (self._eff_price_sensitivity() * CONFIG.agent.price_tolerance_scale)
        
        if surge <= 1.0:
            price_tag = "FAIR (Base Price)"
            # 如果倍率 < 1.0 (比如夜间折扣)，那就是 Bargain
            if surge < 0.9: price_tag = "BARGAIN (Discounted)"
        elif surge < tolerance:
            price_tag = "ELEVATED (Surge)"
        else:
            price_tag = "EXTREMELY OVERPRICED (High Surge)"

        # =====================================================
        # 2. 电量感知 (Battery Perception) - 修正层级逻辑
        # =====================================================
        foundation = getattr(self, "_physical_stations", None) is not None
        dist_to_go = triggers.get("remaining_dist", 0.0) if foundation else CONFIG.agent.dist_to_go_default_km
        
        # 2. 获取三级阈值
        thresholds = self._calculate_dynamic_thresholds(dist_to_go)
        survival_soc = max(thresholds["survival_soc"], triggers.get("required_recovery_soc", 0.0))
        preferred_reserve = triggers.get("preferred_recovery_soc")
        panic_soc = thresholds["panic_soc"] if preferred_reserve is None else preferred_reserve
        comfort_soc = thresholds["comfort_soc"]   # 舒适线 (e.g. 60%)
        
        # 3. 精细化语义映射 (三层漏斗)
        # 层级 A: 生存危机 (物理层报警)
        if obs.soc < survival_soc:
            batt_tag = "DEADLY (Physical Risk)" 
            # 这是一个极强的信号：不管贵不贵，必须充，否则抛锚
            margin = obs.soc - survival_soc # 负数
            
        # 层级 B: 心理恐慌 (认知层报警)
        elif obs.soc < panic_soc:
            batt_tag = "PANIC (High Anxiety)" if preferred_reserve is None else "BELOW PREFERRED RESERVE (Route Feasible)"
            # 这是一个强信号：我很慌，但我还可以选择去哪充
            margin = obs.soc - panic_soc
            
        # 层级 C: 舒适区边缘 (偏好层报警)
        elif obs.soc < comfort_soc:
            batt_tag = "CONCERNED (Below Comfort)"
            # 这是一个弱信号：最好充一下，但不充也行
            margin = obs.soc - comfort_soc
            
        # 层级 D: 完全舒适
        else:
            batt_tag = "COMFORTABLE"
            margin = obs.soc - comfort_soc

        # =====================================================
        # 3. 时间感知 (Time Perception)
        # =====================================================
        lat = obs.lateness_min
        if lat <= 0: time_tag = "ON TIME"
        elif lat < CONFIG.agent.slight_late_min: time_tag = "SLIGHTLY LATE"
        else: time_tag = "SEVERELY LATE"

        # =====================================================
        # 4. 生成自然语言描述
        # =====================================================
        desc = (
            f"Sensory Check: "
            f"Battery is {batt_tag} (Margin: {margin*100:+.1f}%). "
            f"Grid Price is {price_tag} ({surge:.1f}x Surge). "
            f"Schedule is {time_tag}."
        )
        if getattr(self, "public_recharge_return", None) is not None:
            desc = f"{desc} {obs.upcoming_schedule_text}"

        return PerceptionContext( 
            price_status=price_tag,
            price_ratio=surge, # 直接存倍率
            battery_status=batt_tag,
            safety_margin=margin,
            schedule_status=time_tag,
            description_text=desc
        )
    
    @property
    def driving_soc_per_km(self):
        if getattr(self, "metered_driving", False):
            return self.avatar.driving_soc_per_km
        return CONFIG.agent.consumption_per_km

    def _calculate_dynamic_thresholds(self, distance_km: float) -> dict:
        """
        [核心数值统一] 计算当前行程相关的所有物理和心理阈值。
        确保 _determine_charging_need (进站逻辑) 和 is_ready_to_depart (离站逻辑)
        使用的是同一套标准，防止逻辑死锁。
        """
        # --- 基础参数 ---
        # 假设百公里耗电 15kWh (即 1km 消耗 0.5% SoC) - 取自 config
        consumption_per_km = self.driving_soc_per_km
        # --- 1. 物理消耗 (Physics) ---
        trip_consumption = distance_km * consumption_per_km

        # --- 2. 生存底线 (Survival) ---
        # 无论去哪，必须保留的绝对物理死线 (统一为 2%)
        survival_soc = trip_consumption + CONFIG.agent.survival_buffer

        # --- 3. 舒适底线 (Comfort - 有明确目的地桩时) ---
        # 焦虑越高，需要的安全余量越大
        # 统一公式：基础 5% + (焦虑值 * 15%)
        # 例如：焦虑 0.0 -> 5%; 焦虑 1.0 -> 20%
        comfort_buffer = CONFIG.agent.comfort_base + (self._eff_anxiety() * CONFIG.agent.comfort_anxiety_scale)
        comfort_soc = trip_consumption + comfort_buffer

        # --- 4. 恐慌阈值 (Panic - 无明确目的地桩时) ---
        # 这是一个绝对的 SoC 数值 (如 40%, 80%)
        # 统一公式：基础 30% + (焦虑值 * 50%)
        base_panic_level = CONFIG.agent.panic_base + (self._eff_anxiety() * CONFIG.agent.panic_anxiety_scale)

        # 职业修正
        if getattr(self, "_physical_stations", None) is None:
            if self.profile.role_type == "GIG_WORKER":
                base_panic_level += CONFIG.agent.panic_gig_offset
            if self.profile.price_trait == "SENSITIVE":
                base_panic_level += CONFIG.agent.panic_sensitive_offset
            
        return {
            "trip_consumption": trip_consumption,
            "survival_soc": survival_soc,
            "comfort_soc": comfort_soc,
            "panic_soc": base_panic_level
        }
    
    # ==========================================
    # ★★★ 新增：通信接口 ★★★
    # ==========================================
    
    def receive_news(self, news: NewsMessage, current_time: datetime.datetime):
        """接收广播消息"""
        # 1. 放入收件箱 (用于触发 _should_agent_think 和做决策)
        self.news_inbox.append(news)
        # 2. ★★★ 放入存档 (用于反应和复盘) ★★★
        self.daily_news_archive.append(news)
        # 2. ★★★ 记忆植入 (Flashbulb Memory) ★★★

        # 只有高优先级新闻才值得进入长期记忆
        if news.priority in ["CRITICAL", "HIGH"]:
            # 构造一条强烈的记忆文本，确保 keyword 触发高分打分
            # 直接写入记忆流 (会自动打高分)
            imp = 9 if news.priority == "CRITICAL" else 5
            self.memory.add_snapshot(
                description=f"Received Broadcast [{news.priority}]: {news.content}",
                importance=imp,
                tags={"type": "news", "category": news.category},
                current_time=current_time,
            )
            # print(f"🧠 {self.id} 深刻记住了这次危机事件！")

        # 3. ★★★ 心理状态强制重置 (Mental State Reset) ★★★
        # 如果是危机事件，强制唤醒，取消所有闹钟
        if news.priority == "CRITICAL":
            if self.current_mental_state != "ALERT":
                print(f"❗ {self.id} 被新闻惊醒！状态从 {self.current_mental_state} -> ALERT")
                self.current_mental_state = "ALERT"
                self.next_wake_up_time = None # 闹钟失效，进入战备状态

    def get_unread_high_priority_news(self) -> List[NewsMessage]:
        """
        检查是否有高优先级新闻，用于打破静默。
        注意：这里只‘看’不‘删’，真正的消费在 think_async 里。
        """
        urgent_news = [
            msg for msg in self.news_inbox 
            if msg.priority in ["CRITICAL", "HIGH"]
        ]
        return urgent_news

    def clear_inbox(self):
        """清空收件箱 (在思考完成后调用)"""
        self.news_inbox = []


    def get_observation(self, current_time: datetime.datetime, cs_manager: CSManager, grid_manager: Any, city_map: CityMap, 
                        focus_type: str = "ALL",processing_level: str = "FULL") -> EnvironmentObservation:
        """
       [科研级 - 观察生成]
        processing_level: 
          - "FULL": 计算交通、距离、Top-K (用于决策) - 耗时
          - "SIMPLE": 仅计算基础状态和市场均价 (用于反应) - 极速
        """
        # A. 确定当前物理位置 (基础数据，极快)
        current_edge_id = self.current_location
        road = getattr(self, "road", None)
        if self.state in ["DRIVING", "DRIVING_TO_CHARGE"]:
            try:
                active_vehs = road.active_ids() if road else traci.vehicle.getIDList()
                if self.id in active_vehs:
                    road_id = road.vehicle_edge(self.id) if road else traci.vehicle.getRoadID(self.id)
                    if road_id and not road_id.startswith(":"):
                        current_edge_id = road_id
            except Exception: pass

        # B. 交通状态 (SUMO API 调用，仅 FULL 模式需要)
        traffic_status = "Unknown" 
        current_speed_kmh = 0.0
        
        foundation = getattr(self, "_physical_stations", None) is not None
        tariff_unit = "CNY/kWh" if foundation else None
        if processing_level == "FULL" and current_edge_id:
            try:
                mean_speed = road.edge_mean_speed(current_edge_id) if road else traci.edge.getLastStepMeanSpeed(current_edge_id)
                if mean_speed >= 0:
                    current_speed_kmh = mean_speed * 3.6
                    if foundation and city_map.net.hasEdge(current_edge_id):
                        max_speed = city_map.net.getEdge(current_edge_id).getSpeed()
                        if max_speed > 0:
                            ratio = mean_speed / max_speed
                            if ratio < 0.4:
                                traffic_status = "Congested"
                            elif ratio < 0.8:
                                traffic_status = "Moderate"
                            else:
                                traffic_status = "Fluency"
            except (traci.exceptions.TraCIException, KeyError):
                pass

        # --- C. 市场行情 (核心价值，SIMPLE 模式也保留) ---
        raw_infos = cs_manager.get_observation_data(current_time)
        if getattr(cs_manager, "physical_protocol", False):
            raw_infos = [info for info in raw_infos if info["station_type"] == "FCS"
                         or info["station_id"] in self.avatar.destination_charging]
        
        # 计算分类市场均价 (纯数学计算，很快)
        fcs_prices = [s['price_per_kwh'] for s in raw_infos if s.get('station_type') == 'FCS']
        scs_prices = [s['price_per_kwh'] for s in raw_infos if s.get('station_type') == 'SCS']
        avg_fcs = sum(fcs_prices) / len(fcs_prices) if fcs_prices else 0.0
        avg_scs = sum(scs_prices) / len(scs_prices) if scs_prices else 0.0

        # --- D. 站点筛选与测距 (Smart Mix Top-K) ---
        final_stations = []
        if processing_level == "FULL":
            # 1. 获取所有站点并进行物理预筛选 (Physical Filter)
            # 计算距离并分类
            fcs_candidates = []
            scs_candidates = []
            
            for info in raw_infos:
                station_id = info['station_id']
                s_type = info.get('station_type', 'FCS') 
                s_obj = cs_manager.get_station(station_id)
                
                # 基础物理可达性检查
                # 如果是 SCS，通常只关注当前位置或者极近的（除非是目的地桩，已经在 dest_info 处理了）
                # 这里我们稍微放宽，允许检索附近的 SCS
                
                # 计算距离 (Dijkstra) - 这是最耗时的，所以先做简单的 Edge 过滤
                # 优化：如果是 SCS 且不在当前 Edge，跳过？不，为了 Smart Mix，我们允许看附近的 SCS
                
                real_dist = 999.0
                if current_edge_id:
                    real_dist = self._charger_distance_km(city_map, current_edge_id, s_obj.edge_id)
                
                if real_dist == float('inf'): continue
                
                # 包装对象
                s_info = ChargingStationInfo(
                    station_id=station_id,
                    station_type=s_type,
                    distance_km=real_dist if getattr(self, "_physical_sumo", None) else round(real_dist, 2),
                    price_per_kwh=info['price_per_kwh'],
                    queue_length=info['queue_length'],
                    estimated_wait_time_min=info['estimated_wait_time_min']
                )
                
                if s_type == "FCS":
                    fcs_candidates.append(s_info)
                else:
                    scs_candidates.append(s_info)

            # 2. 智能混合筛选策略 (Smart Mix Strategy)
            # 策略目标：给 LLM 提供 [2个最近FCS] + [1个最便宜FCS] + [2个最近SCS] + [1个最便宜SCS]
            # 这样既有快充保底，又有慢充诱惑，覆盖了 Time vs Money 的博弈空间
            
            def get_top_k(candidates, sort_key, k):
                return sorted(candidates, key=sort_key)[:k]

            # 选 FCS
            top_fcs_dist = get_top_k(fcs_candidates, lambda x: x.distance_km, 2)
            top_fcs_price = get_top_k(fcs_candidates, lambda x: x.price_per_kwh, 1)
            
            # 选 SCS
            top_scs_dist = get_top_k(scs_candidates, lambda x: x.distance_km, 2)
            top_scs_price = get_top_k(scs_candidates, lambda x: x.price_per_kwh, 1)

            # 合并去重
            # 使用字典去重，key 为 station_id
            selection_map = {}
            for s in top_fcs_dist + top_fcs_price + top_scs_dist + top_scs_price:
                selection_map[s.station_id] = s
            
            final_stations = list(selection_map.values())
            
            # 最终排序：按距离排序，方便 LLM 阅读
            final_stations.sort(key=lambda x: x.distance_km)

        # ... (前文 A, B, C 及 Smart Mix 筛选逻辑保持不变) ...
        # 假设此时 final_stations 已经包含了 Smart Mix 的结果
        
        # ★★★ 新增：注入目的地充电桩作为虚拟选项 ★★★
        dest_charger_str = "No trip destination today" if foundation else "None"
        
        next_trip = self._active_trip()
        if next_trip is not None and (processing_level == "FULL" or foundation):
            trip = next_trip
            d_edge = trip.dest_loc.edge_id
            d_type = trip.dest_loc.type
            
            # 1. 检查目的地是否有桩
            d_station = self._destination_scs(cs_manager, d_edge)
            
            # 2. 检查桩的有效性 (职业过滤)
            is_valid_dest = False
            if d_station and d_station.station_type == "SCS":
                if self.profile.role_type == "COMMUTER" and d_type in ["Work", "Home"]:
                    is_valid_dest = True
                elif d_type == "Home": # Gig Worker 回家也能充
                    is_valid_dest = True
            
            if is_valid_dest:
                current_price = d_station.get_price(current_time.hour * 3600 + current_time.minute * 60)
                rate = f"{current_price:.2f} {tariff_unit}" if tariff_unit else f"${current_price:.2f}/kWh"
                dest_charger_str = f"Available at {d_type} ({rate})"
            else:
                dest_charger_str = "Not available at destination"
            if is_valid_dest and processing_level == "FULL":
                # 3. 计算目的地桩的参数
                # 距离 = 剩余行程距离 (如果正在 DRIVING) 或 全程 (IDLE)
                # 这里简单取 trip.distance_km，更严谨可以用 remaining_dist (如果在 triggers 里算过)
                # 但为了解耦，重新算一下也不贵，或者直接用 trip.distance_km 近似
                dist_to_dest = trip.distance_km
                
                # 如果已经在路上了，应该算剩余距离
                if self.state == "DRIVING":
                     # 这里没办法直接拿 current_edge 到 dest 的距离，因为 city_map 需要 edge_id
                     # 近似处理：如果已经开了一半，就不准了。
                     # 更好的办法：直接调用 map 算一次
                     dist_to_dest = city_map.get_route_distance(self.current_location, d_edge)
                
                if dist_to_dest == float('inf'): dist_to_dest = 999.0 # 容错
                
                # 4. 构造虚拟站点对象
                # ID 特殊标记为 DEST_XXX，方便 LLM 识别
                virtual_id = f"DEST_{d_type}" 
                
                dest_info_obj = ChargingStationInfo(
                    station_id=virtual_id,
                    station_type="SCS (Dest)", # 特殊标记类型
                    distance_km=round(dist_to_dest, 2),
                    price_per_kwh=current_price,
                    queue_length=d_station.get_wait_count(),
                    estimated_wait_time_min=(d_station.estimated_wait_minutes(current_time)
                                             if getattr(cs_manager, "physical_protocol", False) else 0),
                )
                
                # 5. 加入列表 (去重检查：防止 Smart Mix 里已经选了它)
                # 如果列表中已经有了 ID 相同的真实站点，就不加虚拟的了？
                # 不，虚拟 ID 是 DEST_Work，真实 ID 是 CS_12。
                # 为了让 LLM 明白这是同一个物理实体但不同意义，我们允许并存，或者替换。
                # 策略：直接追加。LLM 会看到 "CS_12" 和 "DEST_Work"。
                # 更好策略：如果在 Smart Mix 里已经有了该 Edge 上的桩，就改名；如果没有，就追加。
                
                # 简单起见，直接追加到列表头部，作为 Top-0 选项
                final_stations.insert(0, dest_info_obj)
                
        current_lateness = 0
        correct_schedule_context = foundation or CONFIG.ablation.correct_schedule_context
        if next_trip and (processing_level == "FULL" or correct_schedule_context):
            current_lateness = max(0, self._schedule_offset_minutes(next_trip, current_time))
        # --- F. 电网直觉 (保留) ---
        grid_status = "Unknown"
        if grid_manager is not None:
            try: grid_status = grid_manager.get_grid_intuition()
            except: pass

        grid_mult = grid_manager.get_current_multiplier()

        # ★★★ 新增：生成行程预告 ★★★
        schedule_text = "No upcoming trips."
        if getattr(self, "public_recharge_return", None) is not None:
            schedule_text = (f"Return to {next_trip.dest_loc.type} by {next_trip.latest_arrival_time:%H:%M} "
                             "to finish the parking-window charging detour.")
        elif next_trip and correct_schedule_context:
            schedule_text = describe_upcoming_schedule(next_trip, current_time)
        elif next_trip:
            trip = next_trip
            target_time_str = trip.depart_time.strftime('%H:%M')
            now_time_str = current_time.strftime('%H:%M')
            
            # 计算分钟差
            diff_min = int((trip.depart_time - current_time).total_seconds() / 60)
            
            if diff_min > 0:
                schedule_text = (f"NEXT_TRIP: To {trip.dest_loc.type}. "
                                 f"Scheduled at {target_time_str} (Now: {now_time_str}, Buffer: {diff_min} mins). "
                                 f"STATUS: Early - You can wait or start early if needed.")
            elif diff_min == 0:
                schedule_text = (f"NEXT_TRIP: To {trip.dest_loc.type}. "
                                 f"Scheduled at {target_time_str} (Now: {now_time_str}). "
                                 f"STATUS: On Time - Depart immediately recommended.")
            elif -15 <= diff_min <= 0:
                 schedule_text = (f"NEXT_TRIP: To {trip.dest_loc.type} at {target_time_str} (in {abs(diff_min)}m). "
                                 f"STATUS: READY - Preparing to depart.")
            else:
                # 提前超过 15 分钟：过早
                # ★★★ 关键修改：明确告知太早了 ★★★
                schedule_text = (f"NEXT_TRIP: To {trip.dest_loc.type} at {target_time_str} (in {abs(diff_min)}m). "
                                 f"STATUS: TOO EARLY. Converting time to energy/rest is recommended.")
        # E. 构建对象并取出反馈
        obs = EnvironmentObservation(
            current_time=current_time,
            soc=self.avatar.soc if self.metered_driving else round(self.avatar.soc, 2),
            driving_soc_per_km=self.driving_soc_per_km if self.metered_driving else None,
            charger_arrival_reserve_soc=0.0 if foundation else None,
            location=current_edge_id if current_edge_id else "Unknown",
            charging_power_kw=round(self.avatar.last_charging_power_kw, 1),
            nearby_stations=final_stations, # SIMPLE模式下为空，节省 Token
            traffic_status=traffic_status,
            current_speed=round(current_speed_kmh, 1),
            last_action_feedback=self.feedback_buffer,
            dest_charger_info=dest_charger_str,
            lateness_min=current_lateness,
            market_avg_fcs_price=round(avg_fcs, 2),
            market_avg_scs_price=round(avg_scs, 2),
            charging_tariff_unit=tariff_unit,
            grid_status_intuition=grid_status,
            grid_surge_multiplier=grid_mult,
            upcoming_schedule_text=schedule_text,
            trip_departure_allowed=(next_trip is not None and current_time >= next_trip.depart_time)
            if foundation else None,
        )
        
        # ★ 取出后清空缓存，防止重复反馈
        self.feedback_buffer = None
        
        return obs

    def _determine_charging_need(self, next_trip_dist_km: float, dest_has_scs: bool) -> str:
        """
        [科研级 - 三层漏斗模型]
        基于物理约束、职业特征和心理人格的混合过滤机制。
        不再使用简单的阈值切断，而是评估“当前状态的不适感”。
        """
        soc = self.avatar.soc
        
        # ★ 调用统一计算器
        thresholds = self._calculate_dynamic_thresholds(next_trip_dist_km)
        
        # =========================================================
        # Layer 1: 生存筛选 (The Survival Filter)
        # 物理底线：无论任何性格、任何职业，跑不到就是跑不到。
        # =========================================================
        # 预留 2% 的绝对物理死线 (Dead Zone)
        # 1. 生存筛选
        if soc < thresholds["survival_soc"]:
            return "CRITICAL" # 必须立即寻找最近的桩 (FCS/SCS皆可)
  
        # ★★★ 修复 2: 尊重 COMMITTED 状态 ★★★
        # 如果 Agent 处于 DRIVING 且 已经是 COMMITTED 状态，
        # 只要物理上能到 (过了上面的 Layer 1)，就视为 NONE，不再进行恐慌检查。
        # (这解决了你日志里 17:57 - 18:09 的死循环)
        if (getattr(self, "_physical_stations", None) is None
                and self.state == "DRIVING" and self.current_mental_state == "COMMITTED"):
            return "NONE"
        
        # =========================================================
        # Layer 2: 设施有效性筛选 (The Validity Filter)
        # "目的地有桩" 对不同的人意义不同。
        # =========================================================
        is_dest_charger_valid = False
        
        if dest_has_scs:
            # 分支 A: 通勤者 (Commuter)
            # 去 Work 或 Home 通常意味着长时间停留 -> 目的地桩有效
            if self.profile.role_type == "COMMUTER":
                is_dest_charger_valid = True
            
            # 分支 B: 网约车 (Gig Worker)
            # 即使商场(目的地)有桩，但我还要接下一单，没空充慢充 -> 目的地桩无效
            # 除非是回 Home 收车
            elif self.profile.role_type == "GIG_WORKER":
                # 这里假设最后一段回家才算有效，中间的单子不算
                # 简单起见，如果目的地是 Home，则有效；否则视为无效
                # (这打破了 Gig Worker 也会死守慢充的僵局)
                current_trip = self._active_trip()
                if current_trip and current_trip.dest_loc.type == "Home":
                    is_dest_charger_valid = True
                else:
                    is_dest_charger_valid = False

        # =========================================================
        # Layer 3: 心理与经济博弈 (The Psycho-Economic Game)
        # 这是体现 LLM 优越性和涌现性的核心区域
        # =========================================================
        
        # --- 场景 I: 有明确保底 (知道终点能充) ---
        if is_dest_charger_valid:
            if getattr(self, "_physical_stations", None) is not None:
                return "DECISION_NEEDED" if soc < thresholds["comfort_soc"] else "NONE"
            # 1. 计算"心理舒适区" (Comfort Zone)
            # 焦虑越高，需要的安全余量越大
            # Calm (0.0) -> 需要留 5% 余量
            # Anxious (1.0) -> 需要留 15% 余量
            comfort_buffer = CONFIG.agent.comfort_base + (self._eff_anxiety() * CONFIG.agent.comfort_anxiety_scale_alt)
            
            # 预计到达时的剩余电量
            if soc >= thresholds["comfort_soc"]:
                # 物理能到，心理也不慌。
                # 但等等！如果是"土豪"，他可能嫌现在的电量看着难受(比如40%)，想去快充爽一下
                if self.profile.price_trait == "INSENSITIVE" and soc < CONFIG.agent.insensitive_emerge_soc:
                    # 涌现点：土豪的任性。虽然能到家，但我就想满电。
                    # 让 LLM 决定（LLM 可能会看到路边有快充，然后决定去充）
                    return "DECISION_NEEDED"
                else:
                    # 正常人/省钱的人：既然能安全舒适到达，就在路上别折腾了。
                    # 阻断思考，直奔终点。
                    return "NONE"
            else:
                # 物理能到，但心理慌得要死 (低于舒适区)。
                # 涌现点：焦虑的体现。虽然理智告诉他能到，但他可能会在路边找个桩补一点。
                return "DECISION_NEEDED"

        # --- 场景 II: 前途未卜 (终点没桩，或没时间充) ---
        else:
            # 回归传统的阈值判断，因为没有保底了
            
            # 基础阈值：0.3 ~ 0.8
            # 获取基准恐慌值
            limit = thresholds["panic_soc"]
            
            # 场景折扣 (开车时稍微忍忍)
            if getattr(self, "_physical_stations", None) is None and self.state in ("DRIVING", "DRIVING_TO_CHARGE"):
                limit *= CONFIG.agent.driving_discount
                
            if soc < limit:
                return "DECISION_NEEDED"

        return "NONE"
    
    def is_ready_to_depart(self, trip) -> Tuple[bool, str]:
        """
        [标准化版] 判断是否离站就绪
        使用与 _determine_charging_need 相同的数值标准，防止"刚出门就后悔"。
        """
        current_soc = self.avatar.soc
        
        # ★ 调用统一计算器
        distance = trip.distance_km
        if getattr(self, "_physical_stations", None) is not None:
            destination = trip.dest_loc.edge_id
            if self.current_location == destination:
                return True, "Already at destination"
            sumo = getattr(self, "_physical_sumo", None)
            if sumo is not None:
                distance = sumo.route_length_km(self.current_location, destination)
        thresholds = self._calculate_dynamic_thresholds(distance)
        
        # 这里的核心逻辑是：
        # 为了防止出门就触发 "DECISION_NEEDED" 从而掉头回来，
        # 我们的"离站标准"必须 高于或等于 刚才那个函数的"触发标准"。
        
        # 策略：采用 "Comfort SoC" 作为离站标准。
        # 理由：Comfort SoC 包含了 (行程 + 5% + 焦虑Buffer)。
        # 只要充到了 Comfort SoC，根据 _determine_charging_need 的逻辑，
        # 只要目的地有效，它就会返回 "NONE" (不思考)。
        # 这样就完美形成了闭环：
        # 充到 Comfort -> 离站 -> 判定 Need 为 NONE -> 继续开 -> 成功。
        
        needed = thresholds["comfort_soc"]
        
        # 如果当前电量小于舒适线
        if current_soc < needed:
            # 有个小特例：如果目的地没桩怎么办？
            # 理论上应该充到 panic_soc，但 panic_soc 通常很高 (比如 80%)，
            # 强制充到 80% 可能会导致严重迟到。
            # 这里我们做一个折中：至少要满足 Comfort 标准 (这是物理安全+心理底线)。
            # System 2 (LLM) 可以在没充满时选择提前拔枪，但在物理层我们设这个底线是合理的。
            
            return False, f"Not Confident: Has {current_soc*100:.1f}%, Needs {needed*100:.1f}% (Comfort Level)"
        
        return True, "Ready to depart"
    
    def _has_survival_energy(self, trip, start_edge: str, city_map: CityMap) -> bool:
        destination = trip.dest_loc.edge_id
        if start_edge == destination:
            return True
        if getattr(self, "_physical_stations", None):
            needed = self._physical_stations.trip_required_soc(
                self.avatar, start_edge, destination, city_map.get_route_distance)
            return self.avatar.soc + 1e-12 >= needed
        distance = (trip.distance_km if start_edge == trip.origin_loc.edge_id
                    else city_map.get_route_distance(start_edge, destination))
        needed = distance * self.driving_soc_per_km + CONFIG.agent.survival_buffer
        return self.avatar.soc + 1e-12 >= needed

    def _charger_distance_km(self, city_map, origin, destination):
        sumo = getattr(self, "_physical_sumo", None)
        if sumo is not None and self.state in ("DRIVING", "DRIVING_TO_CHARGE"):
            stage = sumo.route_from_vehicle(self.id, destination)
            return stage.length / 1000.0 if stage is not None else float("inf")
        return city_map.get_route_distance(origin, destination)

    def _destination_scs(self, cs_manager, edge_id):
        if getattr(cs_manager, "physical_protocol", False):
            return cs_manager.destination_station(edge_id, self.avatar)
        return cs_manager.find_station_on_edge(edge_id)

    def _energy_to_return_home(self, remaining, reserve, distance_km):
        """Forecast the energy needed to reach the next connection at home."""
        total_km = 0.0
        for leg in remaining:
            total_km += distance_km(leg.origin_loc.edge_id, leg.dest_loc.edge_id)
            if leg.dest_loc.edge_id == self.current_location:
                return reserve + total_km * self.driving_soc_per_km
        return math.inf

    def initialize_opening_charge(self, now, step_minutes, cs_manager):
        """Initialize an ongoing charge or a timer from this day's prescribed state."""
        self._opening_charge_due_at = None
        opening = self.schedule.opening_slow_charge
        if opening is None:
            return
        station = cs_manager.get_station(opening.station_id)
        trips = self.schedule.trips
        if not trips or trips[0].depart_time < now + timedelta(minutes=step_minutes):
            return
        if station is None or station.station_type != "SCS" or station.edge_id != self.current_location:
            raise ValueError(f"{self.id}: infeasible preset opening charge at {opening.station_id}")
        start_minute = getattr(opening, "start_minute", None)
        if start_minute is not None:
            due_at = now + timedelta(minutes=start_minute)
            if (not station.allows(self.avatar) or opening.target_soc <= self.avatar.soc
                    or due_at + timedelta(minutes=step_minutes) > trips[0].depart_time):
                raise ValueError(f"{self.id}: infeasible preset charge timer at {opening.station_id}")
            self._opening_charge_due_at = due_at
            return
        if not station.start_for_trip(self.avatar, now, trips[0].depart_time,
                                      opening.target_soc, step_minutes, opening=True):
            raise ValueError(f"{self.id}: infeasible preset opening charge at {opening.station_id}")
        self.state = "CHARGING"
        self.arrival_time = now
        self._enter_charging_attention()

    def _record_scheduled_destination_charge(self, now):
        self._opening_charge_due_at = None
        self.avatar.declined_destination_charge = None
        self.state = "CHARGING"
        self.arrival_time = now
        self._enter_charging_attention()
        self.execution_stats["scheduled_destination_sessions"] += 1

    async def _use_destination_charging(self, now, step_minutes, cs_manager, sumo_manager, city_map, logger):
        if self.state not in ("IDLE", "CHARGING") or not self.avatar.destination_charging:
            return False
        station = cs_manager.destination_station(self.current_location, self.avatar)
        if station is None:
            return False
        remaining = self.schedule.trips[self.current_trip_idx:]
        day_offset = 0
        if not remaining:
            # After arriving home, use the recurring itinerary to estimate replenishment before tomorrow.
            remaining = self.daily_itinerary or self.schedule.trips
            day_offset = 1
        trip = remaining[0] if remaining else None
        departure = trip.depart_time + timedelta(days=day_offset) if trip else None

        if self.avatar.expected_disconnect_at is not None:
            if self.baseline_mode in ("full", "event_llm", "mnl") and self.get_unread_high_priority_news():
                return False
            if self.current_trip_idx < len(self.schedule.trips) and now >= departure:
                if self._has_survival_energy(trip, station.edge_id, city_map):
                    await self._execute_departure_async(station, sumo_manager, cs_manager, now, city_map,
                                                        logger=logger, source="SYS1_REFLEX")
                else:
                    self.execution_stats["charging_steps_below_departure_energy"] += 1
            return True
        if (self.state != "IDLE" or trip is None or trip.origin_loc.edge_id != self.current_location
                or trip.dest_loc.edge_id == self.current_location):
            return False
        deferred_index = getattr(self, "deferred_recharge_trip_index", None)
        if (deferred_index is not None and self.current_trip_idx <= deferred_index
                and self.public_recharge_plan is not None and now < self.public_recharge_plan.return_by
                and self._has_survival_energy(trip, self.current_location, city_map)):
            return False
        due_at = getattr(self, "_opening_charge_due_at", None)
        if due_at is not None and self.current_trip_idx == 0 and now >= due_at:
            opening = self.schedule.opening_slow_charge
            if now >= departure or self.avatar.soc >= opening.target_soc:
                self._opening_charge_due_at = None
            elif station.id == opening.station_id and station.start_for_trip(
                    self.avatar, now, departure, opening.target_soc, step_minutes, scheduled_start=True):
                self._record_scheduled_destination_charge(now)
                self.execution_stats["opening_charge_timer_starts"] += 1
                return True
        declined = self.avatar.declined_destination_charge
        if declined is not None and declined[:2] == (station.id, departure) and now < departure:
            seconds = (now.hour * 60 + now.minute) * 60 + now.second
            price_fell = station.get_price(seconds) < declined[2]
            if self.baseline_mode == "full":
                # An unplug decision persists during this stay. Small load feedback
                # after unplugging should not create a new automatic charging start.
                scheduled_price_fell = station.get_price(seconds, include_grid=False) < declined[3]
                if (not price_fell or not scheduled_price_fell) and self._has_survival_energy(
                        trip, self.current_location, city_map):
                    return False
            elif not price_fell:
                return False
        cycle = getattr(self.schedule, "recharge_cycle", None)
        reserve = cycle.reserve_soc if cycle else CONFIG.agent.survival_buffer
        overnight_target = getattr(self.profile, "overnight_charge_target_soc", None)
        calibrated_home_charge = overnight_target is not None and trip.origin_loc.type == "Home"
        preferred_target = overnight_target if calibrated_home_charge else self.profile.destination_charge_target_soc
        minimum_soc = cs_manager.planned_charge_target_soc(
            self.avatar, self.current_location, [leg.dest_loc.edge_id for leg in remaining],
            city_map.get_route_distance, arrival_reserve_soc=reserve)
        if (cycle and minimum_soc is not None and len(remaining) == 1
                and getattr(self.profile, "public_charge_start_weights", None)):
            home = trip.dest_loc.edge_id
            extra = self._post_return_charge_distance_km(home, cs_manager, city_map.get_route_distance)
            forecast = reserve + (city_map.get_route_distance(self.current_location, home) + extra) * self.driving_soc_per_km
            if extra and forecast <= 1.0:
                minimum_soc = max(minimum_soc, forecast)
        if (minimum_soc is not None and getattr(self.profile, "prefer_home_charging", False)
                and trip.origin_loc.type == "Home"):
            destination = cs_manager.destination_station(trip.dest_loc.edge_id, self.avatar)
            if destination is None or destination.available_power_kw(self.avatar) <= 0:
                home_soc = self._energy_to_return_home(remaining, reserve, city_map.get_route_distance)
                if minimum_soc < home_soc <= 1.0 and self.avatar.soc < home_soc:
                    # A partial fill can cover the round trip even when the preferred
                    # target cannot fit before departure.
                    recorder = Planner._run_recorder
                    required_soc = home_soc
                    if recorder is not None and not recorder.protocol.get("home_required_charge_window"):
                        required_soc = max(home_soc, preferred_target or 0.0)
                    minutes = station.estimate_charge_minutes(self.avatar, self.avatar.soc, required_soc)
                    if minutes + step_minutes <= (departure - now).total_seconds() / 60:
                        minimum_soc = home_soc
        if minimum_soc is None:
            return False
        target_soc = max(minimum_soc, preferred_target or 0.0)
        overnight_prior = getattr(self.profile, "overnight_charge_start_weights", None)
        weights = (overnight_prior if overnight_prior and trip.origin_loc.type == "Home"
                   else self.profile.destination_charge_start_weights)
        optional_work_charge = self.avatar.soc >= minimum_soc
        if optional_work_charge:
            # At a workplace connector, replenish the typical commute's energy
            # if the battery is a full day's use below its preferred fill.
            if (getattr(self.profile, "role_type", None) != "COMMUTER" or trip.origin_loc.type != "Work"
                    or preferred_target is None or not weights):
                return False
            itinerary = getattr(self, "daily_itinerary", None) or self.schedule.trips
            normal_day_km = sum(city_map.get_route_distance(leg.origin_loc.edge_id, leg.dest_loc.edge_id)
                                for leg in itinerary)
            # Credit energy already delivered during this parking stay against its top-up budget.
            arrival_soc = (self.daily_trip_logs[-1].get("arrival_soc", self.avatar.soc)
                           if self.daily_trip_logs else self.avatar.soc)
            target_soc = arrival_soc + normal_day_km * self.driving_soc_per_km
            if target_soc >= preferred_target:
                return False
            home = itinerary[0].origin_loc
            home_station = cs_manager.destination_station(home.edge_id, self.avatar) if home.type == "Home" else None
            if (home_station is not None and self.daily_trip_logs
                    and home_station.available_power_kw(self.avatar) > 0):
                # Leave the remaining day's replenishment for the accessible home connector.
                driven_km = sum(leg["distance_km"] for leg in self.daily_trip_logs)
                target_soc = arrival_soc + min(driven_km, normal_day_km) * self.driving_soc_per_km
            if self.avatar.soc + 1e-12 >= target_soc:
                return False
            needed_min = station.estimate_charge_minutes(self.avatar, self.avatar.soc, target_soc)
            available_min = (departure - now).total_seconds() / 60
            if not math.isfinite(needed_min) or math.ceil(needed_min / step_minutes) * step_minutes > available_min:
                return False
            if CONFIG.ablation.workplace_preferred_fill and home.type == "Home" and home_station is None:
                # A driver without a home connector can reach their usual target at work
                # when the remaining parking window can accommodate the entire refill.
                preferred_min = station.estimate_charge_minutes(self.avatar, self.avatar.soc, preferred_target)
                if math.isfinite(preferred_min) and math.ceil(preferred_min / step_minutes) * step_minutes <= available_min:
                    target_soc = preferred_target
        if not station.start_for_trip(
                self.avatar, now, departure, target_soc, step_minutes,
                hourly_weights=weights,
                prefer_low_tariff=self.profile.price_trait == "SENSITIVE",
                price_sensitivity=self.profile.price_sensitivity,
                minimum_soc=None if optional_work_charge else minimum_soc,
                dwell_target_soc=preferred_target if optional_work_charge and CONFIG.ablation.workplace_dwell_fill else None):
            return False
        self._record_scheduled_destination_charge(now)
        if optional_work_charge:
            self.execution_stats["optional_workplace_sessions"] += 1
            if self.avatar.requested_charge_soc > target_soc:
                self.execution_stats["optional_workplace_dwell_extensions"] += 1
        return True

    def _public_parking_windows(self, now, cs_manager, road):
        trips = self.schedule.trips
        if not trips:
            return []
        first, last = trips[0], trips[-1]
        home = first.origin_loc
        home_station = cs_manager.destination_station(home.edge_id, self.avatar)
        shared_home = getattr(getattr(self, "profile", None), "shared_home_charging", False)
        if home_station is not None and not shared_home:
            return []
        home_available = home_station is not None and home_station.available_power_kw(self.avatar) > 0
        distance = road.route_length_km
        recurring = self.daily_itinerary or trips
        first_stop = recurring[0].dest_loc.edge_id
        next_km = distance(home.edge_id, first_stop) + cs_manager.recharge_distance_km(first_stop, self.avatar, distance)
        if self.current_trip_idx == 0:
            if not home_available and self.current_location == home.edge_id and now < first.depart_time:
                return [ParkingWindow(home, now, first.depart_time, self.avatar.soc, next_km)]
            return []
        if last.dest_loc.edge_id != home.edge_id:
            return []
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        if self.current_trip_idx == len(trips):
            if not home_available and self.current_location == home.edge_id:
                if getattr(getattr(self, "profile", None), "role_type", None) == "GIG_WORKER":
                    next_departure = first.depart_time + timedelta(days=1)
                    next_km = distance_to_recharge_opportunity(
                        self.avatar, self.schedule.recharge_cycle, recurring, cs_manager, road,
                        CONFIG.simulation.step_minutes,
                    )
                    return [ParkingWindow(home, now, next_departure, self.avatar.soc, next_km, midnight)]
                return [ParkingWindow(home, now, midnight, self.avatar.soc, next_km)]
            return []
        if self.current_trip_idx != len(trips) - 1 or self.current_location != last.origin_loc.edge_id:
            return []
        to_home = distance(self.current_location, home.edge_id)
        arrival_seconds = road.route_time_seconds(self.current_location, home.edge_id)
        arrival = (max(now, last.depart_time) + timedelta(seconds=arrival_seconds)
                   if math.isfinite(arrival_seconds) else last.latest_arrival_time)
        windows = []
        if not home_available:
            windows.append(ParkingWindow(home, arrival, midnight,
                                         self.avatar.soc - to_home * self.driving_soc_per_km, next_km))
        if cs_manager.destination_station(self.current_location, self.avatar) is None:
            # The next charging opportunity is at home when its connector has power.
            until_charge = to_home if home_available else to_home + next_km
            windows.append(ParkingWindow(last.origin_loc, now, last.depart_time, self.avatar.soc, until_charge,
                                         distance_to_slow_charge_km=to_home if home_available else None))
        return windows

    async def _use_public_parking_recharge(self, now, step_minutes, cs_manager, road, city_map, logger):
        return_trip = getattr(self, "public_recharge_return", None)
        if return_trip is not None:
            if self.state == "CHARGING":
                station = cs_manager.get_station(self.avatar.entry_station_id)
                if station is not None:
                    back_s = road.route_time_seconds(station.edge_id, return_trip.dest_loc.edge_id)
                    target = self.avatar.requested_charge_soc
                    ready = target is not None and self.avatar.soc + 1e-12 >= target
                    cutoff = now + timedelta(seconds=back_s, minutes=step_minutes) >= return_trip.latest_arrival_time
                    if ready or cutoff:
                        await self._execute_departure_async(station, road, cs_manager, now, city_map,
                                                            logger=logger, source="SYS1_PARKING_RECHARGE")
            elif self.state == "IDLE":
                # Rejected admission still leaves a real return leg to the parking location.
                target = return_trip.dest_loc.edge_id
                if self.current_location == target:
                    self.on_arrive_at_destination(now)
                elif self.guarded_execution and not self._has_survival_energy(return_trip, self.current_location, city_map):
                    self.trip_block_reason = "insufficient_trip_energy"
                elif road.add_vehicle_to_sumo(self.id, self.current_location, target):
                    self.state = "DRIVING"
            return True

        weights = getattr(self.profile, "public_charge_start_weights", None)
        cycle = getattr(self.schedule, "recharge_cycle", None)
        if self.state != "IDLE" or not weights or cycle is None:
            return False
        deferred_index = getattr(self, "deferred_recharge_trip_index", None)
        if deferred_index is not None and self.current_trip_idx < deferred_index:
            return False
        if (self.profile.role_type == "GIG_WORKER" and self.current_trip_idx < len(self.schedule.trips)
                and self.current_trip_idx != deferred_index):
            return False
        key = now.date(), self.current_trip_idx, self.current_location
        plan = self.public_recharge_plan
        if self.public_recharge_check != key:
            self.public_recharge_check = key
            if deferred_index is None and not (plan and plan.location.edge_id == self.current_location and now <= plan.dispatch_at):
                windows = self._public_parking_windows(now, cs_manager, road)
                plan = choose_parking_recharge(self.avatar, cycle, windows, cs_manager, road, weights,
                                               seed=CONFIG.generation.agents_seed, step_minutes=step_minutes)
                self.public_recharge_plan = plan
        if plan is None or plan.location.edge_id != self.current_location or now < plan.dispatch_at:
            return False
        self.public_recharge_plan = None
        self.deferred_recharge_trip_index = None
        station = cs_manager.get_station(plan.station_id)
        if station is None:
            return False
        out = road.route_length_km(self.current_location, station.edge_id)
        back = road.route_length_km(station.edge_id, self.current_location)
        back_to_charge = cs_manager.recharge_distance_km(self.current_location, self.avatar, road.route_length_km)
        reserve = CONFIG.agent.survival_buffer
        if (not can_reach_station(self.avatar.soc, out, self.driving_soc_per_km, reserve)
                or not can_reach_station(plan.target_soc, back + back_to_charge, self.driving_soc_per_km, reserve)):
            return False
        wait = station.estimated_wait_minutes(now)
        if wait is None:
            return False
        arrival_soc = self.avatar.soc - out * self.driving_soc_per_km
        if arrival_soc >= plan.target_soc:
            return False
        seconds = road.route_time_seconds(self.current_location, station.edge_id) + road.route_time_seconds(station.edge_id, self.current_location)
        minutes = wait + station.estimate_charge_minutes(self.avatar, arrival_soc, plan.target_soc) + 2 * step_minutes
        if not math.isfinite(seconds + minutes) or now + timedelta(seconds=seconds, minutes=minutes) > plan.return_by:
            return False
        self.public_recharge_return = Trip(
            trip_id=f"{self.id}_parking_recharge", origin_loc=plan.location.model_copy(update={"edge_id": station.edge_id}),
            dest_loc=plan.location, depart_time=now, latest_arrival_time=plan.return_by, distance_km=back)
        self.avatar.requested_charge_soc = plan.target_soc
        await self._execute_transition(
            {"source": "SYS1_RULE", "action": "FIND_CHARGER", "next_state": "DRIVING_TO_CHARGE",
             "new_mental_state": "ALERT", "target_id": station.id, "reason": "Optional recharge within parking window"},
            {"time": now, "cs": cs_manager, "sumo": road, "map": city_map, "log": logger})
        if self.state not in ("DRIVING_TO_CHARGE", "CHARGING"):
            self.public_recharge_return = None
            self.avatar.requested_charge_soc = None
            return False
        self.execution_stats["parking_recharge_dispatches"] += 1
        if deferred_index is not None:
            self.execution_stats["deferred_recharge_dispatches"] += 1
        return True

    def _strand(self, current_time):
        road = getattr(self, "road", None)
        if road:
            if self.id in road.active_ids() or self.id in road.pending_trip_ids():
                road.remove_vehicle_from_sumo(self.id, stranded=True)
        elif self.id in active_vehicle_ids() or self.id in pending_vehicle_ids():
            traci.vehicle.remove(self.id, reason=traci.constants.REMOVE_VAPORIZED)
        self.memory.add_episode(
            trigger="Battery depleted", mental_state=self.current_mental_state,
            decision="Stop vehicle", outcome="No energy for road travel.", evaluation="FAILURE",
            current_time=current_time,
        )
        self.state = "STRANDED"
        self.target_station_id = None
        self.pending_decision_context = None
        self._fast_charge_intent = None
        self.execution_stats["stranded_agents"] += 1
        print(f"🪫 {current_time:%H:%M} | {self.id} 电量耗尽，结束当日车辆行驶。")

    def _remaining_route_km(self, end_edge, fallback):
        road = getattr(self, "road", None)
        if self.id not in (road.active_ids() if road else active_vehicle_ids()):
            return fallback
        try:
            if road:
                km = road.remaining_distance_km(self.id, end_edge, at_edge_end=not self.metered_driving)
                return km if math.isfinite(km) and km >= 0 else fallback
            anchor = CONFIG.vehicle.length_m if self.metered_driving else traci.lane.getLength(f"{end_edge}_0")
            distance = traci.vehicle.getDrivingDistance(self.id, end_edge, anchor)
        except traci.exceptions.TraCIException:
            return fallback
        return distance / 1000.0 if math.isfinite(distance) and distance >= 0 else fallback

    @staticmethod
    def _station_departure_deadline(trip, station_edge, sumo):
        if sumo is None:
            return None
        travel = sumo.route_time_seconds(station_edge, trip.dest_loc.edge_id)
        return trip.latest_arrival_time - timedelta(seconds=travel) if math.isfinite(travel) else None

    def _active_trip(self) -> Trip | None:
        detour_return = getattr(self, "public_recharge_return", None)
        if detour_return is not None:
            return detour_return
        trips = self.schedule.trips
        return trips[self.current_trip_idx] if self.current_trip_idx < len(trips) else None

    def _schedule_offset_minutes(self, trip, current_time):
        reference = trip.depart_time
        if getattr(self, "_physical_stations", None) is not None:
            if self.state in ("DRIVING", "DRIVING_TO_CHARGE"):
                reference = trip.latest_arrival_time
            elif self.state == "CHARGING":
                reference = self._station_departure_deadline(
                    trip, self.current_location, getattr(self, "_physical_sumo", None)) or trip.latest_arrival_time
        return int((current_time - reference).total_seconds() / 60)

    def _scheduled_workplace_refill(self, now, trip, station, step_minutes):
        """At the first powered interval, offer another fill within the same parking stay."""
        first_interval = now - timedelta(minutes=step_minutes)
        release = self.avatar.expected_disconnect_at
        target = self.avatar.requested_charge_soc
        if (station.station_type != "SCS" or trip is None or trip.origin_loc.type != "Work"
                or release is None or not now < release <= trip.depart_time
                or self.avatar.first_power_time != first_interval or target is None):
            return None
        preferred = self.profile.destination_charge_target_soc
        if preferred is None or preferred <= target:
            return None
        minutes = (release - now).total_seconds() / 60
        available_minutes = math.floor(minutes / step_minutes) * step_minutes
        reachable = station.estimate_reachable_soc(self.avatar, preferred, available_minutes)
        return reachable if reachable > max(target, self.avatar.soc) + 1e-12 else None

    def _charging_conditions(self, now, trip, cs_manager, sumo):
        station = cs_manager.get_station(self.avatar.entry_station_id)
        if station is None:
            return None
        tariff = station.get_price(now.hour * 3600 + now.minute * 60 + now.second)
        waiting = self.avatar.status == "Waiting"
        unavailable = station.available_power_kw(self.avatar) <= 0
        deadline_conflict = False
        target = self.avatar.requested_charge_soc
        if trip is not None and sumo is not None and not (waiting or unavailable):
            departure = self._station_departure_deadline(trip, station.edge_id, sumo)
            planned_disconnect = self.avatar.expected_disconnect_at
            if planned_disconnect is not None and departure is not None:
                # The routine parking plan can intentionally finish below the preferred fill.
                # A conflict means it can no longer supply energy for the scheduled departure.
                target = cs_manager.trip_required_soc(
                    self.avatar, station.edge_id, trip.dest_loc.edge_id, sumo.route_length_km)
                departure = min(departure, planned_disconnect)
            if departure is not None and target is not None and target > self.avatar.soc:
                minutes = station.estimate_charge_minutes(self.avatar, self.avatar.soc, target)
                deadline_conflict = minutes * 60 > (departure - now).total_seconds()
        return station.id, tariff, waiting, unavailable, deadline_conflict

    def _sense_triggers(self, current_time: datetime.datetime, cs_manager: CSManager) -> Dict[str, Any]:
        """
        [感知层] 扫描 System 1 信号，构建决策上下文。
        这里汇总了所有"可能触发思考"的条件。
        """
        
        triggers = {
            "current_time": current_time,
            "is_late": False,
            "lateness_min": 0,
            "urgency": "NONE",
            "has_news": False,
            "trip": None,
            "dest_has_scs": False,
            "remaining_dist": 0.0
        }

        # 1. 检查行程与迟到 (Schedule Scan)
        trip = self._active_trip()
        if trip is not None:
            triggers["trip"] = trip
            
            # 计算时间差（单位：分钟）
            # 正值表示已迟到，负值表示距离出发还有多久
            time_diff_min = self._schedule_offset_minutes(trip, current_time)
            triggers["lateness_min"] = time_diff_min
            
            if time_diff_min > 0:
                # 情况：已超过预定出发时间
                triggers["is_late"] = True
            else:
                # 情况：还没到时间，或者正好准点
                triggers["is_late"] = False
            
        # 2. ★★★ 新增：End-of-Day 回家逻辑 (System 1 补全) ★★★
        elif not self.metered_driving:
            # 行程表跑完了，检查物理位置
            # 注意：我们需要判断"当前位置"是不是"Home"
            # 这需要 CityMap 的支持，或者我们简单的判断：
            # 如果当前位置的 Edge ID 不在 Home Edge 列表里（这里需要一点 trick）
            
            # 简化方案：检查当前是不是 IDLE 且不在家
            # 我们可以假设 Schedule 的第一站起点就是家 (Standard Assumption)
            home_edge = self.schedule.trips[0].origin_loc.edge_id if self.schedule.trips else None
            
            if home_edge and self.current_location != home_edge and self.state == "IDLE":
                # 触发回家逻辑
                from src.env.map import Trip, Location # 需要导入
                
                # 构造一个虚拟的回家 Trip
                dummy_trip = Trip(
                    trip_id=f"{self.id}_return_home",
                    origin_loc=Location(id="Current", type="Other", x=0, y=0, edge_id=self.current_location, taz_id=""),
                    dest_loc=Location(id="Home", type="Home", x=0, y=0, edge_id=home_edge, taz_id=""),
                    depart_time=current_time, # 立即出发
                    latest_arrival_time = current_time + datetime.timedelta(minutes=30),
                    distance_km=5.0 # 估算值
                )
                
                triggers["trip"] = dummy_trip
                triggers["is_late"] = True # 标记为"迟到"，迫使 System 1 立即放行
                triggers["is_end_of_day_return"] = True
                print(f"🏠 {self.id} 检测到流浪在外，自动生成回家行程: {self.current_location}-> {home_edge}")

        # 2. 计算空间关系 (Spatial Scan)
        # 确定目的地是否有桩 (影响 System 1 阈值)
        # 以及计算剩余距离 (用于物理消耗估算)
        if self.state == "DRIVING":
            if triggers["trip"]:
                destination = triggers["trip"].dest_loc.edge_id
                distance = triggers["trip"].distance_km
                if self.use_remaining_route:
                    distance = self._remaining_route_km(destination, distance)
                triggers["remaining_dist"] = distance
                dest_station = self._destination_scs(cs_manager, destination)
                if dest_station and dest_station.station_type == "SCS":
                    triggers["dest_has_scs"] = True

        elif self.state == "DRIVING_TO_CHARGE" and self.use_remaining_route:
            station = cs_manager.get_station(self.target_station_id)
            if station:
                triggers["remaining_dist"] = self._remaining_route_km(station.edge_id, 0.0)
        
        elif self.state in ["IDLE", "CHARGING"]:
            # 在家/在站，距离即为行程全程
            if triggers["trip"]:
                trip = triggers["trip"]
                sumo = getattr(self, "_physical_sumo", None)
                triggers["remaining_dist"] = (sumo.route_length_km(self.current_location, trip.dest_loc.edge_id)
                                              if sumo is not None else trip.distance_km)
            
            # 检查当前位置是否有桩 (如果是 IDLE，这决定了能不能原地充)
            # 注意：这里的逻辑是"目的地有桩"，对于 IDLE 来说，
            # 如果下一站去公司，那我们关心的是公司有没有桩
            if triggers["trip"]:
                dest_station = self._destination_scs(cs_manager, triggers["trip"].dest_loc.edge_id)
                if dest_station and dest_station.station_type == "SCS":
                    triggers["dest_has_scs"] = True

        # 3. 计算物理紧迫性 (Urgency Scan)
        # 复用现有的 System 1 逻辑
        triggers["urgency"] = self._determine_charging_need(
            triggers["remaining_dist"], 
            triggers["dest_has_scs"]
        )
        trip = triggers["trip"]
        sumo = getattr(self, "_physical_sumo", None)
        if sumo is not None and trip is not None and self.state in ("IDLE", "DRIVING"):
            destination = trip.dest_loc.edge_id
            if self.state == "IDLE":
                needed = cs_manager.trip_required_soc(
                    self.avatar, self.current_location, destination, sumo.route_length_km)
            else:
                onward = cs_manager.recharge_distance_km(destination, self.avatar, sumo.route_length_km)
                # The departure reserve absorbs modest changes in the actual route.
                needed = (triggers["remaining_dist"] + onward) * self.driving_soc_per_km
            triggers["required_recovery_soc"] = needed
            triggers["recharge_needed"] = self.avatar.soc + 1e-12 < needed
            cycle = getattr(self.schedule, "recharge_cycle", None)
            if self.state == "DRIVING" and cycle is not None and CONFIG.ablation.event_physical_protocol:
                comfort_soc = self._calculate_dynamic_thresholds(triggers["remaining_dist"])["comfort_soc"]
                buffer_soc = max(needed + cycle.reserve_soc, comfort_soc)
                triggers["preferred_recovery_soc"] = buffer_soc
                triggers["below_operating_reserve"] = self.avatar.soc + 1e-12 < buffer_soc
                triggers["urgency"] = "DECISION_NEEDED" if triggers["below_operating_reserve"] else "NONE"
            if triggers["recharge_needed"]:
                triggers["urgency"] = "CRITICAL"
        # 同步缓存，供外部/日志使用
        self.latest_urgency = triggers["urgency"]

        # 4. 检查新闻 (Event Scan)
        triggers["has_news"] = len(self.get_unread_high_priority_news()) > 0

        return triggers
    
    def _check_filter_logic(self, triggers: Dict[str, Any]) -> bool:
        """
        [过滤器核心 - 最终强化版] 
        决定是否唤醒 System 2 (LLM)。
        必须严格执行：生存 > 睡眠/专注 > 迟到 > 普通需求。
        """
        # 0. 基础锁
        if self.is_thinking: return False

        # ==========================================
        # ★ [消融 A] 事件触发型 Baseline: 剥离认知状态机制 ★
        # ==========================================
        # 只保留"事件触发 + LLM 决策"，去掉 COMMITTED/LIGHT_SLEEP/DEEP_FOCUS 护盾、
        # 贪睡闹钟、优先级矩阵与深夜宵禁。注意/精神状态不再拦截任何触发。
        if self.bypasses_cognitive_filter:
            return (triggers["urgency"] != "NONE" or triggers["has_news"] or triggers["is_late"])

        urgency = triggers["urgency"]
        has_news = triggers["has_news"]
        is_late = triggers["is_late"]
        current_time = triggers["current_time"]
        foundation = getattr(self, "_physical_stations", None) is not None

        # ==========================================
        # ★★★ 新增：深夜宵禁 (Hard Curfew) ★★★
        # ==========================================
        # 逻辑：0点到6点之间，除了生存危机，一律强制休眠
        # 这模拟了人类的生物钟，也节省了大量算力
        hour = current_time.hour
        if not foundation and CONFIG.agent.curfew_start_hour <= hour < CONFIG.agent.curfew_end_hour:
            # 只有 P0 (生存危机) 可以打破宵禁
            if triggers["urgency"] == "CRITICAL" or triggers["has_news"]:
                return True
            
            # 其他情况 (包括迟到、普通需求、惯性) 全部拦截
            return False

        # 迟到危机检测 (仅针对充电状态)
        is_charging_late = (self.state == "CHARGING" and is_late)
        if foundation:
            is_charging_late = is_charging_late and triggers.get("lateness_min", 0) >= CONFIG.agent.slight_late_min

        # ==========================================
        # 优先级矩阵 (Priority Matrix)
        # ==========================================
        
        # ★ Priority 0: 生存与突发 (最高级) ★
        # 逻辑修复：虽然 CRITICAL 很紧急，但如果我已经在充电解决它了，并且我说了要睡一会，那就别叫我。
        if has_news:
            return True # 新闻总是最高优先级
            
        if urgency == "CRITICAL":
            # --- [修复开始] ---
            # 特例：正在抢救中 (Charging) + 已挂起 (Light Sleep) + 闹钟没响
            if not foundation and self.state == "CHARGING" and self.current_mental_state == "LIGHT_SLEEP":
                if self.next_wake_up_time and current_time < self.next_wake_up_time:
                    # 此时虽然物理上 CRITICAL，但心理上已经安排好了，强制抑制
                    return False
            # --- [修复结束] ---
            
            # 其他情况（如在路上 CRITICAL，或者充电时处于 ALERT 状态），必须唤醒
            return True

        # ★ Priority 1: 专注护盾 (Committed Shield) ★
        # 如果处于 COMMITTED (赶路/强制发车后)，屏蔽一切非致命干扰。
        # 包括迟到提醒(已知)、低电量(已知)。
        if self.current_mental_state in ("COMMITTED", "DEEP_FOCUS"):
            return False 

        # ★ Priority 2: 贪睡护盾 (Snooze Shield) ★
        # 如果处于 LIGHT_SLEEP (WAIT/KEEP后)，必须等到闹钟响。
        if self.current_mental_state == "LIGHT_SLEEP":
            if self.next_wake_up_time:
                if current_time >= self.next_wake_up_time:
                    # 闹钟响了 -> 唤醒
                    # 顺便重置状态为 ALERT，防止下一帧死循环
                    self.current_mental_state = "ALERT" 
                    self.next_wake_up_time = None
                    return True
                else:
                    # 没响 -> 继续睡
                    return False
            else:
                # 异常状态：说是睡觉但没定闹钟 -> 强制唤醒重置
                if foundation:
                    self.current_mental_state = "ALERT"
                return True

        # ★ Priority 4: 迟到唤醒 (Lateness Alarm) ★
        # 只有在清醒状态 (ALERT) 下，迟到才会触发思考。
        if is_charging_late:
            return True

        # ★ Priority 5: 惯性保护 (Inertia) ★
        # 正在去充电的路上，只要没死(P0)，就别换来换去。
        if self.state == "DRIVING_TO_CHARGE":
            return False

        # ★ Priority 6: 普通需求触发 ★
        # 只有在 ALERT 状态下，且有 Need 时才触发。
        if urgency != "NONE":
            return True

        # 默认不思考
        return False
    

    async def update_state_machine(self, current_time: datetime.datetime, 
                                   dt_minutes: int, 
                                   cs_manager: CSManager, 
                                   grid_manager: Any,
                                   sumo_manager: SumoManager, 
                                   city_map: CityMap,
                                   semaphore: asyncio.Semaphore,
                                   logger=None):
        """
        [主控入口] 唯一的状态更新入口。
        替代分散的 update_physics 和 think_async。
        """
        # 1. 物理环境同步 (代谢层)
        # 无论处于何种状态，物理耗电和时间流逝是永恒的
        mode = self.baseline_mode
        continuous = mode == "continuous_llm"
        if self.state in ("STRANDED", "INCOMPLETE"):
            if continuous:
                await self._poll_stranded(current_time, semaphore)
            return
        self._current_sim_time = current_time
        self._update_physics_consumption(dt_minutes, sumo_manager) 
        physical_protocol = getattr(cs_manager, "physical_protocol", False)
        detour_return = getattr(self, "public_recharge_return", None)
        if physical_protocol and not continuous and detour_return is None:
            handled = await self._use_destination_charging(
                current_time, dt_minutes, cs_manager, sumo_manager, city_map, logger)
            if handled and (self.state != "CHARGING" or mode not in ("full", "event_llm", "mnl")):
                return
        if self.guarded_execution and self.avatar.soc <= 0 and self.state != "CHARGING":
            station = cs_manager.find_station_on_edge(self.current_location) if self.state == "IDLE" else None
            if station is not None and getattr(cs_manager, "physical_protocol", False) and not station.allows(self.avatar):
                station = None
            if station is None:
                self._strand(current_time)
            elif not self.metered_driving:
                self.on_arrive_at_charging_station(station.id, cs_manager, city_map, current_time)
            if not continuous and (station is None or not self.metered_driving):
                return
            if self.state == "STRANDED":
                await self._poll_stranded(current_time, semaphore)
                return
        
        # 2. 上下文准备 (Context Preparation)
        # 统一收集所有可能用到的工具和数据，打包传给 Handler
        ctx = {
            "time": current_time,
            "dt": dt_minutes,
            "cs": cs_manager,
            "grid": grid_manager,
            "sumo": sumo_manager,
            "map": city_map,
            "sem": semaphore,
            "log": logger,
            "continuous": continuous,
            "physical_rule": mode == "pure_rule" and physical_protocol,
        }
        uses_event_gate = mode in ("full", "event_llm") or (mode == "mnl" and physical_protocol)
        if CONFIG.ablation.paper_event_gate and uses_event_gate:
            triggers = self._sense_triggers(current_time, cs_manager)
            road = getattr(self, "road", None)
            trip = triggers["trip"]
            deferred_index = getattr(self, "deferred_recharge_trip_index", None)
            if deferred_index is not None:
                plan = self.public_recharge_plan
                if (plan is None or current_time >= plan.return_by or self.current_trip_idx > deferred_index
                        or triggers.get("recharge_needed") or triggers["has_news"]):
                    self.public_recharge_plan = None
                    self.deferred_recharge_trip_index = None
                    self.execution_stats["deferred_recharge_reopened"] += 1
                elif self.state == "IDLE":
                    triggers["deferred_recharge_active"] = True
            if (CONFIG.ablation.event_physical_protocol and self.state == "CHARGING"
                    and getattr(self, "_physical_stations", None) is not None):
                conditions = self._charging_conditions(current_time, trip, cs_manager, sumo_manager)
                if conditions is not None:
                    triggers["charging_conditions"] = conditions
                    station = cs_manager.get_station(conditions[0])
                    if (conditions[-1] and trip is not None and station.station_type == "FCS"
                            and self._has_survival_energy(trip, station.edge_id, city_map)):
                        triggers["deadline_departure_feasible"] = True
                    if self.avatar.expected_disconnect_at is not None:
                        triggers["scheduled_tariff_multiplier"] = station.tariff_multiplier
                        if mode == "full":
                            offer = self._scheduled_workplace_refill(current_time, trip, station, dt_minutes)
                            if offer is not None:
                                triggers["parking_refill_offer"] = offer
            if (CONFIG.ablation.event_physical_protocol and self.state == "IDLE"
                    and getattr(self, "_physical_stations", None) is not None
                    and trip is not None and current_time < trip.depart_time
                    and not triggers.get("deferred_recharge_active")):
                station_id = self._routine_rule_charge_station(trip, current_time, cs_manager, sumo_manager)
                if station_id is not None:
                    triggers["scheduled_recharge_station"] = station_id
                    if triggers["urgency"] == "NONE":
                        triggers["urgency"] = "DECISION_NEEDED"
            if (CONFIG.ablation.event_physical_protocol and self.state in ("DRIVING", "DRIVING_TO_CHARGE")
                    and self.id in (road.active_ids() if road else active_vehicle_ids())):
                try:
                    time_loss = road.vehicle_delay_seconds(self.id) if road else traci.vehicle.getTimeLoss(self.id)
                    if time_loss >= 0:
                        triggers["traffic_time_loss_s"] = time_loss
                except (traci.exceptions.TraCIException, KeyError):
                    pass
            ctx["triggers"] = triggers
            ctx["decision_edge"] = decision_edge(self, triggers, grid_manager, CONFIG)
        if (physical_protocol and not continuous and (detour_return is not None or (
                self.state == "IDLE" and getattr(self.profile, "public_charge_start_weights", None)))):
            if uses_event_gate and "triggers" not in ctx:
                ctx["triggers"] = self._sense_triggers(current_time, cs_manager)
            if (not self._priority_override(ctx, ctx.get("triggers", {}))
                    and await self._use_public_parking_recharge(
                        current_time, dt_minutes, cs_manager, sumo_manager, city_map, logger)):
                return
        if ctx.get("decision_edge") and Planner._run_recorder:
            Planner._run_recorder.count_operation(Planner._current_day, "decision_edges")
        event_bypasses_reflexes = ("decision_edge" in ctx and mode == "event_llm"
                                   and not CONFIG.ablation.event_physical_protocol)
        ctx["bypass_reflexes"] = continuous or event_bypasses_reflexes

        # 3. 状态分发 (State Dispatch)
        # 根据当前物理状态，路由到对应的逻辑管道
        transition = None
        
        if self.state == "IDLE":
            transition = await self._handle_state_idle(ctx)
            
        elif self.state == "DRIVING":
            transition = await self._handle_state_driving(ctx)
            
        elif self.state == "DRIVING_TO_CHARGE":
            transition = await self._handle_state_driving_to_charge(ctx)
            
        elif self.state == "CHARGING":
            transition = await self._handle_state_charging(ctx)
            
        else:
            self.feedback_buffer = f"Unknown physical state: {self.state}"
            self.state = "INCOMPLETE"
            self.execution_stats["invalid_physical_states"] += 1
            return

        # 4. 统一执行与日志 (Execution & Logging)
        # 所有的状态变更和物理动作都在这里原子化执行
        if ctx.get("decision_edge") and not ctx.get("decision_policy_evaluated") and Planner._run_recorder:
            Planner._run_recorder.count_operation(Planner._current_day, "edge_preempted_by_rule")
        if mode == "pure_rule" and transition.get("source") == "SYS2_COGNITION":
            transition["source"] = "SYS1_RULE"
        await self._execute_transition(transition, ctx)
        if getattr(self, "_physical_stations", None) is not None and self.current_mental_state != "LIGHT_SLEEP":
            self.next_wake_up_time = None

    async def _poll_stranded(self, current_time, semaphore):
        observation = EnvironmentObservation(current_time=current_time, soc=self.avatar.soc,
                                             location=self.current_location)
        async with semaphore:
            await self.planner._execute_llm_call(
                "The vehicle is immobilized after battery depletion.",
                '[Task] Decision in IDLE state. Reply with JSON including decision STAY_AND_WAIT, '
                'mental_state DEEP_FOCUS, thought_process, and reasoning_summary.',
                ["STAY_AND_WAIT"], observation,
            )

    def _decision_due(self, ctx, triggers, fallback=None):
        if ctx.get("continuous"):
            return True
        if ctx.get("physical_rule") and not CONFIG.ablation.rule_proactive_charging:
            trip = triggers["trip"]
            due = trip is not None and ctx["time"] >= trip.depart_time
            if self.state == "IDLE":
                return due
            if self.state == "CHARGING":
                return due and self.avatar.status == "Charging"
            if self.state == "DRIVING" and "recharge_needed" in triggers:
                return triggers["recharge_needed"]
            reserve = 0.0 if self.state == "DRIVING_TO_CHARGE" else CONFIG.agent.survival_buffer
            needed = triggers["remaining_dist"] * self.driving_soc_per_km + reserve
            return self.avatar.soc + 1e-12 < needed
        if "decision_edge" in ctx:
            if not ctx["decision_edge"]:
                return False
            ctx["decision_policy_evaluated"] = True
            if self.baseline_mode in ("event_llm", "mnl"):
                return True
        cognitive_state = self.current_mental_state
        due = self._check_filter_logic(triggers) if fallback is None else fallback
        if "decision_edge" in ctx and not due and Planner._run_recorder:
            recorder = Planner._run_recorder
            day = Planner._current_day
            recorder.count_operation(day, "edge_suppressed_by_filter")
            recorder.count_operation(day, f"edge_suppressed_in_{str(cognitive_state).lower()}")
        return due

    def _priority_override(self, ctx, triggers):
        return (getattr(self, "_physical_stations", None) is not None
                and self.baseline_mode in ("full", "event_llm", "mnl")
                and ctx.get("decision_edge", True)
                and (triggers.get("urgency") == "CRITICAL" or triggers.get("has_news", False)))

    def _non_llm_decision(self, state, triggers, obs, *, physically_ready: bool = False):
        if self.baseline_mode == "mnl":
            return self._mnl_conventional_decision(state, triggers, obs)
        ready = physically_ready or (
            state == "CHARGING" and triggers["trip"] is not None and self.is_ready_to_depart(triggers["trip"])[0]
        )
        return rule_action(state, triggers["urgency"], obs, CONFIG, triggers["is_late"],
                           ready, bool(self.feedback_buffer), driving_soc_per_km=self.driving_soc_per_km)

    # ==========================================
    # 辅助方法: 物理代谢
    # ==========================================
    def _update_physics_consumption(self, dt_minutes: int, sumo_manager: SumoManager):
        """
        [科研级物理代谢] 基于 SUMO 实测数据的能耗计算。
        """
        # 1. 基础代谢 (空调、车机等) - 无论动不动都消耗
        # 假设基础功率 0.5kW，电池 75kWh -> 每分钟消耗 0.5/60 kWh
        # SoC 消耗 = (0.5/60) / 75 ≈ 0.0001 (每分钟万分之一)
        road = getattr(self, "road", None)
        base_consumption = 0.0 if self.metered_driving else CONFIG.agent.base_consumption_per_min * dt_minutes
        
        drive_consumption = 0.0
        
        # 2. 动能代谢 (仅在车辆受控且在路网上时计算)
        # 注意：需要判断 self.id 是否在 SUMO 的 active list 里
        # 如果车辆不在 SUMO 里（比如在虚拟排队），则不计算动能消耗
        if not self.metered_driving and self.state in ["DRIVING", "DRIVING_TO_CHARGE"]:
            try:
                # 获取上一仿真步的行驶距离 (米)
                # 注意：SUMO 的 getDistance 是获取"自仿真开始以来的总里程"
                # 所以我们需要维护一个 last_odometer 变量来计算增量
                # 或者更简单：直接用平均速度 * 时间
                
                # 方案 B：使用瞬时速度估算 (简化但有效)
                # 假设这一分钟保持当前速度
                speed_mps = road.vehicle_speed(self.id) if road else traci.vehicle.getSpeed(self.id)
                if speed_mps > 0:
                    dist_km = (speed_mps * (dt_minutes * 60)) / 1000.0
                    
                    # 动态能耗率 (kWh/100km)
                    # 简化的物理模型：低速省电，高速费电
                    # 基础: 15 kWh/100km @ 60km/h
                    # 拥堵(0-10km/h): 20 kWh/100km (频繁启停)
                    # 高速(>100km/h): 22 kWh/100km (风阻)
                    speed_kmh = speed_mps * 3.6
                    rate_kwh_100km = 15.0 # default
                    
                    if speed_kmh < 10: 
                        rate_kwh_100km = 20.0
                    elif speed_kmh > 100:
                        rate_kwh_100km = 18.0 + (speed_kmh - 100) * 0.2
                    
                    # 计算消耗 (kWh)
                    energy_kwh = dist_km * (rate_kwh_100km / 100.0)
                    
                    # 转化为 SoC 消耗
                    drive_consumption = energy_kwh / self.avatar.capacity
                    drive_consumption = drive_consumption * CONFIG.agent.drive_consumption_scale
            except Exception:
                # 车辆可能刚从 SUMO 移除或还没加入，忽略动能消耗
                pass

        # 3. 汇总更新
        total_drop = base_consumption + drive_consumption
        self.avatar.soc -= total_drop
        self.avatar.soc = max(0.0, min(1.0, self.avatar.soc))

        # ★★★ 新增：同步 XY 坐标 ★★★
        if self.state in ["DRIVING", "DRIVING_TO_CHARGE"]:
            try:
                # 获取当前坐标 (x, y)
                pos = road.vehicle_position(self.id) if road else traci.vehicle.getPosition(self.id)
                self.current_position_xy = pos
            except:
                pass
        elif self.state in ["IDLE", "CHARGING"]:
            # 如果静止，坐标通常不变，或者是上次的位置
            # 如果在站点，可以用站点坐标校准
            pass

    # ==========================================
    # 状态处理器骨架 (State Handlers Skeleton)
    # ==========================================

    def _post_return_charge_distance_km(self, destination, cs_manager, route_distance_km):
        """Allow a commuter without a home connector to plan through the next morning."""
        profile = getattr(self, "profile", None)
        if getattr(self, "public_recharge_plan", None) is not None:
            return 0.0
        trips = self.schedule.trips
        if (getattr(profile, "role_type", None) != "COMMUTER" or len(trips) < 2
                or self.current_trip_idx != len(trips) - 1
                or destination != trips[0].origin_loc.edge_id):
            return 0.0
        connector = cs_manager.destination_station(destination, self.avatar)
        if connector is not None and connector.available_power_kw(self.avatar) > 0:
            return 0.0
        recurring = getattr(self, "daily_itinerary", None) or trips
        next_stop = recurring[0].dest_loc.edge_id
        return (route_distance_km(destination, next_stop)
                + cs_manager.recharge_distance_km(next_stop, self.avatar, route_distance_km))

    def _fast_charge_target(self, station_edge, cs_manager, route_distance_km, *, arrival_soc=None):
        destinations = [trip.dest_loc.edge_id for trip in self.schedule.trips[self.current_trip_idx:]]
        target = cs_manager.planned_charge_target_soc(
            self.avatar, station_edge, destinations, route_distance_km)
        cycle = getattr(self.schedule, "recharge_cycle", None)
        if cycle and destinations:
            destination = destinations[0]
            onward_km = route_distance_km(station_edge, destination)
            next_day_km = self._post_return_charge_distance_km(destination, cs_manager, route_distance_km)
            # Keep a feasible immediate target when the next morning cannot be covered by this stop.
            if cycle.reserve_soc + (onward_km + next_day_km) * self.driving_soc_per_km <= 1.0:
                onward_km += next_day_km
            onward_soc = onward_km * self.driving_soc_per_km
            if math.isfinite(onward_soc):
                preferred_top = cycle.top_soc
                refill_kwh = getattr(cycle, "preferred_refill_kwh", None)
                gain = getattr(cycle, "refill_drawdown_gain", 0.0)
                minimum = getattr(cycle, "minimum_refill_kwh", 0.0)
                if refill_kwh is not None or gain or minimum:
                    at_station = self.avatar.soc if arrival_soc is None else arrival_soc
                    if refill_kwh is not None:
                        preferred_top = at_station + refill_kwh / self.avatar.capacity
                    else:
                        preferred_top = refill_target_soc(cycle.top_soc, at_station, cycle.refill_reference_soc, gain,
                                                          minimum / self.avatar.capacity)
                target = min(1.0, max(target or 0.0, preferred_top, cycle.reserve_soc + onward_soc))
        if self.baseline_mode == "pure_rule" and CONFIG.ablation.rule_fcs_complete:
            target = max(target or 0.0, CONFIG.station.fcs_full_soc)
        return target

    def _routine_rule_charge_station(self, trip, current_time, cs_manager, sumo):
        cycle = getattr(self.schedule, "recharge_cycle", None)
        if cycle is None or current_time >= trip.latest_arrival_time:
            return None
        origin, destination = self.current_location, trip.dest_loc.edge_id
        distance = sumo.route_length_km(origin, destination)
        if distance <= 0:
            return None
        recovery_distance = cs_manager.recharge_distance_km(destination, self.avatar, sumo.route_length_km)
        next_day_km = self._post_return_charge_distance_km(destination, cs_manager, sumo.route_length_km)
        if cycle.reserve_soc + (distance + next_day_km) * self.driving_soc_per_km <= 1.0:
            recovery_distance = max(recovery_distance, next_day_km)
        projected_soc = self.avatar.soc - (distance + recovery_distance) * self.driving_soc_per_km
        if projected_soc + 1e-12 >= cycle.reserve_soc:
            return None

        departure_in_s = (trip.depart_time - current_time).total_seconds()
        arrival_slack_s = (trip.latest_arrival_time - current_time).total_seconds()
        step_s = CONFIG.simulation.step_minutes * 60
        options = []
        for station in cs_manager.fast_stations:
            to_station = sumo.route_length_km(origin, station.edge_id)
            if not can_reach_station(self.avatar.soc, to_station, self.driving_soc_per_km, 0.0):
                continue
            to_station_s = sumo.route_time_seconds(origin, station.edge_id)
            onward_s = sumo.route_time_seconds(station.edge_id, destination)
            wait_min = station.estimated_wait_minutes(current_time)
            if to_station_s + onward_s >= arrival_slack_s or wait_min is None:
                continue
            arrival_soc = self.avatar.soc - to_station * self.driving_soc_per_km
            target = self._fast_charge_target(station.edge_id, cs_manager, sumo.route_length_km, arrival_soc=arrival_soc)
            if target is None or target <= arrival_soc:
                continue
            charge_min = station.estimate_charge_minutes(self.avatar, arrival_soc, target)
            ready_s = to_station_s + 60 * (wait_min + charge_min) + step_s
            if max(ready_s, departure_in_s) + onward_s <= arrival_slack_s:
                options.append((ready_s + onward_s, ready_s, station.id, to_station_s + 60 * wait_min, charge_min))
        if not options:
            return None
        _, ready_s, station_id, until_charge_s, charge_min = min(options)
        # Use the preceding idle window. Wait until the last controller step
        # unless an observed timing prior selects an earlier feasible start.
        if departure_in_s <= ready_s + step_s:
            return station_id
        profile = getattr(self, "profile", None)
        weights = getattr(profile, "public_charge_start_weights", None)
        if getattr(profile, "role_type", None) != "GIG_WORKER" or not weights:
            return None
        plan = getattr(self, "routine_recharge_plan", None)
        key = self.current_trip_idx, self.current_location
        if plan is None or plan[0] != key:
            dispatch = routine_recharge_departure(
                self.avatar.id, current_time, trip.depart_time, cs_manager.get_station(station_id), weights,
                until_charge_s=until_charge_s, charge_min=charge_min, ready_s=ready_s, step_s=step_s,
                price_sensitivity=profile.price_sensitivity if profile.price_trait == "SENSITIVE" else 0.0)
            plan = self.routine_recharge_plan = (key, dispatch)
        return station_id if current_time >= plan[1] else None

    async def _handle_state_idle(self, ctx) -> Dict[str, Any]:
        """
        [状态逻辑] IDLE: 静止/在途待机
        决策空间: START_TRIP, FIND_CHARGER, STAY_AND_WAIT
        """
        triggers = ctx.get("triggers") or self._sense_triggers(ctx['time'], ctx['cs'])
        # 自动回家任务
        if triggers.get('is_end_of_day_return') and not ctx.get("bypass_reflexes"):
            return {
                    "source": "SYS1_REFLEX",
                    "action": "AUTO_DEPART",
                    "next_state": "DRIVING",
                    # 如果是回家任务，意图设为 COMMITTED (以此屏蔽路上的诱惑)
                    "new_mental_state": "COMMITTED" if triggers.get('is_end_of_day_return') else "ALERT",
                    "reason": "End of Day Return" if triggers.get('is_end_of_day_return') else "Schedule Trigger",
                    "trip": triggers['trip'],
                    "target_id": None,
                    "wait_duration": None,
                    "target_soc": None,
                    "station": None,
                    "llm_data": None
                }
        # --- Path A: System 1 Reflex (规则触发) ---
        trip = triggers["trip"]
        physical_rule = ctx.get("physical_rule", False)
        foundation = getattr(self, "_physical_stations", None) is not None
        due = (trip is not None and ctx["time"] >= trip.depart_time) if foundation or physical_rule else triggers["is_late"]
        if physical_rule and due:
            triggers["is_late"] = True
        if physical_rule and trip is not None and not ctx.get("bypass_reflexes"):
            station_id = self._routine_rule_charge_station(trip, ctx["time"], ctx["cs"], ctx["sumo"])
            if station_id is not None:
                self.execution_stats["routine_recharge_dispatches"] += 1
                return {
                    "source": "SYS1_RULE", "action": "FIND_CHARGER", "next_state": "DRIVING_TO_CHARGE",
                    "new_mental_state": "ALERT", "target_id": station_id,
                    "reason": "Schedule recharge for a projected deficit at the next charging opportunity",
                }
        if due and not ctx.get("bypass_reflexes") and not self._priority_override(ctx, triggers):
            # Long dwell suppresses routine reasoning, but cannot lock a feasible scheduled trip.
            departure_after_dwell = foundation and self.current_mental_state == "DEEP_FOCUS"
            follows_recharge_plan = triggers.get("deferred_recharge_active", False)
            is_ready = (self._has_survival_energy(trip, self.current_location, ctx["map"])
                        if physical_rule or departure_after_dwell or follows_recharge_plan
                        else self.is_ready_to_depart(trip)[0])
            if foundation and not (physical_rule or departure_after_dwell or follows_recharge_plan):
                is_ready = is_ready and self._has_survival_energy(trip, self.current_location, ctx["map"])
            if is_ready:
                # 规则放行：自动发车
                return {
                    "source": "SYS1_REFLEX",
                    "action": "AUTO_DEPART",
                    "next_state": "DRIVING",
                    "new_mental_state": "COMMITTED" if follows_recharge_plan else "ALERT",
                    "reason": "Schedule Trigger (Ready)",
                    "trip": triggers['trip'],
                    "target_id": None,
                    "wait_duration": None,
                    "target_soc": None,
                    "station": None,
                    "llm_data": None
                }

        # --- Path B: System 2 Cognition (LLM 介入) ---
        if self._decision_due(ctx, triggers):
            self.is_thinking = True
            self.has_thought_this_step = True
            try:
                # 准备数据
                current_news = list(self.news_inbox)
                self.clear_inbox()
                # ==========================================
                # ★★★ 强制过滤：根据角色定死 Focus ★★★
                # ==========================================
                focus = "ALL" # 默认
                obs = self.get_observation(ctx['time'], ctx['cs'], ctx['grid'], ctx['map'], focus_type=focus, processing_level="FULL")
                later_recharge = ()
                later_description = ""
                scheduled_recharge = triggers.get("scheduled_recharge_station")
                if (scheduled_recharge and self.baseline_mode not in NON_LLM_MODES
                        and self.profile.role_type == "GIG_WORKER"):
                    later_description, later_recharge = self._describe_later_recharge(ctx, triggers)
                offered = bool(later_recharge) and self.baseline_mode == "full"
                perception_triggers = triggers
                if offered:
                    required = triggers["required_recovery_soc"]
                    reserve = self.schedule.recharge_cycle.reserve_soc
                    perception_triggers = {
                        **triggers,
                        "preferred_recovery_soc": required + max(0., reserve - CONFIG.agent.survival_buffer),
                    }
                perception = self._interpret_sensory_input(obs, perception_triggers)
                if offered:
                    perception.recharge_window_offered = True
                    perception.recharge_window_count = len(later_recharge)
                if scheduled_recharge and not offered:
                    perception.description_text += (
                        "\nThe battery would fall below its normal operating reserve before the next charging opportunity. "
                        "A reachable fast-charge stop can fit before the trip's latest arrival if started now. "
                        "Waiting until the scheduled departure can consume the time needed for that recharge."
                    )
                if later_description:
                    perception.description_text += later_description
                if foundation and trip is not None and self.baseline_mode not in NON_LLM_MODES:
                    beyond_next_trip_km = None
                    if offered and len(later_recharge) == 1:
                        onward_trips = self.schedule.trips[self.current_trip_idx + 1:later_recharge[0][0]]
                        beyond_next_trip_km = math.fsum(
                            ctx["sumo"].route_length_km(leg.origin_loc.edge_id, leg.dest_loc.edge_id)
                            for leg in onward_trips
                        )
                    perception.description_text += self._describe_charging_detours(
                        ctx["time"], trip, obs, ctx["cs"], ctx["sumo"],
                        step_minutes=ctx["dt"], parked_edge=self.current_location,
                        beyond_next_trip_km=beyond_next_trip_km, use_scheduled_tariffs=offered)
                if not physical_rule:
                    print(f"🕒 {ctx['time'].strftime('%H:%M')} |🧠 {self.id} (🔋{self.avatar.soc})(IDLE) 思考: 出发还是找桩?")
                
                # 调用 LLM (或 Baseline B: 传统 MNL 决策)
                if self.baseline_mode in NON_LLM_MODES:
                    llm_result = self._non_llm_decision("IDLE", triggers, obs)
                else:
                    async with ctx['sem']:
                        llm_result = await self.planner.plan_idle_action(obs, current_news, perception)
                
                # 解析决策
                decision = llm_result.get("decision")
                mental_state = llm_result.get("mental_state", "ALERT")
                if not physical_rule:
                    print(f"🕒 {ctx['time'].strftime('%H:%M')} |🧠 {self.id} (🔋{self.avatar.soc})(IDLE) 决定：{decision}|mental:{mental_state}")

                if decision == "START_TRIP":
                    # IDLE + START_TRIP -> 强制发车 (Survival Mode)
                    # 对应：FORCE_DEPART (System 2 强行要求发车)
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "FORCE_DEPART", 
                        "next_state": "DRIVING",
                        "new_mental_state": mental_state, # 可能是 COMMITTED
                        "reason": "Cognitive Decision: Force Start",
                        "trip": triggers['trip'],
                        "llm_data": llm_result,
                        "target_id": None, "wait_duration": None, "target_soc": None, "station": None
                    }
                
                elif decision == "FIND_CHARGER":
                    # IDLE + FIND_CHARGER -> 找桩
                    # 对应：REROUTE (去找桩)
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "FIND_CHARGER",
                        "next_state": "DRIVING_TO_CHARGE",
                        "new_mental_state": mental_state, # 可能是 ALERT
                        "reason": "Cognitive Decision: Find Charger",
                        "target_id": llm_result.get("target_station_id"),
                        "llm_data": llm_result,
                        "trip": None, "wait_duration": None, "target_soc": None, "station": None
                    }
                elif decision == "STAY_AND_WAIT":
                    wait_duration = llm_result.get("recheck_delay_min", 15)
                    accepted = accepted_parking_recharge(llm_result, later_recharge) if offered else None
                    if accepted is not None:
                        self.deferred_recharge_trip_index, self.public_recharge_plan = accepted
                        self.execution_stats["deferred_recharge_choices"] += 1
                        # The scheduled trip and charging plan supply the wake events.
                        mental_state, wait_duration = "DEEP_FOCUS", 0
                    if physical_rule and due:
                        self.trip_block_reason = "no_reachable_charging_station"
                    # IDLE + WAIT -> 继续等
                    # 对应：WAIT (继续等)
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "STAY_AND_WAIT",
                        "next_state": "IDLE",
                        "new_mental_state": mental_state, # 可能是 LIGHT_SLEEP 或 DEEP_FOCUS
                        "reason": "Cognitive Decision: Wait",
                        "wait_duration": wait_duration,
                        "llm_data": llm_result,
                        "trip": None, "target_id": None, "target_soc": None, "station": None
                    }

            finally:
                self.is_thinking = False

         # --- Path C: Inertia (默认保持) ---
        return {
            "source": "SYS1_REFLEX",
            "action": "STAY",
            "next_state": "IDLE",
            "new_mental_state": self.current_mental_state, # 保持当前的意图状态
            "reason": "Idle Inertia",
            "target_id": None, "wait_duration": None, "target_soc": None, "trip": None, "station": None, "llm_data": None
        }

    def _describe_later_recharge(self, ctx, triggers, *, current_route=None):
        minimum = triggers.get("required_recovery_soc")
        if current_route is not None:
            trip = triggers["trip"]
            access = ctx["cs"].recharge_distance_km(trip.dest_loc.edge_id, self.avatar, ctx["sumo"].route_length_km)
            minimum = (current_route[0] + access) * self.driving_soc_per_km + CONFIG.agent.survival_buffer
        if minimum is None or self.avatar.soc < minimum:
            return "", ()
        margin = (self.avatar.soc - minimum) * self.avatar.capacity
        trip_phase = "remaining trip" if current_route is not None else "immediate trip"
        direct = (f"\nThe {trip_phase} and recovery route are physically feasible. "
                  f"Battery margin above their safety requirement: {margin:.1f} kWh.")
        weights = self.profile.public_charge_start_weights
        cycle = self.schedule.recharge_cycle
        if not weights or cycle is None:
            return direct, ()
        trips = self.schedule.trips
        first = (self.daily_itinerary or trips)[0]
        if self.baseline_mode == "full":
            quotes = quote_parking_recharge_choices(
                self.avatar, cycle, trips[self.current_trip_idx:], first, self.current_location, ctx["time"],
                ctx["cs"], ctx["sumo"], weights, seed=CONFIG.generation.agents_seed, step_minutes=ctx["dt"],
                current_route=current_route,
            )
            if not quotes:
                return direct, ()
            lines = [direct, f"Preferred station arrival reserve is {cycle.reserve_soc:.1%}."]
            for index, quote in enumerate(quotes, start=1):
                plan = quote.plan
                heading = "Scheduled later charge" if len(quotes) == 1 else f"Scheduled later charge {index}"
                lines.append(
                    f"[{heading}] After {quote.trips_before_charge} planned trips, dispatch at "
                    f"{plan.dispatch_at:%H:%M} to {plan.station_id}. Arrival SoC {quote.arrival_soc:.1%}. "
                    f"First power {quote.first_power:%H:%M}. Add {quote.energy_kwh:.1f} kWh in "
                    f"{quote.minutes:.1f} min for {quote.fee:.2f} CNY ({quote.fee / quote.energy_kwh:.2f} CNY/kWh). "
                    f"Return at {quote.expected_return:%m-%d %H:%M} with {quote.return_soc:.1%} SoC, "
                    f"before the deadline of {plan.return_by:%m-%d %H:%M}."
                )
            lines.append("Quotes use the scheduled tariffs and current grid multiplier. The forecast checks each "
                         "intervening trip. Station access and return time will be rechecked before dispatch.")
            return "\n".join(lines), tuple((self.current_trip_idx + q.trips_before_charge, q.plan) for q in quotes)

        later = forecast_later_recharge(
            self.avatar, cycle, trips[self.current_trip_idx:], first, self.current_location, ctx["time"],
            ctx["cs"], ctx["sumo"], weights, seed=CONFIG.generation.agents_seed, step_minutes=ctx["dt"],
            current_route=current_route,
        )
        if later is None:
            return direct, ()
        legs, window, plan = later
        station = ctx["cs"].get_station(plan.station_id)
        approach = ctx["sumo"].route_length_km(window.location.edge_id, station.edge_id)
        entry = window.soc - approach * self.driving_soc_per_km
        energy = (plan.target_soc - entry) * self.avatar.capacity
        eta = ctx["sumo"].route_time_seconds(window.location.edge_id, station.edge_id)
        eta += 60 * station.estimated_wait_minutes(window.opens)
        start = plan.dispatch_at + timedelta(seconds=eta, minutes=ctx["dt"])
        tariff = station.get_price(start.hour * 3600 + start.minute * 60 + start.second)
        description = (
            f"{direct}\nLater feasible fast-charge window after {legs} scheduled trips. "
            f"Dispatch to {station.id} at about {plan.dispatch_at:%H:%M}. "
            f"Projected station arrival SoC is {entry:.1%}; charging can add {energy:.1f} kWh "
            f"and return the vehicle before {plan.return_by:%H:%M} at current queue and power estimates. "
            f"The scheduled tariff at the forecast start is {tariff:.2f} CNY/kWh at the current grid multiplier. "
            "A charge now protects the preferred reserve earlier. Deferring can avoid a short additional stop "
            "if you accept the forecast reserve. To defer now, choose STAY_AND_WAIT until the scheduled departure."
        )
        return description, ((self.current_trip_idx + legs, plan),)

    def _describe_charging_detours(self, now, trip, obs, stations, road, *, step_minutes, parked_edge=None,
                                   beyond_next_trip_km=None, use_scheduled_tariffs=False, direct_route_km=None):
        rate = self.driving_soc_per_km
        direct_soc = (self.avatar.soc - direct_route_km * rate
                      if direct_route_km is not None and math.isfinite(direct_route_km) else None)
        fast_estimates = []
        slow_estimates = []
        for option in obs.nearby_stations:
            is_fast = option.station_type == "FCS"
            if (option.estimated_wait_time_min is None
                    or (not is_fast and (option.station_type != "SCS" or parked_edge is not None))):
                continue
            station = stations.get_station(option.station_id)
            if station is None or not can_reach_station(self.avatar.soc, option.distance_km, self.driving_soc_per_km, 0.0):
                continue
            deadline = self._station_departure_deadline(trip, station.edge_id, road)
            if deadline is None:
                continue
            if parked_edge is None:
                approach = road.route_from_vehicle(self.id, station.edge_id)
                if approach is None:
                    continue
                approach_km = approach.length / 1000
                travel_s = approach.travelTime
            else:
                approach_km = road.route_length_km(parked_edge, station.edge_id)
                travel_s = road.route_time_seconds(parked_edge, station.edge_id)
            at_station = self.avatar.soc - approach_km * self.driving_soc_per_km
            if at_station < 0:
                continue
            target = (self._fast_charge_target(station.edge_id, stations, road.route_length_km, arrival_soc=at_station)
                      if is_fast else self._slow_detour_target(station.edge_id, trip, stations, road.route_length_km))
            if target is None or target <= at_station:
                continue
            lead_min = travel_s / 60 + option.estimated_wait_time_min + step_minutes
            window = (deadline - now).total_seconds() / 60 - lead_min
            target_min = station.estimate_charge_minutes(self.avatar, at_station, target)
            if not math.isfinite(lead_min + target_min):
                continue
            target_steps = math.ceil(target_min / step_minutes)
            earliest_leave = max((trip.depart_time - now).total_seconds() / 60,
                                 lead_min + target_steps * step_minutes)
            full_delay = max(0., earliest_leave - (deadline - now).total_seconds() / 60)
            # Windows thinner than one control interval cannot support a whole metering step.
            feasible = math.floor(max(0., window) / step_minutes) * step_minutes
            partial_soc = station.estimate_reachable_soc(self.avatar, target, feasible, from_soc=at_station)
            usable_kwh = (partial_soc - at_station) * self.avatar.capacity
            full_kwh = (target - at_station) * self.avatar.capacity
            checkpoint = ""
            partial_outcome = ""
            if beyond_next_trip_km is not None or use_scheduled_tariffs:
                partial_outcome = f" Estimated SoC after that partial refill: {partial_soc:.1%}."
                start = now + timedelta(minutes=lead_min)
                usable_cost = station.estimate_charge_cost(self.avatar, at_station, partial_soc, start)
                full_cost = station.estimate_charge_cost(self.avatar, at_station, target, start)
                tariff_basis = "under scheduled tariffs at the current grid multiplier"
                unit_cost = f" ({full_cost / full_kwh:.2f} CNY/kWh)"
            else:
                usable_cost = usable_kwh * option.price_per_kwh
                full_cost = full_kwh * option.price_per_kwh
                tariff_basis = "at the current tariff"
                unit_cost = ""
            if direct_soc is not None or beyond_next_trip_km is not None:
                onward_soc = road.route_length_km(station.edge_id, trip.dest_loc.edge_id) * rate
            if direct_soc is not None and math.isfinite(onward_soc):
                destination_soc = target - onward_soc
                net_kwh = (destination_soc - direct_soc) * self.avatar.capacity
                checkpoint = (f" Full refill changes destination SoC to {destination_soc:.1%} "
                              f"({net_kwh:+.2f} kWh versus staying on route).")
                if feasible:
                    deadline_net = (partial_soc - onward_soc - direct_soc) * self.avatar.capacity
                    partial_outcome += f" Net energy at destination for this on-time refill: {deadline_net:+.2f} kWh."
                else:
                    partial_outcome += " Earliest first power is too late to complete a charging step before departure."
            if beyond_next_trip_km is not None:
                checkpoint_soc = target - onward_soc - beyond_next_trip_km * rate
                checkpoint += (
                    f" Projected battery at the comparison parking location after the same scheduled trips "
                    f"on this refill alone: {checkpoint_soc:.1%} SoC."
                    if checkpoint_soc >= 0 else
                    " The same scheduled trips would require additional energy before the comparison location."
                )
            estimates = fast_estimates if is_fast else slow_estimates
            estimates.append(
                f"{station.id}: {lead_min:.1f} min to first power. Before latest departure, "
                f"up to {feasible} charging min can add {usable_kwh:.1f} kWh for "
                f"{usable_cost:.2f} CNY {tariff_basis}.{partial_outcome} "
                f"The {target:.1%} target takes {target_min:.1f} charging min and "
                f"{full_cost:.2f} CNY{unit_cost}, with {full_delay:.1f} min arrival delay.{checkpoint}"
            )
        description = (f"\nContinuing on the current route projects {direct_soc:.1%} SoC at the destination. "
                       "The extra energy for a detour is measured at this same destination, after driving."
                       if direct_soc is not None else "")
        if fast_estimates:
            description += "\nEstimated fast-charge detours with current queues and charger power: " + " ".join(fast_estimates)
        if slow_estimates:
            description += "\nEstimated slow-charge detours with current queues and charger power: " + " ".join(slow_estimates)
        return description

    def _slow_detour_target(self, station_edge, trip, stations, route_distance_km):
        preferred = getattr(getattr(self, "profile", None), "destination_charge_target_soc", None) or 1.0
        required = (stations.trip_required_soc(self.avatar, station_edge, trip.dest_loc.edge_id, route_distance_km)
                    if trip is not None else 0.0)
        return min(1.0, max(preferred, required))

    async def _handle_state_driving(self, ctx) -> Dict[str, Any]:
        """
        [状态逻辑] DRIVING: 在途行驶
        决策空间: KEEP_ROUTE, REROUTE_TO_CHARGER
        """
        triggers = ctx.get("triggers") or self._sense_triggers(ctx['time'], ctx['cs'])

        # --- Path B: System 2 Cognition ---在driving阶段没有Path A
        # 1. 检查过滤器
        if self._decision_due(ctx, triggers):
            self.is_thinking = True
            self.has_thought_this_step = True
            try:
                current_news = list(self.news_inbox)
                self.clear_inbox()
                
                focus = "ALL"
                obs = self.get_observation(ctx['time'], ctx['cs'], ctx['grid'], ctx['map'], focus_type=focus, processing_level="FULL")
                perception = self._interpret_sensory_input(obs, triggers)

                required = triggers.get("required_recovery_soc")
                later_recharge = ()
                if "below_operating_reserve" in triggers and required is not None and math.isfinite(required):
                    expected = (self.avatar.soc - required) * self.avatar.capacity
                    perception.description_text += (
                        f"\nAfter completing this trip and reaching an available charger, "
                        f"the battery is projected to have {expected:.1f} kWh remaining."
                    )
                    if expected > 0 and triggers["below_operating_reserve"] and not triggers["recharge_needed"]:
                        perception.description_text += (
                            " The current route is energy-feasible. The reserve warning refers to a preferred buffer."
                        )
                        trip = triggers["trip"]
                        if (self.baseline_mode == "full" and self.profile.role_type == "GIG_WORKER"
                                and trip is not None and getattr(self, "public_recharge_plan", None) is None):
                            route = ctx["sumo"].route_from_vehicle(self.id, trip.dest_loc.edge_id)
                            if route is not None:
                                remaining_km = max(triggers["remaining_dist"], route.length / 1000)
                                description, later_recharge = self._describe_later_recharge(
                                    ctx, triggers, current_route=(remaining_km, route.travelTime),
                                )
                                if later_recharge:
                                    perception.description_text += (
                                        f"\nThe battery capacity used by these estimates is {self.avatar.capacity:.1f} kWh."
                                        f"{description}"
                                    )
                                    perception.recharge_window_offered = True
                                    perception.recharge_window_count = len(later_recharge)
                    if self.baseline_mode not in NON_LLM_MODES and triggers["trip"] is not None:
                        perception.description_text += self._describe_charging_detours(
                            ctx["time"], triggers["trip"], obs, ctx["cs"], ctx["sumo"], step_minutes=ctx["dt"],
                            use_scheduled_tariffs=bool(later_recharge),
                            direct_route_km=triggers["remaining_dist"])

                if not ctx.get("physical_rule"):
                    print(f"🕒 {ctx['time'].strftime('%H:%M')} |🧠 {self.id}(🔋{self.avatar.soc}) (DRIVING) 思考: 保持还是改道?")
                
                if self.baseline_mode in NON_LLM_MODES:
                    llm_result = self._non_llm_decision("DRIVING", triggers, obs)
                else:
                    async with ctx['sem']:
                        llm_result = await self.planner.plan_driving_action(obs, current_news, perception)
                
                decision = llm_result.get("decision")
                mental_state = llm_result.get("mental_state", "ALERT")

                if not ctx.get("physical_rule"):
                    print(f"🕒 {ctx['time'].strftime('%H:%M')} |🧠 {self.id}(🔋{self.avatar.soc}) (DRIVING) 思考: 保持还是改道?(decision:{decision}|mental:{mental_state})")

                if decision == "REROUTE_TO_CHARGER":
                     return {
                        "source": "SYS2_COGNITION",
                        "action": "CHANGE_STATION",
                        "next_state": "DRIVING_TO_CHARGE",
                        "new_mental_state": mental_state,
                        "reason": "Cognitive Decision: Reroute",
                        "target_id": llm_result.get("target_station_id"),
                        "llm_data": llm_result,
                        "trip": None, "wait_duration": None, "target_soc": None, "station": None
                    }
                elif decision == "KEEP_ROUTE":
                    accepted = accepted_parking_recharge(llm_result, later_recharge)
                    if accepted is not None:
                        self.deferred_recharge_trip_index, self.public_recharge_plan = accepted
                        self.execution_stats["deferred_recharge_choices"] += 1
                        self.execution_stats["on_road_recharge_choices"] += 1
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "KEEP_DRIVING",
                        "next_state": "DRIVING",
                        "new_mental_state": mental_state, # 这里可能是 COMMITTED
                        "reason": "Cognitive Decision: Keep Route",
                        "llm_data": llm_result,
                        "trip": None, "target_id": None, "wait_duration": None, "target_soc": None, "station": None
                    }

            finally:
                self.is_thinking = False

        # 2. 默认保持
        # --- Path C: Inertia ---
        return {
            "source": "SYS1_REFLEX",
            "action": "KEEP_DRIVING",
            "next_state": "DRIVING",
            "new_mental_state": self.current_mental_state,
            "reason": "Driving Inertia",
            "trip": None, "target_id": None, "wait_duration": None, "target_soc": None, "station": None, "llm_data": None
        }

    async def _handle_state_driving_to_charge(self, ctx) -> Dict[str, Any]:
        """
        [状态逻辑] DRIVING_TO_CHARGE: 去充电路上
        决策空间: CONTINUE_TO_STATION, CHANGE_STATION, ABORT_AND_RETURN
        """
        # 1. 检查导航失败 (System Feedback)
        # 只有在有失败反馈时才触发思考 (或者收到 CRITICAL 报警)
        triggers = ctx.get("triggers") or self._sense_triggers(ctx['time'], ctx['cs'])
        should_think = None
        if getattr(self, "_physical_stations", None) is None:
            should_think = bool(self.feedback_buffer) or triggers["urgency"] == "CRITICAL"
        
        if self._decision_due(ctx, triggers, fallback=should_think):
            self.is_thinking = True
            self.has_thought_this_step = True
            try:
                current_news = list(self.news_inbox)
                self.clear_inbox()
                focus = "ALL"
                obs = self.get_observation(ctx['time'], ctx['cs'], ctx['grid'], ctx['map'], focus_type=focus, processing_level="FULL")
                perception = self._interpret_sensory_input(obs, triggers)

                print(f"🕒 {ctx['time'].strftime('%H:%M')} |🧠 {self.id}(🔋{self.avatar.soc}) (HUNTING) 思考: 导航受阻/后悔?")
                
                if self.baseline_mode in NON_LLM_MODES:
                    llm_result = self._non_llm_decision("DRIVING_TO_CHARGE", triggers, obs)
                else:
                    async with ctx['sem']:
                        llm_result = await self.planner.plan_hunting_action(obs, current_news, perception)
                
                decision = llm_result.get("decision")
                mental_state = llm_result.get("mental_state", "ALERT")

                if decision == "CHANGE_STATION":
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "CHANGE_STATION",
                        "next_state": "DRIVING_TO_CHARGE",
                        "new_mental_state": mental_state,
                        "reason": "Cognitive Decision: Retry Reroute",
                        "target_id": llm_result.get("target_station_id"),
                        "llm_data": llm_result,
                        "trip": None, "wait_duration": None, "target_soc": None, "station": None
                    }
                elif decision == "ABORT_AND_RETURN":
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "ABORT_CHARGE",
                        "next_state": "DRIVING",
                        "new_mental_state": mental_state, # 这里通常是 COMMITTED
                        "reason": "Cognitive Decision: Abort Charging",
                        "trip": triggers['trip'],
                        "llm_data": llm_result,
                        "target_id": None, "wait_duration": None, "target_soc": None, "station": None
                    }
                elif decision == "CONTINUE_TO_STATION":
                     return {
                        "source": "SYS2_COGNITION",
                        "action": "KEEP_DRIVING",
                        "next_state": "DRIVING_TO_CHARGE",
                        "new_mental_state": mental_state,
                        "reason": "Cognitive Decision: Persist",
                        "llm_data": llm_result,
                        "trip": None, "target_id": None, "wait_duration": None, "target_soc": None, "station": None
                    }
            finally:
                self.is_thinking = False

         # --- Path C: Inertia ---
        return {
            "source": "SYS1_REFLEX",
            "action": "KEEP_DRIVING",
            "next_state": "DRIVING_TO_CHARGE",
            "new_mental_state": self.current_mental_state,
            "reason": "Hunting Inertia",
            "trip": None, "target_id": None, "wait_duration": None, "target_soc": None, "station": None, "llm_data": None
        }

    async def _handle_state_charging(self, ctx) -> Dict[str, Any]:
        """
        [状态逻辑] CHARGING: 在桩补能
        决策空间: UNPLUG_AND_LEAVE, CONTINUE_CHARGING
        """
        triggers = ctx.get("triggers") or self._sense_triggers(ctx['time'], ctx['cs'])
        station = ctx['cs'].get_station(self.avatar.entry_station_id) if getattr(ctx["cs"], "physical_protocol", False) else None
        if station is None:
            station = ctx['cs'].find_station_on_edge(self.current_location)
        # 容错：如果万一找不到（比如位置数据异常），再尝试用 target_station_id 兜底
        if not station and self.target_station_id:
            station = ctx['cs'].get_station(self.target_station_id)
            
        if not station:
            if ctx.get("continuous"):
                await self._poll_stranded(ctx["time"], ctx["sem"])
            # 极端异常：既没位置也没ID，说明状态机错乱
            print(f"❌ {self.id} 在 CHARGING 状态但找不到站点句柄！强制重置为 IDLE。")
            return {
                "source": "SYSTEM_ERR",
                "action": "RESET",
                "next_state": "IDLE",
                "new_mental_state": "ALERT",
                "reason": "Lost Station Handle",
                "trip": None, "target_id": None, "wait_duration": None, "target_soc": None, "station": None, "llm_data": None
            }

        trip = triggers["trip"]
        requested = getattr(self.avatar, "requested_charge_soc", None)
        early_fast_release = (
            getattr(self, "_physical_stations", None) is not None
            and self.baseline_mode == "full" and station.station_type == "FCS"
            and trip is not None and ctx["time"] < trip.depart_time
        )
        priority_override = self._priority_override(ctx, triggers)
        if (getattr(self, "_physical_stations", None) and station.station_type == "FCS"
                and self.baseline_mode in NON_LLM_MODES and not priority_override
                and (self.avatar.status != "Charging" or
                     (requested is not None and self.avatar.soc + 1e-12 < requested))):
            completes_target = self.baseline_mode == "pure_rule" and CONFIG.ablation.rule_fcs_complete
            if trip is not None and not completes_target and ctx["time"] >= trip.depart_time:
                latest_departure = self._station_departure_deadline(trip, station.edge_id, ctx.get("sumo"))
                if (latest_departure is not None and ctx["time"] + timedelta(minutes=ctx["dt"]) > latest_departure
                        and self._has_survival_energy(trip, station.edge_id, ctx["map"])):
                    self.execution_stats["conventional_deadline_departures"] += 1
                    return {
                        "source": "SYS1_REFLEX", "action": "AUTO_UNPLUG", "next_state": "IDLE",
                        "new_mental_state": "ALERT", "reason": "Latest feasible departure from fast charger",
                        "station": station,
                    }
            return {
                "source": "SYS1_REFLEX", "action": "KEEP_CHARGING", "next_state": "CHARGING",
                "new_mental_state": self.current_mental_state, "reason": "Wait for connection or planned recharge",
            }
        cannot_depart = (self.guarded_execution and not ctx.get("bypass_reflexes") and trip is not None
                         and not self._has_survival_energy(trip, station.edge_id, ctx["map"]))
        if cannot_depart and not priority_override:
            self.execution_stats["charging_steps_below_departure_energy"] += 1
            return {
                "source": "SYS1_REFLEX", "action": "KEEP_CHARGING", "next_state": "CHARGING",
                "new_mental_state": self.current_mental_state, "reason": "Insufficient energy for departure",
            }

         # 1. 检查自动充满 (System 1 Reflex)
         # --- Path A: System 1 Reflex (自动充满/阈值触发) ---
        if not ctx.get("bypass_reflexes") and not priority_override and not getattr(self.avatar, "expected_disconnect_at", None):
            should_auto_leave = False
            if requested is not None:
                should_auto_leave = (self.avatar.soc + 1e-12 >= requested
                                     and self.avatar.status in ("Charging", "Done"))
            elif self.target_soc_trigger and self.avatar.soc >= self.target_soc_trigger:
                should_auto_leave = True
            elif station.station_type == "FCS" and self.avatar.soc >= CONFIG.station.fcs_full_soc:
                should_auto_leave = True
            
            if should_auto_leave:
                return {
                    "source": "SYS1_REFLEX",
                    "action": "AUTO_UNPLUG",
                    "next_state": "IDLE", # 离站后通常变为 IDLE 或 DRIVING，具体看 Executor 处理
                    "new_mental_state": "ALERT",
                    "reason": "Reflex: Battery Full/Target Reached",
                    "station": station,
                    "trip": None, "target_id": None, "wait_duration": None, "target_soc": None, "llm_data": None
                }

        # 2. 检查迟到危机 (System 1 -> System 2)
        # --- Path B: System 2 Cognition ---
        rule_waits_for_completion = (
            self.baseline_mode == "pure_rule" and CONFIG.ablation.rule_fcs_complete
            and station.station_type == "FCS"
        )
        if not rule_waits_for_completion and self._decision_due(ctx, triggers):
            self.is_thinking = True
            self.has_thought_this_step = True
            try:
                # 只需要 SIMPLE 模式
                obs = self.get_observation(ctx['time'], ctx['cs'], ctx['grid'], ctx['map'], processing_level="SIMPLE")
                perception = self._interpret_sensory_input(obs, triggers)

                # 准备会话数据
                duration = 0
                if hasattr(self, 'arrival_time') and self.arrival_time:
                    duration = int((ctx['time'] - self.arrival_time).total_seconds() / 60)
                
                session_info = {
                    "Duration": f"{duration} mins",
                    "Energy Added": f"{self.avatar.added_energy_kwh:.2f} kWh",
                    "Cost Incurred": f"${self.avatar.incurred_cost:.2f}"
                }
                if getattr(self, "_physical_stations", None) is not None:
                    now = ctx["time"]
                    session_info["Cost Incurred"] = f"{self.avatar.incurred_cost:.2f} CNY"
                    session_info["Connection state"] = (
                        "Waiting for a connector" if self.avatar.status == "Waiting"
                        else "Connected; power delivered" if self.avatar.first_power_time
                        else "Connected; no energy delivered yet"
                    )
                    session_info["Powered minutes"] = str(self.avatar.active_charge_minutes)
                    seconds = (now.hour * 60 + now.minute) * 60 + now.second
                    tariff = station.get_price(seconds)
                    session_info["Current tariff"] = f"{tariff:.2f} CNY/kWh"
                    previous_tariff = triggers.get("previous_charging_tariff")
                    if previous_tariff is not None:
                        session_info["Tariff change"] = f"{previous_tariff:.2f} to {tariff:.2f} CNY/kWh"
                    planned_disconnect = self.avatar.expected_disconnect_at
                    if planned_disconnect is not None:
                        session_info["Scheduled connector release"] = f"{planned_disconnect:%Y-%m-%d %H:%M}"
                    parked_until_departure = (planned_disconnect is not None and now < planned_disconnect
                                              and (trip is None or now < trip.depart_time))
                    scheduled_parking = (
                        self.baseline_mode == "full" and station.station_type == "SCS" and parked_until_departure
                        and (trip is None or planned_disconnect <= trip.depart_time)
                    )
                    if parked_until_departure:
                        session_info["Time saved by unplugging now"] = (
                            "0 minutes. The car stays parked until its next scheduled road departure."
                        )
                        session_info["If the session ends now"] = (
                            f"Battery SoC at disconnect is {self.avatar.soc:.1%}. "
                            "This connector delivers zero further energy after disconnect."
                        )
                    if scheduled_parking and trip is not None:
                        minutes_until_departure = (trip.depart_time - now).total_seconds() / 60
                        session_info["Current parking and next trip"] = (
                            f"Parked at {trip.origin_loc.type}. The next road trip goes to {trip.dest_loc.type} "
                            f"in {minutes_until_departure:.0f} min at {trip.depart_time:%m-%d %H:%M}. "
                            "Keeping the connector until the scheduled release fits before that departure."
                        )
                    if early_fast_release:
                        minutes_before_trip = (trip.depart_time - now).total_seconds() / 60
                        session_info["Pre-departure parking"] = (
                            f"The trip starts in {minutes_before_trip:.1f} min at {trip.depart_time:%H:%M}. "
                            "Unplugging now saves 0 road minutes. The vehicle stays parked until that time."
                        )
                    offer = triggers.get("parking_refill_offer")
                    if offer is not None:
                        extra_kwh = (offer - max(requested, self.avatar.soc)) * self.avatar.capacity
                        session_info["Optional refill at the same departure"] = (
                            f"An adjusted target of {offer:.1%} fits this parking stay. "
                            f"Compared with keeping the existing charging target, it delivers {extra_kwh:.2f} kWh "
                            f"for about {extra_kwh * tariff:.2f} CNY at the current tariff. "
                            "Both charging targets preserve the planned departure."
                        )
                        if triggers.get("parking_refill_only"):
                            session_info["Refill choice"] = "Keep the existing plan or accept the optional higher target."
                    minutes_to_target = None
                    if requested is not None:
                        remaining = max(0.0, requested - self.avatar.soc) * self.avatar.capacity
                        minutes_to_target = station.estimate_charge_minutes(self.avatar, self.avatar.soc, requested)
                        session_info["Current target"] = f"{requested:.1%}; {remaining:.2f} kWh remaining"
                        session_info["Charging time to target"] = (
                            f"{minutes_to_target:.1f} min at current charger power" if math.isfinite(minutes_to_target)
                            else "Power currently unavailable"
                        )
                        if early_fast_release:
                            step = ctx["dt"]
                            starts_at = now + timedelta(minutes=step)
                            fee = station.estimate_charge_cost(self.avatar, self.avatar.soc, requested, starts_at)
                            session_info["Estimated fees to finish at scheduled tariffs"] = (
                                f"{fee:.2f} CNY" if math.isfinite(fee) else "Power currently unavailable"
                            )
                            if self.avatar.status == "Charging":
                                window = math.floor(minutes_before_trip / step) * step
                                reachable = station.estimate_reachable_soc(self.avatar, requested, window)
                                extra = (reachable - self.avatar.soc) * self.avatar.capacity
                                cost = station.estimate_charge_cost(self.avatar, self.avatar.soc, reachable, starts_at)
                                session_info["Charge until the trip starts"] = (
                                    f"Projected {reachable:.1%} SoC, +{extra:.2f} kWh for {cost:.2f} CNY. "
                                    "The scheduled departure time is preserved."
                                )
                        elif not scheduled_parking:
                            session_info["Extra cost to finish at current tariff"] = f"{remaining * tariff:.2f} CNY"
                        if planned_disconnect is not None and self.avatar.status == "Charging":
                            step = CONFIG.simulation.step_minutes
                            window = max(0, math.floor((planned_disconnect - now).total_seconds() / (60 * step))) * step
                            if parked_until_departure or minutes_to_target > window:
                                reachable = station.estimate_reachable_soc(self.avatar, requested, window)
                                energy = max(0.0, reachable - self.avatar.soc) * self.avatar.capacity
                                if scheduled_parking:
                                    cost = station.estimate_charge_cost(
                                        self.avatar, self.avatar.soc, reachable, now + timedelta(minutes=step),
                                    )
                                    if minutes_to_target > window:
                                        session_info["Charging time to target"] = (
                                            "The requested target exceeds the scheduled parking window at current power. "
                                            "Use the estimated outcome at scheduled release."
                                        )
                                    conditions = "at current power and the scheduled tariffs"
                                else:
                                    cost = energy * tariff
                                    conditions = "at current conditions"
                                session_info["If the scheduled connector release is kept"] = (
                                    f"Up to {window} min of parking remain; estimated {reachable:.1%} SoC at release, "
                                    f"+{energy:.2f} kWh and +{cost:.2f} CNY {conditions}"
                                )
                    if trip is not None:
                        if station.station_type == "FCS" and self.baseline_mode not in NON_LLM_MODES:
                            minimum = ctx["cs"].trip_required_soc(
                                self.avatar, station.edge_id, trip.dest_loc.edge_id,
                                ctx["map"].get_route_distance)
                            if math.isfinite(minimum):
                                energy_margin = (self.avatar.soc - minimum) * self.avatar.capacity
                                session_info["Battery margin if leaving now"] = (
                                    f"{energy_margin:+.2f} kWh after the trip and energy reserve "
                                    "to the next available charging opportunity"
                                )
                            previous = self.pending_decision_context
                            if previous and previous["decision"] in ("FIND_CHARGER", "CHANGE_STATION"):
                                session_info["Reason for the stop"] = (
                                    "Your preceding decision was to visit a charger. Time spent reaching "
                                    "the station cannot be recovered; compare leaving now with the energy, "
                                    "cost and arrival time of additional charging."
                                )
                        if getattr(self, "public_recharge_return", None) is not None:
                            session_info["Planned trip"] = (f"Return to {trip.dest_loc.type} after this charging detour, "
                                                            f"latest arrival {trip.latest_arrival_time:%H:%M}")
                        else:
                            session_info["Planned trip"] = (
                                f"Depart {trip.depart_time:%H:%M}; latest arrival {trip.latest_arrival_time:%H:%M}"
                            )
                        latest_departure = self._station_departure_deadline(trip, station.edge_id, ctx.get("sumo"))
                        if latest_departure is not None:
                            session_info["Latest feasible station departure"] = f"{latest_departure:%H:%M}"
                            if early_fast_release:
                                remaining_min = (latest_departure - now).total_seconds() / 60
                                session_info["Latest feasible station departure"] += f" ({remaining_min:.1f} min from now)"
                            ready = max(now, trip.depart_time)
                            late_now = max(0.0, (ready - latest_departure).total_seconds() / 60)
                            session_info["Arrival delay if unplugging now and able to drive"] = f"{late_now:.1f} min"
                            if (not parked_until_departure and minutes_to_target is not None and math.isfinite(minutes_to_target)
                                    and self.avatar.status == "Charging"):
                                step = CONFIG.simulation.step_minutes
                                target_steps = math.ceil(minutes_to_target / step)
                                ready = max(ready, now + timedelta(minutes=step * target_steps))
                                late_target = max(0.0, (ready - latest_departure).total_seconds() / 60)
                                session_info["Arrival delay if finishing the target"] = f"{late_target:.1f} min"
                                if late_target > 0 and late_now == 0:
                                    steps_left = math.floor((latest_departure - now).total_seconds() / (60 * step))
                                    window = steps_left * step
                                    if window > 0:
                                        reachable = station.estimate_reachable_soc(self.avatar, requested, window)
                                        energy = (reachable - self.avatar.soc) * self.avatar.capacity
                                        session_info["Partial recharge within arrival deadline"] = (
                                            f"Charge up to {window} more min; estimated {reachable:.1%} SoC, "
                                            f"+{energy:.2f} kWh and +{energy * tariff:.2f} CNY at current conditions"
                                        )
                    else:
                        session_info["Planned trip"] = "No remaining trip today. The vehicle stays parked if unplugged."
                
                print(f"🕒 {ctx['time'].strftime('%H:%M')} |🧠 {self.id}(🔋{self.avatar.soc}) (CHARGING) 思考: 拔枪还是继续?")
                
                if self.baseline_mode in NON_LLM_MODES:
                    if ctx.get("physical_rule") and trip is not None and ctx["time"] >= trip.depart_time:
                        triggers["is_late"] = True
                    if self.baseline_mode == "mnl":
                        self.clear_inbox()
                    llm_result = self._non_llm_decision(
                        "CHARGING", triggers, obs, physically_ready=bool(
                            ctx.get("physical_rule") and trip is not None
                            and self._has_survival_energy(trip, station.edge_id, ctx["map"])))
                else:
                    async with ctx['sem']:
                        if getattr(self, "_physical_stations", None) is not None:
                            news = list(self.news_inbox)
                            self.clear_inbox()
                            llm_result = await self.planner.plan_charging_action(
                                obs, session_info, perception, news=news, departure_feasible=not cannot_depart)
                        else:
                            llm_result = await self.planner.plan_charging_action(obs, session_info, perception)
                
                decision = llm_result.get("decision")
                mental_state = llm_result.get("mental_state", "ALERT") # CHARGING 时通常是 LIGHT_SLEEP
                print(f"🕒 {ctx['time'].strftime('%H:%M')} |🧠 {self.id}(🔋{self.avatar.soc}) (CHARGING) 决定：{decision}|mental:{mental_state}")
                recheck_delay_min_s = llm_result.get("recheck_delay_min")
                target_soc_s = llm_result.get("target_soc")
                print(f"recheck_delay_min{recheck_delay_min_s}|target_soc:{target_soc_s}")
                
                if decision == "UNPLUG_AND_LEAVE":
                    wait_duration = None
                    if early_fast_release and recheck_delay_min_s and recheck_delay_min_s > 0:
                        wait_duration = min(recheck_delay_min_s, (trip.depart_time - ctx["time"]).total_seconds() / 60)
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "COGNITIVE_DEPART",
                        "next_state": "DRIVING", # 假设走人就是为了赶路
                        "new_mental_state": "COMMITTED", # 带着意图离开，通常是赶时间
                        "reason": "Cognitive Decision: Depart",
                        "station": station,
                        "llm_data": llm_result,
                        "trip": None, "target_id": None, "wait_duration": wait_duration, "target_soc": None
                    }
                elif decision == "CONTINUE_CHARGING":
                    target_soc = llm_result.get("target_soc")
                    if target_soc is not None and triggers.get("parking_refill_only"):
                        target_soc = min(triggers["parking_refill_offer"], max(requested, target_soc))
                    return {
                        "source": "SYS2_COGNITION",
                        "action": "KEEP_CHARGING",
                        "next_state": "CHARGING",
                        "new_mental_state": mental_state, # 可能是 LIGHT_SLEEP
                        "reason": "Cognitive Decision: Keep Charging",
                        "wait_duration": llm_result.get("recheck_delay_min"),
                        "target_soc": target_soc,
                        "llm_data": llm_result,
                        "trip": None, "target_id": None, "station": None
                    }
            finally:
                self.is_thinking = False

        # --- Path C: Inertia ---
        return {
            "source": "SYS1_REFLEX",
            "action": "KEEP_CHARGING",
            "next_state": "CHARGING",
            "new_mental_state": self.current_mental_state,
            "reason": "Charging Inertia",
            "trip": None, "target_id": None, "wait_duration": None, "target_soc": None, "station": None, "llm_data": None
        }


    ## ==========================================
    # ★★★ 状态机组件 4: 统一执行器 (The Executor) ★★★
    # ==========================================

    async def _execute_transition(self, trans: Dict[str, Any], ctx: Dict[str, Any]):
        """
        [原子执行器] 将状态转移指令转化为物理动作。
        支持 Action: 
        - AUTO_DEPART, FORCE_DEPART, AUTO_UNPLUG
        - REROUTE, ABORT_CHARGE
        - WAIT, KEEP_CHARGING
        - COGNITIVE_DEPART
        - STAY, KEEP_DRIVING
        """
        requested = getattr(self.avatar, "requested_charge_soc", None)
        completion_soc = CONFIG.station.fcs_full_soc if requested is None else requested
        if (CONFIG.ablation.enforce_station_occupancy and ctx.get("bypass_reflexes")
                and self.state == "CHARGING" and self.avatar.status == "Charging"
                and self.avatar.soc + 1e-12 >= completion_soc
                and trans["action"] not in ("AUTO_UNPLUG", "COGNITIVE_DEPART")):
            station = ctx["cs"].find_station_on_edge(self.current_location)
            if station and station.station_type == "FCS":
                if trans["source"] == "SYS2_COGNITION" and Planner._run_recorder:
                    Planner._run_recorder.count_operation(Planner._current_day, "fcs_completion_overrides")
                trans = dict(source="SYS1_REFLEX", action="AUTO_UNPLUG", station=station,
                             next_state="IDLE", new_mental_state="ALERT", reason="Fast charge completed")

        source = trans["source"]
        action = trans["action"]
        reason: str = trans["reason"]
        llm_data = trans.get("llm_data")
        foundation = getattr(self, "_physical_stations", None) is not None
        
        prev_state = self.state
        time_str = ctx['time'].strftime("%H:%M")

        # --- 1. 意图与状态同步 (Intent & State Sync) ---
        # 严格听从 Packet 指令，实现“意图显式化”
        # 1. 暂存目标状态 (Pending State)，暂不应用到 self
        target_state = trans.get("next_state")
        if foundation:
            transitions = PHYSICAL_TRANSITIONS.get(self.state, {})
            if action not in transitions:
                self.execution_stats["physical_transitions_rejected"] += 1
                self.feedback_buffer = f"Action {action} is unavailable in {self.state}."
                return
            target_state = transitions[action]
        target_mental_state = trans["new_mental_state"]
        wait_duration = trans.get("wait_duration")
        schedule_charge_recheck = self.timed_charge_recheck and action == "KEEP_CHARGING" and source == "SYS2_COGNITION"
        scheduled_release = getattr(self.avatar, "expected_disconnect_at", None)
        wait_for_charging_event = (foundation and schedule_charge_recheck and wait_duration == 0
                                   and scheduled_release is not None and ctx["time"] < scheduled_release)

        # ★ [消融 A] 剥离认知状态: 强制所有精神状态为 ALERT，使 LLM 返回的
        # COMMITTED/LIGHT_SLEEP/DEEP_FOCUS 不产生任何注意控制效果。
        if self.bypasses_cognitive_filter:
            target_mental_state = "ALERT"
            if foundation:
                wait_duration = None
        elif schedule_charge_recheck:
            target_mental_state = "LIGHT_SLEEP"
            if not wait_for_charging_event:
                if wait_duration is None or wait_duration <= 0:
                    wait_duration = ActionOutput.model_fields["recheck_delay_min"].default
                self.execution_stats["charge_rechecks_scheduled"] += 1
        elif (self.guarded_execution and action == "STAY_AND_WAIT" and target_mental_state == "ALERT"
              and wait_duration is not None and wait_duration > 0):
            # A timed wait uses the existing LIGHT_SLEEP gate. Critical alerts and
            # scheduled System 1 departures still take their original paths.
            target_mental_state = "LIGHT_SLEEP"
            self.execution_stats["alert_waits_scheduled"] += 1

        if foundation and source == "SYS2_COGNITION" and not self.bypasses_cognitive_filter:
            if action in ("FIND_CHARGER", "CHANGE_STATION"):
                target_mental_state = "ALERT"
            elif action in ("KEEP_DRIVING", "ABORT_CHARGE"):
                target_mental_state = "COMMITTED"
            elif action == "FORCE_DEPART" and target_mental_state not in ("COMMITTED", "ALERT"):
                target_mental_state = "COMMITTED"
            elif action == "STAY_AND_WAIT":
                if target_mental_state == "DEEP_FOCUS":
                    wait_duration = None
                else:
                    target_mental_state = "LIGHT_SLEEP"
                    if wait_duration is None or wait_duration <= 0:
                        wait_duration = ActionOutput.model_fields["recheck_delay_min"].default

        # ★★★ 新增：解析虚拟 ID (Virtual ID Resolution) ★★★
        # 如果 LLM 选了 "DEST_Work" 这种虚拟 ID，我们需要把它转回真实的物理 Station ID
        raw_target_id = trans.get("target_id")
        resolved_target_id = raw_target_id
        
        # 检查是否是虚拟 ID 前缀
        if raw_target_id and raw_target_id.startswith("DEST_"):
            # 从当前的行程中获取真实的 station id
            # 逻辑：查找目的地 Edge 上的桩
            trip = self._active_trip()
            if trip is not None:
                dest_edge = trip.dest_loc.edge_id
                real_station = self._destination_scs(ctx["cs"], dest_edge)
                if real_station:
                    resolved_target_id = real_station.id
                    # print(f"🔗 [Intent] 意图锚定: {raw_target_id} -> {resolved_target_id}")

        # --- 2. 科研日志过滤器 (Research Log Filter) ---
        if source == "SYS2_COGNITION":
            # ★ 仅当 System 2 介入时，开启或更新 Pending Episode
            # 我们记录：Trigger (原因) + Mental (心态) + Decision (动作)
            # 等到结果出来（Outcome），再打包存入 Memory
            
            # 从 LLM 数据中提取更丰富的 Trigger 描述
            trigger_desc = trans["reason"] 
            if trans.get("llm_data"):
                # 如果有 LLM output，尝试提取 thought_process 的前一句话作为 trigger
                # 或者简单复用 reason
                pass

            self.pending_decision_context = {
                "trigger": trigger_desc,
                "mental_state": target_mental_state if (
                    (action == "STAY_AND_WAIT" and self.guarded_execution)
                    or (schedule_charge_recheck and not self.bypasses_cognitive_filter)
                ) else trans["new_mental_state"],
                "decision": trans["action"], # 或 llm_data["decision"]
                "start_time": ctx['time']
            }
            
            # 注意：删除了原有的 _try_add_committed_memory 调用
            # 因为我们不想现在存，想等结果出来再存
     
        else:
            # ★ 来自 System 1 的反射动作，仅在 Console 输出，不写入 CSV 保证数据纯净
            # 过滤掉高频的静止/行驶动作，只打印关键的反射（如自动发车/充满拔枪）
            if action not in ["STAY", "KEEP_DRIVING", "KEEP_CHARGING"]:
                 print(f"🤖 {time_str} | {self.id}(🔋{self.avatar.soc}) [Reflex] {action} | Reason: {reason}")

        # --- 3. 物理执行逻辑 (Physical Actuation) ---
        
        # >>> 分类 A: 发车逻辑 (Departures from IDLE/Home) <<<
        if action in ["AUTO_DEPART", "FORCE_DEPART"]:
            trip = trans["trip"]
            success = False

            # ★★★ 关键修复：必须先检查 None，再访问属性 ★★★
            if not trip:
                # ★★★ 优化：不再惩罚性睡眠，而是保持现状并报警 ★★★
                print(f"⚠️ {time_str} | {self.id} Action '{action}' ignored: No trip data available in context.")
                self.state = "IDLE"
                self.current_mental_state = "ALERT" # 保持清醒，等待下一帧触发正确逻辑
                return 
            if foundation and ctx["time"] < trip.depart_time:
                self.feedback_buffer = "The scheduled trip has not reached its departure time."
                self.execution_stats["early_trip_departures_blocked"] += 1
                return

            origin = (self.current_location if getattr(self, "metered_driving", False) or CONFIG.ablation.enforce_station_occupancy
                      else trip.origin_loc.edge_id)
            if self.guarded_execution and not self._has_survival_energy(trip, origin, ctx["map"]):
                self.feedback_buffer = "The planned trip exceeds the available energy."
                self.trip_block_reason = "insufficient_trip_energy"
                self.execution_stats["road_departures_blocked"] += 1
                if source == "SYS2_COGNITION" and Planner._run_recorder:
                    Planner._run_recorder.count_operation(Planner._current_day, "survival_overrides")
                return
            
            same_edge = origin == trip.dest_loc.edge_id
            if same_edge:
                self.on_arrive_at_destination(ctx['time'])
                success = True
            else:
                if ctx['sumo'].add_vehicle_to_sumo(self.id, origin, trip.dest_loc.edge_id):
                    success = True
                else:
                    self.feedback_buffer = f"{action} Failed: SUMO gridlock."
                    print(f"❌ {time_str} | {self.id} {action} Failed!")

            # [状态结算]
            if success:
                self.trip_block_reason = None
                if CONFIG.ablation.enforce_station_occupancy:
                    origin_station = ctx["cs"].find_station_on_edge(origin)
                    if origin_station and origin_station.has_vehicle(self.id):
                        origin_station.remove_vehicle(self.id)
                if resolved_target_id:
                    self.target_station_id = resolved_target_id
                if target_state and (not self.guarded_execution or not same_edge):
                    self.state = target_state
                if not foundation or not same_edge:
                    self.current_mental_state = target_mental_state # 成功才锁定意图
            else:
                # 失败保持原样，并保持警觉
                self.trip_block_reason = "road_insertion_rejected"
                self.current_mental_state = "ALERT" 

        # >>> 分类 B: 离站逻辑 (Departures from CHARGING) <<<
        elif action in ["AUTO_UNPLUG", "COGNITIVE_DEPART"]:
            station = trans.get("station")
            if station:
                # 内部处理了物理移除和 SUMO 注入
                success = await self._execute_departure_async(station, ctx['sumo'], ctx['cs'], ctx['time'], ctx['map'], logger=ctx.get('log'), source=source)
                
                # [状态结算]
                if success:
                    # The departure routine knows whether it actually entered the road.
                    if target_state and not self.guarded_execution:
                        self.state = target_state
                    if (self.charge_departure_commitment and self.state == "DRIVING"
                            and not self.bypasses_cognitive_filter):
                        target_mental_state = "COMMITTED"
                        self.execution_stats["charge_departures_committed"] += 1
                    elif foundation and self.state == "IDLE":
                        if action == "COGNITIVE_DEPART" and wait_duration is not None and wait_duration > 0:
                            self.next_wake_up_time = ctx["time"] + timedelta(minutes=wait_duration)
                            target_mental_state = "LIGHT_SLEEP"
                            self.execution_stats["parked_unplug_rechecks"] += 1
                        elif target_mental_state == "COMMITTED":
                            target_mental_state = "ALERT"
                    self.current_mental_state = target_mental_state
                else:
                    self.feedback_buffer = f"{action} executed, but re-entry to road failed."
                    # 如果失败，通常维持 IDLE 或原状态
                    self.current_mental_state = "ALERT"

        # >>> 分类 C: 导航与改道 (Navigation) <<<
        elif action in ["FIND_CHARGER", "CHANGE_STATION"]:
            target_id = resolved_target_id if self.guarded_execution else raw_target_id
            station = ctx['cs'].get_station(target_id)
            success = False
            detour_target = None
            
            if station and (not getattr(ctx["cs"], "physical_protocol", False) or station.allows(self.avatar)):
                measured_route = None
                if getattr(self, "_physical_sumo", None) is not None:
                    driving = self.state in ("DRIVING", "DRIVING_TO_CHARGE")
                    if driving:
                        measured_route = self._physical_sumo.route_from_vehicle(self.id, station.edge_id)
                        distance = measured_route.length / 1000 if measured_route is not None else float("inf")
                    else:
                        distance = ctx["map"].get_route_distance(self.current_location, station.edge_id)
                    if not can_reach_station(self.avatar.soc, distance, self.driving_soc_per_km, 0.0):
                        self.trip_block_reason = "charging_station_out_of_range"
                        self.feedback_buffer = "The selected charger is unreachable from the vehicle's current position."
                        self.execution_stats["charging_routes_blocked"] += 1
                        return
                detour_return = getattr(self, "public_recharge_return", None)
                if foundation and detour_return is not None and source == "SYS2_COGNITION":
                    required = self._physical_stations.trip_required_soc(
                        self.avatar, station.edge_id, detour_return.dest_loc.edge_id, ctx["map"].get_route_distance)
                    if required > 1.0:
                        self.feedback_buffer = "A full battery cannot cover the return from the selected charger."
                        self.execution_stats["charging_routes_blocked"] += 1
                        return
                    detour_target = max(required, self.avatar.requested_charge_soc or 0.0)
                # 记录预期
                seconds = ctx['time'].hour * 3600 + ctx['time'].minute * 60
                self.expected_price = station.get_price(seconds)
                self.expected_queue = station.get_wait_count()
                if (CONFIG.ablation.enforce_station_occupancy and self.state == "IDLE"
                        and station.edge_id == self.current_location):
                    if detour_target is not None:
                        self.avatar.requested_charge_soc = detour_target
                    self.target_station_id = station.id
                    self.on_arrive_at_charging_station(station.id, ctx["cs"], ctx["map"], ctx["time"])
                    if self.state == "CHARGING" and getattr(self.avatar, "entry_station_id", None) == station.id:
                        self._record_fast_charge_intent(station, source)
                    self.execution_stats["same_edge_station_entries"] += 1
                    return
                
                # ★★★ 关键修复：此时 self.state 还是旧状态，逻辑判断正确 ★★★
                if self.state in ["DRIVING", "DRIVING_TO_CHARGE"]:
                    success = (ctx['sumo'].change_target(self.id, station.edge_id, route=measured_route)
                               if measured_route is not None else ctx['sumo'].change_target(self.id, station.edge_id))
                elif self.state == "IDLE":
                    # 调试日志
                    # print(f"🕵️ [DEBUG-SUMO] {self.id} IDLE->Charge: {self.current_location} -> {station.edge_id}")
                    success = ctx['sumo'].add_vehicle_to_sumo(self.id, self.current_location, station.edge_id)
            
            # [状态结算]
            if success:
                if detour_target is not None:
                    self.avatar.requested_charge_soc = detour_target
                if self.guarded_execution and target_id != raw_target_id:
                    self.execution_stats["destination_alias_navigations"] += 1
                self.target_station_id = target_id
                if target_state: self.state = target_state # 变为 DRIVING_TO_CHARGE
                self.current_mental_state = target_mental_state # 变为 COMMITTED/ALERT
                self._record_fast_charge_intent(station, source)
            else:
                self.state = prev_state # 保持 IDLE 或 DRIVING
                self.feedback_buffer = f"Navigation to {target_id} failed."
                self.trip_block_reason = "charging_route_unavailable"
                self.current_mental_state = "ALERT" # ★ 失败强转 ALERT，防止死锁
                print(f"❌ {self.id} {action} 物理失败! Feedback: {self.feedback_buffer}")

        # >>> 分类 D: 放弃充电 (Abort) <<<
        elif action == "ABORT_CHARGE":
            trip = trans["trip"]
            success = False
            if foundation and trip:
                if ctx["time"] < trip.depart_time:
                    self.feedback_buffer = "The scheduled trip has not reached its departure time."
                    self.execution_stats["early_trip_departures_blocked"] += 1
                    return
                destination = trip.dest_loc.edge_id
                sumo = ctx["sumo"]
                route = sumo.route_from_vehicle(self.id, destination)
                if route is not None:
                    onward = self._physical_stations.recharge_distance_km(
                        destination, self.avatar, sumo.route_length_km)
                    if can_reach_station(self.avatar.soc, route.length / 1000 + onward,
                                         self.driving_soc_per_km, CONFIG.agent.survival_buffer):
                        success = sumo.change_target(self.id, destination, route=route)
            elif trip:
                success = ctx["sumo"].change_target(self.id, trip.dest_loc.edge_id)
            if success:
                self.target_station_id = None
                self._fast_charge_intent = None
                if target_state: self.state = target_state
                self.current_mental_state = target_mental_state
            else:
                self.feedback_buffer = ("The original route is unavailable or beyond the available charge."
                                        if foundation else "Abort Charging failed (SUMO Error).")
                self.current_mental_state = "ALERT"

        # >>> 分类 E: 等待与保持 (Persistence) <<<
        elif action in ["STAY", "STAY_AND_WAIT", "KEEP_CHARGING"]:
            # 这些动作没有物理失败的风险，直接应用
            if wait_duration:
                self.next_wake_up_time = ctx['time'] + datetime.timedelta(minutes=wait_duration)
            elif wait_for_charging_event or (foundation and target_mental_state == "DEEP_FOCUS"):
                self.next_wake_up_time = None
            
            target_soc = trans.get("target_soc")
            if target_soc:
                self.target_soc_trigger = target_soc
                if getattr(self, "_physical_stations", None) and self.state == "CHARGING":
                    minimum = 0.0
                    trip = self._active_trip()
                    if trip is not None:
                        minimum = self._physical_stations.trip_required_soc(
                            self.avatar, self.current_location, trip.dest_loc.edge_id, ctx["map"].get_route_distance)
                    self.avatar.requested_charge_soc = min(1.0, max(target_soc, minimum))
            
            # 直接更新状态
            if target_state: self.state = target_state
            self.current_mental_state = target_mental_state
            
            # 这种被动动作一般不需要写 COMMITTED 记忆，除非以后有特殊需求

        # >>> 分类 F: 保持行驶 (Inertia) <<<
        elif action == "KEEP_DRIVING":
            # ★★★ 关键修改：如果 LLM 指定了目标（即它是奔着目的地桩去的），我们要锁死这个意图 ★★★
            if resolved_target_id and not foundation:
                self.target_station_id = resolved_target_id
                # 哪怕是 KEEP_DRIVING，如果有了目标桩，状态也可以稍微带点倾向，
                # 但为了不破坏 SUMO 逻辑，物理状态还是 DRIVING，只是心里有了 target
            # 直接更新状态
            if target_state: self.state = target_state
            self.current_mental_state = target_mental_state

        # >>> 分类 G: 异常重置 <<<
        elif action == "RESET":
            self.state = "INCOMPLETE" if foundation else "IDLE"
            self.target_station_id = None
            self._fast_charge_intent = None
            self.current_mental_state = "ALERT"
            print(f"⚠️ {time_str} | {self.id} System Reset performed.")

    
    def _record_fast_charge_intent(self, station, source):
        """Keep the dispatched recharge decision until its station visit ends."""
        recorder = Planner._run_recorder
        if (source != "SYS2_COGNITION" or getattr(station, "station_type", None) != "FCS"
                or getattr(self, "_physical_stations", None) is None
                or (recorder is not None and not recorder.protocol.get("fast_charge_visit_attribution"))):
            self._fast_charge_intent = None
            return
        current = getattr(self, "_fast_charge_intent", None)
        if current is None or current[0] != station.id:
            self._fast_charge_intent = (station.id, self.pending_decision_context)

    async def _execute_departure_async(self, station, sumo_manager, cs_manager, current_time, city_map, logger=None, source="UNKNOWN"):
        """
        [脊髓层 - 统一离站执行器]
        处理拔枪、账单结算、记忆生成、SUMO注入的所有逻辑。
        """
        time_str = current_time.strftime("%H:%M")
        station_id = station.id
        physical = getattr(cs_manager, "physical_protocol", False)
        trip = self._active_trip()
        if physical and not station.has_vehicle(self.id):
            self.trip_block_reason = "not_at_charging_station"
            return False
        planned_disconnect = self.avatar.expected_disconnect_at if physical else None
        scheduled_charge = planned_disconnect is not None
        early_release = physical and trip is not None and current_time < trip.depart_time
        if self.guarded_execution and trip is not None:
            if (not early_release or scheduled_charge) and not self._has_survival_energy(trip, station.edge_id, city_map):
                self.execution_stats["road_departures_blocked"] += 1
                self.trip_block_reason = "insufficient_trip_energy"
                if source == "SYS2_COGNITION" and Planner._run_recorder:
                    Planner._run_recorder.count_operation(Planner._current_day, "survival_overrides")
                return False
        if early_release:
            trip = None
        if physical and trip is not None and station.edge_id != trip.dest_loc.edge_id:
            if not sumo_manager.add_vehicle_to_sumo(self.id, station.edge_id, trip.dest_loc.edge_id):
                self.trip_block_reason = "road_insertion_rejected"
                return False

        # 1. 账单结算与异步记忆生成 (必须在 remove 之前或同时进行，因为需要站点数据)
        # 这会自动计算 Duration, Cost, Lateness 并调用 LLM 生成感想
        await self.react_to_departure_async(station_id, cs_manager, city_map, current_time)

        # 2. 物理移除 (从 Python 站对象移除)
        if not physical:
            station.remove_vehicle(self.id)
        if self.charge_departure_commitment:
            if self.target_soc_trigger is not None:
                self.execution_stats["charge_targets_cleared"] += 1
            self.target_soc_trigger = None
            self.next_wake_up_time = None

        # ★ [阶段1 埋点] 记录一次完整充电会话的微观事件 (进站 SoC / 起止 / 时长 / 费用 / 来源)
        if logger is not None and physical:
            logger.log_metered_charging_event(current_time, station, self.avatar, source)
        elif logger is not None:
            seconds = current_time.hour * 3600 + current_time.minute * 60
            try:
                price = station.get_price(seconds)
            except Exception:
                price = None
            duration_min = 0
            if self.avatar.charge_start_time is not None:
                duration_min = int((current_time - self.avatar.charge_start_time).total_seconds() / 60)
            logger.log_charging_event(
                day=logger.current_day,
                time_str=time_str,
                agent_id=self.id,
                role=self.profile.role_type,
                station_id=station_id,
                station_type=getattr(station, 'station_type', 'Unknown'),
                entry_soc=self.avatar.entry_soc,
                exit_soc=self.avatar.soc,
                charge_start_time=self.avatar.charge_start_time,
                charge_end_time=current_time,
                duration_min=duration_min,
                energy_kwh=self.avatar.added_energy_kwh,
                cost=self.avatar.incurred_cost,
                price_per_kwh=price,
                decision_source=source,
            )

        if physical:
            if source == "SYS2_COGNITION" and trip is None and scheduled_charge and current_time < planned_disconnect:
                seconds = (current_time.hour * 60 + current_time.minute) * 60 + current_time.second
                self.avatar.declined_destination_charge = (
                    station.id, planned_disconnect, station.get_price(seconds),
                    station.get_price(seconds, include_grid=False),
                )
            station.remove_vehicle(self.id)
        # 3. SUMO 重生 (尝试进入物理路网)
        success = False
        if trip is not None:
            start_edge = station.edge_id
            dest_edge = trip.dest_loc.edge_id

            if start_edge == dest_edge:
                # 情况 A: 就在目的地，直接进入 IDLE
                self.state = "IDLE"
                self.current_location = start_edge
                success = True
                print(f"🅿️ {self.id} (🔋{self.avatar.soc})已在目的地({station_id})，结束充电进入待机。")
                self.on_arrive_at_destination(current_time) # 触发到达结算
            else:
                # 情况 B: 中途充电，充完上路
                if physical or sumo_manager.add_vehicle_to_sumo(self.id, start_edge, dest_edge):
                    self.state = "DRIVING"
                    success = True
                    print(f"🕒 {time_str} |🚗 {self.id} 离开 {station_id}，奔向目的地！")
                else:
                    # 容错：如果 SUMO 注入失败（比如路口死锁）
                    print(f"❌ {self.id}(🔋{self.avatar.soc}) 离站注入 SUMO 失败！被迫进入路边 IDLE 状态。")
                    self.state = "IDLE"
                    self.current_location = start_edge
        else:
            # 没有后续行程了
            self.state = "IDLE"
            self.current_location = station.edge_id
            success = True

        # 4. 清理锁定状态
        if success:
            self.trip_block_reason = None
        self.target_station_id = None
        self.last_decision = None

        return success


    # --- 辅助方法：处理 SUMO 事件的回调 ---
    
    async def react_to_arrival_async(self, station_id: str, cs_manager: CSManager, city_map: CityMap, current_time: datetime.datetime):
        """
        [异步] 到站时的心理活动 (引入预期违背机制)
        只有当实际情况与预期严重不符时，才触发 LLM 思考。
        """
        station = cs_manager.get_station(station_id)
        if not station: return
        if getattr(cs_manager, "physical_protocol", False) and not station.allows(self.avatar):
            self.current_location = station.edge_id
            self.state = "IDLE"
            self.target_station_id = None
            self.feedback_buffer = "This destination charger requires declared vehicle access."
            return
        
        # 1. 获取实际情况 (Reality)
        seconds = current_time.hour * 3600 + current_time.minute * 60
        actual_price = station.get_price(seconds)
        actual_queue = station.get_wait_count()
        
        # 2. ★★★ 预期违背检测 (Expectation Violation Check) ★★★
        is_surprised = False
        surprise_reason = ""
        
        if self.expected_price is not None:
            # 检查 A: 价格是否暴涨 (容忍度 0.1 元)
            if actual_price > self.expected_price + CONFIG.agent.price_surprise_tolerance:
                is_surprised = True
                surprise_reason += f"Price surged! (Exp: {self.expected_price}, Act: {actual_price}). "
            
            # 检查 B: 竟然出现了排队 (原本没队，现在有了)
            if self.expected_queue == 0 and actual_queue > 0:
                is_surprised = True
                surprise_reason += f"Unexpected Queue! (Exp: 0, Act: {actual_queue}). "
                
            # 检查 C: 排队严重恶化 (比预想的多 2 辆以上)
            if actual_queue > self.expected_queue + CONFIG.agent.queue_surprise_extra:
                is_surprised = True
                surprise_reason += f"Queue got much worse! (Exp: {self.expected_queue}, Act: {actual_queue}). "

        # 3. 分支处理
        if not is_surprised:
            # ★ 改动：符合预期时，只打 Log 或存 Snapshot (低权重)，不存 Episode
            # 甚至可以完全跳过 add_memory，只在 CSV 里留痕
            # 这里我们选择存一个极低权重的 Snapshot，确保轨迹完整，但不会污染检索
            self.memory.add_snapshot(
                description=f"Arrived at {station.id}. Conditions normal.",
                importance=1, # 极低
                tags={"type": "routine_arrival"},
                current_time=current_time,
            )
        else:
            # ★ 改动：预期违背是重要的 Episode 素材
            # 这里可以存一个独立的 Episode，或者更新 pending_context
            # 为了简单，我们存为一个独立的“意外事件” Episode
            self.memory.add_episode(
                trigger="Arrival Check",
                mental_state=self.current_mental_state,
                decision="Enter Station",
                outcome=f"Surprise: {surprise_reason}",
                evaluation="REGRET",
                current_time=current_time,
            )
            print(f"😲 {self.id} 到站意外: {surprise_reason}")

        # 4. 清理预期缓存
        self.expected_price = None
        self.expected_queue = None


     # 2. 离站记忆 (新增方法，在 update 中充电完成时调用)
    async def react_to_departure_async(self, station_id: str, cs_manager: CSManager, city_map: CityMap, current_time: datetime.datetime):
        """
        [离站结算] 闭环完成 (Close the Loop)
        将之前的决策意图与现在的实际后果结合，生成 Episode。
        """
        # 1. 统计结果数据 (Outcome)
        cost = self.avatar.incurred_cost
        energy = self.avatar.added_energy_kwh
        session_start = getattr(self, "arrival_time", None)
        
        # 计算迟到 (Schedule Effect)
        lateness_min = 0
        if self.current_trip_idx < len(self.schedule.trips):
            trip = self.schedule.trips[self.current_trip_idx]
            if current_time > trip.depart_time:
                lateness_min = int((current_time - trip.depart_time).total_seconds() / 60)
                if CONFIG.ablation.case_incremental_charge_delay and session_start is not None:
                    # Count only the overdue minutes that accrued during this charging session.
                    overdue_at_start = max(0, int((session_start - trip.depart_time).total_seconds() / 60))
                    lateness_min = max(0, lateness_min - overdue_at_start)

        # 2. 构建 Outcome 字符串
        outcome_str = f"Cost ${cost:.2f}, Charged {energy:.1f}kWh, Late {lateness_min}m"

        # 3. ★★★ 替换：使用效用函数计算评价 ★★★
        # 传入：迟到时间，花费，当前电量，充入电量
        eval_result = self._calculate_evaluation(
            lateness_min=lateness_min,
            cost=cost,
            final_soc=self.avatar.soc,
            energy_gained=energy
        )

        intent = getattr(self, "_fast_charge_intent", None)
        self._fast_charge_intent = None
        recorded_visit = intent is not None and intent[0] == station_id and self.avatar.entry_station_id == station_id
        if recorded_visit:
            origin = intent[1]
            visit_minutes = (current_time - origin["start_time"]).total_seconds() / 60
            delivery = "No metered energy delivered." if energy == 0.0 else f"Received {energy:.2f} kWh."
            # The visit's charging goal and the decision to depart have separate outcomes.
            self.memory.add_episode(
                trigger=origin["trigger"], mental_state=origin["mental_state"], decision=origin["decision"],
                outcome=f"Fast-charge visit at {station_id} ended {visit_minutes:.1f} min after dispatch. {delivery}",
                evaluation="REGRET" if energy == 0.0 else eval_result, current_time=current_time,
            )
            if self.pending_decision_context is origin:
                self.pending_decision_context = None

        # 4. ★★★ 核心：闭环检测与存储 ★★★
        if self.pending_decision_context:
            # 取出上下文
            ctx = self.pending_decision_context
            
            # 调用新接口存入 Episode
            self.memory.add_episode(
                trigger=ctx["trigger"],        # 当时为什么来充？
                mental_state=ctx["mental_state"], # 当时什么心态？
                decision=ctx["decision"],      # 做了什么决定？
                outcome=outcome_str,           # 结果如何？
                evaluation=eval_result,
                current_time=current_time,
            )
            
            print(f"🧠 [Loop Closed] {self.id}: {ctx['decision']} -> {eval_result} ({outcome_str})")
            
            # 清空 Pending，防止重复闭环
            self.pending_decision_context = None
        elif not recorded_visit:
            # 如果没有 Pending (比如是 System 1 自动进站的)，存一个普通的 Snapshot
            # 或者存一个没有 trigger 的 Episode
            self.memory.add_snapshot(
                description=f"Finished charging at {station_id}. {outcome_str}",
                importance=3,
                tags={"type": "auto_charge_report"},
                current_time=current_time,
            )

        # 5. (可选) 依然可以调用 LLM 生成一句感想 Reaction，作为补充
        # 但这一步不再是必须的，因为 Episode 已经包含了最硬核的信息
        
        # ... (清理状态)
        self.daily_expense += cost
        self.daily_energy += energy
        self.arrival_time = None

    # --- 事件回调接口 (由 Main Loop 或 SumoManager 调用) ---

    def _enter_charging_attention(self):
        if getattr(self, "_physical_stations", None) is not None:
            # The road intention ends on arrival. A later policy decision may
            # set a charge target or a wake-up time based on the session.
            self.current_mental_state = "ALERT"
            self.next_wake_up_time = None

    def _begin_charging_session(self, station, cs_manager, city_map, current_time, *, from_queue=False):
        self.state = "CHARGING"
        self.current_location = station.edge_id
        self.arrival_time = current_time
        if from_queue:
            self.avatar.charge_start_time = self.avatar.first_power_time or current_time
        else:
            self.avatar.begin_charging_session(station.id, current_time)
        self._enter_charging_attention()
        asyncio.create_task(self.react_to_arrival_async(station.id, cs_manager, city_map, current_time))
        print(f"🔌 {self.id} (🔋{self.avatar.soc:.2f}) 成功接入 {station.id}")
        self.target_station_id = None

    def _wait_at_station(self, station, current_time):
        self.state = "CHARGING"
        self.current_location = station.edge_id
        self.arrival_time = current_time
        self.avatar.begin_charging_session(station.id, current_time)
        self._enter_charging_attention()
        self.avatar.last_charging_power_kw = 0.0
        self.target_station_id = None

    def sync_charging_slot(self, cs_manager, city_map, current_time):
        if self.state != "CHARGING" or self.avatar.status != "Charging" or self.avatar.charge_start_time is not None:
            return
        station = cs_manager.get_station(self.avatar.entry_station_id)
        if station and station.has_vehicle(self.id):
            queued_since = getattr(self, "arrival_time", None)
            self._begin_charging_session(station, cs_manager, city_map, current_time,
                                         from_queue=getattr(cs_manager, "physical_protocol", False))
            if CONFIG.ablation.case_incremental_charge_delay and queued_since is not None:
                self.arrival_time = queued_since
            self.execution_stats["started_charging_from_queue"] += 1
    
    def on_arrive_at_charging_station(
        self, station_id: str, cs_manager: CSManager, city_map: CityMap,
        current_time: datetime.datetime, *, completed_road_leg: bool = False,
    ):
        """主线程回调：物理进站 + 意图验证与记忆生成"""
        station = cs_manager.get_station(station_id)
        if not station:
            self._fast_charge_intent = None
            return
        if (completed_road_leg and self.metered_driving and getattr(self, "public_recharge_return", None) is None
                and self.current_trip_idx < len(self.schedule.trips)):
            trip = self.schedule.trips[self.current_trip_idx]
            if station.edge_id == trip.dest_loc.edge_id and current_time >= trip.depart_time:
                intent = getattr(self, "_fast_charge_intent", None)
                self.on_arrive_at_destination(current_time)
                self._fast_charge_intent = intent
        if getattr(cs_manager, "physical_protocol", False) and not station.allows(self.avatar):
            self.current_location = station.edge_id
            self.state = "IDLE"
            self.target_station_id = None
            self._fast_charge_intent = None
            self.feedback_buffer = "This destination charger requires declared vehicle access."
            return

        # 0. 状态自愈：如果已经在站内，修正状态
        if station.has_vehicle(self.id):
            if CONFIG.ablation.enforce_station_occupancy:
                self.current_location = station.edge_id
                self.state = "CHARGING"
                self.target_station_id = None
                return
            print(f"⚠️ {self.id} 已在站内 ({station_id})，修正状态。")
            if self.avatar.status == "Charging":
                self.state = "CHARGING"
            else:
                self.state = "IDLE"
            self.current_location = station.edge_id
            self.target_station_id = None # 到达即销毁意图
            return

        # 1. 尝试物理进站
        if station.add_vehicle(self.avatar):
            if getattr(self, "_physical_stations", None) and self.avatar.requested_charge_soc is None:
                if station.station_type == "FCS":
                    self.avatar.requested_charge_soc = self._fast_charge_target(
                        station.edge_id, cs_manager, city_map.get_route_distance)
                elif station.station_type == "SCS" and self.target_station_id == station_id:
                    self.avatar.requested_charge_soc = self._slow_detour_target(
                        station.edge_id, self._active_trip(), cs_manager, city_map.get_route_distance)
            # --- 情况 A: 成功充上电 (Charging) ---
            if self.avatar.status == "Charging":
                self._begin_charging_session(station, cs_manager, city_map, current_time)

            elif CONFIG.ablation.enforce_station_occupancy and self.avatar.status in ("Waiting", "ParkingWithoutCharging"):
                # Acceptance into the station queue leaves the charging outcome pending.
                if self.avatar.status == "ParkingWithoutCharging":
                    self.current_mental_state = "ALERT"
                self._wait_at_station(station, current_time)

            # --- 情况 B: 没充上电，被迫纯停车 (ParkingWithoutCharging) ---
            elif self.avatar.status == "ParkingWithoutCharging":
                self.state = "IDLE"
                self.current_location = station.edge_id
                self.current_mental_state = "ALERT" # 没充上电，保持警觉
                
                # ★★★ 核心修改：意图验证 (Intent Verification) ★★★
                # 只有当这个站点就是我预定的目标时，才记为失败
                is_targeted_failure = (self.target_station_id == station_id)
                
                if is_targeted_failure:
                    print(f"📉 {self.id} 决策崩盘！目标站点 {station_id} 已满。写入 FAILURE 记忆。")
                    self.memory.add_episode(
                        trigger="Arrival at Target Station",
                        mental_state="COMMITTED", # 当时肯定是铁了心要来这的
                        decision="Charge Here",   # 之前的决定
                        outcome="Station Full (Forced Parking)",
                        evaluation="FAILURE",
                        current_time=current_time,
                    )
                else:
                    # 如果不是目标站点（比如只是路过停一下，或者回家停车），不算决策失误
                    # print(f"ℹ️ {self.id} 停入 {station_id} (满员)，无充电计划。")
                    pass
                
                # 无论是否失败，到达后清除目标锁定
                self.target_station_id = None
                self._fast_charge_intent = None

        else:
            # --- 情况 C: 进站被完全拒绝 (Access Denied) ---
            # 这种情况通常发生在 FCS 满了且不允许排队，或者逻辑错误
            print(f"❌ 进站被拒 {station_id}。强制转为 IDLE。")
            self.state = "IDLE"
            if getattr(self, "public_recharge_return", None) is not None:
                self.current_location = station.edge_id
            self.current_mental_state = "ALERT"
            
            # 如果被拒的站是目标站，这也是 Failure
            if self.target_station_id == station_id:
                self.memory.add_episode(
                    trigger="Charging Attempt",
                    mental_state="COMMITTED",
                    decision="Enter Station",
                    outcome="Access Denied",
                    evaluation="FAILURE",
                    current_time=current_time,
                )
            
            self.target_station_id = None
            self._fast_charge_intent = None

    def on_arrive_at_destination(self, current_time: datetime.datetime): 
        self._fast_charge_intent = None
        if getattr(self, "public_recharge_return", None) is not None:
            self.current_location = self.public_recharge_return.dest_loc.edge_id
            self.public_recharge_return = None
            self.avatar.requested_charge_soc = None
            self.road_trip_distance_m = 0.0
            self.trip_block_reason = None
            self.state = "IDLE"
            self.current_mental_state = "ALERT" if self.current_trip_idx < len(self.schedule.trips) else "DEEP_FOCUS"
            self.execution_stats["parking_recharge_returns"] += 1
            return
        # 记录日志
        time_str = current_time.strftime("%H:%M")
        
        # 1. 先记录刚刚完成的这一单 (此时 idx 指向的是刚跑完的行程)
        if self.current_trip_idx < len(self.schedule.trips):
            trip = self.schedule.trips[self.current_trip_idx]
            delay_min = (current_time - trip.latest_arrival_time).total_seconds() / 60
            self.current_location = trip.dest_loc.edge_id

            log_entry = {
                "trip_id": trip.trip_id,           # 新增：行程ID
                "planned_departure": trip.depart_time,
                "actual_arrival_time": current_time,
                "trip_idx": self.current_trip_idx,
                "origin": trip.origin_loc.type,
                "dest": trip.dest_loc.type,
                "arrival_soc": self.avatar.soc,
                "distance_km": self.road_trip_distance_m / 1000.0 if self.metered_driving else trip.distance_km,   # 新增：物理距离 (用于算 $/km)
                "latest_arrival_time": trip.latest_arrival_time.strftime("%H:%M"),
                "actual_arrival": current_time.strftime("%H:%M"),
                "delay_min": int(delay_min)
            }
            if getattr(self, "_physical_stations", None) is not None and not self.continuous_days:
                log_entry["nominal_departure"] = self._workday_nominal_departure(trip)
            self.daily_trip_logs.append(log_entry)
            print(f"🕒 {time_str} |🏁 {self.id} (🔋{self.avatar.soc:.2f})到达目的地 ({trip.dest_loc.type}) (Delay: {int(delay_min)}m)")

        # ★★★ 核心修复开始 ★★★
        
        # 2. 行程指针步进 (这单跑完了，指向下一单)
        self.current_trip_idx += 1
        self.road_trip_distance_m = 0.0
        self.trip_block_reason = None

        # 3. 检查是否还有下一单
        if self.current_trip_idx < len(self.schedule.trips):
            # 还有行程：保持警觉，准备下一趟
            self.state = "IDLE"
            self.current_mental_state = "ALERT" 
        else:
            # 没有行程了：回家睡觉
            # 确保物理位置定格在最后一次行程的终点
            # (上面的 self.current_location 已经更新过了，这里不需要额外操作，除非你想再次确认)
            
            self.state = "IDLE"
            self.current_mental_state = "DEEP_FOCUS" # ★★★ 只要进入这个状态，core.py 的过滤器就会拦截 LLM 调用
            
            print(f"🛌 {self.id} 已回到家中 (行程表结束)，进入深度睡眠。")
            
        # ★★★ 核心修复结束 ★★★
        
        # 4. 闭环结算逻辑 (保持不变)
        if self.pending_decision_context:
            ctx = self.pending_decision_context
            if ctx["decision"] in ["KEEP_DRIVING", "STAY", "STAY_AND_WAIT", "START_TRIP", "FORCE_DEPART"]:
                final_soc = self.avatar.soc
                lateness_min = 0
                if self.daily_trip_logs:
                    lateness_min = self.daily_trip_logs[-1].get('delay_min', 0)
                
                eval_result = self._calculate_evaluation(
                    lateness_min=max(0, lateness_min), 
                    cost=0.0,
                    final_soc=final_soc,
                    energy_gained=0.0
                )
                self.memory.add_episode(
                    trigger=ctx["trigger"],
                    mental_state=ctx["mental_state"],
                    decision=ctx["decision"],
                    outcome=f"Arrived safely. Final SoC: {final_soc*100:.1f}%",
                    evaluation=eval_result,
                    current_time=current_time,
                )
                print(f"🧠 [Loop Closed] {self.id}: {ctx['decision']} -> {eval_result}")
            self.pending_decision_context = None

    def _workday_nominal_departure(self, trip):
        original = self._nominal_departures[trip.trip_id]
        return original + timedelta(days=(trip.depart_time.date() - original.date()).days)

    def _increments_from_nominal(self, itinerary, adjustments):
        """Translate absolute offsets from the input timetable into changes to the live itinerary."""
        unit = timedelta(minutes=CONFIG.agent.schedule_shift_unit_min)
        increments = []
        for adjustment in adjustments:
            index = adjustment["trip_index"]
            if not 0 <= index < len(itinerary):
                return None
            trip = itinerary[index]
            target = self._workday_nominal_departure(trip) + adjustment["shift_units"] * unit
            increment = (target - trip.depart_time) / unit
            if not increment.is_integer():
                return None
            increments.append({"trip_index": index, "shift_units": int(increment)})
        return increments

    def _schedule_shifts_are_feasible(self, itinerary, adjustments):
        proposed = [trip.depart_time for trip in itinerary]
        seen = set()
        unit_minutes = CONFIG.agent.schedule_shift_unit_min
        for adjustment in adjustments:
            index = adjustment["trip_index"]
            minutes = adjustment["shift_units"] * unit_minutes
            if not 0 <= index < len(itinerary) or index in seen or abs(minutes) >= 24 * 60:
                return False
            seen.add(index)
            trip = itinerary[index]
            departure = trip.depart_time + timedelta(minutes=minutes)
            if departure.date() != trip.depart_time.date() or departure > trip.latest_arrival_time:
                return False
            proposed[index] = departure
        return all(first < second for first, second in zip(proposed, proposed[1:]))

    async def perform_daily_reflection_async(self, 
                                             current_time: datetime.datetime, 
                                             cs_manager: CSManager, 
                                             city_map: CityMap, 
                                             day_index: int, 
                                             logger=None,  
                                             avg_price: float = 1.0, *, day_bill=None):
        """
        [Step 4: Orchestrator] 三级反思流水线主控 (Refactored)
        流程: Accountant -> Data Collector -> Psychologist (Intent) -> Scheduler (Calc)
        """
        print(f"🌙 {self.id} 正在执行三级深度反思 (Day {day_index})...")
        
        # =========================================================
        # Stage 1: The Accountant (宏观统计)
        # =========================================================
        if day_bill is None:
            bought_cost, bought_energy = self.daily_expense, self.daily_energy
        else:
            bought_cost, bought_energy = day_bill.bought_cny, day_bill.bought_kwh
            self.daily_expense = bought_cost - day_bill.sold_cny
            self.daily_energy = bought_energy - day_bill.sold_kwh
        stats = self.planner._preprocess_daily_stats(self.daily_trip_logs, bought_cost, bought_energy, avg_price)
        fixed_appointments = CONFIG.simulation.workday_departures == "fixed"
        if fixed_appointments:
            stats["workday_departures"] = "fixed"

        freeze_learning = (CONFIG.ablation.freeze_nightly_learning or
                           (CONFIG.ablation.reset_cross_day_cognition and self.baseline_mode == "full"))
        # 快速锚定机制
        today_avg = stats.get('avg_cost_per_kwh', 0.0)
        if not freeze_learning and today_avg > 0.01:
            old_anchor = self.history_avg_price
            self.history_avg_price = CONFIG.agent.price_anchor_new * today_avg + CONFIG.agent.price_anchor_old * old_anchor
            print(f"🧠 {self.id} 价格观重塑: {old_anchor:.2f} -> {self.history_avg_price:.2f}")

        # =========================================================
        # Stage 1.5: The Data Collector (错题集)
        # =========================================================
        negative_episodes = self.memory.negative_episodes(day_index, current_time)
        
        if negative_episodes:
            print(f"📉 [Reflection] 收集到 {len(negative_episodes)} 条负面经历。")

        # =========================================================
        # Stage 2: The Psychologist (战略定调)
        # =========================================================
        # ★ 输入：Stats + Episodes
        # ★ 输出：Strategic Intent (e.g. "PRIORITIZE_TIME")
        if freeze_learning or self.baseline_mode in (*NON_LLM_MODES, "continuous_llm"):
            # [Baseline B] 完全非 LLM: 跳过心理演化 LLM，参数保持不动
            evolution = {
                "delta_anxiety": 0.0,
                "delta_price_sensitivity": 0.0,
                "new_energy_strategy": self.profile.energy_strategy,
                "strategic_intent": "FROZEN_NIGHT_UPDATE" if freeze_learning else "CONVENTIONAL_BASELINE",
                "learned_rules": [],
            }
        else:
            evolution = await self.planner._analyze_evolution_async(
                stats,
                self.profile,
                self.daily_news_archive,
                negative_episodes,
                current_time=current_time
            )
        
        # [执行性格与策略更新]
        old_a = self.profile.range_anxiety_level
        old_p = self.profile.price_sensitivity
        
        new_a = max(0.0, min(1.0, old_a + evolution['delta_anxiety']))
        new_p = max(0.0, min(1.0, old_p + evolution['delta_price_sensitivity']))
        if CONFIG.ablation.fixed_personality:
            new_a, new_p = old_a, old_p
        
        self.profile.range_anxiety_level = new_a
        self.profile.price_sensitivity = new_p
        self.profile.energy_strategy = evolution['new_energy_strategy']
        
        # [日志记录]
        if logger:
            logger.log_evolution(
                day=day_index,
                agent_id=self.id,
                role=self.profile.role_type,
                old_a=old_a, delta_a=0.0 if CONFIG.ablation.fixed_personality else evolution['delta_anxiety'], new_a=new_a,
                old_p=old_p, delta_p=0.0 if CONFIG.ablation.fixed_personality else evolution['delta_price_sensitivity'], new_p=new_p,
                insight=evolution['strategic_intent'] # 记录战略意图
            )

        # =========================================================
        # Stage 3: The Scheduler (精细计算)
        # =========================================================
        # ★ 准备数据：必须将 Trip Log 传给 Scheduler
        # self.daily_trip_logs 已经在 on_arrive_at_destination 中填充好了
        # 格式示例: [{"trip_idx": 0, "delay_min": 15, ...}]
        
        # 调用 Scheduler，传入战略意图 + 详细日志
        # A fixed-demand workday has exactly one admissible departure timetable.
        if fixed_appointments or freeze_learning or self.baseline_mode in (*NON_LLM_MODES, "continuous_llm"):
            # [Baseline B] 完全非 LLM: 跳过行程优化 LLM，日程仅做基础平移
            plan = {"trip_adjustments": []}
        else:
            plan = await self.planner._plan_schedule_async(
                self.daily_trip_logs,
                evolution['strategic_intent'],
                current_time=current_time
            )
        
        if self.continuous_days:
            unfinished = self.schedule.trips[self.current_trip_idx:]
            next_itinerary = [trip.model_copy() for trip in self.daily_itinerary]
        else:
            next_itinerary = self.schedule.trips
        for trip in next_itinerary:
            trip.depart_time += datetime.timedelta(days=1)
            trip.latest_arrival_time += datetime.timedelta(days=1)
        
        # 2. 应用精细调整 (Units -> Minutes)
        shift_log = []
        adjustments = plan["trip_adjustments"]
        if adjustments and self._physical_stations is not None and not self.continuous_days:
            adjustments = self._increments_from_nominal(next_itinerary, adjustments)
            if adjustments is None:
                self.execution_stats["schedule_plans_rejected"] += 1
                adjustments = []
        if (adjustments and getattr(self, "_physical_stations", None) is not None
                and not self._schedule_shifts_are_feasible(next_itinerary, adjustments)):
            self.execution_stats["schedule_plans_rejected"] += 1
            adjustments = []
        for adj in adjustments:
            idx = adj['trip_index']
            units = adj['shift_units']
            
            # ★ 核心转换：1 Unit = 5 Minutes
            offset_min = units * CONFIG.agent.schedule_shift_unit_min
            
            if 0 <= idx < len(next_itinerary) and offset_min != 0:
                target_trip = next_itinerary[idx]
                target_trip.depart_time += datetime.timedelta(minutes=offset_min)
                

                sign = "+" if offset_min > 0 else ""
                shift_log.append(f"T{idx}({sign}{offset_min}m)")

        if self.continuous_days:
            self.daily_itinerary = next_itinerary
            self.schedule.trips = [*unfinished, *next_itinerary]
            self.current_trip_idx = 0
            if not unfinished and self.state == "IDLE" and self.current_mental_state == "DEEP_FOCUS":
                self.current_mental_state = "ALERT"

        if shift_log:
            print(f"📈 {self.id} 行程优化: {evolution['strategic_intent']} -> [{', '.join(shift_log)}]")
        else:
            print(f"📈 {self.id} 行程保持: {evolution['strategic_intent']}")
         # =========================================================
        # ★★★ 新增：Stage 3.5 - 数据持久化 (Data Persistence) ★★★
        # =========================================================
        # 在清空 daily_trip_logs 之前，将其写入 trips.csv
        if logger:
            # 1. 计算当天总里程 (Total Distance Traveled)
            total_dist_km = sum([log.get('distance_km', 0.0) for log in self.daily_trip_logs])
            
            # 2. 计算平均每公里成本 ($/km)
            # 公式: 当天总充电花费 / 当天总行驶里程
            # 注意: 如果今天没跑或者没花钱，做容错处理
            avg_cost_per_km = 0.0
            if total_dist_km > 0.1:
                avg_cost_per_km = self.daily_expense / total_dist_km
            
            # 3. 逐条写入 CSV
            role = getattr(self.profile, 'role_type', 'Unknown')
            for trip_log in self.daily_trip_logs:
                logger.log_trip(
                    day=day_index,
                    agent_id=self.id,
                    role=role,
                    trip_data=trip_log,
                    daily_cost_per_km=avg_cost_per_km
                )
        # =========================================================
        # Stage 4: Memory & Cleanup (收尾)
        # =========================================================
        # 存入 Rule
        if not CONFIG.ablation.no_distillation:
            for rule in evolution['learned_rules']:
                self.memory.add_heuristic(rule_text=rule, day_index=day_index, current_time=current_time)
            
        # 存入 Summary
        currency = "CNY " if day_bill is not None and self._physical_stations is not None else "$"
        summary_text = (
            f"Day {day_index} Summary: Cost {currency}{self.daily_expense:.2f}, "
            f"Delay {stats['total_delay_min']}m. "
            f"Intent: {evolution['strategic_intent']}. "
            f"Shifts: {', '.join(shift_log) if shift_log else 'None'}."
        )
        self.memory.add_snapshot(
            description=summary_text,
            importance=8,
            tags={"type": "daily_summary", "day": day_index},
            current_time=current_time,
        )
        
        # 清理
        self.daily_expense = 0.0
        self.daily_energy = 0.0
        self.daily_trip_logs = []
        self.daily_news_archive = []

    def _calculate_evaluation(self, lateness_min: int, cost: float, final_soc: float, energy_gained: float = 0) -> str:
        """
        [科研级效用评价函数] Utility-based Assessment
        基于 Agent 的个性特征 (Profile)，计算当前结果的主观效用得分，并映射为评价标签。
        
        Utility = w_time * (-Delay) + w_money * (-Cost) + w_anxiety * (SoC_Comfort) + w_gain * Energy
        """
        # --- 1. 确定权重 (Weights) ---
        w_time = CONFIG.agent.w_time_base
        w_money = CONFIG.agent.w_money_base
        w_anxiety = CONFIG.agent.w_anxiety_base

        # ★ [消融 C] 参数统一: uniform_numeric_params=True 时用固定标签选权重
        eff_role = CONFIG.ablation.uniform_param_role if CONFIG.ablation.uniform_numeric_params else self.profile.role_type
        eff_price_trait = CONFIG.ablation.uniform_param_price_trait if CONFIG.ablation.uniform_numeric_params else self.profile.price_trait
        eff_anxiety_trait = CONFIG.ablation.uniform_param_anxiety_trait if CONFIG.ablation.uniform_numeric_params else self.profile.anxiety_trait

        # 根据角色调整时间权重
        if eff_role == "COMMUTER":
            w_time = CONFIG.agent.w_time_commuter # 通勤者极其看重时间
        elif eff_role == "GIG_WORKER":
            w_time = CONFIG.agent.w_time_gig # 网约车也看重，但不如通勤者死板

        # 根据性格调整金钱权重
        if eff_price_trait == "SENSITIVE":
            w_money = CONFIG.agent.w_money_sensitive # 吝啬鬼
        else:
            w_money = CONFIG.agent.w_money_insensitive # 土豪

        # 根据性格调整焦虑权重
        if eff_anxiety_trait == "ANXIOUS":
            w_anxiety = CONFIG.agent.w_anxiety_anxious
        else:
            w_anxiety = CONFIG.agent.w_anxiety_calm

        # --- 2. 计算各项得分 (Scores) ---
        # A. 时间项 (Time Utility): 迟到惩罚
        # 迟到 1分钟 = -1分 (基准)
        u_time = CONFIG.agent.u_time_per_min * max(0, lateness_min) * w_time

        # B. 金钱项 (Cost Utility): 花费惩罚
        # 花费 $1 = -2分 (基准: 假设$1的痛感约等于迟到2分钟)
        u_cost = CONFIG.agent.u_cost_per_dollar * cost * w_money

        # C. 电量项 (SoC Utility): 安全感奖励/惩罚
        # 这是一个非线性函数：电量越低惩罚越重，电量高了奖励边际递减
        # 基准线是 20%
        if final_soc < 0.2:
            # 极度恐慌区：每少 1% 扣 50分
            u_soc = CONFIG.agent.u_soc_critical_scale * (0.2 - final_soc) * 100 * w_anxiety
        elif final_soc < 0.5:
            # 舒适爬坡区：每多 1% 加 1分
            u_soc = CONFIG.agent.u_soc_climb * (final_soc - 0.2) * 100 * w_anxiety
        else:
            # 饱和区：奖励很少
            u_soc = CONFIG.agent.u_soc_saturated * w_anxiety # 固定奖励

        # D. 补能效率项 (Gain Utility): 只要充进电了就是好事
        # 避免出现“为了不花钱不迟到所以干脆不充电”的逻辑漏洞
        u_gain = 0
        if energy_gained > 0:
            u_gain = CONFIG.agent.u_gain_per_kwh * energy_gained # 每充1度电给5分基础分

        # --- 3. 总效用汇总 ---
        total_utility = u_time + u_cost + u_soc + u_gain

        # --- 4. 标签映射 (Mapping) ---
        # 这些阈值可能需要根据实验微调，这里给出一组经验值
        if total_utility < CONFIG.agent.eval_failure:
            return "FAILURE" # 严重崩盘 (如迟到30分钟+没电)
        elif total_utility < CONFIG.agent.eval_regret:
            return "REGRET"  # 感觉亏了 (如贵了点或者晚了点)
        elif total_utility < CONFIG.agent.eval_acceptable:
            return "ACCEPTABLE" # 不功不过
        else:
            return "SUCCESS" # 赚到了
