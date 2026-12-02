# scripts/main.py
import sys
import os
import time
import datetime
import math
import asyncio # ★ 引入 asyncio
from collections import Counter, defaultdict
from itertools import zip_longest
import random
from pathlib import Path
from typing import List

# ==========================================
# 1. 环境路径配置
# ==========================================
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent
sys.path.append(str(project_root))
if __name__ == "__main__":
    from scripts.run_local import main as run_local_main
    raise SystemExit(run_local_main())
from config import CONFIG

# ==========================================
# 2. 模块导入
# ==========================================
from src.env.stations import CSManager
from src.env.map import CityMap
from src.env.sumo_interface import SumoManager
from src.agent.factory import AgentFactory
from src.agent.core import SimulationAgent
from src.env.grid_manager import GridManager 
from src.agent.npc import NPCAgent 
from src.agent.memory import MemoryStream
from src.agent.planner import Planner
import json
from src.utils.logger import SimulationLogger
from src.utils.run_record import RunRecorder
from src.utils.repeated_workday import RepeatedWorkday
from src.utils import buffered_csv
import sys # 确保引入了 sys
from src.env.traci_backend import traci
# ★★★ 配置：最大并发数 ★★★
# 免费版 Gemini 建议设置在 2-5 之间，付费版可以更高
MAX_API_CONCURRENCY = CONFIG.simulation.max_api_concurrency


async def await_all(tasks):
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results

class LoggerWriter:
    def __init__(self, file_path, stream=None, mode="w", shared_log=None):
        self.terminal = stream if stream is not None else sys.stdout  # 保存原本的输出句柄
        # 支持复用已有文件句柄 (stdout/stderr 共写同一文件，避免多句柄冲突)
        self.log = shared_log if shared_log is not None else open(file_path, mode, encoding='utf-8')

    def write(self, message):
        self.terminal.write(message) # 写到屏幕 (终端)
        self.log.write(message)      # 写到文件
        if os.environ.get("DUALSYS_OPTIMIZE", "1") == "0":
            self.log.flush()

    def flush(self):
        # 必须实现 flush 方法，因为 print 经常会调用它
        self.terminal.flush()
        self.log.flush()

def select_decision_cohort(agents, count, seed):
    if count is None:
        return {profile.agent_id for profile, _ in agents}
    if not 0 <= count <= len(agents):
        raise ValueError("Policy vehicle count exceeds the controlled fleet")
    groups = defaultdict(list)
    for profile, _ in agents:
        groups[(profile.role_type, profile.price_trait, profile.anxiety_trait)].append(profile.agent_id)
    rng = random.Random(seed)
    pools = [sorted(groups[key]) for key in sorted(groups)]
    for pool in pools:
        rng.shuffle(pool)
    ordered = [name for row in zip_longest(*pools) for name in row if name is not None]
    return set(ordered[:count])


class MultiAgentSimulation:
    def __init__(self, agents_file: str = CONFIG.paths.agents_file, npcs_file_rel: str = CONFIG.paths.npcs_file):

                # 4. 日志与并发控制
        self.foundation_inputs = CONFIG.paths.input_set == "foundation"
        self.logger = SimulationLogger(metered_sessions=self.foundation_inputs)
        # ★★★ 信号量：控制同时飞向 Google 的请求数量 ★★★
        self.semaphore = asyncio.Semaphore(MAX_API_CONCURRENCY)
        
        print(f"📊 数据记录于: {self.logger.base_dir}")
        print(f"🚀 异步仿真引擎就绪，最大并发数: {MAX_API_CONCURRENCY}")


         # ==========================================
        # ★★★ 新增：启动控制台日志保存 ★★★
        # ==========================================
        # 1. 定义日志文件路径 (存到本次运行的 results/xxx/console.log 中)
        console_log_path = self.logger.base_dir / "console_output.log"
        
        # 2. 将系统标准输出 (print) 重定向到我们的 LoggerWriter
        # 这样以后所有的 print() 都会自动同时写入文件和屏幕
        _console = LoggerWriter(console_log_path, stream=sys.stdout, mode="w")
        self.console_log = _console.log
        sys.stdout = _console
        # 3. stderr 也接入同一文件 (追加同一句柄)，traceback/异常也能落盘
        #    (例如 CRITICAL ERROR 的 traceback.print_exc 默认写 stderr)
        sys.stderr = LoggerWriter(console_log_path, stream=sys.stderr, shared_log=_console.log)

         # ==========================================
        # ★★★ 新增：将 CSV 路径注入到 MemoryStream 类 ★★★
        # ==========================================
        # 这样所有的 Agent 实例都能自动往这个路径写文件
        MemoryStream.set_log_path(self.logger.memory_csv_path)
        # ★ 向量库也随本次运行独立 (results/<时间戳>/chroma_db)，防止跨运行累积/记忆污染
        MemoryStream.set_db_path(self.logger.base_dir / "chroma_db")

        # ★ [阶段1 埋点] 将 Logger 注入 Planner 类 (LLM 用量日志复用全局单例)
        Planner.set_logger(self.logger)
        Planner.set_api_semaphore(asyncio.Semaphore(MAX_API_CONCURRENCY))
        self.recorder = RunRecorder(self.logger.base_dir, CONFIG, project_root)
        self.metered_physical_intervals = self.recorder.protocol.get("metered_physical_intervals", False)
        self.metered_driving = self.recorder.protocol.get(
            "road_odometer_energy", self.recorder.protocol.get("sumo_odometer_energy", False))
        self.continuous_days = CONFIG.simulation.day_boundary == "continuous"
        self.track_physical_days = self.metered_physical_intervals and self.metered_driving
        self.road_ledger_key = f"{CONFIG.simulation.traffic_engine}_road_use"
        Planner.set_run_recorder(self.recorder)
        MemoryStream.set_journal(self.recorder)
        MemoryStream.set_current_day(1)

        print(f"📊 数据记录于: {self.logger.base_dir}")

        # 1. 基础设施初始化
        self.sumo_net_file = CONFIG.paths.net_file
        self.city_map = CityMap(
            net_file=self.sumo_net_file,
            taz_file=CONFIG.paths.taz_file,
            type_file=CONFIG.paths.type_file,
            deterministic_locations=self.metered_driving,
            read_signal_programs=CONFIG.simulation.traffic_engine == "uxsim",
        )
        self.cs_manager = CSManager(
            station_file=CONFIG.paths.station_file, physical_protocol=self.foundation_inputs,
        )
        if self.foundation_inputs:
            for station in self.cs_manager.stations.values():
                if not self.city_map.net.hasEdge(station.edge_id):
                    raise ValueError(f"{station.id}: unknown road edge {station.edge_id}")
        
        if CONFIG.simulation.traffic_engine == "uxsim":
            from src.env.uxsim_interface import UXsimManager

            self.sumo = UXsimManager(self.city_map.net, track_distance=self.metered_driving)
            for station in self.cs_manager.stations.values():
                if not self.sumo.has_location(station.edge_id):
                    raise ValueError(f"{station.id}: UXsim station road {station.edge_id!r} is not usable by cars")
        else:
            self.sumo = SumoManager(
                net_file=self.sumo_net_file, gui=CONFIG.simulation.sumo_gui,
                observation_dir=self.logger.base_dir / "sumo" if self.metered_physical_intervals else None,
                track_distance=self.metered_driving,
            )
        self.sumo.start()
        if self.metered_driving:
            self.city_map.native_route_length_km = self.sumo.route_length_km
        
        # 电网
        print("⚡ 初始化智能电网系统...")
        self.grid_manager = GridManager(
            grid_file=CONFIG.paths.grid_file,
            cs_manager=self.cs_manager,
            price_window_per_step=self.recorder.protocol.get("price_window_per_step", False),
            strict=self.foundation_inputs,
        )
        if self.foundation_inputs:
            solver = self.grid_manager.solver
            self.recorder.manifest["distribution_network"] = {
                "base_kv": solver.base_kv,
                "slack_voltage_pu": {solver.bus_ids[i]: v for i, v in solver.roots.items()},
                "days": [],
            }

        # 2. Agent 加载
        self.factory = AgentFactory(self.city_map)
        self.current_time = datetime.datetime.combine(CONFIG.simulation.base_date, datetime.time(0, 0, 0))
        
        self.agents: List[SimulationAgent] = []
        planned_km = self.sumo.route_length_km if self.metered_driving else None
        loaded_data = self.factory.load_agents_from_file(agents_file, route_length_km=planned_km)
        
        cohort_seed = CONFIG.simulation.policy_cohort_seed
        if cohort_seed is None:
            cohort_seed = CONFIG.generation.agents_seed
        policy_cohort = select_decision_cohort(loaded_data, CONFIG.simulation.policy_vehicles, cohort_seed)
        for profile, schedule in loaded_data:
            agent = SimulationAgent(
                profile, schedule, self.current_time,
                guarded_execution=self.recorder.protocol.get("guarded_execution", False),
                charge_departure_commitment=self.recorder.protocol.get("charge_departure_commitment", False),
                use_remaining_route=self.recorder.protocol.get("use_remaining_route", False),
                timed_charge_recheck=self.recorder.protocol.get("timed_charge_recheck", False),
                metered_driving=self.metered_driving, continuous_days=self.continuous_days,
                physical_stations=self.cs_manager if self.foundation_inputs else None,
                physical_sumo=self.sumo if self.foundation_inputs else None,
                road=self.sumo,
                baseline_mode=None if profile.agent_id in policy_cohort else "pure_rule",
            )
            if self.foundation_inputs:
                self.cs_manager.validate_destination_access(agent.avatar)
            self.agents.append(agent)
            
        self.recorder.manifest["decision_population"] = {
            "policies": dict(Counter(agent.baseline_mode for agent in self.agents)),
            "selected_vehicle_ids": sorted(policy_cohort),
        }
        self._agents_by_id = {}
        for agent in self.agents:
            self._agents_by_id.setdefault(agent.id, agent)
        print(f"✅ 世界创建完毕，共 {len(self.agents)} 个 Agent 已就绪。")

        # 3. NPC 加载
        self.npcs: List[NPCAgent] = []
        npcs_data_list = []
        npcs_path = project_root / npcs_file_rel
        npcs_data_list = []
        if npcs_path.exists():
            print(f"🤖 正在加载 NPC...")
            with open(npcs_path, 'r', encoding='utf-8') as f:
                npcs_data_list = json.load(f)
            seen_ids = set(self._agents_by_id)
            for item in npcs_data_list:
                if self.foundation_inputs and "is_electric" not in item:
                    raise ValueError(f"{item['id']}: declare is_electric in the foundation vehicle input")
                if self.metered_driving:
                    vehicle_id = item["id"]
                    if vehicle_id in seen_ids:
                        raise ValueError(f"Duplicate vehicle ID: {vehicle_id}")
                    seen_ids.add(vehicle_id)
                    home, work = item["initial_edge_id"], item.get("work_edge_id")
                    if not self.city_map.net.hasEdge(home):
                        raise ValueError(f"{vehicle_id}: unknown home edge {home}")
                    if "planned_trips" in item:
                        origin = home
                        for leg in item["planned_trips"]:
                            end = leg["destination_edge"]
                            if (origin == end or not self.city_map.net.hasEdge(end)
                                    or not math.isfinite(planned_km(origin, end))):
                                raise ValueError(f"{vehicle_id}: invalid planned leg {origin} -> {end}")
                            origin = end
                    elif item.get("role_type", "COMMUTER") == "COMMUTER":
                        if not work or home == work or not self.city_map.net.hasEdge(work):
                            raise ValueError(f"{vehicle_id}: invalid work edge {work}")
                        if not (math.isfinite(planned_km(home, work)) and math.isfinite(planned_km(work, home))):
                            raise ValueError(f"{vehicle_id}: commute has an unreachable leg")
                npc = NPCAgent(
                    npc_id=item['id'],
                    role_type=item.get('role_type', 'COMMUTER'), # ★ 新增
                    strategy=item['strategy'],
                    initial_soc=item['initial_soc'] if item.get('is_electric', True) else 0.0,
                    initial_edge_id=item['initial_edge_id'],
                    work_edge_id=item.get('work_edge_id'),
                    max_daily_trips=item.get('max_daily_trips', CONFIG.npc.max_daily_trips_default), # ★ 新增
                    consumption_rate=item.get('consumption_rate', CONFIG.npc.consumption_rate_default),
                    seed=item.get('seed', CONFIG.generation.npcs_seed),
                    capacity=item.get('capacity', CONFIG.npc.capacity_kwh),
                    first_trip_time=item.get('first_trip_time', "08:00"),
                    return_trip_time=item.get('return_trip_time'),
                    is_electric=item.get('is_electric', True),
                    planned_trips=item.get('planned_trips'), continuous_days=self.continuous_days,
                    destination_charging=item.get("destination_charging"),
                    max_slow_power_kw=item.get("max_slow_power_kw", CONFIG.vehicle.max_slow_power_kw),
                    physical_protocol=self.foundation_inputs,
                    road=self.sumo,
                )
                if self.foundation_inputs:
                    self.cs_manager.validate_destination_access(npc.avatar)
                self.npcs.append(npc)
        self.npcs.sort(key=lambda npc: npc.id)
        if (CONFIG.simulation.traffic_engine == "sumo"
                and CONFIG.simulation.sumo_background_routing == "adaptive"):
            self.sumo.use_adaptive_background_routes(npc.id for npc in self.npcs if not npc.is_electric)
        background_departures = Counter(
            departure[0] for npc in self.npcs for departure, _ in (npc.planned_trips or ())
        )
        self.recorder.manifest["background_traffic"] = {
            "vehicles": len(self.npcs),
            "electric_vehicles": sum(npc.is_electric for npc in self.npcs),
            "vehicles_with_explicit_powertrain": sum("is_electric" in item for item in npcs_data_list),
            "implicit_destination_charging": not self.metered_physical_intervals,
            "vehicles_with_destination_access": sum(bool(npc.avatar.destination_charging) for npc in self.npcs),
            "vehicles_with_planned_itineraries": sum(npc.planned_trips is not None for npc in self.npcs),
            "planned_departures_by_hour": [background_departures[hour] for hour in range(24)],
        }

         # ★★★ 新增调试代码 ★★★
        print(f"🕵️ [DEBUG] 内存中已加载 {len(self.npcs)} 个 NPC 对象。")
        if len(self.npcs) > 0:
            print(f"   - 第一个 NPC ID: {self.npcs[0].id}")
            print(f"   - 它的出发逻辑: Role={self.npcs[0].role_type}, IDLE={self.npcs[0].state=='IDLE'}")


        
        if self.metered_driving:
            self._electric_vehicles = {a.id: a.avatar for a in self.agents}
            self._electric_vehicles.update((npc.id, npc.avatar) for npc in self.npcs if npc.is_electric)
            self._npcs_by_id = {npc.id: npc for npc in self.npcs}
            self.recorder.manifest[self.road_ledger_key] = {
                "controlled_vehicles": len(self.agents),
                "activity_anchor_from_edge_start_m": CONFIG.vehicle.length_m,
                "departure_lane": "best",
                "background_vehicles_by_role": dict(Counter(npc.role_type for npc in self.npcs)),
                "days": [],
            }

        self.billing_vehicles = [a.avatar for a in self.agents] + [n.avatar for n in self.npcs if n.is_electric]
        self.repeated_workday = None
        if CONFIG.ablation.reset_cross_day_cognition or os.environ.get("DUALSYS_MEASURE_REPEATED_WORKDAY") == "1":
            if self.continuous_days or CONFIG.ablation.baseline_mode != "full" or CONFIG.ablation.disable_memory:
                raise ValueError("The repeated-workday comparison requires physical resets and a memory-enabled full model")
            self.repeated_workday = RepeatedWorkday(self.agents, self.logger.base_dir,
                                                    CONFIG.ablation.reset_cross_day_cognition)
    # ★★★ 修改点 1: 变为异步方法 ★★★
    async def run(self, days: int = CONFIG.simulation.days):
        """
        异步主运行循环
        """
        sim = CONFIG.simulation
        step_minutes = sim.step_minutes
        traffic_ticks = sim.traffic_ticks_per_step
        base_date = sim.base_date
        print(f"仿真配置: {days} 天, 日界方式 {sim.day_boundary}, 每步 {step_minutes} 分钟")
        abl = CONFIG.ablation
        print("🧪 ═══ 决策引擎与消融开关 (Ablation) ═══")
        print(f"   baseline_mode (决策引擎)        = {abl.baseline_mode}")
        print(f"   no_cognitive_state (认知状态剥离) = {abl.baseline_no_cognitive_state}")
        print(f"   disable_memory (关闭记忆)        = {abl.disable_memory}")
        print(f"   disable_pydantic (关Pydantic校验) = {abl.disable_pydantic_validation}")
        print(f"   disable_fsm (关FSM拦截)          = {abl.disable_fsm_intercept}")
        print(f"   uniform_persona (统一画像)       = {abl.uniform_persona}")
        print(f"   uniform_numeric_params (统一参数) = {abl.uniform_numeric_params}")
        print("🎲 ═══ 随机种子 ═══")
        print(f"   agents_seed = {CONFIG.generation.agents_seed}   npcs_seed = {CONFIG.generation.npcs_seed}")
        print("🗺️  ═══ 运行规模 ═══")
        print(f"   案例 = {CONFIG.paths.case_name}   天数 = {CONFIG.simulation.days}   LLM并发 = {MAX_API_CONCURRENCY}")
        print("=" * 70 + "\n")

        error = None
        try:
            run_start = time.time()
            for day in range(days):
                day_start = time.time()

                current_date = base_date + datetime.timedelta(days=day)
                start_hour, end_hour = sim.day_window(day, days)
                daily_steps = sim.steps_in_window(start_hour, end_hour)
                self.current_time = datetime.datetime.combine(current_date, datetime.time(start_hour))
                current_day_idx = day + 1
                print(f"\n🌞🌞🌞 === 第 {day + 1}/{days} 天开始 ({self.current_time.date()}) === 🌞🌞🌞")
                if day > 0 and not self.continuous_days:
                    self.sumo.reload()
                # 1. 更新 Logger 状态
                self.logger.set_day(current_day_idx)
                
                # 2. 更新 Memory 全局状态
                MemoryStream.set_current_day(current_day_idx)
                # ★ [阶段1 埋点] 同步 Planner 的当前天数 (LLM 用量日志 Day 列)
                Planner.set_current_day(current_day_idx)
                if self.repeated_workday:
                    self.repeated_workday.prepare(current_day_idx, self.current_time)
                if not self.continuous_days:
                     # 2. 强制重置所有 Agent 的 SoC 及 认知状态
                    print("🔋 [System] 正在执行每日 SoC 重置 & 认知缓存清理...")
                    # ★★★ 新增：重置电网历史 ★★★
                    self.grid_manager.reset()
                    for agent in self.agents:
                        # [物理重置]
                        original_soc = agent.schedule.initial_soc
                        if self.foundation_inputs:
                            agent.avatar.reset_physical_state(original_soc)
                            agent.arrival_time = None
                            agent._paper_event_signature = None
                            agent.trip_block_reason = None
                        else:
                            agent.avatar.soc = original_soc
                    
                        # ★★★ 核心修复 1: 重置行程指针 ★★★
                        agent.current_trip_idx = 0
                        agent.road_trip_distance_m = 0.0
                        agent.current_position_xy = (0.0, 0.0)  # No road position has been sampled today.
                    
                        # ★★★ 核心修复 2: 强制瞬移回起点 (Home) ★★★
                        # 如果不加这行，Agent 第二天会从昨天最后的位置开始。
                        # 为了实验严谨性（每天都是新的一天），通常建议重置位置。
                        if agent.schedule.trips:
                            start_edge = agent.schedule.trips[0].origin_loc.edge_id
                            agent.current_location = start_edge
                            # 甚至需要通知 SUMO 移除旧车（如果还在的话），但这在下方“幽灵车清理”里会处理
                    
                        # [状态机重置]
                        agent.state = "IDLE"      # 强制回城
                        agent.target_station_id = None
                        agent.last_decision = None
                        agent.is_thinking = False # 防止锁死
                        agent.public_recharge_plan = None
                        agent.public_recharge_check = None
                        agent.public_recharge_return = None
                        agent.deferred_recharge_trip_index = None
                        agent.routine_recharge_plan = None
                    
                        # [认知重置]
                        agent.current_mental_state = "ALERT" # 早上醒来保持清醒
                        agent.feedback_buffer = None  # 清除昨天的失败反馈
                        if agent.guarded_execution:
                            agent.next_wake_up_time = None
                    
                        # [清理收件箱]
                        agent.news_inbox = []
                        agent.daily_news_archive = [] # 昨天的旧闻归档也清空
                    
                        # [清理缓存变量]
                        agent.expected_price = None
                        agent.expected_queue = None
                        agent.target_soc_trigger = None
                        agent.pending_decision_context = None # 清除未闭环的决策
                        agent._fast_charge_intent = None
                    
                        # 注意：daily_expense 和 daily_trip_logs 已经在 perform_daily_reflection 后清空了
                        # 但为了双重保险，可以在这里再清一次
                        agent.daily_trip_logs = [] 
                    
                    print(f"✅ 全员重置完毕。\n")
                
                for vehicle in self.billing_vehicles:
                    vehicle.start_billing_day()
                self._road_totals = {"controlled": Counter(), "background": Counter()}
                first_leg_number = self.sumo.scheduled_legs if self.metered_driving else 0
                if sim.traffic_engine == "uxsim":
                    opening_traffic = self.sumo.traffic_counters()
                    self._daily_mileage_m = Counter()
                if self.foundation_inputs and start_hour == 0 and (not self.continuous_days or day == 0):
                    for agent in self.agents:
                        agent.initialize_opening_charge(self.current_time, step_minutes, self.cs_manager)
                start_state = self._physical_state() if self.track_physical_days else None
                if self.repeated_workday:
                    self.repeated_workday.record(current_day_idx, "opening")
                charged_kwh = Counter()
                grid_status_counts = Counter()
                lowest_voltage = math.inf
                critical_voltage_steps = line_overload_steps = 0

                for step in range(daily_steps):
                    # self._print_stats()
                    interval_start = self.current_time
                    self.current_time += datetime.timedelta(minutes=step_minutes)
                    arrived_sumo_ids = set() if self.metered_physical_intervals else None
                    if self.metered_physical_intervals:
                        # Settle the elapsed interval before arrivals can join a charger.
                        self.cs_manager.update_all(step_minutes, interval_start, metered=True)
                    
                    # --- [Phase 1: 物理世界同步更新] ---
                    # 这一步是计算密集的，不需要异步，必须按顺序执行
                    
                    for tick in range(traffic_ticks):
                        native_arrivals = self.sumo.step()
                        collision_removals = self.sumo.collision_removals if sim.traffic_engine == "sumo" else ()
                        # 检查到达事件 (同步状态流转)
                        event_time = self.current_time
                        if native_arrivals or collision_removals:
                            event_time = interval_start + datetime.timedelta(seconds=(tick + 1) * sim.traffic_step_seconds)
                        for vehicle_id in collision_removals:
                            self._settle_driving_distance(vehicle_id, event_time, arrived=True)
                            agent = self._agents_by_id.get(vehicle_id)
                            group = "controlled" if agent is not None else "background"
                            self._road_totals[group]["collision_removals"] += 1
                            if agent is not None:
                                agent.trip_block_reason = "collision_removal"
                        arrivals = self._check_sumo_events(event_time, native_arrivals)
                        if arrived_sumo_ids is not None:
                            arrived_sumo_ids.update(arrivals)
                    
                    # 2. 幽灵车/死锁清理机制
                    active_sumo_ids = set(self.sumo.active_ids())
                    pending_sumo_ids = self.sumo.pending_trip_ids()
                    if self.metered_driving:
                        for vehicle_id in active_sumo_ids:
                            self._settle_driving_distance(vehicle_id, self.current_time)
                    # # ★ 新增：获取正在排队进场的车

                    for agent in self.agents:
                        if agent.state in ["DRIVING", "DRIVING_TO_CHARGE"]:
                            if agent.id not in active_sumo_ids and agent.id not in pending_sumo_ids:
                                if self.metered_physical_intervals or abl.enforce_station_occupancy:
                                    agent.state = "INCOMPLETE" if self.metered_driving else "IDLE"
                                    agent.current_mental_state = "ALERT"
                                    agent.target_station_id = None
                                    agent.feedback_buffer = ("Vehicle missing before a SUMO arrival event."
                                                             if sim.traffic_engine == "sumo" else
                                                             "Vehicle missing before a UXsim arrival event.")
                                    agent.execution_stats["unconfirmed_arrivals"] += 1
                                    continue
                                print(f"👻 修正幽灵状态: {agent.id} 已不在路网，强制结算到达。")
                                if agent.state == "DRIVING_TO_CHARGE":
                                    # 尝试在当前位置找桩
                                    station = self.cs_manager.find_station_on_edge(agent.current_location)
                                    if station:
                                        agent.on_arrive_at_charging_station(station.id, self.cs_manager, self.city_map, self.current_time)
                                    else:
                                        # 如果没桩也没车，只能强制 IDLE
                                        agent.state = "IDLE"
                                        agent.current_mental_state = "ALERT"
                                else:
                                    agent.on_arrive_at_destination(self.current_time)
                    # ==========================================

                    # 2. 设施状态更新
                    if abl.enforce_station_occupancy:
                        for agent in self.agents:
                            agent.sync_charging_slot(self.cs_manager, self.city_map, self.current_time)
                    if self.metered_physical_intervals:
                        self.grid_manager.update_power_flow(interval_start, interval_minutes=step_minutes)
                        if self.track_physical_days:
                            _, agent_mw, background_mw = self.grid_manager.interval_load_mw
                            charged_kwh["controlled"] += agent_mw * 1000 * step_minutes / 60
                            charged_kwh["background"] += background_mw * 1000 * step_minutes / 60
                    else:
                        self.cs_manager.update_all(step_minutes, self.current_time)
                        self.grid_manager.update_power_flow(self.current_time)
                    self.grid_manager.apply_smart_charging() # 如下发限流指令

                    # ==========================================
                    # ★★★ 新增：新闻广播系统 ★★★
                    # ==========================================
                    # 1. 电网生成新闻
                    grid_news = self.grid_manager.detect_and_generate_events(self.current_time)
                    
                    # 2. 如果有新闻，分发给所有 Agent
                    if grid_news:
                        print(f"📢 [Broadcast] 广播 {len(grid_news)} 条紧急通知给全员。")
                        for agent in self.agents:
                            for msg in grid_news:
                                agent.receive_news(msg, self.current_time)
                    # ==========================================

                    # 3. NPC 行为 (规则驱动，无需 LLM)
                    for npc in self.npcs:
                        npc.update(
                            self.cs_manager, self.city_map, self.sumo, step_minutes, self.current_time, self.logger,
                            arrived_ids=arrived_sumo_ids,
                            active_ids=active_sumo_ids if arrived_sumo_ids is not None else None,
                            pending_ids=pending_sumo_ids,
                        )

                    # --- [Phase 2: Agent 物理更新] ---
                    # 先更新电量、位置等物理状态

                    # ==========================================
                    # ★★★ 新增：采集全路网宏观交通指标 ★★★
                    # ==========================================
                    # 1. 获取所有活跃车辆 ID
                    active_veh_ids = self.sumo.get_active_vehicles()
                    total_vehs = len(active_veh_ids)
                    
                    # 2. 统计速度与拥堵
                    # 严谨计算：遍历所有车辆获取实时速度
                    # 注意：getSpeed 返回 m/s
                    current_speeds_mps = []
                    halting_count = 0
                    
                    # 批量获取以提升性能 (如果车特别多，这比逐个调用快)
                    # 如果车辆数 < 1000，直接循环也没问题
                    for veh_id in active_veh_ids:
                        try:
                            speed = self.sumo.vehicle_speed(veh_id)
                            # 过滤无效数据 (比如车刚离开瞬间返回 -1073741824.0)
                            if speed >= 0:
                                current_speeds_mps.append(speed)
                                # 定义拥堵：速度小于 0.1 m/s (约等于停车)
                                if speed < 0.1:
                                    halting_count += 1
                        except (traci.exceptions.TraCIException, KeyError):
                            # 车辆可能在这一微秒刚好离开路网
                            continue
                            
                    # 3. 计算宏观平均值
                    net_mean_speed_kmh = 0.0
                    if current_speeds_mps:
                        # 算术平均速度 (Time Mean Speed)
                        avg_mps = sum(current_speeds_mps) / len(current_speeds_mps)
                        net_mean_speed_kmh = avg_mps * 3.6
                    
                    # 4. 写入日志
                    # 确保只在每分钟记录一次，避免 I/O 瓶颈
                    time_str = self.current_time.strftime("%H:%M")
                    self.logger.log_traffic_stats(
                        time_str=time_str,
                        active_count=total_vehs,
                        halting_count=halting_count,
                        mean_speed_kmh=net_mean_speed_kmh
                    )

                    # ==========================================
                    # ★★★ 新增：统计 8 种原型的实时充电负荷 ★★★
                    # ==========================================
                    # 1. 初始化容器 (注意：必须是列表 []，不能是字典 {})
                    current_loads = [] 
                    
                    # 2. 遍历所有 Agent 收集数据
                    for agent in self.agents:
                        # 构造原型标签
                        tag = f"{agent.profile.role_type}_{agent.profile.price_trait}_{agent.profile.anxiety_trait}"
                        
                        # 获取物理功率 (Station 代码修改后，这里直接读即可)
                        power = agent.avatar.last_charging_power_kw
                        
                        # 添加到列表 (Agent_ID, Archetype, Power)
                        current_loads.append((agent.id, tag, power))
                        
                    # 3. 写入日志 (注意：调用的是 log_individual_loads)
                    time_str = self.current_time.strftime("%H:%M")
                    # 确保你的 logger.py 里已经有了 log_individual_loads 方法
                    self.logger.log_individual_loads(time_str, current_loads)

                    # --- [Phase 3: Agent 认知更新 (异步并发)] ---
                    # 收集所有需要思考的 Agent 任务
                    await MemoryStream.drain_pending()
                    tasks = []
                    for agent in self.agents:
                        task = asyncio.create_task(
                            agent.update_state_machine(
                                current_time=self.current_time,
                                dt_minutes=step_minutes,
                                cs_manager=self.cs_manager,
                                grid_manager=self.grid_manager,
                                sumo_manager=self.sumo,
                                city_map=self.city_map,
                                semaphore=self.semaphore,
                                logger=self.logger
                            )
                        )
                        tasks.append(task)
                    
                    if tasks:
                        await await_all(tasks)
                    await MemoryStream.drain_pending()
                    # 每分钟记录一次轨迹 (生成 agent_trajectories.csv)
                        # ★★★ 新增：记录所有 Agent 的轨迹 ★★★
                    # ★★★ 修复点：将 time_str 的定义移到 if 外面，确保每一帧都有值 ★★★
                    time_str = self.current_time.strftime("%H:%M")
                    
                    # 1. 记录所有 Agent 的轨迹 (每一帧都记，这样曲线才平滑)
                    # 确保 SimulationLogger 里有 log_trajectory 方法 (之前加过)
                    if hasattr(self.logger, 'log_trajectory'):
                        for agent in self.agents:
                            self.logger.log_trajectory(time_str, agent)
                            # ★★★ 新增：记录完立刻复位锁存器 ★★★
                            agent.has_thought_this_step = False
                    # 2. 记录电网和站点数据 (建议每一帧都记，或者你可以保留 if step % 60 == 0)
                    # 这里为了数据完整性，建议每分钟记录一次
                    real_total_load = self.grid_manager.get_total_system_load()
                    
                    current_mult = self.grid_manager.get_current_multiplier()
                    self.logger.log_grid(
                        time_str, 
                        self.grid_manager.min_voltage, 
                        real_total_load, # <--- 传这个真的总负荷
                        current_mult
                    )
                    
                    if self.grid_manager.interval_load_mw is not None:
                        curtailed_kwh = sum(station.interval_curtailed_kwh
                                            for station in self.cs_manager.stations.values())
                        self.logger.log_grid_interval(
                            interval_start, self.current_time, *self.grid_manager.interval_load_mw,
                            curtailed_kwh=curtailed_kwh,
                            bus_state=self.grid_manager.interval_bus_state,
                        )
                    if self.foundation_inputs:
                        solver = self.grid_manager.solver
                        grid_status_counts[solver.status] += 1
                        lowest_voltage = min(lowest_voltage, self.grid_manager.min_voltage)
                        critical_voltage_steps += self.grid_manager.min_voltage < self.grid_manager.V_CRITICAL
                        line_overload_steps += solver.line_limit_violations > 0

                    for s in self.cs_manager.stations.values():
                        self.logger.log_station(time_str, s)

                    # print(f"\r⏳ Sim Time: {time_str} | Running...", end="", flush=True)
                    # 3. 控制台打印 (保持每小时一次，避免刷屏)
                    if (step + 1) % 30 == 0:
                        print() # 先换行，避免覆盖上面的进度条
                        self._print_stats()

                    self.logger.flush()
                    buffered_csv.flush()
                    self.console_log.flush()
                    self.recorder.flush()

                # --- 一天结束 ---
                print(f"zzz... 第 {day + 1} 天结束复盘 ...")
                # ★★★ 新增：重置 NPC 状态 ★★★
                if self.metered_driving:
                    self.recorder.manifest[self.road_ledger_key]["days"].append({
                        "day": current_day_idx, "submitted_legs": self.sumo.scheduled_legs - first_leg_number,
                        "controlled": dict(self._road_totals["controlled"]),
                        "background": dict(self._road_totals["background"]),
                    })
                if sim.traffic_engine == "uxsim":
                    counters = self.sumo.traffic_counters() - opening_traffic
                    traffic = {name: counters[name] for name in (
                        "loaded_legs", "inserted_legs", "arrived_legs", "aborted_legs")}
                    inserted = counters["inserted_legs"]
                    traffic.update(running_legs=len(self.sumo.active_ids()), waiting_legs=len(self.sumo.pending_trip_ids()),
                                   mean_insertion_delay_s=counters["insertion_delay_s"] / inserted if inserted else 0.0)
                    self.recorder.manifest.setdefault("uxsim_traffic_days", []).append({
                        "day": current_day_idx, "traffic": traffic, "controlled_mileage_m": dict(self._daily_mileage_m),
                    })

                if self.track_physical_days:
                    end_state = self._physical_state()
                    residual = {
                        group: end_state["battery_kwh"][group] - start_state["battery_kwh"][group]
                        - charged_kwh[group] + self._road_totals[group]["battery_kwh"]
                        for group in ("controlled", "background")
                    }
                    physical_days = self.recorder.manifest.setdefault("physical_days", [])
                    initialization_kwh = {}
                    if physical_days and not self.continuous_days:
                        previous = physical_days[-1]["end"]["battery_kwh"]
                        initialization_kwh = {group: start_state["battery_kwh"][group] - previous[group]
                                              for group in ("controlled", "background")}
                    physical_days.append({
                        "day": current_day_idx, "start": start_state, "end": end_state,
                        "charging_kwh": dict(charged_kwh), "balance_error_kwh": residual,
                        "battery_reset_kwh_at_start": initialization_kwh,
                    })
                if not self.continuous_days and not self.foundation_inputs:
                    for npc in self.npcs:
                        npc.reset_daily_state(self.sumo, self.cs_manager,
                                              confirmed_arrivals=self.metered_physical_intervals,
                                              keep_sumo_vehicles=self.metered_driving)

                if self.foundation_inputs:
                    self.recorder.manifest["distribution_network"]["days"].append({
                        "day": current_day_idx,
                        "solver_steps": dict(grid_status_counts),
                        "min_voltage_pu": lowest_voltage,
                        "steps_below_curtailment_threshold": critical_voltage_steps,
                        "steps_above_branch_current_limit": line_overload_steps,
                    })
                    self._record_activity_day(current_date, current_day_idx)
                    if not self.continuous_days:
                        self._record_background_activity_day(current_date, current_day_idx)
                    if not self.continuous_days or day + 1 == days:
                        end_status = "open_at_reset" if day + 1 < days else "open_at_horizon"
                        for station in self.cs_manager.stations.values():
                            for vehicle in (*station.charging_vehicles, *station.queue):
                                self.logger.log_metered_charging_event(
                                    self.current_time, station, vehicle, "SIMULATION_WINDOW", end_status=end_status)

                bought_kwh = math.fsum(v.daily_bill.bought_kwh for v in self.billing_vehicles)
                bought_cny = math.fsum(v.daily_bill.bought_cny for v in self.billing_vehicles)
                avg_price_today = bought_cny / bought_kwh if bought_kwh > 0 else 0.0
                self.recorder.manifest.setdefault("charging_bill_days", []).append({
                    "day": current_day_idx, "bought_kwh": bought_kwh, "bought_cny": bought_cny,
                    "sold_kwh": math.fsum(v.daily_bill.sold_kwh for v in self.billing_vehicles),
                    "sold_cny": math.fsum(v.daily_bill.sold_cny for v in self.billing_vehicles),
                    "mean_purchase_price_cny_per_kwh": avg_price_today if bought_kwh > 0 else None,
                })

                await MemoryStream.drain_pending()
                if self.repeated_workday:
                    self.repeated_workday.record(current_day_idx, "closing")
                if day == 0 and days > 1:
                    self.recorder.mark_first_day_warmup(daily_steps)
                night_tasks = []
                for agent in self.agents:
                    # 注意：这就需要修改 prepare_for_next_day_async 的签名了
                    # 为了不改动太大，我们可以暂时把 avg_price 设为 core.py 里的硬编码
                    # 或者你再去 core.py 增加这个参数。
                    # 这里建议：去 core.py 增加参数 (见下方补充)
                    night_tasks.append(agent.perform_daily_reflection_async(
                        self.current_time, 
                        self.cs_manager, 
                        self.city_map,
                        day_index=day+1,
                        logger=self.logger,
                        avg_price=avg_price_today, day_bill=agent.avatar.daily_bill
                    ))

                # 并发执行 (让 Gemini 同时处理所有人的复盘)
                if night_tasks:
                    await await_all(night_tasks)
                await MemoryStream.drain_pending()

                # ★★★ 新增：站点硬重置 ★★★
                # 必须确保在 Agent 第二天醒来思考之前，站点已经是空的
                if not self.continuous_days:
                    if self.foundation_inputs:
                        for npc in self.npcs:
                            npc.reset_daily_state(self.sumo, self.cs_manager, confirmed_arrivals=True,
                                                  keep_sumo_vehicles=True)
                    self.cs_manager.reset_all()
                day_elapsed = time.time() - day_start
                total_elapsed = time.time() - run_start
                remaining = (total_elapsed / (day + 1)) * (days - day - 1)
                print(f"✅ 第 {day + 1}/{days} 天复盘完成 (本天 {day_elapsed:.0f}s | 累计 {total_elapsed:.0f}s | 预计剩余 {remaining:.0f}s)。")
                
        except BaseException as exception:
            error = exception
            raise
        finally:
            await MemoryStream.drain_pending()
            await asyncio.gather(*(a.planner.client.close() for a in self.agents), return_exceptions=True)
            self.close()
            execution_stats = Counter()
            for agent in self.agents:
                execution_stats.update(agent.execution_stats)
            self.recorder.manifest["execution_stats"] = dict(execution_stats)
            self.recorder.manifest["background_traffic"].update(
                unconfirmed_arrivals=sum(npc.unconfirmed_arrivals for npc in self.npcs),
                stranded_trips=sum(npc.stranded_trips for npc in self.npcs),
            )
            self.recorder.finish(error)

    def _physical_state(self):
        return {
            "time": self.current_time.isoformat(),
            "battery_kwh": {
                "controlled": math.fsum(a.avatar.soc * a.avatar.capacity for a in self.agents),
                "background": math.fsum(n.avatar.soc * n.avatar.capacity for n in self.npcs if n.is_electric),
            },
            "on_road": len(self.sumo.active_ids()),
            "awaiting_road_insertion": len(self.sumo.pending_trip_ids()),
            "occupied_connectors": sum(len(s.charging_vehicles) for s in self.cs_manager.stations.values()),
            "queued_for_charging": sum(len(s.queue) for s in self.cs_manager.stations.values()),
        }

    def _record_activity_day(self, date, day):
        """Record due activity legs even when they never generated a SUMO vehicle."""
        rows = []
        due = arrived = 0
        outstanding = Counter()
        for agent in self.agents:
            due += sum(trip.depart_time.date() == date and trip.depart_time < self.current_time
                       for trip in agent.schedule.trips)
            arrived += len(agent.daily_trip_logs)
            for trip_log in agent.daily_trip_logs:
                rows.append((day, agent.id, trip_log["trip_id"], trip_log["planned_departure"].isoformat(),
                             trip_log["actual_arrival_time"].isoformat(), "arrived", ""))
            for index, trip in enumerate(agent.schedule.trips[agent.current_trip_idx:]):
                if trip.depart_time >= self.current_time:
                    continue
                status = agent.state if index == 0 else "not_started"
                reason = agent.trip_block_reason if index == 0 else "prior_activity_pending"
                outstanding[status] += 1
                rows.append((day, agent.id, trip.trip_id, trip.depart_time.isoformat(), "", status, reason or ""))
        self.logger.log_activity_outcomes(rows)
        self.recorder.manifest.setdefault("controlled_activities", []).append({
            "day": day, "scheduled_for_day": due, "arrived_during_day": arrived,
            "outstanding_due_at_cutoff": dict(outstanding),
        })

    def _record_background_activity_day(self, date, day):
        midnight = datetime.datetime.combine(date, datetime.time())
        cutoff_minute = (self.current_time - midnight).total_seconds() / 60
        cohort = [npc for npc in self.npcs if npc.planned_trips is not None]
        scheduled = sum(hour * 60 + minute < cutoff_minute
                        for npc in cohort for (hour, minute), _ in npc.planned_trips)
        active, pending = self.sumo.active_ids(), self.sumo.pending_trip_ids()
        self.recorder.manifest["background_traffic"].setdefault("days", []).append({
            "day": day,
            "vehicles_with_planned_itineraries": len(cohort),
            "scheduled_for_day": scheduled,
            "arrived_during_day": sum(npc.completed_trips for npc in cohort),
            "on_road_at_cutoff": sum(npc.id in active for npc in cohort),
            "awaiting_road_insertion_at_cutoff": sum(npc.id in pending for npc in cohort),
            "collision_aborted_road_legs": self._road_totals["background"]["collision_removals"],
        })

    def _settle_driving_distance(self, vehicle_id, current_time, *, arrived=False):
        avatar = self._electric_vehicles.get(vehicle_id)
        if avatar is None:
            return
        distance_m = self.sumo.distance_since_checkpoint(vehicle_id, arrived=arrived)
        if distance_m == 0:
            return
        used_kwh, depleted = avatar.consume_driving_distance(distance_m)
        group = self._road_totals["background" if avatar.background else "controlled"]
        group["distance_m"] += distance_m
        group["battery_kwh"] += used_kwh
        agent = self._agents_by_id.get(vehicle_id)
        if agent:
            agent.road_trip_distance_m += distance_m
            if CONFIG.simulation.traffic_engine == "uxsim":
                self._daily_mileage_m[vehicle_id] += distance_m
        if depleted:
            group["depleted_legs"] += 1
            if agent:
                agent._strand(current_time)
            else:
                npc = self._npcs_by_id[vehicle_id]
                if not arrived:
                    self.sumo.remove_vehicle_from_sumo(vehicle_id)
                npc.is_in_sumo = False
                npc.state = "STRANDED"
                npc.target_station_id = None
                npc.stranded_trips += 1

    def _check_sumo_events(self, current_time, arrived_ids=None):
        """处理 SUMO 到达事件"""
        if arrived_ids is None:
            arrived_ids = self.sumo.get_arrived_vehicles()
        for veh_id in arrived_ids:
            if self.metered_driving:
                self._settle_driving_distance(veh_id, current_time, arrived=True)
                group = "controlled" if veh_id in self._agents_by_id else "background"
                self._road_totals[group]["native_arrivals"] += 1
            agent = self._agents_by_id.get(veh_id)
            if not agent: continue

            # 状态机流转
            if agent.state == "DRIVING_TO_CHARGE":
                agent.on_arrive_at_charging_station(
                    agent.target_station_id,
                    self.cs_manager,
                    self.city_map,
                    current_time,
                    completed_road_leg=True,
                )
            elif agent.state == "DRIVING":
                agent.on_arrive_at_destination(current_time)
        return arrived_ids

    def _print_stats(self):
        """
        [全景仪表盘] 实时监控 Agent 的物理、认知与危机状态
        """
        # 1. 物理计数器
        loc_stats = {"home": 0, "work": 0, "other": 0, "road": 0, "charge": 0}
        
        # 2. 认知计数器 (Mental State)
        mental_stats = {"FOCUS": 0, "LIGHT": 0, "ALERT": 0, "COMMIT": 0}
        
        # 3. 危机计数器 (SoC Alerts)
        risk_stats = {"safe": 0, "low": 0, "critical": 0}
        
        # 4. 充电偏好 (FCS vs SCS)
        charge_type = {"FCS": 0, "SCS": 0}

        for agent in self.agents:
            # --- A. 物理位置 ---
            if agent.state == "CHARGING":
                loc_stats["charge"] += 1
                # 细分充电类型
                if agent.target_station_id:
                    # 这是一个简单的判断，假设 station_id 包含 FCS 字样，或者查表
                    # 更好的方式是查 cs_manager，但这里为了快，先假设 ID 有特征
                    # 或者根据功率判断？这里简单归类
                    charge_type["SCS"] += 1 # 默认归为 SCS，除非明确
            elif agent.state in ["DRIVING", "DRIVING_TO_CHARGE"]:
                loc_stats["road"] += 1
            else:
                # IDLE 状态，看在哪里
                curr = agent.current_location
                # 简单映射：如果 edge_id 在 case/taz_type.txt 的 Home 列表里...
                # 这里简化处理：
                loc_stats["other"] += 1

            # --- B. 认知状态 ---
            # 统计大家的精神状态
            ms = agent.current_mental_state
            if "FOCUS" in ms: mental_stats["FOCUS"] += 1
            elif "LIGHT" in ms: mental_stats["LIGHT"] += 1
            elif "ALERT" in ms: mental_stats["ALERT"] += 1
            elif "COMMIT" in ms: mental_stats["COMMIT"] += 1

            # --- C. 风险分布 ---
            soc = agent.avatar.soc
            if soc < 0.2: risk_stats["critical"] += 1
            elif soc < 0.4: risk_stats["low"] += 1
            else: risk_stats["safe"] += 1

        # 5. 格式化输出 (单行显示太多，分三行)
        time_str = self.current_time.strftime('%H:%M')
        
        # Line 1: 物理分布 (Physical)
        # 🏠(Home/Work/Idle) 🚗(Road) 🔌(Charge)
        print(f"🕒 {time_str} | [Phys] 🅿️ :{loc_stats['other']} 🚗:{loc_stats['road']} 🔌:{loc_stats['charge']}")
        
        # Line 2: 认知分布 (Cognitive)
        # 💤(Focus/Light) 👀(Alert) 🔥(Committed)
        # 这能让你一眼看出 Agent 是在“躺平”还是在“拼命”
        print(f"            | [Mind] 💤:{mental_stats['FOCUS']+mental_stats['LIGHT']} 👀:{mental_stats['ALERT']} 🔥:{mental_stats['COMMIT']}")
        
        # Line 3: 危机与决策 (Risk & Strategy)
        # 只有当有危机时才标红显示
        risk_str = ""
        if risk_stats['critical'] > 0:
            risk_str = f" 💀CRITICAL:{risk_stats['critical']}"
        if risk_stats['low'] > 0:
            risk_str += f" ⚠️LOW:{risk_stats['low']}"
            
        if risk_str:
            print(f"            | [Risk]{risk_str}")
            
    def close(self):
        self.sumo.close()
        self.logger.save_agent_memories(self.agents)
        self.logger.close()
        buffered_csv.close()
        self.console_log.flush()
        Planner.set_run_recorder(None)
        MemoryStream.set_journal(None)
        print("仿真结束。")

# ★★★ 程序入口 ★★★
if __name__ == "__main__":
    sim = MultiAgentSimulation()
    # 使用 asyncio.run 运行异步主函数
    asyncio.run(sim.run())
