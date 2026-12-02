# src/utils/logger.py
import csv
import os
import json
import datetime
from pathlib import Path
from config import CONFIG
from contextlib import contextmanager

class SimulationLogger:
    def __init__(self, log_dir=CONFIG.paths.results_dir, *, metered_sessions=False):
        # 创建带时间戳的结果目录
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.base_dir = Path(log_dir) / timestamp
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._csv_handles = {}
        self.current_day = 1
        self.metered_sessions = metered_sessions
        if metered_sessions:
            self.activity_outcomes_path = self.base_dir / "activity_outcomes.csv"
            self._init_csv(self.activity_outcomes_path, [
                "Day", "Agent_ID", "Trip_ID", "Planned_Departure", "Actual_Arrival", "Status", "Reason",
            ])
        
        # 1. [Env] 电网日志 (增加 Day)
        self.grid_log_path = self.base_dir / "grid_stats.csv"
        self._init_csv(self.grid_log_path, ["Day", "Time", "Min_Voltage", "Total_Load_MW", "Price_Multiplier"])

        # 2. [Env] 站点日志 (增加 Day)
        self.station_log_path = self.base_dir / "station_stats.csv"
        self._init_csv(self.station_log_path, ["Day", "Time", "Station_ID", "Type", 
                                               "Queue_Len", "Occupied_Slots", "Limit_Factor",
                                               "Commuter_Q", "Commuter_Occ", "Gig_Q", "Gig_Occ"])

        # 3. [Agent] 行为闭环日志 (增加 Day)
        self.episode_log_path = self.base_dir / "episode_logs.csv"
        self._init_csv(self.episode_log_path, [
            "Day", "Time", "Agent_ID", "Role", 
            "Trigger", "Mental_State", "Decision", 
            "Outcome_Text", "Evaluation", 
            "Importance"
        ])

        # 4. [Agent] 轨迹日志 (增加 Day 和 原型特征)
        self.traj_log_path = self.base_dir / "agent_trajectories.csv"
        self._init_csv(self.traj_log_path, [
            "Day", 
            "Time", 
            "Agent_ID", 
            "Role",          
            "Price_Trait",   
            "Anxiety_Trait", 
            "SoC", 
            "Current_Edge", 
            "Status", 
            "Is_Thinking",
            "X", "Y"  # <--- ★★★ 新增坐标列 ★★★
        ])

        # 5. [Agent] 认知演化日志 (已有 Day，保持不变)
        self.evolution_log_path = self.base_dir / "agent_evolution.csv"
        self._init_csv(self.evolution_log_path, [
            "Day", "Agent_ID", "Role", 
            "Old_Anxiety", "Delta_Anxiety", "New_Anxiety",
            "Old_PriceSens", "Delta_PriceSens", "New_PriceSens",
            "Strategic_Intent"
        ])

        # 6. [System] 原始记忆流水 (增加 Day)
        self.memory_csv_path = self.base_dir / "raw_memories.csv"
        self._init_csv(self.memory_csv_path, [
            "Day", "Time", "Agent_ID", "Type", "Source", "Importance", "Content_Str"
        ])

        # 7. [Global] 全局充电会话日志 (用于统计所有 Agent + NPC 的充电行为)
        self.session_log_path = self.base_dir / "charging_sessions.csv"
        self._init_csv(self.session_log_path, [
            "Time", "ID", "Role", "Station_ID", "Station_Type", "Energy_kWh", "Duration_Min"
        ])

        # ==========================================
        # ★★★ 新增：全路网交通流宏观指标日志 ★★★
        # ==========================================
        # 用于绘制基本图 (Fundamental Diagram) 和 拥堵演化曲线
        self.traffic_log_path = self.base_dir / "network_traffic.csv"
        self._init_csv(self.traffic_log_path, [
            "Day", 
            "Time", 
            "Active_Vehicles_Count",    # 对应密度 k (Density)
            "Halting_Vehicles_Count",   # 拥堵指数分子 (Congestion)
            "Network_Mean_Speed_kmh",   # 对应速度 v (Speed)
            "Network_Flow_Proxy",       # 对应流量 q (Flow) = k * v
            "Congestion_Index"          # 停驶车辆占比
        ])

        # ==========================================
        # ★★★ 新增：行程级 OD 统计日志 (Trip-Level OD) ★★★
        # ==========================================
        # 用于绘制迟到率 CDF 和 公里成本分布
        self.trips_log_path = self.base_dir / "trips.csv"
        self._init_csv(self.trips_log_path, [
            "Day", 
            "Agent_ID", 
            "Role", 
            "Trip_ID",          # 行程唯一标识
            "Origin_Type",      # 起点类型 (Home/Work/...)
            "Dest_Type",        # 终点类型
            "Distance_km",      # 行程物理距离
            "Planned_Arr_Time", # 计划最晚到达时间
            "Actual_Arr_Time",  # 实际到达时间
            "Delay_Min",        # 延误分钟数 (>0 为迟到)
            "Lateness_Status",  # 迟到标签 (OnTime/Late/Severe)
            "Daily_Avg_Cost_Per_Km" # 当天该 Agent 的平均每公里能耗成本 ($/km)
        ])

        # ==========================================
        # ★★★ 修改：Agent 负载细分日志 (原子级) ★★★
        # ==========================================
        self.agent_load_log_path = self.base_dir / "agent_loads.csv"
        # 修改表头：增加 Agent_ID，不再是聚合后的数据
        self._init_csv(self.agent_load_log_path, [
            "Day", "Time", "Agent_ID", "Archetype", "Load_kW"
        ])

        # ==========================================
        # ★ [阶段1 埋点] 微观充电事件日志 (逐事件) ★
        # ==========================================
        # 为类别一(个体级真实性) 与 类别四(可扩展性) 提供底层数据。
        # 每个 LLM Agent 每次充电会话写一行。
        self.charging_event_log_path = self.base_dir / "charging_events.csv"
        charging_event_headers = [
            "Day", "Time", "ID", "Role", "Station_ID", "Station_Type",
            "Entry_SoC", "Exit_SoC", "Charge_Start_Time", "Charge_End_Time",
            "Duration_Min", "Energy_kWh", "Cost", "Price_per_kwh", "Decision_Source",
        ]
        if self.metered_sessions:
            charging_event_headers += [
                "Station_Arrival", "Connected_At", "First_Positive_Power", "Disconnected_At", "Positive_Power_Min",
                "Requested_Target_SoC", "Session_End_Status", "Observed_Until",
                "Started_Before_Window",
            ]
        self._init_csv(self.charging_event_log_path, charging_event_headers)

        # ==========================================
        # ★ [阶段1 埋点] LLM 用量日志 (Token / 耗时 / 裸输出合法性) ★
        # ==========================================
        # 为类别四(Scaling 曲线) 与 类别六(动作合法性归因) 提供底层数据。
        self.llm_usage_log_path = self.base_dir / "llm_usage.csv"
        self._init_csv(self.llm_usage_log_path, [
            "Day", "Time", "Agent_ID", "Call_Type", "Model",
            "Prompt_Tokens", "Completion_Tokens", "Total_Tokens", "API_Latency_ms",
            "Prompt_Len", "Raw_Decision", "Validated_Decision", "Is_Illegal",
            "Pydantic_Changed", "FSM_Intercepted", "Retrieved_Memories", "Raw_JSON"
        ])

    def _init_csv(self, path, headers):
        with open(path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(headers)

    # ★★★ 新增：外部调用此方法更新天数 ★★★
    def set_day(self, day: int):
        self.flush()
        self.current_day = day

    # --- Env Logs ---


    @contextmanager
    def _csv(self, path):
        if os.environ.get("DUALSYS_OPTIMIZE", "1") == "0":
            with open(path, 'a', newline='', encoding='utf-8') as stream:
                yield stream
        else:
            if path not in self._csv_handles:
                self._csv_handles[path] = open(path, 'a', newline='', encoding='utf-8')
            yield self._csv_handles[path]

    def flush(self):
        for stream in self._csv_handles.values():
            stream.flush()

    def close(self):
        for stream in self._csv_handles.values():
            stream.close()
        self._csv_handles.clear()

    def log_grid(self, time_str, min_v, load, price_mult):
        with self._csv(self.grid_log_path) as f:
            writer = csv.writer(f)
            # ★ 写入 self.current_day
            writer.writerow([self.current_day, time_str, f"{min_v:.3f}", f"{load:.3f}", f"{price_mult:.2f}"])

    def log_grid_interval(self, start, end, base_mw, agent_mw, background_mw, *, curtailed_kwh=0.0,
                          bus_state=None):
        path = self.base_dir / "grid_intervals.csv"
        if path not in self._csv_handles and not path.exists():
            self._init_csv(path, ["Day", "Start", "End", "Base_Load_MW",
                                  "Agent_Charging_MW", "Background_Charging_MW", "Total_Load_MW",
                                  "Curtailed_Charging_kWh"])
        with self._csv(path) as stream:
            csv.writer(stream).writerow([
                self.current_day, start.isoformat(), end.isoformat(), f"{base_mw:.9f}",
                f"{agent_mw:.9f}", f"{background_mw:.9f}", f"{base_mw + agent_mw + background_mw:.9f}",
                f"{curtailed_kwh:.9f}",
            ])
        if bus_state is not None:
            p_mw, q_mvar, voltages = bus_state
            path = self.base_dir / "grid_bus_intervals.csv"
            if path not in self._csv_handles and not path.exists():
                self._init_csv(path, ["Day", "End", "Bus_ID", "Load_MW", "Load_Mvar", "Voltage_pu"])
            end_time = end.isoformat()
            with self._csv(path) as stream:
                csv.writer(stream).writerows(
                    (self.current_day, end_time, bus_id, f"{load:.9f}", f"{q_mvar[bus_id]:.9f}",
                     f"{voltages[bus_id]:.9f}" if bus_id in voltages else "")
                    for bus_id, load in p_mw.items()
                )

    def log_station(self, time_str, station):
        c_q, c_occ, g_q, g_occ = station.get_role_counts()
        with self._csv(self.station_log_path) as f:
            writer = csv.writer(f)
            # ★ 写入 self.current_day
            writer.writerow([
                self.current_day, time_str, station.id, station.station_type,
                len(station.queue), len(station.charging_vehicles),
                f"{getattr(station, '_grid_limit_factor', 1.0):.2f}",
                c_q, c_occ, g_q, g_occ
            ])

    # --- Agent Logs ---
    def log_trajectory(self, time_str, agent):
        with self._csv(self.traj_log_path) as f:
            writer = csv.writer(f)
            role = getattr(agent.profile, 'role_type', 'Unknown')
            did_think = 1 if agent.has_thought_this_step else 0
            
            # ★★★ 获取精确坐标 ★★★
            # agent.current_position_xy 需要在 core.py 里维护，或者现场查
            x, y = agent.current_position_xy if hasattr(agent, 'current_position_xy') else (0.0, 0.0)
            
            writer.writerow([
                self.current_day,
                time_str, 
                agent.id,
                role,
                getattr(agent.profile, 'price_trait', 'Unknown'),
                getattr(agent.profile, 'anxiety_trait', 'Unknown'),
                f"{agent.avatar.soc:.4f}",
                agent.current_location,
                agent.state,
                did_think,
                f"{x:.2f}", f"{y:.2f}" # <--- 写入坐标
            ])

    def log_evolution(self, day, agent_id, role, old_a, delta_a, new_a, old_p, delta_p, new_p, insight):
        """每日反思结果"""
        with self._csv(self.evolution_log_path) as f:
            writer = csv.writer(f)
            writer.writerow([
                day, agent_id, role,
                f"{old_a:.3f}", f"{delta_a:.3f}", f"{new_a:.3f}",
                f"{old_p:.3f}", f"{delta_p:.3f}", f"{new_p:.3f}",
                insight
            ])

    # ★★★ 删除旧的 log_event 和 log_decision，它们已经被 memory 模块接管 ★★★
    # (实际上，决策日志现在通过 memory.add_episode 间接记录到了 raw_memories 和 episode_logs 中)
    
    def save_agent_memories(self, agents):
        """仿真结束时导出 txt 供阅读"""
        memory_file = self.base_dir / "final_memory_dump.txt"
        with open(memory_file, 'w', encoding='utf-8') as f:
            for agent in agents:
                role = getattr(agent.profile, 'role_type', 'Unknown')
                f.write(f"=== Agent: {agent.id} ({role}) ===\n")
                if hasattr(agent.memory, 'recent_memories_buffer'):
                    for mem in agent.memory.recent_memories_buffer:
                        # 简单的文本展示
                        desc = getattr(mem, 'description', 'No Desc')
                        if mem.type == 'EPISODE':
                            desc = mem.get_semantic_content()
                        elif mem.type == 'HEURISTIC':
                            desc = f"[RULE] {mem.rule_text}"
                        f.write(f"[{mem.created_at.strftime('%H:%M')}] {desc} (Imp: {mem.importance})\n")
                f.write("\n")

    def log_charging_session(self, time_str, agent_id, role, station, energy, duration):
        """记录一次完整的充电会话 (Agent 或 NPC)"""
        with self._csv(self.session_log_path) as f:
            writer = csv.writer(f)
            writer.writerow([
                time_str, agent_id, role, 
                station.id, station.station_type,
                f"{energy:.2f}", int(duration)
            ])


    # ==========================================
    # ★★★ 新增：记录交通流指标的方法 ★★★
    # ==========================================
    def log_traffic_stats(self, time_str, active_count, halting_count, mean_speed_kmh):
        """
        记录宏观交通指标
        :param active_count: 当前路网上活跃车辆总数 (包含排队)
        :param halting_count: 停驶/拥堵车辆数 (速度 < 0.1 m/s)
        :param mean_speed_kmh: 全网车辆平均速度
        """
        # 计算衍生指标
        # 1. 流量代理 (Flow Proxy) = 密度 * 速度。虽然单位不是 veh/h，但趋势一致，可用于画基本图。
        flow_proxy = active_count * mean_speed_kmh
        
        # 2. 拥堵指数 (Congestion Index) = 停驶车辆 / 总车辆
        congestion_index = 0.0
        if active_count > 0:
            congestion_index = halting_count / active_count

        with self._csv(self.traffic_log_path) as f:
            writer = csv.writer(f)
            writer.writerow([
                self.current_day,
                time_str,
                active_count,
                halting_count,
                f"{mean_speed_kmh:.2f}",
                f"{flow_proxy:.2f}",
                f"{congestion_index:.4f}"
            ])

    # ==========================================
    # ★★★ 新增：记录单次行程的方法 ★★★
    # ==========================================
    def log_trip(self, day, agent_id, role, trip_data, daily_cost_per_km):
        """
        记录单次行程的详细数据
        :param trip_data: 字典，包含单次行程的元数据 (由 Agent.daily_trip_logs 提供)
        :param daily_cost_per_km: 当天该 Agent 的平均每公里成本 (用于经济性分析)
        """
        # 确定迟到标签
        delay = trip_data.get('delay_min', 0)
        status = "ON_TIME"
        if delay > 30: status = "SEVERE_LATE"
        elif delay > 5: status = "LATE"
        
        with self._csv(self.trips_log_path) as f:
            writer = csv.writer(f)
            writer.writerow([
                day,
                agent_id,
                role,
                trip_data.get('trip_id', 'Unknown'),
                trip_data.get('origin', 'Unknown'),
                trip_data.get('dest', 'Unknown'),
                f"{trip_data.get('distance_km', 0.0):.2f}",
                trip_data.get('latest_arrival_time', 'N/A'),
                trip_data.get('actual_arrival', 'N/A'),
                int(delay),
                status,
                f"{daily_cost_per_km:.4f}"
            ])

    # ==========================================
    # ★★★ 修改：记录个体负载的方法 ★★★
    # ==========================================
    def log_individual_loads(self, time_str, agent_load_list):
        """
        :param agent_load_list: List of tuples [(agent_id, archetype_tag, load_kw), ...]
        """
        with self._csv(self.agent_load_log_path) as f:
            writer = csv.writer(f)
            for (agent_id, archetype, load) in agent_load_list:
                # 只有当功率 > 0 时才记录？
                # 为了数据完整性（方便画图时对齐时间轴），建议即使是 0 也记录
                # 或者为了节省空间，只记录 > 0。
                # 这里建议：全部记录，方便 Pandas 处理
                writer.writerow([
                    self.current_day,
                    time_str,
                    agent_id,
                    archetype,
                    f"{load:.2f}"
                ])

    # ==========================================
    # ★ [阶段1 埋点] 记录一次完整充电会话 (逐事件微观数据) ★
    # ==========================================
    def log_charging_event(self, day, time_str, agent_id, role, station_id, station_type,
                           entry_soc, exit_soc, charge_start_time, charge_end_time, duration_min,
                           energy_kwh, cost, price_per_kwh, decision_source, *, arrival_at=None,
                           first_power_at=None, active_minutes=None, requested_soc=None,
                           end_status="completed", observed_until=None, started_before_window=False):
        """逐事件记录 LLM Agent 的一次充电会话 (进/离站 SoC / 起止时刻 / 选站 / 费用)。"""
        def _fmt_soc(v):
            return f"{v:.4f}" if isinstance(v, (int, float)) else ""

        def _fmt_time(v):
            return v.strftime("%H:%M") if v is not None else ""

        row = [
            day, time_str, agent_id, role, station_id, station_type,
            _fmt_soc(entry_soc), _fmt_soc(exit_soc), _fmt_time(charge_start_time), _fmt_time(charge_end_time),
            int(duration_min) if duration_min is not None else "",
            f"{energy_kwh:.2f}" if energy_kwh is not None else "",
            f"{cost:.2f}" if cost is not None else "",
            f"{price_per_kwh:.2f}" if price_per_kwh is not None else "",
            decision_source,
        ]
        if self.metered_sessions:
            row += [
                arrival_at.isoformat() if arrival_at is not None else "",
                charge_start_time.isoformat() if arrival_at is not None and charge_start_time is not None else "",
                first_power_at.isoformat() if first_power_at is not None else "",
                charge_end_time.isoformat() if arrival_at is not None and charge_end_time is not None else "",
                active_minutes if active_minutes is not None else "",
                _fmt_soc(requested_soc), end_status,
                observed_until.isoformat() if observed_until is not None else "",
                int(started_before_window),
            ]
        with self._csv(self.charging_event_log_path) as f:
            csv.writer(f).writerow(row)

    def log_metered_charging_event(self, current_time, station, vehicle, source, *, end_status="completed"):
        start = vehicle.charge_start_time
        self.log_charging_event(
            day=self.current_day, time_str=current_time.strftime("%H:%M"),
            agent_id=vehicle.id, role=vehicle.role, station_id=station.id, station_type=station.station_type,
            entry_soc=vehicle.entry_soc, exit_soc=vehicle.soc, charge_start_time=start,
            charge_end_time=current_time if end_status == "completed" else None,
            duration_min=int((current_time - start).total_seconds() / 60) if start else None,
            energy_kwh=vehicle.added_energy_kwh, cost=vehicle.incurred_cost,
            price_per_kwh=station.get_price(current_time.hour * 3600 + current_time.minute * 60),
            decision_source=source, arrival_at=vehicle.charging_arrival_time,
            first_power_at=vehicle.first_power_time, active_minutes=vehicle.active_charge_minutes,
            requested_soc=vehicle.requested_charge_soc, end_status=end_status, observed_until=current_time,
            started_before_window=getattr(vehicle, "charge_started_before_window", False),
        )

    def log_activity_outcomes(self, rows):
        with self._csv(self.activity_outcomes_path) as f:
            csv.writer(f).writerows(rows)

    # ==========================================
    # ★ [阶段1 埋点] 记录一次 LLM 调用 (Token / 耗时 / 裸输出合法性) ★
    # ==========================================
    def log_llm_usage(self, day, time_str, agent_id, call_type, model,
                      prompt_tokens, completion_tokens, total_tokens, latency_ms,
                      prompt_len, raw_decision, validated_decision, is_illegal,
                      pydantic_changed, fsm_intercepted, retrieved_memories="", raw_json=""):
        """逐调用记录 Token 消耗、API 耗时、Prompt 长度、裸输出/校验/FSM 纠偏与记忆命中。"""
        with self._csv(self.llm_usage_log_path) as f:
            writer = csv.writer(f)
            writer.writerow([
                day, time_str, agent_id, call_type, model,
                prompt_tokens if prompt_tokens is not None else "",
                completion_tokens if completion_tokens is not None else "",
                total_tokens if total_tokens is not None else "",
                f"{latency_ms:.1f}" if latency_ms is not None else "",
                prompt_len if prompt_len is not None else "",
                raw_decision if raw_decision is not None else "",
                validated_decision if validated_decision is not None else "",
                1 if is_illegal else 0,
                1 if pydantic_changed else 0,
                1 if fsm_intercepted else 0,
                (retrieved_memories or "").replace("\n", " ").replace("\r", " ")[:300],
                (raw_json or "").replace("\n", " ").replace("\r", " ")[:500]
            ])
