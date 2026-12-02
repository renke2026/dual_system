#这是新的调度中心，负责连接 拓扑、求解器 和 充电站。
import math
from typing import Dict, Any, List
from src.env.grid import GridTopology
from src.env.solver import PowerFlowSolver
from src.env.stations import CSManager
from src.common import NewsMessage # ★★★ 引入消息类 ★★★
import datetime
import collections
import numpy as np
from config import CONFIG
class GridManager:
    def __init__(self, grid_file: str, cs_manager: CSManager, *, price_window_per_step: bool = True,
                 strict: bool = False):
        """
        电网调度中心：负责计算电压、制定电价、下发功率限制。
        """
        # 1. 加载拓扑与求解器
        self.topology = GridTopology(grid_file)
        # ★ 修复：将 XML 中读到的 sb_mva 传给求解器
        self.solver = PowerFlowSolver(self.topology, base_mva=self.topology.sb_mva, strict=strict)
        self.cs_manager = cs_manager
        if strict:
            unbound = [s.id for s in cs_manager.stations.values() if s.bus_id not in self.topology.buses]
            if unbound:
                raise ValueError(f"Stations reference unknown buses: {', '.join(unbound)}")
        self.price_window_per_step = price_window_per_step
        self._last_price_voltages = None
        self._price_by_bus = {}
        
        # 2. 状态记录
        self.last_voltages: Dict[str, float] = {} # BusID -> Voltage(p.u.)
        self.min_voltage = 1.0
        
        # 3. 阈值参数 (从 config.py 读取)
        self.V_SAFE = CONFIG.grid.v_safe          # 安全电压 (低于此值开始涨价)
        self.V_CRITICAL = CONFIG.grid.v_critical  # 临界电压 (低于此值开始限流)
        # ★★★ 新增：价格历史缓存 (用于移动平均滤波) ★★★
        # key: bus_id, value: deque of last N multipliers
        self.price_history = collections.defaultdict(
            lambda: collections.deque(maxlen=CONFIG.grid.price_history_len)
        )
        self.last_broadcast_time = None
        self.interval_load_mw: tuple[float, float, float] | None = None
        self.interval_bus_state: tuple[dict[str, float], dict[str, float], dict[str, float]] | None = None

    def update_power_flow(self, current_time, *, interval_minutes: int | None = None):
        """
        [物理层] 执行一次潮流计算 (增加了时间参数以支持动态负荷)
        """
        # 计算当前是全天第几分钟 (0-1339)
        minute_idx = current_time.hour * 60 + current_time.minute
        
        load_p_mw = {}
        load_q_mvar = {}
        
        # A. 快速查表获取基础负荷
        for bid, bus in self.topology.buses.items():
            # 直接从预计算数组拿值，不进行插值计算
            bus.pd_base_mw = bus.pd_array[minute_idx]
            bus.qd_base_mvar = bus.qd_array[minute_idx]
            
            load_p_mw[bid] = bus.pd_base_mw
            load_q_mvar[bid] = bus.qd_base_mvar

        self.interval_load_mw = None
        self.interval_bus_state = None
        if interval_minutes is None:
            for station in self.cs_manager.stations.values():
                if station.bus_id in load_p_mw:
                    load_p_mw[station.bus_id] += station.get_current_load_kw() / 1000.0
            self.last_voltages = self.solver.solve(load_p_mw)
        else:
            base_mw = sum(load_p_mw.values())
            agent_kwh = background_kwh = 0.0
            mw_per_kwh = 60.0 / (1000.0 * interval_minutes)
            for station in self.cs_manager.stations.values():
                agent_kwh += station.interval_agent_kwh
                background_kwh += station.interval_background_kwh
                station_mw = (station.interval_agent_kwh + station.interval_background_kwh) * mw_per_kwh
                load_p_mw[station.bus_id] += station_mw
                load_q_mvar[station.bus_id] += station_mw * CONFIG.solver.tan_phi

            self.interval_load_mw = base_mw, agent_kwh * mw_per_kwh, background_kwh * mw_per_kwh
            self.last_voltages = self.solver.solve(load_p_mw, load_q_mvar)
            self.interval_bus_state = load_p_mw, load_q_mvar, self.last_voltages

        # 3. 统计
        if self.last_voltages:
            self.min_voltage = min(self.last_voltages.values())
        else:
            self.min_voltage = 0.0 # 计算失败

    def calculate_price_multiplier(self) -> Dict[str, float]:
        """
        [经济层 - 优化版] 计算节点电价倍率 (LMP 信号)
        策略：
        1. 物理层：分段函数 (Piecewise Function)
           - V >= 0.95: 1.0x (正常)
           - 0.90 <= V < 0.95: 1.0x -> 3.0x (线性增长，温和警告)
           - V < 0.90: 3.0x -> 10.0x (指数增长，强力劝退)
        2. 信号层：移动平均 (Moving Average)
           - 对过去 5 分钟的计算结果取均值，消除瞬间电压波动带来的价格毛刺。
        """
        if not self.last_voltages:
            return {}
        if self.price_window_per_step and self._last_price_voltages is self.last_voltages:
            return self._price_by_bus
        final_multipliers = {}

        for bus_id, v in self.last_voltages.items():
            # --- Step A: 计算瞬时倍率 (Instantaneous Multiplier) ---
            raw_mult = 1.0
            
            if v >= self.V_SAFE:
                # 区域 1: 安全区 (>= 0.95)
                raw_mult = 1.0
                
            elif v >= self.V_CRITICAL:
                # 区域 2: 预警区 (0.90 - 0.95) -> 线性涨价
                # 逻辑: 电压每跌 0.01，倍率涨 0.4
                # v=0.95 -> 1.0
                # v=0.90 -> 1.0 + (0.05 * 40) = 3.0
                slope = (CONFIG.grid.price_linear_high - 1.0) / (self.V_SAFE - self.V_CRITICAL)
                deviation = self.V_SAFE - v
                raw_mult = 1.0 + (deviation * slope)

            else:
                # 区域 3: 危险区 -> 指数暴涨
                # 基础是 price_linear_high，在此基础上叠加指数惩罚
                deviation = self.V_CRITICAL - v
                raw_mult = CONFIG.grid.price_linear_high * math.exp(CONFIG.grid.price_surge_exp * deviation)

            # 封顶保护 (防止数学爆炸)
            raw_mult = min(CONFIG.grid.price_max, raw_mult)

            # --- Step B: 移动平均滤波 (Smoothing) ---
            # 将瞬时值存入历史队列
            self.price_history[bus_id].append(raw_mult)
            
            # 计算均值
            history_queue = self.price_history[bus_id]
            avg_mult = sum(history_queue) / len(history_queue)
            
            final_multipliers[bus_id] = round(avg_mult, 2)

        if self.price_window_per_step:
            self._last_price_voltages = self.last_voltages
            self._price_by_bus = final_multipliers
        return final_multipliers
    def apply_smart_charging(self):
        """
        [控制层] 闭环控制：下发“价格信号”和“物理限流”
        """
        if not self.last_voltages:
            return

        # 1. 计算价格倍率
        price_map = self.calculate_price_multiplier()
        
        # 2. 遍历所有站点，下发指令
        limit_triggered_count = 0
        
        for station in self.cs_manager.stations.values():
            bus_id = station.bus_id
            if not bus_id or bus_id not in self.last_voltages:
                continue
                
            v = self.last_voltages[bus_id]
            
            # --- A. 下发动态电价 ---
            # 如果该节点有倍率，就设置；否则恢复 1.0
            mult = price_map.get(bus_id, 1.0)
            station.set_price_multiplier(mult)
            
            # --- B. 下发物理限流 (Smart Charging) ---
            # 策略：低于 0.90 开始限流，低于 0.85 几乎掐断
            # 这是一个 P-Controller (比例控制)
            if not CONFIG.ablation.disable_curtailment and v < self.V_CRITICAL:
                # 线性下降 (P-Controller)
                # 公式：1.0 - (V_CRITICAL - v) * slope
                factor = 1.0 - (self.V_CRITICAL - v) * CONFIG.grid.limit_slope
                factor = max(CONFIG.grid.limit_floor, min(1.0, factor)) # 最低保留部分功率维持连接
                
                station.set_grid_limit(factor)
                limit_triggered_count += 1
            else:
                # 电压恢复，解除限制
                station.set_grid_limit(1.0)
    def get_current_multiplier(self) -> float:
        """
        获取当前全网最高的电价倍率 (用于 Observation 给 Agent 看)
        """
        multipliers = self.calculate_price_multiplier()
        if not multipliers:
            return 1.0
        # 返回最大值，代表当前电网最紧张区域的状态
        return max(multipliers.values())
    # ==========================================
    # ★★★ 新增：事件检测与广播生成 ★★★
    # ==========================================
    def detect_and_generate_events(self, current_time: datetime.datetime) -> List[NewsMessage]:
        """
        检测电网状态，生成广播新闻
        (增加了 30 分钟冷却机制，防止刷屏)
        """
        # --- 1. 冷却检查 (Cooldown Check) ---
        if self.last_broadcast_time:
            # 计算时间差 (秒)
            delta_seconds = (current_time - self.last_broadcast_time).total_seconds()
            # 如果距离上次广播不足冷却时间，直接返回空列表
            if delta_seconds < CONFIG.grid.broadcast_cooldown_s:
                return []

        events = []
        
        if not self.last_voltages:
            return events

        # --- 2. 异常检测逻辑 (保持原有逻辑) ---
        
        # A. 检测高电价 (Price Surge)
        price_map = self.calculate_price_multiplier()
        if price_map:
            max_multiplier = max(price_map.values())
            # 阈值 > price_surge_threshold
            if max_multiplier > CONFIG.grid.price_surge_threshold:
                # 在生成前先打印原因
                print(f"⚡ [Grid Detection] 触发价格预警原因: 全网最高倍率 {max_multiplier:.2f}x (阈值: {CONFIG.grid.price_surge_threshold})")
                msg = NewsMessage(
                    timestamp=current_time,
                    source="Grid Operator",
                    category="PRICE_SURGE",
                    content=f"URGENT: Grid load is extremely high! Electricity prices have surged to {max_multiplier:.1f}x base rate. Charging is NOT recommended.",
                    priority="CRITICAL"
                )
                events.append(msg)

        # B. 检测电压崩溃风险 (Grid Alert)
        # 只有当没有生成价格预警时，或者你想同时发送时才检查
        # 这里我们假设同时检查，放入同一个列表
        if self.min_voltage < CONFIG.grid.grid_alert_voltage:
             print(f"⚡ [Grid Detection] 触发电压预警原因: 局部最低电压 {self.min_voltage:.3f} p.u. (临界线: {CONFIG.grid.grid_alert_voltage})")
             msg = NewsMessage(
                timestamp=current_time,
                source="Grid Operator",
                category="GRID_ALERT",
                content=f"CRITICAL WARNING: Brownout imminent. Voltage dropped to {self.min_voltage:.3f} p.u. Please stop charging immediately.",
                priority="CRITICAL"
            )
             events.append(msg)

        # --- 3. 更新冷却时间 ---
        # 只有真的生成了事件，才更新时间戳
        if events:
            self.last_broadcast_time = current_time
            # 可选：打印日志方便调试
            # print(f"📢 [Grid] 广播发送于 {current_time.strftime('%H:%M')} (包含 {len(events)} 条消息)")

        return events

    # 在 GridManager 类中新增：
    def get_grid_intuition(self) -> str:
        """
        [直觉生成器] 将物理数据转化为定性的宏观环境感知。
        """
        # 如果还没计算过潮流，默认稳定
        if not self.last_voltages:
            return "STABLE (Off-peak)"
            
        # 逻辑：电压越低，负荷越重，往往伴随高电价
        if self.min_voltage < CONFIG.grid.intuition_critical:
            return "CRITICAL OVERLOAD (Extreme prices, Risk of outage)"
        elif self.min_voltage < CONFIG.grid.intuition_heavy:
            return "HEAVY LOAD (Peak Hours, Prices surging)"
        else:
            return "STABLE (Normal Operation)"
    
    def get_total_system_load(self) -> float:
        """
        [新增] 获取全网总有功负荷 (MW) = 基础负荷 + 充电负荷
        用于 Logger 记录真实的物理压力。
        """
        if self.interval_load_mw is not None:
            return sum(self.interval_load_mw)

        total_mw = 0.0
        
        # 1. 基础负荷
        for bus in self.topology.buses.values():
            total_mw += bus.pd_base_mw
            
        # 2. 充电负荷
        for station in self.cs_manager.stations.values():
            # kW -> MW
            total_mw += station.get_current_load_kw() / 1000.0
            
        return total_mw
    
    def reset(self):
        """清空历史价格缓存，确保第二天从零开始"""
        self.price_history.clear()
        self.last_voltages = {}
        self.min_voltage = 1.0
        self.last_broadcast_time = None
        self._last_price_voltages = None
        self._price_by_bus.clear()
        self.interval_load_mw = None
        print("⚡ [Grid] 电网状态缓存已清除。")
