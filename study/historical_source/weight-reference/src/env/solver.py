import cvxpy as cp
import numpy as np
import math
from collections import Counter, defaultdict
from typing import Dict, Optional
from src.env.grid import GridTopology
from config import CONFIG

class PowerFlowSolver:
    def __init__(self, grid: GridTopology, base_mva: float, *, strict: bool = False):
        """
        LinDistFlow 求解器 (优化版)
        :param grid: 电网拓扑
        :param base_mva: 系统基准功率 (默认 10 MVA, 需与 pdn.grid.xml 匹配)
        """
        self.grid = grid
        self.base_mva = base_mva
        self.strict = strict
        self.status = "not_solved"
        self.line_limit_violations = 0
        
        # 1. 建立索引映射
        self.bus_ids = list(grid.buses.keys())
        self.bus_map = {bid: i for i, bid in enumerate(self.bus_ids)}
        self.num_buses = len(self.bus_ids)
        self.num_lines = len(grid.lines)
        
        # 寻找根节点 (Slack Bus)
        # 默认取第一个，或根据电压等级判断 (通常 b0 连接外网)
        self.root_idx = 0 
        
        # 2. 计算基准阻抗 Z_base
        # 公式: Z_base = (U_base_kV)^2 / S_base_MVA
        # 假设根节点的基准电压代表全网 (配电网通常只有一个电压等级，忽略变压器)
        root_bus = grid.buses[self.bus_ids[self.root_idx]]
        self.base_kv = root_bus.base_kv
        self.z_base = (self.base_kv ** 2) / self.base_mva
        
        print(f"🧮 [Solver] Init: Base={self.base_mva}MVA, {self.base_kv}kV -> Z_base={self.z_base:.4f}Ω")

        # 3. 预处理线路参数 (转换为标幺值)
        self.line_from = []
        self.line_to = []
        self.line_r_pu = []
        self.line_x_pu = []
        self.line_limits_ka = []
        
        for line in grid.lines:
            if line.from_bus in self.bus_map and line.to_bus in self.bus_map:
                f_idx = self.bus_map[line.from_bus]
                t_idx = self.bus_map[line.to_bus]
                
                self.line_from.append(f_idx)
                self.line_to.append(t_idx)
                
                # 物理值 -> 标幺值
                self.line_r_pu.append(line.r_ohm / self.z_base)
                self.line_x_pu.append(line.x_ohm / self.z_base)
                self.line_limits_ka.append(line.max_i_ka)
            else:
                if self.strict:
                    raise ValueError(f"Grid line {line.id} references an unknown bus")
                print(f"⚠️ [Solver] 忽略无效线路: {line.id}")

        # 4. 构建 CVXPY 模型 (参数化构建，避免重复编译)
        self.roots = self._radial_roots() if self.strict else {self.root_idx: 1.0}
        self._build_model()

    def _radial_roots(self) -> dict[int, float]:
        incoming = Counter(self.line_to)
        outgoing = defaultdict(list)
        for start, end in zip(self.line_from, self.line_to):
            outgoing[start].append(end)
        roots = {i: self.grid.buses[bus_id].v_pu for i, bus_id in enumerate(self.bus_ids)
                 if not incoming[i]}
        if any(count != 1 for count in incoming.values()):
            raise ValueError("LinDistFlow requires one upstream line per non-root bus")
        visited = set()
        remaining = list(roots)
        while remaining:
            bus = remaining.pop()
            visited.add(bus)
            remaining.extend(outgoing[bus])
        if len(visited) != self.num_buses:
            raise ValueError("Every feeder must be a directed tree connected to a root")
        if any(not math.isfinite(v) or v <= 0 for v in roots.values()):
            raise ValueError("Slack-bus voltage must be finite and positive")
        return roots

    def _build_model(self):
        """构建 LinDistFlow 凸优化模型"""
        # --- 变量 ---
        # U = V^2 (电压平方)
        self.U = cp.Variable(self.num_buses, name="U")
        # P_ij, Q_ij (线路功率流)
        self.P_lines = cp.Variable(self.num_lines, name="P_lines")
        self.Q_lines = cp.Variable(self.num_lines, name="Q_lines")
        
        # --- 参数 (动态输入) ---
        # 节点净负荷 (Load)
        self.P_load = cp.Parameter(self.num_buses, name="P_load")
        self.Q_load = cp.Parameter(self.num_buses, name="Q_load")
        
        constraints = []
        
        # 1. 根节点电压固定 (Slack Bus)
        for root, voltage in self.roots.items():
            constraints.append(self.U[root] == voltage ** 2)
        
        # 2. 线路电压降 (LinDistFlow: U_j = U_i - 2(RP + XQ))
        for k in range(self.num_lines):
            i = self.line_from[k]
            j = self.line_to[k]
            r = self.line_r_pu[k]
            x = self.line_x_pu[k]
            
            constraints.append(
                self.U[j] == self.U[i] - 2 * (r * self.P_lines[k] + x * self.Q_lines[k])
            )
            
        # 3. 节点功率平衡 (KCL)
        # 流入 - 流出 = 负荷
        # 对于辐射状网络，除了根节点外：
        # Sum(P_in_lines) - Sum(P_out_lines) = P_load_j
        
        # 预计算每个节点的进出线索引
        node_in_lines = [[] for _ in range(self.num_buses)]
        node_out_lines = [[] for _ in range(self.num_buses)]
        
        for k in range(self.num_lines):
            f_idx = self.line_from[k]
            t_idx = self.line_to[k]
            node_out_lines[f_idx].append(k)
            node_in_lines[t_idx].append(k)
            
        for j in range(self.num_buses):
            if j in self.roots:
                continue
            
            p_bal = 0
            q_bal = 0
            
            # 流入
            for k in node_in_lines[j]:
                p_bal += self.P_lines[k]
                q_bal += self.Q_lines[k]
            
            # 流出
            for k in node_out_lines[j]:
                p_bal -= self.P_lines[k]
                q_bal -= self.Q_lines[k]
                
            constraints.append(p_bal == self.P_load[j])
            constraints.append(q_bal == self.Q_load[j])

        # 4. 物理约束 (防止负电压)
        constraints.append(self.U >= CONFIG.solver.u_min) # V >= 0.5 p.u.
        
        # 目标函数：最小化网损 (可选) 或 可行性检测 (Min 0)
        # 为了求解稳定性，使用最小化 0
        prob = cp.Problem(cp.Minimize(0), constraints)
        
        self.prob = prob

    def solve(self, load_p_mw: Dict[str, float], load_q_mvar: Dict[str, float] = None) -> Dict[str, float]:
        """
        执行潮流计算
        :param load_p_mw: 有功负荷 {bus_id: MW}
        :param load_q_mvar: 无功负荷 {bus_id: MVar} (可选)
        :return: 电压标幺值 {bus_id: v_pu}
        """
        # 1. 数据准备
        p_vec = np.zeros(self.num_buses)
        q_vec = np.zeros(self.num_buses)
        
        # 默认功率因数 tan(arccos(0.95)) ≈ 0.328
        tan_phi = CONFIG.solver.tan_phi

        for bus_id, p_mw in load_p_mw.items():
            if bus_id in self.bus_map:
                idx = self.bus_map[bus_id]
                # 单位换算：MW -> p.u.
                p_pu = p_mw / self.base_mva
                p_vec[idx] = p_pu
                
                # Q的处理逻辑
                if load_q_mvar and bus_id in load_q_mvar:
                    q_vec[idx] = load_q_mvar[bus_id] / self.base_mva
                else:
                    # 如果没给 Q，按 PF=0.95 估算 (假设是感性负载)
                    q_vec[idx] = p_pu * tan_phi
        
        # 赋值给参数
        self.P_load.value = p_vec
        self.Q_load.value = q_vec
        
        # 2. 求解
        try:
            # 使用 ECOS 或 OSQP 求解器 (名称由 config 指定)
            self.prob.solve(solver=getattr(cp, CONFIG.solver.solver_name), verbose=False)
        except Exception as e:
            self.status = "solver_error"
            if self.strict:
                raise RuntimeError(f"Power flow solver failed: {e}") from e
            print(f"❌ [Solver] Math Error: {e}")
            return self._fallback_result()

        # 3. 结果校验
        return self._check_convergence()

    def _check_convergence(self) -> Dict[str, float]:
        """校验收敛性与物理合理性"""
        # 1. 检查求解器状态
        self.status = self.prob.status
        if self.prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            # print(f"⚠️ [Solver] Infeasible Status: {self.prob.status}")
            return self._fallback_result()
        
        # 2. 提取电压
        u_val = self.U.value
        if u_val is None or not np.all(np.isfinite(u_val)):
            self.status = "missing_voltage"
            return self._fallback_result()
            
        v_pu = np.sqrt(np.maximum(u_val, 0)) # 防止极小负数
        
        # 3. 检查物理极值
        min_v = np.min(v_pu)
        max_v = np.max(v_pu)
        
        # 如果电压跌破崩溃下限，说明电网已经崩溃，数学解无意义
        if min_v < CONFIG.solver.collapse_v_min or max_v > CONFIG.solver.collapse_v_max:
            self.status = "voltage_out_of_model_range"
            # print(f"⚠️ [Solver] Voltage Collapse Detected (Min V={min_v:.2f}). Triggering Fallback.")
            return self._fallback_result()
            
        # 4. 格式化输出
        if self.strict:
            current_base_ka = self.base_mva / (math.sqrt(3) * self.base_kv)
            line_current = current_base_ka * np.hypot(self.P_lines.value, self.Q_lines.value) / v_pu[self.line_from]
            self.line_limit_violations = int(np.sum(line_current > np.array(self.line_limits_ka)))
        result = {}
        for i, idx in enumerate(self.bus_ids):
            result[idx] = float(v_pu[i])
            
        return result

    def _fallback_result(self) -> Dict[str, float]:
        """兜底机制：返回全网兜底电压"""
        if self.strict:
            raise RuntimeError(f"Power flow has no usable voltage result ({self.status})")
        return {bid: CONFIG.solver.fallback_voltage for bid in self.bus_ids}
