import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from config import CONFIG
# ==========================================
# 1. 基础数据结构 (Dataclasses)
# ==========================================

@dataclass
class Bus:
    """电网节点 (母线)"""
    id: str
    base_kv: float  # 基准电压 kV
    v_pu: float = 1.0     # 当前电压 (标幺值 per unit)
    v_min: float = 0.9    # 最小电压限制
    v_max: float = 1.1    # 最大电压限制
    
    # ★ 新增：预计算好的 1440 分钟负荷数组
    pd_array: np.ndarray = None # 有功
    qd_array: np.ndarray = None # 无功

    # 基础负载 (不含充电站)
    pd_base_mw: float = 0.0 # 有功负载 MW
    qd_base_mvar: float = 0.0 # 无功负载 Mvar

@dataclass
class Line:
    """输电线路"""
    id: str
    from_bus: str
    to_bus: str
    r_ohm: float  # 电阻 (欧姆)
    x_ohm: float  # 电抗 (欧姆)
    max_i_ka: float = float('inf') # 最大电流 (kA)

@dataclass
class Gen:
    """电源/发电机"""
    id: str
    bus_id: str
    p_max_mw: float
    p_min_mw: float

# ==========================================
# 2. 拓扑管理类
# ==========================================

class GridTopology:
    def __init__(self, grid_file: str):
        self.grid_file = grid_file
        
        # 全局基准值 (默认值取自 config, XML 会覆盖 sb_mva)
        self.sb_mva: float = CONFIG.grid.sb_mva   # 基准功率 (MVA)
        self.ub_kv: float = CONFIG.grid.ub_kv     # 基准电压 (kV)
        
        # 容器
        self.buses: Dict[str, Bus] = {}
        self.lines: List[Line] = []
        self.gens: List[Gen] = []
        
        # 映射：Bus ID -> 连接在该 Bus 上的 Station ID 列表
        # (这个由 CSManager 填充，Grid 只负责提供容器)
        self.bus_station_map: Dict[str, List[str]] = {}

        print(f"⚡ [Grid] 正在加载电网拓扑: {grid_file}")
        self._load_xml()
        self._precompute_profiles() # ★ 加载完立即预计算

    def _parse_value(self, val_str: str) -> float:
        """
        辅助工具：去除单位后缀并转为 float
        例如: "10.2MW" -> 10.2, "0.008ohm" -> 0.008, "inf" -> inf
        """
        if val_str == "inf":
            return float("inf")
        
        if val_str is None:
            return 0.0
        # 常见单位去除 (根据 pdn.grid.xml 的格式)
        units = ["MW", "Mvar", "MVA", "kV", "ohm", "$/MWh2", "$/MWh", "$"]
        clean_str = val_str
        for u in units:
            clean_str = clean_str.replace(u, "")
            
        try:
            return float(clean_str)
        except ValueError:
            return 0.0

    def _load_xml(self):
        tree = ET.parse(self.grid_file)
        root = tree.getroot()
        
        # 1. 读取全局基准
        # ★ 修复：自动读取 XML 定义的 Sb
        sb_str = root.get("Sb", "1.0MVA")
        self.sb_mva = float(sb_str.replace("MVA", ""))
        self.ub_kv = self._parse_value(root.get("Ub", str(self.ub_kv)))
        if not all(np.isfinite(value) and value > 0 for value in (self.sb_mva, self.ub_kv)):
            raise ValueError(f"Invalid grid base power or voltage in {self.grid_file}")
        
        # 2. 读取 Bus (节点)
        for elem in root.findall("bus"):
            bid = elem.get("ID")
            # 注意：XML 里的 V="1.0" 是标幺值
            v_pu = self._parse_value(elem.get("V", "1.0"))
            v_min = self._parse_value(elem.get("MinV", "0.9"))
            v_max = self._parse_value(elem.get("MaxV", "1.1"))
            
            # 读取基础负载
            # ★ 增强版解析逻辑：支持 const 和 分时 item
            pd_profile = {}
            qd_profile = {}
            
            pd_elem = elem.find("Pd")
            if pd_elem is not None:
                if "const" in pd_elem.attrib:
                    val = self._parse_value(pd_elem.get("const"))
                    for h in range(25): pd_profile[h*3600] = val
                else:
                    for item in pd_elem.findall("item"):
                        pd_profile[int(item.get("time"))] = self._parse_value(item.get("value"))
                        
            qd_elem = elem.find("Qd")
            if qd_elem is not None:
                if "const" in qd_elem.attrib:
                    val = self._parse_value(qd_elem.get("const"))
                    for h in range(25): qd_profile[h*3600] = val
                else:
                    for item in qd_elem.findall("item"):
                        qd_profile[int(item.get("time"))] = self._parse_value(item.get("value"))
            
            # 创建 Bus 对象时，将 profile 存入临时变量
            # 稍后在 _precompute_profiles 中统一处理
            bus = Bus(id=bid, base_kv=self.ub_kv, v_pu=v_pu, v_min=v_min, v_max=v_max)
            bus._temp_pd = pd_profile # 临时存储
            bus._temp_qd = qd_profile 
            self.buses[bid] = bus

        # 3. 读取 Line (线路)
        for elem in root.findall("line"):
            line = Line(
                id=elem.get("ID"),
                from_bus=elem.get("From"),
                to_bus=elem.get("To"),
                r_ohm=self._parse_value(elem.get("R")),
                x_ohm=self._parse_value(elem.get("X")),
                max_i_ka=self._parse_value(elem.get("MaxIkA", "inf"))
            )
            self.lines.append(line)

        # 4. 读取 Gen (电源)
        for elem in root.findall("gen"):
            pmin = elem.find("Pmin")
            pmax = elem.find("Pmax")
            
            gen = Gen(
                id=elem.get("ID"),
                bus_id=elem.get("Bus"),
                p_min_mw=self._parse_value(pmin.get("const")) if pmin is not None else 0.0,
                p_max_mw=self._parse_value(pmax.get("const")) if pmax is not None else 0.0
            )
            self.gens.append(gen)

        print(f"✅ 电网加载完成: {len(self.buses)} Nodes, {len(self.lines)} Lines, {self.sb_mva} MVA Base.")

    def get_bus(self, bus_id: str) -> Optional[Bus]:
        return self.buses.get(bus_id)
    
    def _precompute_profiles(self):
        """预计算全天 1440 分钟的负荷，存入数组提升性能"""
        minutes_in_day = 1440
        x_minutes = np.arange(minutes_in_day) # 0, 1, 2...1439
        
        for bus in self.buses.values():
            # 处理 Pd
            times = sorted(bus._temp_pd.keys())
            vals = [bus._temp_pd[t] for t in times]
            # 将秒转为分钟
            time_mins = [t // 60 for t in times]
            bus.pd_array = np.interp(x_minutes, time_mins, vals)
            
            # 处理 Qd
            q_times = sorted(bus._temp_qd.keys())
            q_vals = [bus._temp_qd[t] for t in q_times]
            q_time_mins = [t // 60 for t in q_times]
            bus.qd_array = np.interp(x_minutes, q_time_mins, q_vals)
            
            # 清理临时变量
            del bus._temp_pd
            del bus._temp_qd
