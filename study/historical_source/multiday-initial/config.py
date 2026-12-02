# -*- coding: utf-8 -*-
"""
================================================================================
 config.py —— 项目总控文件 (Master Configuration / 唯一参数来源)
================================================================================

这个文件是整个项目的【唯一参数来源】。仿真循环、电网、充电站、SUMO、
Agent 认知、记忆系统、LLM 调用、数据生成、绘图……所有可调参数都集中在这里。

任何模块需要参数时，都应该：
    from config import CONFIG
    print(CONFIG.simulation.days)

而不是在代码里写死 magic number。

-------------------------------------------------------------------------------
使用方法
-------------------------------------------------------------------------------
1. 直接改这个文件的默认值。
2. 数据准备与仿真已分离为两个入口：
       python generate.py                # 生成数据 (定价/Agent/NPC)
       python generate.py --case 12nodes # 切路网生成
       python generate.py --npcs 250     # 指定 NPC 数量
       python run.py                     # 用现有数据跑仿真 + 绘图
       python run.py --case 12nodes      # 切路网仿真
       python run.py --days 5            # 覆盖仿真天数
       python run.py --skip-plot         # 只仿真不绘图
3. 敏感信息 (API Key) 支持环境变量覆盖：
       $env:DEEPSEEK_API_KEY="..."   (Windows PowerShell)
       $env:GOOGLE_API_KEY="..."
   未设置环境变量时，回退到下方 Secrets 里的默认值 (不破坏原有运行方式)。

⚠️ 安全提示：API Key 属于敏感信息。若此仓库会被分享/提交，请务必改为
   环境变量注入，并删除 Secrets 里的明文默认值。
================================================================================
"""

import os

# ---------------------------------------------------------------------------
# HuggingFace 下载镜像
#   国内直连 huggingface.co 会超时，导致 sentence-transformers 无法下载
#   向量模型 (all-MiniLM-L6-v2 / cross-encoder 等)。这里默认走 hf-mirror.com。
#   用 setdefault，保证用户自己设置的 HF_ENDPOINT (如代理) 优先。
# ---------------------------------------------------------------------------
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional

# ============================================================
# 0. 项目根目录与路径常量
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent
CASE_DIR = PROJECT_ROOT / "case"

# ============================================================
# 路网案例注册表 (Case Registry)
#   每个案例显式列出其 9 个配套文件，PathConfig 据此生成全部路径。
#   新增案例只需在此加一个 dict。
#   - "nanjing": case/nanjing_nodes/37nodes.*
#   - "12nodes": 命名不统一 —— 路网用 12nodes.* 前缀，但电网叫 pdn.grid.xml、
#                TAZ 标注叫 taz_type.txt、Agent/NPC 叫 agents.json / npcs.json。
# ============================================================
CASE_REGISTRY = {
    "nanjing": {
        "net_file": CASE_DIR / "nanjing_nodes" / "37nodes.net.xml",
        "taz_file": CASE_DIR / "nanjing_nodes" / "37nodes.taz.xml",
        "type_file": CASE_DIR / "nanjing_nodes" / "37nodes_taz_type.txt",
        "station_file": CASE_DIR / "nanjing_nodes" / "37nodes.cs.price.xml",
        "grid_file": CASE_DIR / "nanjing_nodes" / "37nodes.grid.xml",
        "fcs_file": CASE_DIR / "nanjing_nodes" / "37nodes.fcs.xml",
        "scs_file": CASE_DIR / "nanjing_nodes" / "37nodes.scs.xml",
        "agents_file": CASE_DIR / "nanjing_nodes" / "37nodes_agents.json",
        "npcs_file": CASE_DIR / "nanjing_nodes" / "37nodes_npcs.json",
    },
    "12nodes": {
        "net_file": CASE_DIR / "12nodes" / "12nodes.net.xml",
        "taz_file": CASE_DIR / "12nodes" / "12nodes.taz.xml",
        "type_file": CASE_DIR / "12nodes" / "taz_type.txt",
        "station_file": CASE_DIR / "12nodes" / "12nodes.cs.price.xml",
        "grid_file": CASE_DIR / "12nodes" / "pdn.grid.xml",
        "fcs_file": CASE_DIR / "12nodes" / "12nodes.fcs.xml",
        "scs_file": CASE_DIR / "12nodes" / "12nodes.scs.xml",
        "agents_file": CASE_DIR / "12nodes" / "agents.json",
        "npcs_file": CASE_DIR / "12nodes" / "npcs.json",
    },
}
DEFAULT_CASE = "12nodes"  # 默认路网案例 (不带 --case 时生效；改这里即改默认)


# ============================================================
# 1. 路径配置 (PathConfig)
#    所有文件路径集中在此，改成绝对路径后，无论从哪个目录启动都能定位。
# ============================================================
@dataclass
class PathConfig:
    # --- 路网案例选择 (唯一需要改的开关) ---
    #   "12nodes" -> case/12nodes.*        (默认)
    #   "nanjing" -> case/nanjing_nodes/37nodes.*
    case_name: str = DEFAULT_CASE
    input_set: str = "foundation"

    # --- 以下路径由 __post_init__ 依据 case_name 自动生成 (初始为空串占位) ---
    net_file: str = ""
    taz_file: str = ""
    type_file: str = ""
    station_file: str = ""   # 由 overwrite_prices.py 生成
    grid_file: str = ""
    fcs_file: str = ""       # 生成价格时的输入
    scs_file: str = ""       # 生成价格时的输入
    agents_file: str = ""
    npcs_file: str = ""

    # --- 案例无关的固定路径 ---
    archetypes_file: str = str(CASE_DIR / "archetypes.json")
    results_dir: str = str(PROJECT_ROOT / "results")
    chroma_db: str = str(PROJECT_ROOT / "chroma_db")
    sumo_log: str = str(PROJECT_ROOT / "sumo_error.log")

    def __post_init__(self):
        info = CASE_REGISTRY.get(self.case_name)
        if info is None:
            raise ValueError(
                f"未知路网案例: {self.case_name!r}，可选: {sorted(CASE_REGISTRY)}"
            )
        if self.input_set not in ("foundation", "legacy"):
            raise ValueError("Case inputs must be foundation or legacy")
        info = dict(info)
        if self.input_set == "foundation":
            foundation = info["agents_file"].parent / "foundation"
            for key in ("agents_file", "npcs_file"):
                info[key] = foundation / info[key].name
            if self.case_name == "nanjing":
                for key in ("net_file", "grid_file", "station_file"):
                    info[key] = foundation / info[key].name
        for key, path in info.items():
            setattr(self, key, str(path))


# ============================================================
# 3. 仿真循环 (SimulationConfig)
# ============================================================
@dataclass
class SimulationConfig:
    days: int = 1                      # 仿真天数
    policy_vehicles: int | None = None
    policy_cohort_seed: int | None = None
    step_minutes: int = 1              # 每个仿真步长 (分钟)
    start_hour: int = 0                # 重置模式每天、连续模式首日的起始小时
    end_hour: int = 24                 # 每天结束运行的小时 (24:00)
    day_boundary: str = "reset"
    workday_departures: str = "adaptive"
    traffic_engine: str = "sumo"
    base_date: datetime.date = field(
        default_factory=lambda: datetime.date(2025, 5, 20)
    )
    max_api_concurrency: int = 5       # 同时飞向 LLM 的最大并发数 (遇 429 限流可降到 3)
    sumo_gui: bool = False             # False=命令行模式 (更快); 看动画时用 run.py --gui 临时开
    sumo_step_length: float = 1.0      # SUMO 仿真步长 (秒)
    sumo_threads: int = 1             # SUMO 微观仿真线程数
    sumo_background_routing: str = "static"
    sumo_max_end_time: int = 86400 * 100  # SUMO 最大结束时间, 保持待命不退出
    sumo_waiting_time_memory: int = 1000  # SUMO 死锁保护 (等待时间记忆窗口)

    @property
    def steps_per_day(self) -> int:
        return self.steps_in_window(*self.day_window(0, self.days))

    def day_window(self, day: int, days: int) -> tuple[int, int]:
        if self.day_boundary == "reset":
            return self.start_hour, self.end_hour
        return self.start_hour if day == 0 else 0, self.end_hour if day == days - 1 else 24

    def steps_in_window(self, start_hour: int, end_hour: int) -> int:
        if not 0 <= start_hour < end_hour <= 24:
            raise ValueError("Simulation window must lie within 00:00..24:00")
        minutes = (end_hour - start_hour) * 60
        if self.step_minutes < 1 or minutes % self.step_minutes:
            raise ValueError("step_minutes must be positive and divide the daily simulation window")
        return minutes // self.step_minutes

    @property
    def traffic_step_seconds(self) -> float:
        return 1.0 if self.traffic_engine == "uxsim" else self.sumo_step_length

    @property
    def traffic_ticks_per_step(self) -> int:
        return 60 * self.step_minutes if self.traffic_engine == "uxsim" else self.sumo_ticks_per_step

    @property
    def sumo_ticks_per_step(self) -> int:
        from decimal import Decimal

        tick = Decimal(str(self.sumo_step_length))
        if not tick.is_finite() or tick <= 0:
            raise ValueError("SUMO step length must be positive and finite")
        step_seconds = self.step_minutes * 60
        if tick % Decimal("0.001") or step_seconds % tick:
            raise ValueError("SUMO ticks must use whole milliseconds and divide the controller step")
        return int(step_seconds // tick)


# ============================================================
# 4. 车辆物理参数 (VehicleConfig)
# ============================================================
@dataclass
class VehicleConfig:
    capacity_kwh: float = 75.0         # 电池总容量 (Tesla Model Y Long Range)
    max_charge_power_kw: float = 250.0 # 最大快充功率
    max_slow_power_kw: float = 11.0    # 最大慢充功率
    car_model: str = "Tesla Model Y"
    # Zhan et al., 10.5281/zenodo.13852045, Fig. 2c, Nanjing passenger EVs in May.
    driving_kwh_per_100km: float = 16.46518987341772
    # --- SUMO 车型物理尺寸 ---
    length_m: float = 4.8
    width_m: float = 2.0
    min_gap_m: float = 2.5


# ============================================================
# 5. 充电站 (StationConfig)
# ============================================================
@dataclass
class StationConfig:
    fcs_max_power_kw: float = 120.0    # 快充桩硬件功率
    scs_max_power_kw: float = 7.0      # 12nodes，论文表 3 每个慢充槽位的额定功率
    default_slots: int = 10            # XML 未指定 slots 时的默认桩数
    wait_time_factor: float = 30.0     # 预估等待 = (排队数/桩数) * 此系数 (分钟)
    fcs_full_soc: float = 0.95         # FCS 充满判定阈值 (达到即自动拔枪)


# ============================================================
# 6. 电网调度 (GridConfig)
# ============================================================
@dataclass
class GridConfig:
    sb_mva: float = 1.0                # 基准功率 (MVA) 默认值, XML 可覆盖
    ub_kv: float = 10.0                # 基准电压 (kV) 默认值
    v_safe: float = 0.98               # 安全电压: 低于此值开始涨价
    v_critical: float = 0.92           # 临界电压: 低于此值进入指数暴涨区
    price_linear_high: float = 3.0     # 线性涨价区上限倍率
    price_max: float = 10.0            # 倍率封顶
    price_surge_exp: float = 10.0      # 危险区指数惩罚系数
    price_history_len: int = 5         # 移动平均滤波窗口 (分钟)
    limit_slope: float = 10.0          # 限流 P-Controller 斜率
    limit_floor: float = 0.1           # 限流最低保留功率比例
    broadcast_cooldown_s: int = 1800   # 新闻广播冷却时间 (秒)
    price_surge_threshold: float = 3.0 # 触发 PRICE_SURGE 事件的倍率阈值
    grid_alert_voltage: float = 0.88   # 触发 GRID_ALERT 事件的电压阈值
    intuition_critical: float = 0.92   # 直觉: CRITICAL OVERLOAD 分界
    intuition_heavy: float = 0.96      # 直觉: HEAVY LOAD 分界


# ============================================================
# 7. 潮流求解器 (SolverConfig)
# ============================================================
@dataclass
class SolverConfig:
    tan_phi: float = 0.328             # 功率因数角 tan(arccos(0.95)) ≈ 0.328
    u_min: float = 0.25                # U = V^2 下界 (V >= 0.5 p.u.)
    collapse_v_min: float = 0.5        # 电压崩溃判定下限
    collapse_v_max: float = 1.5        # 电压崩溃判定上限
    fallback_voltage: float = 0.85     # 求解失败时的兜底电压
    solver_name: str = "ECOS"          # cvxpy 求解器 (ECOS / OSQP)


# ============================================================
# 8. Agent 认知与行为 (AgentConfig)
# ============================================================
@dataclass
class AgentConfig:
    # --- 物理代谢 ---
    consumption_per_km: float = 0.005  # 每公里 SoC 消耗 (0.5% / km)
    survival_buffer: float = 0.02      # 生存底线绝对保留量 (2%)
    base_consumption_per_min: float = 0.0001  # 每分钟基础代谢 (空调/车机)
    drive_consumption_scale: float = 1.3       # 动能消耗修正系数

    # --- 舒适/恐慌阈值 ---
    comfort_base: float = 0.05         # 舒适缓冲基础值
    comfort_anxiety_scale: float = 0.15    # 舒适缓冲焦虑系数
    comfort_anxiety_scale_alt: float = 0.10  # Layer3 场景的舒适系数 (稍低)
    panic_base: float = 0.30           # 恐慌阈值基础值
    panic_anxiety_scale: float = 0.50  # 恐慌阈值焦虑系数
    panic_gig_offset: float = 0.10     # 网约车恐慌加成
    panic_sensitive_offset: float = -0.05  # 价格敏感者恐慌减成
    driving_discount: float = 0.8      # 开车时恐慌阈值折扣

    # --- 涌现点 ---
    insensitive_emerge_soc: float = 0.40   # 土豪在电量低于此值时产生"想满电"的涌现点

    # --- 价格感知 ---
    price_tolerance_base: float = 1.5      # 价格容忍度基础值
    price_tolerance_scale: float = 0.4     # 价格容忍度敏感度系数
    bargain_threshold: float = 0.9         # 低于此倍率视为 BARGAIN

    # --- 时间感知 ---
    slight_late_min: int = 15              # 轻微迟到阈值 (分钟)
    dist_to_go_default_km: float = 10.0    # IDLE 时评估电量的默认距离

    # --- 宵禁 (深夜禁止思考) ---
    curfew_start_hour: int = 0
    curfew_end_hour: int = 6

    # --- 预期违背检测 ---
    price_surprise_tolerance: float = 0.1  # 到站价格暴涨容忍度 ($)
    queue_surprise_extra: int = 2          # 排队比预期多几辆视为恶化

    # --- 效用评价权重 ---
    w_time_base: float = 1.0
    w_time_commuter: float = 3.0
    w_time_gig: float = 1.5
    w_money_base: float = 1.0
    w_money_sensitive: float = 3.0
    w_money_insensitive: float = 0.5
    w_anxiety_base: float = 1.0
    w_anxiety_anxious: float = 3.0
    w_anxiety_calm: float = 0.8

    # --- 效用系数 ---
    u_time_per_min: float = -1.0           # 迟到每分钟扣分
    u_cost_per_dollar: float = -2.0        # 每美元扣分
    u_soc_critical_scale: float = -50.0    # 电量 < 20% 时每 1% 扣分
    u_soc_climb: float = 1.0               # 20%~50% 区间每 1% 加分
    u_soc_saturated: float = 30.0          # >50% 固定奖励
    u_gain_per_kwh: float = 5.0            # 每充 1 度电加分

    # --- 效用评价标签阈值 ---
    eval_failure: float = -100.0
    eval_regret: float = -30.0
    eval_acceptable: float = 20.0

    # --- 价格心理锚点 ---
    price_anchor_new: float = 0.8          # 新价格占比
    price_anchor_old: float = 0.2          # 旧锚点占比
    initial_history_avg_price: float = 1.0 # 初始价格先验

    # --- 日程调度 (5min / unit) ---
    schedule_shift_unit_min: int = 5


# ============================================================
# 9. NPC 行为 (NPCConfig)
# ============================================================
@dataclass
class NPCConfig:
    max_daily_trips_default: int = 2   # 通勤者每日最大行程
    consumption_rate_default: float = 0.01
    capacity_kwh: float = 60.0
    fcs_full_soc: float = 0.95


# ============================================================
# 10. 记忆系统 (MemoryConfig)
# ============================================================
@dataclass
class MemoryConfig:
    alpha_recency: float = 1.0         # 检索权重: 近因
    beta_importance: float = 1.0       # 检索权重: 重要性
    gamma_relevance: float = 1.0       # 检索权重: 相关性
    reflection_threshold: int = 100    # 累积重要性达到此值触发反思
    snapshot_storage_threshold: int = 4  # 低于此重要性的 Snapshot 不入库
    recent_buffer_maxlen: int = 50     # 近期记忆缓冲区大小
    decay_factor: float = 0.99         # 近因衰减系数 (每小时)
    default_top_k: int = 3             # 默认检索条数
    reflect_model: str = "Qwen2.5-7B-Instruct"  # 反思用的 Gemini 模型


# ============================================================
# 11. 向量库存储 (StorageConfig)
# ============================================================
@dataclass
class StorageConfig:
    embedding_model: str = "all-MiniLM-L6-v2"           # 本地向量化模型
    scorer_model: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"  # 重要性打分模型
    collection_name: str = "global_memory_space"        # Chroma 全局集合名
    hnsw_space: str = "cosine"                          # 相似度度量


# ============================================================
# 12. LLM 配置 (LLMConfig)
# ============================================================
@dataclass
class LLMConfig:
    # --- DeepSeek (Agent 决策 / 反思) ---
    deepseek_model: str = "Qwen2.5-7B-Instruct"
    deepseek_temperature: float = 0.7
    deepseek_retries: int = 3
    deepseek_request_interval_s: float = 0.1  # 每次调用后间隔 (原 0.5，已降低以提速)
    deepseek_backoff_base_s: float = 2.0      # 重试退避基数
    use_mock_llm: bool = False               # True=不调用 API, 用 mock 返回 (调试用)

    # --- Gemini (原型生成) ---
    gemini_model: str = "Qwen2.5-7B-Instruct"

    # --- 检索策略 ---
    retrieve_similar_top_k: int = 2      # 相似经历通道
    retrieve_trauma_top_k: int = 2       # 创伤经历通道
    retrieve_critical_top_k: int = 1     # 关键快照通道
    critical_snapshot_importance: int = 8  # 关键快照的最低重要性


# ============================================================
# 13. 数据生成 (GenerationConfig)
# ============================================================
@dataclass
class GenerationConfig:
    # --- Agent 生成 (generate_agents_file.py) ---
    agents_seed: int = 42
    instances_per_archetype: int = 4    # 每个原型生成实例数 (8 原型 x N)
    force_new_archetypes: bool = False  # True=强制重新用 LLM 生成原型
    initial_soc_min: float = 0.25       # 初始 SoC 下界
    initial_soc_max: float = 0.75       # 初始 SoC 上界

    # 数值映射范围 (定性 -> 定量)
    sensitive_price_range: Tuple[float, float] = (0.75, 1.0)
    insensitive_price_range: Tuple[float, float] = (0.0, 0.25)
    anxious_range: Tuple[float, float] = (0.7, 1.0)
    calm_range: Tuple[float, float] = (0.0, 0.3)

    # 安全缓冲 (分钟)
    anxious_safety_buffer: Tuple[int, int] = (5, 10)
    calm_safety_buffer: Tuple[int, int] = (0, 5)

    # 物理耗时估算
    speed_noise_sigma: float = 3.0      # 高斯噪声标准差 (km/h)
    speed_floor: float = 10.0           # 最低速度下限
    overhead_min: Tuple[int, int] = (2, 5)  # 停车/启动基础时间

    # --- NPC 生成 (generate_npcs.py) ---
    npcs_count: int = 10000
    npcs_seed: int = 42
    npc_commuter_ratio: float = 0.7     # 通勤者占比
    npc_cheapest_ratio: float = 0.5     # CHEAPEST 策略占比
    npc_soc_min: float = 0.2
    npc_soc_max: float = 0.65
    npc_commuter_first_depart: Tuple[int, int] = (7, 8)   # 上班 7:00-8:59
    npc_commuter_return: Tuple[int, int, int, int] = (16, 18, 30, 30)  # 下班 16:30-18:30
    npc_gig_first_depart: Tuple[int, int] = (6, 6)        # 网约车 6:00-6:59
    npc_gig_max_trips: Tuple[int, int] = (20, 25)
    npc_consumption_rate: Tuple[float, float] = (0.015, 0.025)
    npc_path_check_attempts: int = 50   # 连通性校验重试次数


# ============================================================
# 14. 定价策略 (PricingConfig)
#     格式: (开始小时, 价格倍率), 必须按时间顺序覆盖 0-24h
# ============================================================
@dataclass
class PricingConfig:
    profiles: dict = field(default_factory=lambda: {
        # Profile A: 住宅区 (Home) - 夜间低谷福利
        "HOME": [(0, 0.5), (7, 1.0), (22, 0.5)],
        # Profile B: 工作区 (Work) - 白天高峰惩罚
        "WORK": [(0, 1.0), (8, 1.5), (17, 1.0)],
        # Profile C: 公共快充 (FCS) - 全天高价 + 尖峰惩罚
        "FCS": [(0, 1.5), (8, 3.0), (10, 2.0), (17, 3.0), (20, 1.5)],
    })
    fcs_psell: float = 0.5             # FCS V2G 回购价 (FCS 通常不支持 V2G)
    scs_psell: float = 1.0             # SCS V2G 回购价


# ============================================================
# 15. 绘图 (PlotConfig)
# ============================================================
@dataclass
class PlotConfig:
    result_dir: Optional[str] = None    # None = 自动找 results/ 下最新目录
    output_subdir: str = "plots"
    font_family: str = "Arial"
    figsize: Tuple[float, float] = (12.0, 6.0)


# ============================================================
# 16. 流水线开关 (PipelineConfig)
#     决定 run.py 一键执行哪些阶段。
# ============================================================
@dataclass
class PipelineConfig:
    # --- 数据生成 (由 generate.py 读取) ---
    generate_prices: bool = True        # 阶段 1: 生成定价 XML
    generate_agents: bool = True        # 阶段 2: 生成 Agent (含原型)
    generate_npcs: bool = True          # 阶段 3: 生成 NPC
    # --- 仿真与绘图 (由 run.py 读取) ---
    simulate: bool = True               # 阶段 4: 运行仿真
    plot: bool = True                   # 阶段 5: 绘图


# ============================================================
# 17. 消融实验开关 (AblationConfig)
#     [阶段 1: 代码埋点准备] 审稿意见回复所需的对照组开关。
#     所有开关默认 False —— 默认跑出的结果与改造前完全一致。
#     后续跑对照实验时，直接翻这里 (或用 DUALSYS_* 环境变量) 即可。
# ============================================================
@dataclass
class AblationConfig:
    # --- 决策引擎 Baseline 总开关 (run.py --baseline) ---
    # "full"      = 完整双系统 (System-1 规则 + System-2 LLM 决策)，默认。
    # "event_llm" = Baseline A: 事件触发型 LLM (无认知状态机)。等价于 baseline_no_cognitive_state=True。
    # "mnl"       = Baseline B: 传统 MNL 离散选择模型 (完全非 LLM，个性化权重)。
    baseline_mode: str = "full"

    # --- A. 事件触发型 Baseline (解决 R2-P2, R3-P3) ---
    # True = 剥离"认知状态(注意/精神)机制"，只保留"事件触发 + LLM 决策"。
    #   剥离范围：COMMITTED/LIGHT_SLEEP/DEEP_FOCUS 护盾、贪睡闹钟、优先级矩阵。
    #   保留范围：记忆检索、System-1 阈值规则 (因为"记忆机制"是类别五的独立议题)。
    baseline_no_cognitive_state: bool = False

    # --- B. FSM / Pydantic 约束消融 (解决 R3-P4, R2-P5) ---
    # True = 不做 Pydantic schema 校验，接受 LLM 裸 JSON (记录裸输出非法率)。
    disable_pydantic_validation: bool = False
    # True = 关闭状态机/逻辑纠偏 (_validate_logic)，裸动作直接执行并记录物理碰撞率。
    disable_fsm_intercept: bool = False

    # --- C. 画像 vs 参数消融 (解决 R2-P4, R3-P8) ---
    # uniform_persona:      True = 所有 Agent 用同一份画像提示词 (参数仍异质)。
    # uniform_numeric_params: True = 所有 Agent 用同一组数值参数
    #                           (range_anxiety_level / price_sensitivity + 效用权重标签)，
    #                           但提示词仍异质。
    uniform_persona: bool = False
    uniform_numeric_params: bool = False

    # 统一画像的固定原型 (uniform_persona=True 时生效)
    uniform_persona_role: str = "COMMUTER"
    uniform_persona_price_trait: str = "SENSITIVE"
    uniform_persona_anxiety_trait: str = "ANXIOUS"

    # 统一数值参数的固定值 (uniform_numeric_params=True 时生效)
    uniform_anxiety_level: float = 0.5
    uniform_price_sensitivity: float = 0.5
    uniform_param_role: str = "COMMUTER"          # 效用权重选取用的固定职业
    uniform_param_price_trait: str = "SENSITIVE"  # 效用权重选取用的固定价格标签
    uniform_param_anxiety_trait: str = "ANXIOUS"  # 效用权重选取用的固定焦虑标签

    # --- D. 记忆系统消融 (解决类别五：记忆机制是否必要) ---
    # True = 完全关闭记忆系统：不加载向量模型、不检索、不写入、不反思。
    #   Agent 每次决策只用「当前状态 + System-1 规则 + 画像提示词」，无任何历史。
    #   与 A/B/C 正交，可叠加。
    #   默认 True (无记忆)：要开启记忆用 run.py --memory，或把这里改成 False。
    disable_memory: bool = True

    # Table 7 toggles operate on separate parts of the memory/evolution pipeline.
    no_negative_bias: bool = False
    fixed_personality: bool = False
    no_distillation: bool = False
    freeze_nightly_learning: bool = False
    reset_cross_day_cognition: bool = False
    disable_curtailment: bool = False
    paper_event_gate: bool = False
    event_physical_protocol: bool = False
    seed_local_inference: bool = False
    enforce_station_occupancy: bool = False
    rule_fcs_complete: bool = False
    rule_proactive_charging: bool = False
    workplace_preferred_fill: bool = False
    workplace_dwell_fill: bool = False
    enforce_action_constraints: bool = False
    correct_schedule_context: bool = False
    case_incremental_charge_delay: bool = False


# ============================================================
# 18. Baseline B: MNL 传统选站模型配置 (MNLConfig)
#     [Baseline B] 非 LLM 传统基准：基于效用 (时间成本 + 电费成本 + 距离) 的
#     Multinomial Logit 离散选择，softmax 采样选站。
# ============================================================
@dataclass
class MNLConfig:
    # 效用: U_i = -β_time·时间_i - β_price·价格_i - β_distance·距离_i
    #   时间_i = 排队等待(min) + 行驶时间(distance/avg_speed*60)
    beta_time: float = 0.5        # 时间成本权重 (每分钟)
    beta_price: float = 30.0      # 电费成本权重 (每 $/kWh)
    beta_distance: float = 1.0    # 距离权重 (每 km)
    low_energy_penalty: float = 400.0  # Quadratic penalty for a fractional SoC deficit.
    # 个性化缩放 (用 profile 的 range_anxiety_level / price_sensitivity)
    anxiety_time_scale: float = 1.0         # β_time *= (1 + anxiety * scale)
    price_sensitivity_scale: float = 1.0    # β_price *= (1 + price_sensitivity * scale)
    # 行驶时间折算参数
    avg_speed_kmh: float = 30.0   # 城市平均车速假设 (km/h)
    # softmax 温度 (越小越接近 argmax，越大越随机)
    temperature: float = 1.0


# ============================================================
# 根配置 (Root Config)
# ============================================================
@dataclass
class LocalLLMConfig:
    model_name: str = "Qwen2.5-7B-Instruct"
    base_url: str = "http://127.0.0.1:18080/v1"
    source_model_dir: str = "D:/llm_model_qwen2.5"
    gguf_file: str = str(PROJECT_ROOT / ".cache/local_models/Qwen2.5-7B-Instruct.Q8_0.gguf")
    precision: str = "Q8_0"
    runtime_tag: str = "b12556"
    server_slots: int = 4
    context_per_slot: int = 8192
    speculative: str = "none"
    max_new_tokens: int = 4096
    top_p: float = 0.8
    top_k: int = 20
    repeat_penalty: float = 1.05
    auto_start: bool = True

@dataclass
class Config:
    local_llm: LocalLLMConfig = field(default_factory=LocalLLMConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    station: StationConfig = field(default_factory=StationConfig)
    grid: GridConfig = field(default_factory=GridConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    npc: NPCConfig = field(default_factory=NPCConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    plot: PlotConfig = field(default_factory=PlotConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    mnl: MNLConfig = field(default_factory=MNLConfig)
    compact_replies: bool = False

    def describe(self) -> str:
        return (f"Case: {self.paths.case_name}; days: {self.simulation.days}; "
                f"traffic: {self.simulation.traffic_engine}; "
                f"window: {self.simulation.start_hour}:00-{self.simulation.end_hour}:00\n"
                f"LLM: {self.local_llm.model_name} ({self.local_llm.precision}, local GPU)\n"
                f"Endpoint: {self.local_llm.base_url}; concurrency: {self.simulation.max_api_concurrency}\n"
                f"Memory enabled: {not self.ablation.disable_memory}; baseline: {self.ablation.baseline_mode}")


# 全局单例：所有模块从这里读取参数
CONFIG = Config()


# ============================================================
# 环境变量覆盖桥 (Env Override Bridge)
#     run.py 通过设置这些环境变量，把命令行参数传递给各阶段的子进程。
#     你也可以手动 export 它们来临时覆盖，而无需改动本文件。
# ============================================================
def _apply_env_overrides():
    def _int(name):
        v = os.environ.get(name)
        return int(v) if v is not None else None

    def _bool(name):
        v = os.environ.get(name)
        return (v == "1") if v is not None else None

    # --- 路网案例切换 (优先处理，会影响 paths 下的所有路径) ---
    CONFIG.paths.case_name = os.environ.get("DUALSYS_CASE", CONFIG.paths.case_name)
    CONFIG.paths.input_set = os.environ.get("DUALSYS_INPUT_SET", CONFIG.paths.input_set)
    CONFIG.paths.__post_init__()

    if _int("DUALSYS_DAYS") is not None:
        CONFIG.simulation.days = _int("DUALSYS_DAYS")
    if _bool("DUALSYS_GUI") is not None:
        CONFIG.simulation.sumo_gui = _bool("DUALSYS_GUI")
    if _int("DUALSYS_CONCURRENCY") is not None:
        CONFIG.simulation.max_api_concurrency = _int("DUALSYS_CONCURRENCY")
    if _int("DUALSYS_NPCS") is not None:
        CONFIG.generation.npcs_count = _int("DUALSYS_NPCS")
    if _int("DUALSYS_SEED") is not None:
        CONFIG.generation.agents_seed = _int("DUALSYS_SEED")
        CONFIG.generation.npcs_seed = _int("DUALSYS_SEED")
    if _int("DUALSYS_INSTANCES") is not None:
        CONFIG.generation.instances_per_archetype = _int("DUALSYS_INSTANCES")
    if _bool("DUALSYS_FORCE_NEW") is not None:
        CONFIG.generation.force_new_archetypes = _bool("DUALSYS_FORCE_NEW")
    if os.environ.get("DUALSYS_RESULT_DIR"):
        CONFIG.plot.result_dir = os.environ.get("DUALSYS_RESULT_DIR")

    from runtime_support import ABLATION_OVERRIDES, BASELINE_MODES
    if CONFIG.paths.input_set == "foundation":
        CONFIG.ablation.enforce_station_occupancy = True
        CONFIG.ablation.enforce_action_constraints = True
        CONFIG.ablation.paper_event_gate = True
        CONFIG.ablation.event_physical_protocol = True
        CONFIG.ablation.case_incremental_charge_delay = True
    for field, variable in ABLATION_OVERRIDES.items():
        value = _bool(variable)
        if value is not None:
            setattr(CONFIG.ablation, field, value)

    # --- Baseline 决策引擎选择 (run.py --baseline): full / event_llm / mnl ---
    bm = os.environ.get("DUALSYS_BASELINE")
    if bm:
        if bm not in BASELINE_MODES:
            raise ValueError(f"Unknown decision baseline: {bm}")
        CONFIG.ablation.baseline_mode = bm
    # 派生: event_llm / mnl 都强制剥离认知状态机 (无 ALERT/COMMITTED/LIGHT_SLEEP 多级拦截)
    if CONFIG.ablation.baseline_mode != "full":
        CONFIG.ablation.baseline_no_cognitive_state = True


_apply_env_overrides()


if __name__ == "__main__":
    print(CONFIG.describe())


# Runtime acceleration; no behavioral parameters are overridden here.
from runtime_support import configure_runtime
configure_runtime(CONFIG)
