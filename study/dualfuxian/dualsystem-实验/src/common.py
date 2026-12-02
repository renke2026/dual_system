#存放通用数据结构
import datetime
from typing import Annotated, List, Optional, Literal, TypedDict, Any, Dict
from uuid import uuid4, UUID
from pydantic import BaseModel, Field
from config import CONFIG


# 定义记忆类型枚举
MemoryType = Literal["SNAPSHOT", "EPISODE", "HEURISTIC"]

# --- 基类 ---
class MemoryBase(BaseModel):
    """所有记忆的基类，包含通用元数据"""
    id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime.datetime = Field(default_factory=datetime.datetime.now)
    type: MemoryType
    importance: int = Field(default=1, ge=0, le=10)
    source: str = Field(default="System", description="来源: System, Cognition, Reflection")

    def get_semantic_content(self) -> str:
        """必须由子类实现：返回用于 Embedding 的文本"""
        # Pydantic 模型的方法，子类必须覆盖它
        raise NotImplementedError("Subclasses must implement get_semantic_content")
    
# --- 类型 A: 瞬间快照 (Snapshot) ---
class MemorySnapshot(MemoryBase):
    """
    [短期记忆] 用于记录环境观察、瞬时状态。
    特点：寿命短，大部分会被过滤，不进入长期向量库。
    """
    type: Literal["SNAPSHOT"] = "SNAPSHOT"
    description: str = Field(..., description="自然语言描述，如 'Arrived at Station A'.")
    context_tags: Dict[str, Any] = Field(default_factory=dict, description="辅助标签")

    # ★★★ 关键：必须包含这个方法 ★★★
    def get_semantic_content(self) -> str:
        return f"Snap: {self.description}"
    
# --- 类型 B: 完整情节 (Episode) ---
class MemoryEpisode(MemoryBase):
    """
    [核心记忆] CASE 模型 (Context-Action-State-Effect)。
    这是科研价值最高的数据，用于 System 2 检索相似困境。
    """
    type: Literal["EPISODE"] = "EPISODE"
    simulation_day: Optional[int] = None
    
    # 1. Context (情境)
    trigger_event: str = Field(..., description="触发思考的事件，如 'Low Battery (15%)' 或 'Price Surge'")
    
    # 2. State (意图/心态)
    mental_state: str = Field(..., description="决策时的心态，如 'PANIC', 'COMMITTED', 'LIGHT_SLEEP'")
    
    # 3. Action (决策)
    decision: str = Field(..., description="做出的决定，如 'Reroute to FCS'")
    
    # 4. Effect (后果 - 物理/经济指标)
    outcome: str = Field(..., description="客观结果，如 'Late by 10min', 'Cost $15'")
    
    # 5. Evaluation (主观评价 - 关键!)
    evaluation: Literal["SUCCESS", "ACCEPTABLE", "FAILURE", "REGRET"] = Field(..., description="对此决策的自我评价")
    
    def get_semantic_content(self) -> str:
        """
        [关键 - 优化版] 极致压缩的语义文本。
        格式: "Epi: {Trigger} ({Mental}) -> {Decision} -> {Outcome} [{Eval}]"
        节省 ~30% Token，同时强化因果链条。
        """
        # 示例输出: 
        # "Epi: Low Battery (PANIC) -> Reroute to FCS -> Late 10m, Cost $15 [FAILURE]"
        return (
            f"Epi: {self.trigger_event} ({self.mental_state}) -> "
            f"{self.decision} -> "
            f"{self.outcome} [{self.evaluation}]"
        )

# --- 类型 C: 经验法则 (Heuristic) ---
class MemoryHeuristic(MemoryBase):
    """
    [长期记忆] 经过反思提炼出的规则。
    """
    type: Literal["HEURISTIC"] = "HEURISTIC"
    rule_text: str = Field(..., description="抽象规则，如 'Avoid FCS during morning rush'.")
    derived_from_day: int = Field(default=0, description="第几天总结出来的")

    def get_semantic_content(self) -> str:
        return f"[RULE] {self.rule_text}"

# 1. 定义策略枚举 (移出 Planner，变成全局通用)
EnergyStrategyType = Literal[
    "CONVENIENCE_FIRST",    # 随遇而安：哪里近去哪，不看价格
    "COST_MINIMIZER",       # 价格敏感：对比 Home/Work/Public 价格，选最低
    "RANGE_PROTECTOR",      # 焦虑优先：电量一低(e.g. 60%)就开始找桩，不管价格
    "GRID_TRADER"           # V2G套利：主动寻找放电机会 (高级)
]


class NewsMessage(BaseModel):
    """
    环境广播的消息
    """
    timestamp: datetime.datetime = Field(..., description="新闻发布时间")
    source: str = Field(..., description="来源: Grid, Traffic, Weather")
    category: Literal["PRICE_SURGE", "GRID_ALERT", "TRAFFIC_JAM", "WEATHER"]
    content: str = Field(..., description="自然语言描述，LLM 可读")
    priority: Literal["CRITICAL", "HIGH", "NORMAL"] = Field(default="NORMAL", description="优先级")

    def __str__(self):
        return f"[{self.category}] {self.content}"

# ==========================================
# 1. 记忆模块 (Memory Module)
# ==========================================

# class MemoryObject(BaseModel):
#     """
#     记忆流中的基本单元。
#     对应 Generative Agents 论文中的 Observation / Reflection。
#     """
#     id: UUID = Field(default_factory=uuid4, description="记忆的唯一标识符")
    
#     # --- 内容 ---
#     description: str = Field(..., description="记忆的自然语言描述，例如：'昨天我在A站排队排了很久'")
    
#     # --- 检索所需的元数据 (Retrieval Metadata) ---
#     created_at: datetime.datetime = Field(default_factory=datetime.datetime.now, description="记忆产生的时间")
#     last_accessed_at: datetime.datetime = Field(default_factory=datetime.datetime.now, description="上次被检索到的时间 (用于计算 Recency)")
#     importance_score: int = Field(default=1, ge=1, le=10, description="重要性评分 1-10 (用于计算 Importance)")
    
#     # --- 向量化 (Embedding) ---
#     # 这里使用 List[float] 存储，未来会通过 Gemini API 填充这个向量
#     embedding: Optional[List[float]] = Field(default=None, description="内容的向量表示，用于计算 Relevance (余弦相似度)")

#     def update_access_time(self, current_time: datetime.datetime):
#         """当这条记忆被检索到时，更新访问时间"""
#         self.last_accessed_at = current_time


# ==========================================
# 2. 环境感知模块 (Environment Perception)
# ==========================================

class ChargingStationInfo(BaseModel):
    """单个充电站的信息快照"""
    station_id: str
    station_type: str = "FCS" # ★ 新增：FCS 或 SCS
    distance_km: float
    price_per_kwh: float
    queue_length: int = 0
    estimated_wait_time_min: Optional[int] = 0

class EnvironmentObservation(BaseModel):
    """
    Agent 在某个时间步看到的“世界”。
    V2Sim 的数值环境需要转化为这个对象，再转化为 Prompt。
    """
    current_time: datetime.datetime
    
    # --- 车辆自身状态 ---
    soc: float = Field(..., ge=0.0, le=1.0, description="当前电量 (State of Charge), 0.0-1.0")
    driving_soc_per_km: Optional[float] = Field(default=None, gt=0.0)
    charger_arrival_reserve_soc: Optional[float] = Field(default=None, ge=0.0)
    location: str = Field(..., description="当前位置坐标或描述")
    current_speed: float = Field(default=0.0, description="当前车速 km/h")
    charging_power_kw: float = Field(default=0.0, description="Current charging speed if plugged in.")
    # --- 外部环境 ---
    traffic_status: Literal["Fluency", "Moderate", "Congested", "Unknown"] = "Unknown"
    nearby_stations: List[ChargingStationInfo] = Field(default_factory=list, description="视野范围内的充电站列表")
     # ★★★ 新增：动作反馈字段 ★★★
    # 告诉 LLM 上一分钟发生了什么，而不是用代码强行控制它
    last_action_feedback: Optional[str] = Field(default=None, description="Result of the previous action (e.g., 'Navigation Failed').")
    #  ★★★ 新增：目的地充电设施情报 ★★★
    # 这是一个专门的提示，告诉 LLM 终点有没有桩
    dest_charger_info: Optional[str] = Field(default=None, description="Info about charger at destination, e.g., 'SCS Available at Work'")
    # ★★★ 新增：分类市场均价 (Spatial Anchors) ★★★
    # 相比于单一的 average_market_price，这两个字段能提供更精准的参考系
    market_avg_fcs_price: float = Field(default=0.0, description="全网快充(FCS)平均价格")
    market_avg_scs_price: float = Field(default=0.0, description="全网慢充(SCS)平均价格")
    charging_tariff_unit: Optional[str] = None

    # ★★★ 新增：电网直觉 ★★★
    grid_status_intuition: str = Field(default="Unknown", description="电网宏观状态描述")
    grid_surge_multiplier: float = Field(default=1.0, description="当前电网的溢价倍率 (The Surge Factor)")
    # ★★★ 新增：迟到时长 (Lateness) ★★★
    # 这是一个极其关键的压力指标
    lateness_min: int = Field(default=0, description="当前行程已延误的分钟数 (Current Time - Scheduled Departure)")
    upcoming_schedule_text: Optional[str] = Field(default=None, description="Description of the next trip")
    trip_departure_allowed: Optional[bool] = None
    # def to_natural_language(self, focus_type: Literal["FCS", "SCS", "ALL"] = "ALL") -> str:
    #     """
    #     生成完整的环境描述文本，包含：
    #     1. 自身状态 (时间、位置、电量)
    #     2. 宏观推荐 (最近、最便宜)
    #     3. 详细列表 (所有可见站点)
    #     """
    #     # 1. 基础状态
    #     status_desc = (
    #         f"- Current Time: {self.current_time.strftime('%H:%M')}\n"
    #         f"- My Location: {self.location}\n"
    #         f"- Battery SoC: {self.soc*100:.1f}%\n"
    #         f"- Traffic Condition: {self.traffic_status}"
    #     )

    #     # 2. 筛选站点
    #     if focus_type == "ALL":
    #         target_stations = self.nearby_stations
    #     else:
    #         target_stations = [s for s in self.nearby_stations if s.station_type == focus_type]

    #     # 3. 生成描述
    #     if not target_stations:
    #         # 话术区分
    #         if focus_type == "ALL":
    #             station_desc = "No charging stations found nearby."
    #         else:
    #             station_desc = f"I am looking for {focus_type}, but none are nearby."
    #     else:
    #         # 这里的逻辑简化了，因为目标明确了，直接列出即可
    #         highlights = []
    #         nearest = min(target_stations, key=lambda x: x.distance_km)
    #         cheapest = min(target_stations, key=lambda x: x.price_per_kwh)
    #         highlights.append(f"  * Nearest Station: {nearest.station_id} ({nearest.distance_km:.2f} km)\n"  
    #                             f" * Cheapest Station: {cheapest.station_id} ({cheapest.price_per_kwh:.2f} $/kWh)")

    #         details_list = []
    #         for s in target_stations:
    #             line = (
    #                 f"  - [{s.station_id}] Type:{s.station_type} | "
    #                 f"Price:{s.price_per_kwh:.2f} | Queue:{s.queue_length} | "
    #                 f"Dist:{s.distance_km:.2f}km"
    #             )
    #             details_list.append(line)
            
    #         station_desc = (
    #             f"Looking for: {focus_type}\n" + 
    #             "Summary:\n" + "\n".join(highlights) + "\n"
    #             "Available Options:\n" + "\n".join(details_list)
    #         )

    #     return f"{status_desc}\n\n[Surroundings]\n{station_desc}"


# ==========================================
# 3. Agent 档案与状态 (Agent Profile)
# ==========================================

# 新增：车辆规格定义
class VehicleSpec(BaseModel):
    """车辆物理参数"""
    # 默认值取自 config (唯一参数来源)
    capacity_kwh: float = Field(default=CONFIG.vehicle.capacity_kwh, description="电池总容量 (Tesla Model Y Long Range)")
    max_charge_power_kw: float = Field(default=CONFIG.vehicle.max_charge_power_kw, description="最大快充功率")
    max_slow_power_kw: float = Field(default=CONFIG.vehicle.max_slow_power_kw, description="最大慢充功率")
    car_model: str = Field(default=CONFIG.vehicle.car_model, description="车型描述")

class AgentProfile(BaseModel):
    """
    定义 Agent 的'人设'。
    包含【定性标签】(给LLM看) 和 【定量数值】(给物理引擎看)。
    """
    agent_id: str
    name: str
    
    # --- A. 定性标签 (Qualitative Traits) - 用于 Prompt ---
    role_type: Literal["COMMUTER", "GIG_WORKER"] = Field(..., description="职业角色，决定行程约束")
    
    price_trait: Literal["SENSITIVE", "INSENSITIVE"] = Field(..., description="价格偏好标签")
    
    anxiety_trait: Literal["ANXIOUS", "CALM"] = Field(..., description="焦虑偏好标签")
    
    personality_traits: str = Field(..., description="详细性格描述文本")
    
    # --- B. 定量数值 (Quantitative Values) - 用于 规则/物理计算 ---
    # 数值必须与上面的标签对应 (例如 SENSITIVE 对应 >0.7)
    range_anxiety_level: float = Field(..., ge=0.0, le=1.0, description="焦虑阈值 (0-1)")
    price_sensitivity: float = Field(..., ge=0.0, le=1.0, description="价格敏感度 (0-1)")
    
    # --- C. 车辆属性 ---
    vehicle: VehicleSpec = Field(default_factory=VehicleSpec)
    destination_charging: list[str] = Field(default_factory=list)
    destination_charge_start_weights: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...] | None = Field(
        default=None, min_length=24, max_length=24)
    overnight_charge_start_weights: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...] | None = Field(
        default=None, min_length=24, max_length=24)
    public_charge_start_weights: tuple[Annotated[float, Field(ge=0, allow_inf_nan=False)], ...] | None = Field(
        default=None, min_length=24, max_length=24)
    prefer_home_charging: bool = False
    shared_home_charging: bool = False
    destination_charge_target_soc: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    overnight_charge_target_soc: float | None = Field(default=None, gt=0.0, le=1.0, allow_inf_nan=False)
    energy_strategy: EnergyStrategyType = Field(default="CONVENIENCE_FIRST", description="当前的充电策略模式")

    def get_system_prompt(self) -> str:
        """
        [Prompt Engineering]
        根据定性标签生成 System Prompt，指导 LLM 的决策逻辑。
        """
        # [消融] 统一画像: uniform_persona=True 时，所有 Agent 用同一组定性标签
        if CONFIG.ablation.uniform_persona:
            role = CONFIG.ablation.uniform_persona_role
            price = CONFIG.ablation.uniform_persona_price_trait
            anxiety = CONFIG.ablation.uniform_persona_anxiety_trait
        else:
            role = self.role_type
            price = self.price_trait
            anxiety = self.anxiety_trait

        # 1. 构建角色描述
        role_desc = ""
        if role == "COMMUTER":
            role_desc = ("You value punctuality. Use the departure and arrival times "
                         "of the actual trip described in the current situation.")
        else:
            role_desc = "You drive for a living. Time is money, but charging costs eat into your profits."

        # 2. 构建价格策略描述
        price_desc = ""
        if price == "SENSITIVE":
            price_desc = (
                "You are HIGHLY SENSITIVE to charging prices. "
                "You prefer waiting for off-peak hours or finding cheaper slow chargers. "
                "You hate paying surge prices."
            )
        else:
            price_desc = (
                "You are NOT sensitive to price. "
                "You prioritize convenience and speed over cost. "
                "You are willing to pay extra for fast charging to save time."
            )

        # 3. 构建焦虑策略描述
        anxiety_desc = ""
        if anxiety == "ANXIOUS":
            anxiety_desc = (
                "You have HIGH range anxiety. "
                "You prefer a larger usable driving reserve and may recharge earlier "
                "when the current itinerary offers few reliable charging opportunities."
            )
        else:
            anxiety_desc = (
                "You are CALM about your range. "
                "You are comfortable using more of your available range when the current "
                "route and a later charging opportunity are feasible."
            )

        destination_guideline = ""
        if self.destination_charge_target_soc is not None:
            destination_guideline = (
                "\n        4. **Destination charging**: For an eligible session at home or work, "
                f"you prefer to finish near {self.destination_charge_target_soc:.0%} SoC within the parking window."
            )

        # 4. 组合最终 Prompt
        return f"""
        Role: You are {self.name}, a {role}.
        
        [Core Personality]
        {self.personality_traits}
        
        [Behavioral Guidelines]
        1. **Schedule**: {role_desc}
        2. **Spending Habit**: {price_desc}
        3. **Risk Tolerance**: {anxiety_desc}{destination_guideline}
        
        Your decisions MUST reflect these traits. Do not break character.
        """

# ==========================================
# 4. 状态转移协议 (State Transition Protocol)
# ==========================================

# 4.1 归因来源 (Attribution Source)
# 显式区分是谁做出的决定
TransitionSource = Literal[
    "SYS1_REFLEX",      # 系统 1：规则、反射、生理需求 (无需 LLM)
    "SYS2_COGNITION"    # 系统 2：LLM 深度思考 (耗费 Token)
]

# 4.2 认知意图 / 精神状态 (Mental State / Intent)
# 显式标记 System 2 对 System 1 下达的“封口令”或“配置”
MentalState = Literal[
    "ALERT",        # 警觉：每一帧都检查 Need，随时准备触发思考
    "COMMITTED",    # 专注/承诺：屏蔽普通干扰，强制执行当前计划 (如：强行赶路)
    "LIGHT_SLEEP",  # 浅睡：设定闹钟等待，忽略微小波动 (如：等降价)
    "DEEP_FOCUS"    # 深睡/沉浸：在家睡觉或长途工作，屏蔽一切非致命干扰
]

# 4.3 物理动作 (Physics Action)
# 纯粹的物理操作指令，去除了 "AUTO_" / "COGNITIVE_" 等归因前缀
# 4.3 物理动作 (Physics Action) - ★★★ 回归细粒度定义 ★★★
PhysicsAction = Literal[
    # --- 发车类 ---
    "AUTO_DEPART",       # System 1: 时间/规则触发发车
    "FORCE_DEPART",      # System 2: 强行发车 (忽略焦虑)
    
    # --- 离站类 ---
    "AUTO_UNPLUG",       # System 1: 充满自动拔枪
    "COGNITIVE_DEPART",  # System 2: 没充满但决定拔枪走人

    # --- 导航类 ---
    "FIND_CHARGER",      # 从静止状态决定去找桩
    "CHANGE_STATION",    # 半路换桩
    "ABORT_CHARGE",      # 放弃充电，回原目的地
    "REROUTE",           # 通用改道 (备用)

    # --- 保持/等待类 ---
    "STAY",              # 惯性静止 (无明确目的)
    "STAY_AND_WAIT",     # 有目的的等待 (如等降价)
    "KEEP_DRIVING",      # 继续行驶
    "KEEP_CHARGING",     # 继续充电
    
    # --- 异常类 ---
    "RESET"
]


# 4.4 标准转移数据包 (Transition Packet)
# 这是状态机函数 (_handle_state_xxx) 返回的唯一合法结构
class TransitionPacket(TypedDict):
    # --- 核心层 (必填) ---
    source: TransitionSource        # 谁做的决定？(用于归因分析)
    action: PhysicsAction           # 做什么物理动作？(用于 SUMO 执行)
    new_mental_state: MentalState   # 下一帧的意图是什么？(用于配置 System 1)
    reason: str                     # 原因描述 (用于 Debug)

    # --- 状态层 (选填) ---
    next_state: Optional[str]       # 下一步的物理状态 (IDLE, DRIVING, CHARGING...)
                                    # 如果为 None，通常意味着由执行器根据执行结果动态决定

    # --- 负载层 (Payload - 根据动作选填) ---
    target_id: Optional[str]        # 目标 Station ID 或 目的地 ID (DEPART/REROUTE 用)
    wait_duration: Optional[int]    # 等待时长/闹钟设定 (WAIT/LIGHT_SLEEP 用)
    target_soc: Optional[float]     # 目标电量 (KEEP_CHARGING 用)
    
    trip: Optional[Any]             # 相关的 Trip 对象 (DEPART 用)
    station: Optional[Any]          # 相关的 Station 对象 (DEPART/UNPLUG 用)
    
    llm_data: Optional[Dict[str, Any]] # 如果是 SYS2，这里存放 LLM 的原始输出 (用于写详细日志)

class PerceptionContext(BaseModel):
    """
    [Step 5 Refined] 模糊感知上下文
    使用语言变量 (Linguistic Variables) 描述物理状态，而非简单的布尔报警。
    """
    # 价格感知
    price_status: str = Field(..., description="e.g., 'Cheap', 'Fair', 'Expensive', 'Extremely Overpriced'")
    price_ratio: float = Field(..., description="Current/Average ratio")
    
    # 电量感知
    battery_status: str = Field(..., description="e.g., 'Comfortable', 'Anxious', 'Critical'")
    safety_margin: float = Field(..., description="SoC margin above panic threshold")
    
    # 时间感知
    schedule_status: str = Field(..., description="e.g., 'Early', 'On Time', 'Late', 'Severely Late'")
    
    # 综合描述 (直接注入 Prompt)
    description_text: str = Field(..., description="Natural language summary of the perception.")
    recharge_window_offered: bool = False
    recharge_window_count: int = 0

# ==========================================
# 测试代码 (Verify)
# ==========================================
if __name__ == "__main__":
    print("=== Testing Data Structures ===")
    
    # 1. 测试 Agent Profile (补全必填字段)
    try:
        driver = AgentProfile(
            agent_id="agent_001",
            name="张伟",
            # ★★★ 必须填入这三个字段 ★★★
            role_type="GIG_WORKER",     
            price_trait="SENSITIVE",
            anxiety_trait="ANXIOUS",
            # ---------------------------
            personality_traits="精打细算，为了省几毛钱愿意多跑路。",
            range_anxiety_level=0.7,
            price_sensitivity=0.9
        )
        print(f"✅ Agent 创建成功: {driver.name} ({driver.role_type})")
        print(f"System Prompt 预览:\n{driver.get_system_prompt()[:100]}...\n")
    except Exception as e:
        print(f"❌ AgentProfile 测试失败: {e}")

    # 2. 测试 Memory Snapshot (验证方法是否存在)
    try:
        snap = MemorySnapshot(description="Test Snapshot", importance=1)
        print(f"✅ Snapshot Semantic: {snap.get_semantic_content()}")
    except Exception as e:
        print(f"❌ MemorySnapshot 测试失败: {e}")

    # 3. 测试 Memory Episode
    try:
        epi = MemoryEpisode(
            trigger_event="Low Battery", 
            mental_state="PANIC", 
            decision="WAIT", 
            outcome="Late", 
            evaluation="FAILURE", 
            importance=9
        )
        print(f"✅ Episode Semantic: {epi.get_semantic_content()}")
    except Exception as e:
        print(f"❌ MemoryEpisode 测试失败: {e}")

    print("=== Test Complete ===")
