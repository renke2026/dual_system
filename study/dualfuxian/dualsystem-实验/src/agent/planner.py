from contextlib import nullcontext
import hashlib
import json
import logging
import asyncio
import os
import random
import re
import time
from src.utils.local_llm import make_async_client, sampling_parameters
from typing import List, Optional, Dict, Any, get_args
from pydantic import BaseModel, Field, ValidationError, field_validator

# ★★★ 修改点：引入 NewsMessage ★★★
from src.common import AgentProfile, EnvironmentObservation, ChargingStationInfo, NewsMessage, EnergyStrategyType
from src.agent.memory import MemoryStream
from src.env.map import DailySchedule
from src.env.map import DailySchedule, CityMap  # <--- 确保导入 CityMap
from src.env.stations import CSManager          # <--- 确保导入 CSManager
import datetime 
from src.common import MentalState, PerceptionContext
from config import CONFIG
from src.env.vehicle import can_reach_station

# ★★★ 配置 DeepSeek API (取自 config) ★★★


class ExperimentAPIError(RuntimeError):
    """Stop a real run when the provider fails, preserving its captured prefix."""


COMPACT_ACTION_SUFFIX = (
    "\n\nKeep the specified JSON keys, field types and decision rules. "
    "Use at most 12 words for thought_process and 12 words for reasoning_summary. "
    "Give no text outside the JSON."
)

# Step 2 的输出：心理与策略演化
class PsychologicalEvolution(BaseModel):
    delta_anxiety: float = Field(..., ge=-0.1, le=0.1, description="Change in anxiety (-0.1 to 0.1).")
    delta_price_sensitivity: float = Field(..., ge=-0.1, le=0.1, description="Change in price sensitivity (-0.1 to 0.1).")
    new_energy_strategy: EnergyStrategyType = Field(..., description="Updated charging strategy for tomorrow.")
    learned_rules: List[str] = Field(default_factory=list, description="New rules derived from today's experience.")
   # ★ 新增：战略意图 (给 Scheduler 的最高指示)
    strategic_intent: str = Field(..., description="High-level instruction for the Scheduler. E.g., 'PRIORITIZE_TIME: Aggressively shift trips to avoid lateness', 'MAINTAIN: Current schedule is fine', 'COST_SAVE: Shift trips to off-peak if possible'.")
# Step 3 的输出：纯粹的数学调整
class TripAdjustment(BaseModel):
    trip_index: int = Field(..., description="Index of the trip in the schedule list.")
    # 核心修改：使用离散单位而非连续分钟
    shift_units: int = Field(..., description="Number of 5-minute units to shift. -4 means 20 mins earlier.")
class SchedulePlan(BaseModel):
    trip_adjustments: List[TripAdjustment] = Field(default_factory=list)

# ★★★ 修改 Output Schema ★★★
class ReflectionOutput(BaseModel):
    # 1. 行程调整 (上一阶段做的)
    trip_adjustments: List[TripAdjustment] = Field(..., description="Adjustments for tomorrow's trips.")
    
    # 2. 性格演化 (上上阶段做的)
    delta_anxiety: float = Field(..., description="Change in Range Anxiety.")
    delta_price_sensitivity: float = Field(..., description="Change in Price Sensitivity.")
    
    # 3. 日志摘要 (用于 CSV 记录)
    daily_summary: str = Field(..., description="A short summary of today for logging.")
    
    # 4. ★★★ 新增：认知蒸馏 (Strategic Insights) ★★★
    # 这些是高价值的“经验法则”，将被写入长期记忆
    learned_rules: List[str] = Field(..., description="List of high-level rules learned today. E.g., 'Avoid Station X at 8am', 'Battery drains faster in traffic'.")
# ==========================================
# 1. Output Schema
# ==========================================
def _normalize_soc(value):
    """归一化 target_soc，兼容 LLM 的两种口径：
    - 0-1 分数 (如 0.8)  ：原样保留；
    - 0-100 百分数 (如 80.0)：除以 100。
    最终 clamp 到 [0.0, 1.0]；无法解析时返回 None。
    """
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v > 1.0:
        v = v / 100.0
    return max(0.0, min(1.0, v))


class ActionOutput(BaseModel):
    thought_process: Optional[str] = Field(..., description="Internal monologue analyzing Trade-offs (Time vs Cost vs Anxiety).")
    decision: str = Field(..., description="Action: CHARGE | DRIVE | WAIT")
    target_station_id: Optional[str] = Field(None, description="Station ID if CHARGE is chosen, else null")
    mental_state: MentalState = Field(..., description="Attention level")
    recheck_delay_min: Optional[int] = Field(default=15, description="Wake up delay")
    target_soc: Optional[float] = Field(default=None, description="Target SoC as a fraction in [0,1]. E.g. 0.8 = 80%.")
    accept_recharge_window: bool | None = Field(default=None, strict=True)
    recharge_window_index: int | None = Field(default=None, strict=True)
    reasoning_summary: str = Field(..., description="Short explanation.")

    @field_validator("target_soc", mode="before")
    @classmethod
    def _normalize_target_soc(cls, v):
        return _normalize_soc(v)

    @classmethod
    def parse_response(cls, text, *, allow_repairs=False):
        if not allow_repairs:
            return cls.model_validate_json(text)
        candidate = parse_action_object(text)
        if candidate is None:
            blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
            if len(blocks) != 1:
                return cls.model_validate_json(text)
            candidate = parse_action_object(blocks[0])
            if candidate is None:
                return cls.model_validate_json(text)
        if (candidate.get("decision") == "CONTINUE_CHARGING"
                and candidate.get("mental_state", "ALERT") not in get_args(MentalState)):
            # Preserve a proposed dwell or recheck for an already connected vehicle.
            # The action is still subject to the normal feasibility checks.
            candidate["mental_state"] = "ALERT"
        return cls.model_validate({
            "thought_process": None, "reasoning_summary": "", "mental_state": "ALERT", **candidate,
        })


def parse_action_object(text):
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None

# ==========================================
# 2. Planner Class
# ==========================================
class Planner:
    _api_semaphore = None
    _run_recorder = None

    @classmethod
    def set_api_semaphore(cls, semaphore):
        cls._api_semaphore = semaphore

    @classmethod
    def set_run_recorder(cls, recorder):
        cls._run_recorder = recorder
    # ★ [阶段1 埋点] 类级日志桥 (复用 MemoryStream 的全局路径模式)
    # 由 scripts/main.py 注入 SimulationLogger 与当前天数，
    # 所有 Agent 的 Planner 实例共享，无需改动每个实例的构造签名。
    _logger = None
    _current_day = 1

    @classmethod
    def set_logger(cls, logger):
        cls._logger = logger

    @classmethod
    def set_current_day(cls, day):
        cls._current_day = day

    # 需要指定目标站点的决策动作 (用于合法性判定)
    NEED_TARGET_DECISIONS = ("FIND_CHARGER", "REROUTE_TO_CHARGER", "CHANGE_STATION")

    @classmethod
    def action_feasibility_errors(cls, action, allowed_decisions, observation):
        errors = set()
        decision = action.get("decision")
        if allowed_decisions is not None and decision not in allowed_decisions:
            errors.add("infeasible_action")
        if observation is not None and decision in cls.NEED_TARGET_DECISIONS:
            station = next((s for s in observation.nearby_stations
                            if s.station_id == action.get("target_station_id")), None)
            if station is None:
                errors.add("invalid_station")
            else:
                rate = getattr(observation, "driving_soc_per_km", None) or CONFIG.agent.consumption_per_km
                reserve = getattr(observation, "charger_arrival_reserve_soc", None)
                if reserve is None:
                    reserve = CONFIG.agent.survival_buffer
                if not can_reach_station(observation.soc, station.distance_km, rate, reserve):
                    errors.add("infeasible_action")
        return errors

    def __init__(self, profile: AgentProfile, memory_stream: MemoryStream):
        self.profile = profile
        self.memory_stream = memory_stream
        
        self.client = make_async_client()
        self.model_name = CONFIG.llm.deepseek_model
        self.USE_MOCK_LLM = CONFIG.llm.use_mock_llm

    # 1. 新增：增强型检索函数
    def _retrieve_relevant_memories(self, state_query: str, current_time: datetime.datetime) -> List[str]:
        """
        [双通道检索策略]
        1. 相似性通道 (Similiarity): 检索当前情境下相似的经历。
        2. 创伤通道 (Trauma): 强制检索过去的失败/后悔经历 (Evaluation='FAILURE'/'REGRET')。
        """
        # 通道 A: 相似经历 (Top-2)
        # 我们只检索 Episode 类型，不检索 Snapshot
        neutral = CONFIG.ablation.no_negative_bias
        quota = CONFIG.llm.retrieve_similar_top_k
        if neutral:
            quota += CONFIG.llm.retrieve_trauma_top_k
        similar_mems = self.memory_stream.retrieve(
            query=state_query,
            current_time=current_time,
            top_k=quota,
            metadata_filter={"type": "EPISODE"}
        )

        # 通道 B: 创伤经历 (Top-2)
        # 专门找那些让自己后悔的事，哪怕相似度没那么高，也要警钟长鸣
        trauma_mems = [] if neutral else self.memory_stream.retrieve(
            query=state_query + " failure regret mistake late expensive", # 增强 Query 的负面语义
            current_time=current_time,
            top_k=CONFIG.llm.retrieve_trauma_top_k,
            metadata_filter={"evaluation": {"$in": ["FAILURE", "REGRET"]}} # 注意：Chroma 的 filter 语法需确认，如果不支持 $in，可以分两次查或只查 FAILURE
            # 简化版：如果不支持高级 filter，可以在 retrieve 内部做后处理，或者这里只传 evaluation="REGRET"
            # 假设 retrieve 支持简单的 dict match: metadata_filter={"evaluation": "REGRET"}
        )
        # 如果 retrieve 不支持复杂 filter，可以先不传 filter，靠 query 的负面词去召回

        # ★★★ 通道 C: 关键环境快照 (Snapshot) ★★★
        # 我们只关心那些 importance >= 8 的 Snapshot (比如 CRITICAL News)
        # 并且它们必须与当前情境相关 (比如 query 里有 "Grid Alert")
        critical_snapshots = self.memory_stream.retrieve(
            query=state_query,
            current_time=current_time,
            top_k=CONFIG.llm.retrieve_critical_top_k, # 只要 1 条最相关的即可，不要抢占 Context 空间
            metadata_filter={
                "$and": [
                    {"type": "SNAPSHOT"},
                    {"importance": {"$gte": CONFIG.llm.critical_snapshot_importance}} # 只查高分
                ]
            }
        )
        # 合并去重
        all_mems = list(set(similar_mems + trauma_mems + critical_snapshots))
        return all_mems


    # 1. 新增：意图关键词生成器
    def _get_rule_query_keywords(self, state: str) -> str:
        """
        [Step 7 Core] 根据物理状态生成规则检索的意图关键词。
        这解决了“语义断层”问题——用状态去撞规则，而不是用问题去撞规则。
        """
        if state == "IDLE":
            return "Planning, Schedule, Departure Time, Morning Traffic, Commute Strategy"
        elif state == "DRIVING":
            return "Range Anxiety, Traffic Congestion, Route Selection, Speed vs Energy"
        elif state == "DRIVING_TO_CHARGE": # Hunting
            return "Charging Station Availability, Navigation Errors, Queueing, Station Reliability"
        elif state == "CHARGING":
            return "Charging Price, Waiting Time, Target Battery Level, When to leave"
        else:
            return "General Strategy, Cost Saving, Time Management"
        
    # ==========================================
    # ★★★ 重构 Step 1: 拆解上下文组件 (积木块) ★★★
    # ==========================================
    def _get_basic_env_str(self, obs: Optional[EnvironmentObservation]) -> str:
        """
        [积木 1 - 优化版] 基础物理环境：CSV/KV 风格，极致压缩 Token。
        """
        if not obs:
            return ""
        
        # 动态构建可选字段，避免空字段占用 Token
        extras = []
        if obs.charging_power_kw > 0:
            extras.append(f"ChgSpeed={obs.charging_power_kw:.1f}kW")
        if obs.dest_charger_info and obs.dest_charger_info != "Unknown":
            # 简化描述，去除冗余词
            short_dest = obs.dest_charger_info.replace("AVAILABLE", "Avail").replace("NOT SUITABLE", "Unsuitable").replace("NOT AVAILABLE", "None")
            extras.append(f"DestChgr={short_dest}")
            
        extra_str = ", ".join(extras)
        if extra_str:
            extra_str = ", " + extra_str

        # 紧凑格式: Time=12:00, Loc=Edge1, SoC=50.0%, ...
        return f"""
        [Self State]
        Time={obs.current_time.strftime('%H:%M')}, Loc={obs.location}, SoC={obs.soc*100:.1f}%, Traffic={obs.traffic_status}{extra_str}
        """

    def _get_market_str(self, obs: Optional[EnvironmentObservation]) -> str:
        """
        [积木 2 - 优化版] 市场直觉：单行摘要。
        """
        if not obs:
            return ""
        # 简化 Grid Status 描述
        grid_status = obs.grid_status_intuition.split('(')[0].strip() # 只取括号前的主状态，如 "STABLE"
        if obs.charging_tariff_unit:
            return (f"[Market] Grid={grid_status}, Average tariff ({obs.charging_tariff_unit}): "
                    f"FCS={obs.market_avg_fcs_price:.2f}, SCS={obs.market_avg_scs_price:.2f}")
        
        return f"[Market] Grid={grid_status}, AvgPrice: FCS=${obs.market_avg_fcs_price:.2f}, SCS=${obs.market_avg_scs_price:.2f}"

    def _get_station_str(self, obs: Optional[EnvironmentObservation], focus_type: str) -> str:
        """
        [积木 3 - 优化版] 周边设施：CSV 表格格式。
        节省 ~40% Token，同时提升数值对比的可读性。
        """
        if not obs or not obs.nearby_stations:
            return "\n[Nearby Stations]\nNone."

        # ★★★ 修改：统一标题，不再显示 Filter 信息，因为现在是 Smart Mix ★★★
        title = "[Nearby Stations (Smart Mix: Nearest & Cheapest)]"

        # 2. CSV Header
        # 格式定义：ID, 类型, 距离(km), 价格($), 排队数, 预估等待(分)
        unit = obs.charging_tariff_unit or "$"
        lines = [title, f"ID, Type, Dist(km), Price({unit}), Queue, Wait(m)"]

        # 3. 数据行构建
        for s in obs.nearby_stations:
            # 缩写类型
            s_type = "FCS" if s.station_type == "FCS" else "SCS"
            
            # 格式化数据行
            # CS1, FCS, 1.2, 1.50, 2, 10
            wait = "unknown" if s.estimated_wait_time_min is None else s.estimated_wait_time_min
            line = f"{s.station_id}, {s_type}, {s.distance_km:.1f}, {s.price_per_kwh:.2f}, {s.queue_length}, {wait}"
            lines.append(line)

        return "\n" + "\n".join(lines) + "\n"

    def _get_crisis_str(self, obs: Optional[EnvironmentObservation]) -> str:
        """
        [积木 4 - 优化版] 危机与反馈：仅保留高亮状态。
        """
        if not obs:
            return ""
        
        alerts = []
        
        # A. 迟到 (Lateness) - 仅保留状态定义
        if obs.lateness_min > 0:
            if obs.lateness_min < 15:
                tag = f"LATE ({obs.lateness_min}m)"
            elif obs.lateness_min < 30:
                tag = f"SEVERELY LATE ({obs.lateness_min}m)"
            else:
                tag = f"CRITICAL LATE ({obs.lateness_min}m)"
            alerts.append(f"SCHEDULE_STATUS: {tag}")

        # B. 反馈 (Feedback)
        if obs.last_action_feedback:
            alerts.append(f"PREV_ACTION_FAILED: {obs.last_action_feedback}")

        if not alerts:
            return ""
            
        return "\n[ALERTS]\n" + "\n".join(alerts) + "\n"
    
    def _get_schedule_str(self, obs: EnvironmentObservation) -> str:
        """[积木 5] 行程预告"""
        if not obs or not obs.upcoming_schedule_text:
            return ""
        return f"""
        [Upcoming Schedule]
        {obs.upcoming_schedule_text}
        """
    
    # ==========================================
    # ★★★ 重构 Step 2: 构建灵活组装器 (The Assembler) ★★★
    # ==========================================
    def _build_context(self, 
                       obs: Optional[EnvironmentObservation], 
                       news: List[NewsMessage], 
                       memories: List[str],  # 这里是 Episode 的语义文本列表
                       focus_type: str = "ALL",
                       perception: Optional[PerceptionContext] = None, 
                       rules: List[str] = None,  # 这里是 Heuristic 的文本列表
                       # --- 控制开关 ---
                       include_schedule: bool = True,
                       include_stations: bool = True,
                       include_market: bool = True,
                       include_crisis: bool = True) -> str:
        """
        [核心组装函数] Context Assembler
        将物理感知、记忆回溯、规则指导、新闻事件拼装成 LLM 的决策上下文。
        """
        sections = []

        # --- [Priority 0] 感知层注入 (Sensory Alerts) ---
        # 生理/直觉报警必须最显眼，位于首位
        if perception and perception.description_text:
            # 如果有特别的 Alert 字段当然更好，没有就用 description
            alert_section = f"""
        [⚠️ INSTINCTIVE PERCEPTION]
        {perception.description_text}
        (This is your immediate situational awareness. Trust your gut.)
            """
            sections.append(alert_section)

        # --- [Priority 1] 规则与信条 (Strategic Rules) ---
        # 经过反思沉淀下来的智慧，作为最高指导原则
        if rules:
            rules_text = "\n".join([f"- {r}" for r in rules])
            sections.append(f"""
        [🧠 STRATEGIC RULES (Heuristics)]
        (Lessons learned from previous days. FOLLOW THESE RULES to avoid repeating mistakes.)
        {rules_text}
            """)

        # --- [Priority 2] 历史经历 (Past Episodes) ---
        # 具体的成功或失败案例，作为参考素材
        if memories:
            mem_text = "\n".join([f"- {m}" for m in memories])
            sections.append(f"""
        [📜 RELEVANT EXPERIENCES (Episodes)]
        (Similar situations from your memory. Pay attention to 'REGRET' or 'FAILURE' outcomes.)
        {mem_text}
            """)
        else:
            sections.append("\n[Relevant Experiences]\nNone recalled.")

        # --- [Priority 3] 物理环境 (Physical World) ---
        if obs:
            # A. 基础环境 (Time, Loc, SoC)
            sections.append(self._get_basic_env_str(obs))
            
            # B. 危机与反馈 (Crisis)
            if include_crisis:
                sections.append(self._get_crisis_str(obs))
            
            # C. 行程 (Schedule)
            if include_schedule:
                sections.append(self._get_schedule_str(obs))
            
            # D. 市场直觉 (Market)
            if include_market:
                sections.append(self._get_market_str(obs))
            
            # E. 站点列表 (Stations)
            if include_stations:
                sections.append(self._get_station_str(obs, focus_type))

        # --- [Priority 4] 突发新闻 (Breaking News) ---
        if news:
            news_lines = [f"!!! {n.source}: [{n.category}] {n.content}" for n in news]
            sections.append(f"\n[BREAKING NEWS - READ CAREFULLY]\n" + "\n".join(news_lines))
        
        # --- [Priority 5] 自我修正协议 (Self-Correction) ---
        # 防止死循环的最后一道防线
        reflection_prompt = """
        [Self-Correction Protocol]
        - Check your [Relevant Experiences]: Did you fail recently in a similar situation?
        - Check [Strategic Rules]: Are you violating any learned rule?
        - If you are LATE, stop optimizing for Price. Speed is priority.
        - If you are POOR, stop optimizing for Speed. Price is priority.
        """
        sections.append(reflection_prompt)

        # 拼接并过滤空行
        return "\n".join(filter(None, sections))
    
    def _validate_logic(self, action: ActionOutput, obs: EnvironmentObservation) -> ActionOutput:
        valid_station_ids = {s.station_id for s in obs.nearby_stations}
        if action.decision == "CHARGE":
            if not action.target_station_id or action.target_station_id not in valid_station_ids:
                action.decision = "DRIVE"
                action.target_station_id = None
                action.reasoning_summary += " (System corrected: Invalid Target)"
        
        if action.decision == "CHARGE" and obs.soc > CONFIG.station.fcs_full_soc:
             action.decision = "DRIVE"
             action.target_station_id = None
             
        if action.mental_state == "ALERT":
            action.recheck_delay_min = 1
            
        return action

    async def _safe_api_call(self, system_prompt: str, user_prompt: str, retries=CONFIG.llm.deepseek_retries,
                             json_mode=True, response_schema=None, *, record_unfinished_action=False):
        recorder = Planner._run_recorder
        result = await recorder.saved_reply(self, system_prompt, user_prompt) if recorder else None
        if result is None:
            if Planner._api_semaphore is None:
                Planner._api_semaphore = asyncio.Semaphore(CONFIG.simulation.max_api_concurrency)
            async with Planner._api_semaphore:
                result = await self._safe_api_call_impl(system_prompt, user_prompt, retries, json_mode, response_schema,
                                                        record_unfinished_action=record_unfinished_action)
        if recorder:
            recorder.record(self, system_prompt, user_prompt, result)
        return result

    async def _safe_api_call_impl(self, system_prompt, user_prompt, retries, json_mode, response_schema=None,
                                  *, record_unfinished_action=False):
        if self.USE_MOCK_LLM:
            await asyncio.sleep(0.1)
            # Mock 返回需适配新 Schema
            if "thought_process" in user_prompt:
                content = json.dumps({
                    "thought_process": "Mock thinking...",
                    "decision": "DRIVE",
                    "target_station_id": None,
                    "mental_state": "LIGHT_SLEEP",
                    "recheck_delay_min": 15,
                    "reasoning_summary": "Mock mode."
                })
            else:
                content = json.dumps({"thought": "Mock thought."})
            return content, None, 0.0

        from openai import APIConnectionError
        from src.utils.local_server import effective_server_profile, ensure_local_server
        if effective_server_profile() is None:
            await asyncio.to_thread(ensure_local_server)
        timeout = float(os.environ.get('DUALSYS_API_TIMEOUT', '180'))
        if not 0 < timeout < float('inf'):
            raise ValueError('API timeout must be finite and positive')
        if retries < 1:
            raise ValueError('At least one API attempt is required')
        response_format = {"type": "json_object"} if json_mode else None
        if response_schema is not None:
            response_format = {"type": "json_schema", "json_schema": {
                "name": "result", "strict": True, "schema": response_schema}}
        recorder = Planner._run_recorder
        slots = recorder.llm_slots if recorder else None
        sampling = sampling_parameters()
        if CONFIG.ablation.seed_local_inference:
            key = f"{CONFIG.generation.agents_seed}\0{self.profile.agent_id}\0{system_prompt}\0{user_prompt}"
            sampling["seed"] = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big") % (2 ** 31 - 1)
        length_retry = False
        request_prompt = user_prompt
        for attempt in range(retries + 1):
            try:
                async with slots.acquire() if slots else nullcontext():
                    started = time.perf_counter()
                    if recorder:
                        recorder.count_operation(Planner._current_day, "api_attempts")
                    response = await asyncio.wait_for(self.client.chat.completions.create(
                        model=self.model_name,
                        messages=[{'role': 'system', 'content': system_prompt},
                                  {'role': 'user', 'content': request_prompt}],
                        response_format=response_format,
                        temperature=CONFIG.llm.deepseek_temperature,
                        **sampling, timeout=timeout), timeout=timeout)
                    latency_ms = (time.perf_counter() - started) * 1000
                usage = None
                if getattr(response, 'usage', None) is not None:
                    usage = {key: getattr(response.usage, key, None)
                             for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
                if getattr(response.choices[0], "finish_reason", None) == "length":
                    if recorder:
                        recorder.count_operation(Planner._current_day, "length_limited_replies")
                    if length_retry and record_unfinished_action:
                        # This is a real generation defect. Preserve its raw output for the dispatch guard.
                        content = response.choices[0].message.content
                        if not isinstance(content, str):
                            raise ValueError("Missing response text for a length-limited action")
                        self.returned_model = getattr(response, 'model', None)
                        return content, {**(usage or {}), "unfinished_action": True}, latency_ms
                    if recorder:
                        for key in ("prompt_tokens", "completion_tokens"):
                            if usage and usage[key]:
                                recorder.count_operation(Planner._current_day, f"discarded_{key}", usage[key])
                    if length_retry or response_format is None:
                        raise ValueError("Local Qwen did not complete its response within the token limit")
                    length_retry = True
                    request_prompt += ("\n\nReturn only the required JSON. Keep explanation fields brief. "
                                       "Use null for optional reasoning when the schema allows it. "
                                       "Include all required keys and substantive results.")
                    continue
                content = response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise ValueError('Empty provider reply')
                self.returned_model = getattr(response, 'model', None)
                if CONFIG.llm.deepseek_request_interval_s:
                    await asyncio.sleep(CONFIG.llm.deepseek_request_interval_s)
                return content, usage, latency_ms
            except Exception as error:
                status = getattr(error, 'status_code', None)
                retryable = (isinstance(error, (APIConnectionError, TimeoutError, ConnectionError))
                             or status in (408, 409, 429) or status is not None and status >= 500)
                if not retryable or attempt + 1 >= retries + length_retry:
                    raise ExperimentAPIError(f'Provider request failed: {type(error).__name__}, status={status}') from error
                delay = CONFIG.llm.deepseek_backoff_base_s * (attempt + 1)
                response = getattr(error, 'response', None)
                if response is not None:
                    try:
                        delay = max(delay, float(response.headers.get('retry-after', 0)))
                    except ValueError:
                        pass
                if delay > 60:
                    raise ExperimentAPIError('Provider requested a long cooldown; resume this capture later') from error
                print(f'[Local Qwen] {type(error).__name__}, status={status}; retry {attempt+2}/{retries + length_retry} in {delay:g}s')
                await asyncio.sleep(delay)

    # ==========================================
    # ★★★ State-Specific Brain 1: IDLE ★★★
    # ==========================================
    async def plan_idle_action(self, obs: EnvironmentObservation, news: List[NewsMessage], perception: PerceptionContext) -> Dict[str, Any]:
        """
        [IDLE 决策] 在家/停车时，决定下一步行动。
        关注点：行程触发、低电量焦虑、新闻事件。
        """
        # --- A. 检索增强版记忆 (Episode Retrieval) ---
        # 构造一个描述当前困境的 Query
        # 例如: "I am IDLE. Battery is Low. Price is High."
        query_context = f"I am IDLE. {perception.description_text}"
        memories = self._retrieve_relevant_memories(query_context, obs.current_time)

        # --- B. 检索规则 (Rule Retrieval) ---
        state_keywords = self._get_rule_query_keywords("IDLE")
        rules = self.memory_stream.retrieve_relevant_rules(state_keywords, obs.current_time)
        
        # 2. 构建上下文 (不含站点列表，因为 IDLE 时不需要立即选站，只需决定是否去找)
        # 注意：这里我们关闭 stations 以节省 Token，如果决定找桩，后续会由 Hunter 逻辑处理
        # 或者，如果你希望它直接选站，可以开启。但在 IDLE 状态，通常先决定"要不要去"。
        # 为了科研严谨，这里建议先做高层决策。
        context = self._build_context(
            obs, news, memories, 
            perception=perception, # ★ 传入 perception
            rules=rules, # ★ 传入规则
            include_schedule=True,
            include_stations=True, # 开启，以便它知道附近有没有桩
            include_market=True, # 决策需要比价
            include_crisis=True # 决策需要知道是否迟到
        )
        task_instruction = """
        [Task] Decision in IDLE state (Parked).
        [Objective] Balance Schedule (Lateness) vs Battery (Range) vs Cost.
        
         [Input Data Reference]
        Look at `[Upcoming Schedule]` above. Find the text: "(in X mins)". 
        - **X** is your time buffer.

        [State Space]
        - DEEP_FOCUS: Long stay (Work/Sleep). Ignore minor price changes.
        - LIGHT_SLEEP: Short wait. Set `recheck_delay_min`.
        - COMMITTED: Force departure. Suppress anxiety.
        - ALERT: Active scanning.
        
        [Action Space]
        1. START_TRIP: 
           - Description: Depart for the next destination immediately.
           - Early Departure: If current time is before schedule, you choose to leave early.
           - Requirement: Set mental_state to "COMMITTED" to lock in this trip.
           - **Warning**: Do NOT start if "TOO EARLY" unless you have a specific strategic reason (e.g. dodging predicted traffic)
        2. FIND_CHARGER: 
           - Description: Reroute to a charging station instead of your destination.
           - Logic: Use this if SoC is too low for the next trip or prices are currently acceptable.
           - Requirement: Pick a `target_station_id`.
        3. STAY_AND_WAIT: 
           - Description: Remain parked.
            - **CRITICAL STRATEGY for Long Waits**:
             - If the next trip is far away (e.g., > 30 mins) and you decide **NOT to charge**:
             - You MUST set `mental_state` to **"DEEP_FOCUS"**.
             - **Reason**: Do NOT set a short delay (15m). Trust the System to auto-wake you when it's time to depart.
             - Only use "LIGHT_SLEEP" with `recheck_delay_min` if you are actively waiting for a price drop or a specific station slot.

        
        [Logic Heuristics]
        - IF LATE -> START_TRIP (Risk) or FIND_CHARGER (Safe).
        - IF LOW BAT -> FIND_CHARGER.
        - IF HIGH PRICE -> STAY_AND_WAIT.
        
        Output JSON:
        {
            "thought_process": "Brief trade-off analysis...",
            "decision": "START_TRIP" | "FIND_CHARGER" | "STAY_AND_WAIT",
            "target_station_id": "ID" | null,
            "mental_state": "COMMITTED" | "ALERT" | "LIGHT_SLEEP" | "DEEP_FOCUS",
            "recheck_delay_min": int,
            "reasoning_summary": "string"
        }
        """
        if CONFIG.paths.input_set == "foundation" or CONFIG.ablation.correct_schedule_context:
            task_instruction = task_instruction.replace(
                'Look at `[Upcoming Schedule]` above. Find the text: "(in X mins)".\n'
                '        - **X** is your time buffer.',
                'Read `[Upcoming Schedule]` above for the departure status. '
                '"Buffer" is time before departure. "LATE by" is elapsed time since departure was due.',
            )
        if getattr(perception, "recharge_window_offered", False):
            task_instruction = task_instruction.replace(
                "Logic: Use this if SoC is too low for the next trip or prices are currently acceptable.",
                "Logic: Choose an available detour to charge before the next trip.",
            ).replace(
                "Description: Remain parked.",
                "Description: Remain parked now. Use accept_recharge_window=true to choose the quoted later charge.",
            ).replace(
                "- IF LOW BAT -> FIND_CHARGER.\n        - IF HIGH PRICE -> STAY_AND_WAIT.",
                "Both quoted charging times are physically feasible. Compare the safety margin, timing, fees, "
                "and projected SoC after the same trips. To commit to [Scheduled later charge], set decision=STAY_AND_WAIT and "
                "accept_recharge_window=true. This keeps the existing trip times and checks the plan again before "
                "dispatch. Set accept_recharge_window=false for other actions or an ordinary wait.",
            ).replace(
                '            "recheck_delay_min": int,',
                '            "recheck_delay_min": int,\n            "accept_recharge_window": true | false,',
            )
            if getattr(perception, "recharge_window_count", 0) > 1:
                task_instruction = self._add_recharge_quote_choice(task_instruction)
        allowed_decisions = ["START_TRIP", "FIND_CHARGER", "STAY_AND_WAIT"]
        if obs.trip_departure_allowed is not None:
            task_instruction = task_instruction.replace(
                "Early Departure: If current time is before schedule, you choose to leave early.",
                "Availability: The scheduled departure time must have arrived.",
            ).replace(
                '           - **Warning**: Do NOT start if "TOO EARLY" unless you have a specific strategic reason (e.g. dodging predicted traffic)\n',
                "",
            )
            if not obs.trip_departure_allowed:
                allowed_decisions.remove("START_TRIP")
                task_instruction = task_instruction.replace(
                    '1. START_TRIP:', '1. START_TRIP is unavailable in this context:',
                ).replace('"START_TRIP" | ', '')
        return await self._execute_llm_call(
            context, task_instruction,
            allowed_decisions=allowed_decisions,
            obs=obs,
            retrieved_memories=(memories + rules)
        )

    # ==========================================
    # ★★★ State-Specific Brain 2: DRIVING ★★★
    # ==========================================
    async def plan_driving_action(self, obs: EnvironmentObservation, news: List[NewsMessage], perception: PerceptionContext) -> Dict[str, Any]:
        """
        [DRIVING 决策] 在路上，决定是否改道。
        关注点：电量焦虑、剩余里程。
        """
        """
        [DRIVING 决策]
        """
         # --- A. 检索增强版记忆 (Episode Retrieval) ---
        # 构造一个描述当前困境的 Query
        # 例如: "I am IDLE. Battery is Low. Price is High."
        query_context = f"I am DRIVING. {perception.description_text}"
        memories = self._retrieve_relevant_memories(query_context, obs.current_time)

        # --- B. 检索规则 (Rule Retrieval) ---
        state_keywords = self._get_rule_query_keywords("DRIVING")
        rules = self.memory_stream.retrieve_relevant_rules(state_keywords, obs.current_time)
        
        context = self._build_context(
            obs, news, memories,
            rules=rules, # 注入规则 
            perception=perception, # ★ 传入 perception
            include_schedule=False, 
            include_stations=True, # 需要看周围有没有救命桩
            include_market=True, 
            include_crisis=False   # 路上不需要迟到警告，因为已经在赶路了
        )

        task_instruction = """
        [Task] Decision in DRIVING state.
        [Objective] Assess Range Anxiety vs Schedule.
        
        [State Space]
        - COMMITTED: Determined to reach dest. BLOCK anxiety warnings.
        - ALERT: Worried about range. Check options.
        
        [Action Space]
        1. KEEP_ROUTE: Continue to destination. (Req: COMMITTED/ALERT).
        2. REROUTE_TO_CHARGER: Divert immediately. (Req: ALERT). Pick `target_station_id`.
        
        [Logic Heuristics]
        - IF Bat > Comfort -> KEEP_ROUTE (Set COMMITTED).
        - IF Bat Critical -> REROUTE_TO_CHARGER.
        
        Output JSON:
        {
            "thought_process": "Brief analysis...",
            "decision": "KEEP_ROUTE" | "REROUTE_TO_CHARGER",
            "target_station_id": "ID" | null,
            "mental_state": "ALERT" | "COMMITTED",
            "reasoning_summary": "string"
        }
        """

        if obs.charging_tariff_unit:
            task_instruction = task_instruction.replace(
                "- IF Bat Critical -> REROUTE_TO_CHARGER.",
                "- Divert to a reachable charger if the current route is projected to run out of energy. "
                "If it is feasible and the concern is a preferred buffer, weigh the benefit of charging "
                "against the predicted detour and delay. Compare energy at the destination, including both driving legs. "
                "Check how much energy the stop can add before the deadline. "
                "The current grid multiplier describes current fees. Use the quoted tariff to price a later refill.",
            )
        if getattr(perception, "recharge_window_offered", False):
            task_instruction = task_instruction.replace(
                '            "mental_state": "ALERT" | "COMMITTED",',
                '            "mental_state": "ALERT" | "COMMITTED",\n            "accept_recharge_window": true | false,',
            )
            task_instruction += (
                "\n[Scheduled later charge] The current route is energy-feasible. "
                "To keep the route and use the quoted charger after the planned trips, "
                "set decision=KEEP_ROUTE and accept_recharge_window=true. "
                "The plan is checked again before going to the charger. Set accept_recharge_window=false "
                "when choosing another action or when continuing without the planned recharge."
            )
            if getattr(perception, "recharge_window_count", 0) > 1:
                task_instruction = self._add_recharge_quote_choice(task_instruction)
        return await self._execute_llm_call(
            context, task_instruction,
            allowed_decisions=["KEEP_ROUTE", "REROUTE_TO_CHARGER"],
            obs=obs,
            retrieved_memories=(memories + rules)
        )

    @staticmethod
    def _add_recharge_quote_choice(instructions):
        return instructions.replace(
            '"accept_recharge_window": true | false,',
            '"accept_recharge_window": true | false,\n            "recharge_window_index": 1 | 2 | null,',
        ) + (
            "\nThere are two numbered parking recharge quotes. Quote 1 is closest to the preferred arrival reserve. "
            "Quote 2 offers a lower fee for the same refill at a different time in that parking stay. "
            "If you accept a later refill, select one quote with its "
            "integer recharge_window_index. For a different action set the index to null."
        )

    # ==========================================
    # ★★★ State-Specific Brain 3: DRIVING_TO_CHARGE ★★★
    # ==========================================
    async def plan_hunting_action(self, obs: EnvironmentObservation, news: List[NewsMessage], perception: PerceptionContext) -> Dict[str, Any]:
        """
        [HUNTING 决策] 去充电路上，处理导航失败或反悔。
        """
        # --- A. 检索增强版记忆 (Episode Retrieval) ---
        # 构造一个描述当前困境的 Query
        # 例如: "I am IDLE. Battery is Low. Price is High."
        query_context = f"I am DRIVING_TO_CHARGE. {perception.description_text}"
        memories = self._retrieve_relevant_memories(query_context, obs.current_time)
        
        # --- B. 检索规则 ---
        state_keywords = self._get_rule_query_keywords("DRIVING_TO_CHARGE")
        rules = self.memory_stream.retrieve_relevant_rules(state_keywords, obs.current_time)
        # 只有在收到反馈(失败)时才触发，所以这里不需要检索太多记忆
        context = self._build_context(
            obs, news, [],
            rules=rules,
            perception=perception, # ★ 传入 perception
            include_schedule=False, 
            include_stations=True, # 需要重新选站
            include_market=True, 
            include_crisis=True
        )

        task_instruction = """
        [Task] Decision in HUNTING state (En route to charger).
        [Context] Navigation failed or reconsidering plan.
        
        [State Space]
        - ALERT: Active hunting. Handle errors immediately.
        - COMMITTED: Abort charging, return to trip.
        
        [Action Space]
        1. CONTINUE_TO_STATION: Retry original target. (Transient error).
        2. CHANGE_STATION: Select NEW target. (Target unreachable/full).
        3. ABORT_AND_RETURN: Cancel charge. Go to destination. (Req: COMMITTED).
        
        Output JSON:
        {
            "thought_process": "Brief analysis...",
            "decision": "CONTINUE_TO_STATION" | "CHANGE_STATION" | "ABORT_AND_RETURN",
            "target_station_id": "ID" | null,
            "mental_state": "ALERT" | "COMMITTED",
            "reasoning_summary": "string"
        }
        """

        allowed_decisions = ["CONTINUE_TO_STATION", "CHANGE_STATION", "ABORT_AND_RETURN"]
        if obs.trip_departure_allowed is False:
            allowed_decisions.remove("ABORT_AND_RETURN")
            task_instruction = task_instruction.replace(
                '3. ABORT_AND_RETURN: Cancel charge. Go to destination. (Req: COMMITTED).',
                '3. ABORT_AND_RETURN is unavailable before a scheduled trip is released.',
            ).replace(' | "ABORT_AND_RETURN"', '')
        return await self._execute_llm_call(
            context, task_instruction,
            allowed_decisions=allowed_decisions,
            obs=obs,
            retrieved_memories=(memories + rules)
        )

    # ==========================================
    # ★★★ State-Specific Brain 4: CHARGING ★★★
    # ==========================================
    async def plan_charging_action(self, obs: EnvironmentObservation, session_info: Dict[str, str],
                                   perception: PerceptionContext, *, news=None, departure_feasible=True) -> Dict[str, Any]:
        """
        [CHARGING 决策] 在桩上，决定走留。
        """
        # --- A. 检索增强版记忆 (Episode Retrieval) ---
        # 构造一个描述当前困境的 Query
        # 例如: "I am IDLE. Battery is Low. Price is High."
        query_context = f"I am CHARGING. {perception.description_text}"
        memories = self._retrieve_relevant_memories(query_context, obs.current_time)
        
        # --- 检索规则 (Charging 状态通常不需要查流水账，只需要查策略规则) ---
        state_keywords = self._get_rule_query_keywords("CHARGING")
        rules = self.memory_stream.retrieve_relevant_rules(state_keywords, obs.current_time)
        
        # 2. 规则层
        rules_str = ""
        if rules:
            r_text = "\n".join([f"- {r}" for r in rules])
            rules_str = f"[🧠 STRATEGY RULES]\n{r_text}\n"

        # 3. 基础信息
        session_str = "\n".join([f"- {k}: {v}" for k, v in session_info.items()])
        dest_str = obs.dest_charger_info if obs.dest_charger_info else "Unknown"
        
        metered_session = "Connection state" in session_info
        schedule_status = "Use the planned trip and latest departure in the session details" if metered_session else "On Time"
        if not metered_session and obs.lateness_min > 0:
            schedule_status = f"⚠️ LATE by {obs.lateness_min} mins"
            if obs.lateness_min > 30: schedule_status = f"💀 CRITICAL LATE ({obs.lateness_min}m)"

        context = f"""
        {memories}
        {rules_str}
        [Current Status]
        - Time: {obs.current_time.strftime('%H:%M')}
        - Battery: {obs.soc*100:.1f}% 
        - Schedule: {schedule_status}
        - Session: {session_str}
        - Dest Charger: {dest_str}
        """
        if news:
            context = "\n".join(f"{notice.priority}: {notice.content}" for notice in news) + "\n" + context

        task_instruction = """
        [Task] Decision in CHARGING state.
        [Objective] Trade-off: Time (Schedule) vs Energy (SoC).
        
        [State Space]
        - LIGHT_SLEEP: Wait for battery. (Set `target_soc` OR `recheck_delay_min`).
        - COMMITTED: Unplug and leave NOW.
        
        [Action Space]
        1. UNPLUG_AND_LEAVE: Depart. (Late / Expensive / Enough Charge).
        2. CONTINUE_CHARGING: Stay. (Critical Bat / Cheap / Early).
        
        [Logic Heuristics]
        - LATE? -> UNPLUG_AND_LEAVE.
        - SoC < Target? -> CONTINUE_CHARGING.
        
        Output JSON:
        {
            "thought_process": "Brief analysis...",
            "decision": "UNPLUG_AND_LEAVE" | "CONTINUE_CHARGING",
            "mental_state": "COMMITTED" | "LIGHT_SLEEP",
            "recheck_delay_min": int,
            "target_soc": float in [0,1] (fraction, e.g. 0.8 = 80%; DO NOT use 0-100),
            "reasoning_summary": "string"
        }
        """

        if metered_session:
            recorder = self._run_recorder
            if recorder is None or recorder.protocol.get("metered_release_wording"):
                task_instruction = task_instruction.replace(
                    "- COMMITTED: Unplug and leave NOW.",
                    "- COMMITTED: Release the connector. Begin the road trip only when it is due and feasible.",
                ).replace(
                    "1. UNPLUG_AND_LEAVE: Depart. (Late / Expensive / Enough Charge).",
                    "1. UNPLUG_AND_LEAVE: Release the connector. Before a scheduled departure, stay parked.",
                )
            task_instruction = task_instruction.replace(
                "- LATE? -> UNPLUG_AND_LEAVE.",
                "- Use the simulator's separate forecasts for leaving now and for finishing the target. "
                "Passing the planned departure time alone does not make a trip late. Before that time, unplugging "
                "leaves the vehicle waiting. If there is no remaining trip today, ending the session keeps the car "
                "parked. Elapsed charge duration is never a trip countdown. If the session reports a partial "
                "recharge within the deadline, you can continue charging and set `recheck_delay_min` within that window.",
            ).replace(
                "- SoC < Target? -> CONTINUE_CHARGING.",
                "- Use the computed extra cost and current target as the basis for the decision. "
                "Compare cost, arrival delay and the risk of needing another stop. A falling tariff reduces future "
                "charging cost; past payments are already incurred. "
                "Keep the current target with a null target_soc unless you mean to revise the recharge plan.",
            )
            if "Time saved by unplugging now" in session_info:
                task_instruction += (
                    "\n[Scheduled parking decision] Read the two outcomes separately. UNPLUG_AND_LEAVE ends "
                    "this charging session immediately and delivers zero further energy, with the same scheduled "
                    "road departure. CONTINUE_CHARGING supplies the projected energy by the scheduled release at "
                    "the stated additional cost. With a feasible plan, use recheck_delay_min=0 unless you can "
                    "identify a specific change that requires reviewing it at a future time. "
                    "Use only the charging alternatives described in the current session details."
                )
            if "Pre-departure parking" in session_info:
                task_instruction += (
                    "\n[Fast charging before a scheduled trip] Read the minutes from now in the session details. "
                    "Releasing the connector does not start the trip early. Compare the cost and reserve from "
                    "charging before the departure with stopping now. To release and reassess power or price "
                    "while parked, set a positive recheck_delay_min. The timer cannot postpone the road departure."
                )
            if "Optional refill at the same departure" in session_info:
                task_instruction += (
                    " Compare the two feasible charge targets with your preference and the added price. "
                    "To keep the original plan, continue charging with a null target_soc. "
                    "To take the optional refill, continue charging with its displayed target_soc as a fraction."
                )
        allowed = ["UNPLUG_AND_LEAVE", "CONTINUE_CHARGING"]
        if "Refill choice" in session_info:
            allowed = ["CONTINUE_CHARGING"]
            task_instruction = (
                '[Task] Decide whether to keep the existing workplace refill plan or use the optional higher target. '
                'Both plans preserve the same scheduled road departure. Compare the forecast energy and added cost '
                'against your preferences. Reply with JSON fields "thought_process", '
                '"decision": "CONTINUE_CHARGING", "mental_state": "LIGHT_SLEEP", "recheck_delay_min": 0, '
                '"target_soc": null to keep the current plan or the displayed fractional target to extend it, '
                'and "reasoning_summary".'
            )
        elif not departure_feasible:
            allowed = ["CONTINUE_CHARGING"]
            task_instruction += "\nThe departure energy check failed. The available decision is CONTINUE_CHARGING."
        return await self._execute_llm_call(
            context, task_instruction,
            allowed_decisions=allowed,
            obs=obs,
            retrieved_memories=(memories + rules)
        )

    # 辅助方法：统一调用 LLM
    # [阶段1 改造] 增加 allowed_decisions (当前状态动作白名单) 与 obs (合法性判定 + 时间戳)。
    # 无论消融开关如何，都先解析裸 JSON 并记录 is_illegal，用于量化"LLM 裸输出非法率"。
    async def _execute_llm_call(self, context, instruction, allowed_decisions=None, obs=None, retrieved_memories=None):
        system_p = self.profile.get_system_prompt()
        full_prompt = f"{context}\n\n{instruction}"
        recorder = Planner._run_recorder
        compact = recorder.protocol['compact_replies'] if recorder else CONFIG.compact_replies
        if compact:
            full_prompt += COMPACT_ACTION_SUFFIX
        current_time = obs.current_time if obs is not None else None
        valid_station_ids = {s.station_id for s in obs.nearby_stations} if obs is not None else set()

        raw_decision = None
        is_illegal = False
        raw_json = ""
        reply_received = False
        reply_processed = False
        final_decision = "ERROR"
        pydantic_changed = fsm_intercepted = False
        validation_error = ""

        try:
            guard_actions = (obs is not None and CONFIG.ablation.enforce_action_constraints
                             and not CONFIG.ablation.disable_fsm_intercept)
            json_str, usage, latency_ms = await self._safe_api_call(
                system_p, full_prompt, json_mode=True, record_unfinished_action=guard_actions)
            reply_received = True
            raw_json = json_str or ""
            if (usage or {}).get("unfinished_action"):
                # Never dispatch a partial action, even if a parseable prefix contains a decision.
                is_illegal = fsm_intercepted = True
                validation_error = "truncated_action"
                reply_processed = True
                return {"decision": "ERROR", "reasoning_summary": "Incomplete model action after retry."}

            # 1. 裸输出解析 (无论开关如何，先拿到裸字段用于非法率统计)
            try:
                raw = json.loads(json_str)
                if not isinstance(raw, dict):
                    raw = {}
                    validation_error = "invalid_json_object"
            except (json.JSONDecodeError, TypeError):
                raw = {}
                validation_error = "invalid_json"
            raw_decision = raw.get("decision")

            # 2. 合法性判定 (Illegality Detection — 纯观测，不改变决策)
            allowed = allowed_decisions or []
            enforce_constraints = CONFIG.ablation.enforce_action_constraints
            if enforce_constraints:
                if raw.get("mental_state", "ALERT") not in get_args(MentalState):
                    validation_error = validation_error or "invalid_schema"
                is_illegal = bool(validation_error or self.action_feasibility_errors(raw, allowed_decisions, obs))
            else:
                if validation_error or raw_decision not in allowed:
                    is_illegal = True
                if raw_decision in self.NEED_TARGET_DECISIONS:
                    tid = raw.get("target_station_id")
                    if not tid or (valid_station_ids and tid not in valid_station_ids):
                        is_illegal = True
            ts = raw.get("target_soc")
            if ts is not None:
                try:
                    if not (0.0 <= float(ts) <= 1.0):
                        is_illegal = True
                except (TypeError, ValueError):
                    is_illegal = True

            # 3. 结构化输出 (Pydantic 开关)
            if CONFIG.ablation.disable_pydantic_validation:
                # 跳过 schema 校验：裸字段兜底 (非法 mental_state 也被原样接受)
                validated = {
                    "thought_process": raw.get("thought_process"),
                    "decision": raw_decision if raw_decision else "ERROR",
                    "target_station_id": raw.get("target_station_id"),
                    "mental_state": raw.get("mental_state", "ALERT"),
                    "recheck_delay_min": raw.get("recheck_delay_min", 15),
                    "target_soc": _normalize_soc(raw.get("target_soc")),
                    "reasoning_summary": raw.get("reasoning_summary", ""),
                }
                for field in ("accept_recharge_window", "recharge_window_index"):
                    if field in raw:
                        validated[field] = raw[field]
            else:
                parsed = ActionOutput.parse_response(json_str, allow_repairs=enforce_constraints)
                validated = parsed.model_dump()
                for field in ("accept_recharge_window", "recharge_window_index"):
                    if field not in parsed.model_fields_set:
                        validated.pop(field)

            # 记录 Pydantic 校验是否改变了 decision (校验前后 Diff)
            pydantic_decision = validated.get("decision")
            pydantic_changed = (
                any(key not in raw or value != raw[key] or type(value) is not type(raw[key])
                    for key, value in validated.items())
                if enforce_constraints and not CONFIG.ablation.disable_pydantic_validation else
                pydantic_decision != raw_decision
            )

            # 4. FSM 拦截开关 (逻辑纠偏)
            if not CONFIG.ablation.disable_fsm_intercept:
                if enforce_constraints:
                    validated = self.enforce_action_feasibility(validated, allowed_decisions, obs)
                else:
                    validated = self._correct_decision(validated, valid_station_ids, obs)

            # 记录 FSM 是否触发强制拦截 (纠偏后 decision 相对校验后是否变化)
            final_decision = validated.get("decision")
            fsm_intercepted = (final_decision != pydantic_decision)

            reply_processed = True
            return validated
        except ExperimentAPIError:
            raise
        except Exception as e:
            if isinstance(e, ValidationError):
                is_illegal = True
                validation_error = validation_error or "invalid_schema"
            elif reply_received:
                validation_error = validation_error or "decision_processing_error"
            print(f"❌ [Planner] LLM Call Failed: {e}")
            return {"decision": "ERROR", "reasoning_summary": str(e)}
        finally:
            # Count every returned decision, including replies rejected by the schema.
            legacy = recorder is not None and recorder.legacy_replay
            if recorder and not legacy and validation_error:
                recorder.decision_validation_errors[validation_error] += 1
            if reply_received and (reply_processed or not legacy):
                self._log_llm_usage(
                    current_time, "decision", usage, latency_ms,
                    len(system_p) + len(full_prompt), raw_decision, final_decision, is_illegal,
                    pydantic_changed, fsm_intercepted, retrieved_memories, raw_json,
                )

    def _correct_decision(self, validated: Dict[str, Any], valid_station_ids, obs) -> Dict[str, Any]:
        """[FSM 拦截] 对非法 target 的决策纠偏为安全动作，避免物理撞车。
        disable_fsm_intercept=True 时跳过此步，非法 target 原样透传 -> 上层导航失败(=物理撞车)。
        """
        d = validated.get("decision")
        if d in self.NEED_TARGET_DECISIONS:
            tid = validated.get("target_station_id")
            if not tid or (valid_station_ids and tid not in valid_station_ids):
                validated["decision"] = "ERROR"
                validated["target_station_id"] = None
                validated["reasoning_summary"] = (
                    validated.get("reasoning_summary", "") + " (FSM corrected: Invalid Target)"
                )
        return validated

    @classmethod
    def enforce_action_feasibility(cls, action, allowed_decisions, observation):
        errors = cls.action_feasibility_errors(action, allowed_decisions, observation)
        if errors:
            return {**action, "decision": "ERROR", "target_station_id": None,
                    "reasoning_summary": f"FSM rejected: {', '.join(sorted(errors))}"}
        return action

    def _log_llm_usage(self, current_time, call_type, usage, latency_ms,
                       prompt_len, raw_decision, validated_decision, is_illegal,
                       pydantic_changed, fsm_intercepted, retrieved_memories=None, raw_json=""):
        """[阶段1 埋点] 通过类级日志桥写一条 LLM 用量记录 (Token / 耗时 / Prompt 长度 / 裸输出合法性 / FSM 拦截 / 记忆命中)。"""
        if Planner._logger is None:
            return
        if usage is None:
            usage = {}
        time_str = current_time.strftime("%H:%M") if current_time else ""
        # 记忆检索命中项 -> 拼接成单行文本 (截断防爆表)
        mem_str = " || ".join(str(m) for m in retrieved_memories) if retrieved_memories else ""
        Planner._logger.log_llm_usage(
            day=Planner._current_day,
            time_str=time_str,
            agent_id=self.profile.agent_id,
            call_type=call_type,
            model=self.model_name,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            latency_ms=latency_ms,
            prompt_len=prompt_len,
            raw_decision=raw_decision,
            validated_decision=validated_decision,
            is_illegal=is_illegal,
            pydantic_changed=pydantic_changed,
            fsm_intercepted=fsm_intercepted,
            retrieved_memories=mem_str,
            raw_json=raw_json,
        )
        
    # ==========================================
    # ★★★ 修改点：升级反应生成 (Reaction) ★★★
    # ==========================================
    async def generate_reaction_async(self, obs: EnvironmentObservation, news: List[NewsMessage], event_type: str, station_name: str, context_details: Dict[str, str]):
        """
        [异步] 生成反应 (积木复用版)
        """
        system_p = self.profile.get_system_prompt()
        
        # ★★★ 关键：复用积木，但精准控制开关 ★★★
        # include_market=True: 这样 Agent 就能看到市场均价，从而判断 context_details 里的价格贵不贵
        # include_stations=False: 不看周边列表，节省 Token
        # include_crisis=False: 写日记不需要被催促
        base_ctx = self._build_context(
            obs, news, [], 
            include_stations=False, 
            include_crisis=False,
            include_market=True 
        )
        
        # 将具体的事件细节拼接到 Prompt 后面
        details_text = "\n".join([f"- {k}: {v}" for k, v in context_details.items()])
        
        task_instruction = f"""
        [Reaction Task]
        Event: **{event_type}** at **{station_name}**.
        
        [Event Details]
        {details_text}

        [Instruction]
        Write a short (1-2 sentences) internal monologue.
        **COMPARE** the event details (e.g., Price) with the `[Macro Market Intuition]` above.
        - Is it cheaper or more expensive than average?
        - Are you happy or annoyed?
        
        Output strictly in JSON: {{'thought': '...'}}
        """
        
        full_prompt = f"{base_ctx}\n\n{task_instruction}"
        
        try:
            res, usage, latency_ms = await self._safe_api_call(system_p, full_prompt, json_mode=True)
            self._log_llm_usage(obs.current_time, "reaction", usage, latency_ms,
                                prompt_len=None, raw_decision=None, validated_decision=None,
                                is_illegal=False, pydantic_changed=False, fsm_intercepted=False,
                                retrieved_memories=None, raw_json=res or "")
            data = json.loads(res)
            return data.get("thought", f"I am at {station_name}.")
        except ExperimentAPIError:
            raise
        except Exception:
            return f"I am at {station_name}."
        
    def _preprocess_daily_stats(self, 
                                trip_logs: List[Dict], 
                                daily_expense: float, 
                                total_energy_kwh: float, # ★ 新增：为了计算单价，必须知道充了多少电
                                market_avg_price: float) -> Dict[str, Any]:
        """
        [Step 1: The Accountant] 纯客观数据预处理
        不进行任何价值判断（如“是否严重”），只负责清洗和统计数据分布。
        """
        # 1. 初始化默认值 (防止日志为空)
        stats = {
            "total_delay_min": 0,
            "max_single_delay_min": 0,
            "on_time_rate": 1.0, # 默认 100% 准点
            "avg_cost_per_kwh": 0.0,
            "price_competitiveness": 1.0 # 默认与市场持平
        }

        # 2. 处理时间统计 (Time Stats)
        if trip_logs:
            # 提取所有行程的延误数据 (注意：假设 log 中 key 为 'delay_min')
            # delay_min > 0 为迟到，< 0 为早到
            delays = [log.get('delay_min', 0) for log in trip_logs]
            
            # Count lateness without letting early arrivals cancel it in foundation runs.
            lateness = [max(0, delay) for delay in delays] if CONFIG.paths.input_set == "foundation" else delays
            stats["total_delay_min"] = sum(lateness)
            
            # B. 单次最大迟到 (只看最糟糕的那一次，反映极值风险)
            stats["max_single_delay_min"] = max(lateness)
            
            # C. 准点率 (Lateness <= 0 视为准点或早到)
            on_time_count = sum(1 for d in delays if d <= 0)
            stats["on_time_rate"] = round(on_time_count / len(delays), 2)

        # 3. 处理经济统计 (Cost Stats)
        # 计算个人平均充电单价 ($/kWh)
        if total_energy_kwh > 0.01: # 防止除以零
            my_avg_price = daily_expense / total_energy_kwh
            stats["avg_cost_per_kwh"] = round(my_avg_price, 2)
            
            # 计算竞争力: 我的单价 / 市场均价
            # > 1.0 意味着我充贵了; < 1.0 意味着我充便宜了
            if market_avg_price > 0.01:
                stats["price_competitiveness"] = round(my_avg_price / market_avg_price, 2)
            else:
                stats["price_competitiveness"] = 1.0
        else:
            # 如果今天没充电，就没有成本竞争力可言
            stats["avg_cost_per_kwh"] = 0.0
            stats["price_competitiveness"] = 1.0

        return stats
    
    # --- Step 2: The Psychologist (定性分析) ---
    async def _analyze_evolution_async(self,
                                       stats: Dict[str, Any],
                                       profile: AgentProfile,
                                       news: List[NewsMessage],
                                       negative_episodes: List[str] = [],
                                       current_time: datetime.datetime = None) -> Dict[str, Any]:
        """
        [Step 2] 心理医生：根据统计数据 (Stats)，决定性格演化和策略调整。
        """
        system_p = profile.get_system_prompt()
        
        # 将统计数据转化为自然语言描述
        stats_str = json.dumps(stats, indent=2)
        news_str = "\n".join([str(n) for n in news]) if news else "None"
        
        # 2. 错题集展示 (如果为空，显示无)
        mistakes_str = "None. (Good job!)"
        if negative_episodes:
            mistakes_str = "\n".join([f"- {ep}" for ep in negative_episodes])

        if stats.get("workday_departures") == "fixed":
            timing_guidance = (
                "The next workday repeats the assigned trip appointments. Keep all planned departure times fixed. "
                "If the driver was late, consider the timing, duration or location of charging. "
                "If charging was expensive, assess an available charging option. "
                "If the day went well, MAINTAIN is a valid strategy."
            )
        else:
            timing_guidance = (
                'If LATE: Intent = "PRIORITIZE_TIME: Aggressively shift departure times earlier."\n'
                'If EXPENSIVE: Intent = "COST_OPTIMIZE: Shift trips to cheaper windows if buffer allows."\n'
                'If OK: Intent = "MAINTAIN: Minor tweaks only."'
            )
        task_instruction = f"""
        [Reflection Step 1: Psychological & Strategic Analysis]
        You are the agent's "Psychologist". Your job is to analyze performance and set the STRATEGY for tomorrow.
        DO NOT calculate specific schedule times. Leave that to the Scheduler.
        
        [Data Inputs]
        - Daily Stats: {stats_str}
        - Major Events: {news_str}
        - Current Strategy: {profile.energy_strategy}
        
        [Specific Mistakes Today (Negative Episodes)]
        {mistakes_str}
        
        [Analysis Tasks]
        1. **Personality Evolution**: 
           - If `total_delay_min` > 20: FAILED schedule -> Increase Anxiety.
           - If `price_competitiveness` > 1.2: OVERSPENT -> Increase Price Sensitivity.
           
        2. **Root Cause Analysis & Rules**:
           - Analyze the `Negative Episodes`. Why did they happen?
           - Generate `learned_rules` to prevent recurrence. (e.g., "If battery < 20%, ignore price.")
           
        3. **Strategic Intent (The Mandate)**:
           - Give a high-level command to the Scheduler based on today's pain points.
           {timing_guidance}

        Base the output on the actual daily statistics and observed station IDs.
        The examples illustrate field shapes; do not copy example rules or invent failures.
        If no new experience justifies a rule, learned_rules may be an empty list.

        [Output contract]
        Return delta_anxiety and delta_price_sensitivity as numbers in [-0.1, 0.1],
        new_energy_strategy as one of CONVENIENCE_FIRST, COST_MINIMIZER, RANGE_PROTECTOR, GRID_TRADER,
        learned_rules as a list of grounded strings, and strategic_intent as a short instruction.
        If the day provides no evidence of a problem, zero parameter changes and no new rules are valid.
        Preserve the current energy strategy unless the observed outcomes justify a change.
        Never describe a system error unless an actual system error was reported in the inputs.
        """
        
        try:
            json_str, usage, latency_ms = await self._safe_api_call(system_p, task_instruction, json_mode=True, response_schema=PsychologicalEvolution.model_json_schema())
            self._log_llm_usage(current_time, "reflection_evolution", usage, latency_ms,
                                prompt_len=None, raw_decision=None, validated_decision=None,
                                is_illegal=False, pydantic_changed=False, fsm_intercepted=False,
                                retrieved_memories=None, raw_json=json_str or "")
            return PsychologicalEvolution.model_validate_json(json_str).model_dump()
        except ExperimentAPIError:
            raise
        except Exception as e:
            print(f"⚠️ [Planner] Step 2 Evolution Failed: {e}")
            # 兜底返回：无变化
            return {
                "delta_anxiety": 0.0,
                "delta_price_sensitivity": 0.0,
                "new_energy_strategy": profile.energy_strategy,
                "learned_rules": [],
                "strategic_intent": "MAINTAIN: System error fallback."
            }

    # --- Step 3: The Scheduler (定量执行) ---
    # ==========================================
    # ★★★ Step 3: The Scheduler (全量精细调度) ★★★
    # ==========================================
    async def _plan_schedule_async(self,
                                   trip_logs: List[Dict[str, Any]], # ★ 升级：接收详细日志
                                   strategic_intent: str,
                                   current_time: datetime.datetime = None) -> Dict[str, Any]:
        """
        [Step 3] 调度员：执行战略意图，进行精细的时间表数学计算。
        Input: 每一段行程的 计划时间 vs 实际时间 vs 延误。
        Output: 基于 5min Unit 的调整量。
        """
        if "MAINTAIN" in strategic_intent and "Minor tweaks" in strategic_intent:
            return {"trip_adjustments": []}

        recorder = Planner._run_recorder
        if not trip_logs and (recorder is None or recorder.protocol['skip_empty_schedule']):
            if recorder:
                recorder.empty_schedules_skipped += 1
            return {"trip_adjustments": []}

        # 1. 构建详细的行程表现表 (Performance Report)
        # 格式：Trip 0 (Home->Work): Planned 08:00, Actual 08:15, DELAY +15m
        log_lines = []
        for log in trip_logs:
            idx = log.get('trip_idx', '?')
            org = log.get('origin', 'Unknown')
            dst = log.get('dest', 'Unknown')
            # 注意：这里的 key 要与 core.py 中记录的一致
            planned = log.get('latest_arrival_time', 'N/A') # 这是一个妥协，或者我们应该在 core.py 传更全的数据
            actual = log.get('actual_arrival', 'N/A')
            delay = log.get('delay_min', 0)
            
            status = "ON TIME"
            if delay > 5: status = f"LATE (+{delay}m)"
            elif delay < -5: status = f"EARLY ({delay}m)"
            
            line = f"- Trip {idx} ({org}->{dst}): Latest permissible arrival {planned}, actual arrival {actual} -> {status}"
            if "nominal_departure" in log:
                line += (f". Input departure {log['nominal_departure']:%H:%M}, "
                         f"today's planned departure {log['planned_departure']:%H:%M}")
            log_lines.append(line)
            
        report_str = "\n".join(log_lines) if log_lines else "No trip data available."

        # 2. 构建计算型 Prompt
        # 这是一个纯逻辑任务，不需要 Agent 的性格 System Prompt
        system_p = "You are an expert Transport Scheduler. You optimize schedules based on performance data. Output JSON only."
        
        task_instruction = f"""
        [Reflection Step 2: Precision Schedule Adjustment]
        
        [Strategic Mandate (From Psychologist)]
        "{strategic_intent}"
        
        [Yesterday's Performance Report]
        {report_str}
        
        [Calculation Rules]
        1. **Unit System**: All adjustments are in **5-minute units**.
           - `shift_units = -1` => 5 mins EARLIER.
           - `shift_units = +2` => 10 mins LATER.
        2. **Adjustment Logic**:
           - If a trip was LATE by X mins: You usually need to shift DEPARTURE earlier by roughly X mins (or slightly more for buffer).
           - Example: Late by 15m -> Shift approx -3 or -4 units (-15 to -20m).
           - If strategic intent is "PRIORITIZE_TIME", add extra buffer units.
        3. **Chain Reaction**:
           - If Trip 0 is shifted earlier, subsequent trips might need adjustment too, OR they might be fine. Use your judgment.
        
        [Task]
        Output a list of `trip_adjustments` to fix the delays and align with the strategic mandate.
        
        [Output contract]
        Return trip_adjustments as an array of objects with integer trip_index and integer shift_units.
        Use only trip indices present in the performance report.
        Under a MAINTAIN mandate with no positive arrival delays, return an empty array.
        Make only adjustments justified by the actual report; do not apply illustrative example shifts.
        """
        if any("nominal_departure" in log for log in trip_logs):
            task_instruction += (
                "\nFor each revised trip, shift_units is the total offset from its original input departure. "
                "Repeating an earlier recommendation preserves the same departure. "
                "An omitted trip keeps its current timetable. An early arrival is not evidence to advance "
                "that departure further. A price concern alone does not identify a cheaper time."
            )
        
        try:
            json_str, usage, latency_ms = await self._safe_api_call(system_p, task_instruction, json_mode=True, response_schema=SchedulePlan.model_json_schema())
            self._log_llm_usage(current_time, "reflection_schedule", usage, latency_ms,
                                prompt_len=None, raw_decision=None, validated_decision=None,
                                is_illegal=False, pydantic_changed=False, fsm_intercepted=False,
                                retrieved_memories=None, raw_json=json_str or "")
            return SchedulePlan.model_validate_json(json_str).model_dump()
        except ExperimentAPIError:
            raise
        except Exception as e:
            print(f"⚠️ [Planner] Step 3 Schedule Failed: {e}")
            return {"trip_adjustments": []}
        
