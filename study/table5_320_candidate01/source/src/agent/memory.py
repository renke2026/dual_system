import datetime
import math
import json
import uuid
import asyncio
import csv
from typing import List, Dict, Any, Union
from collections import deque
from pathlib import Path

from src.common import (
    AgentProfile,
    MemoryBase, 
    MemorySnapshot, 
    MemoryEpisode, 
    MemoryHeuristic
)
from src.agent.storage import ChromaMemoryStore, LocalImportanceScorer
from config import CONFIG
from src.utils import buffered_csv

# ==========================================
# 辅助函数 (保持不变)
# ==========================================
def calculate_recency_score(last_accessed: datetime.datetime, current_time: datetime.datetime, decay_factor=CONFIG.memory.decay_factor) -> float:
    delta_hours = (current_time - last_accessed).total_seconds() / 3600.0
    return math.pow(decay_factor, max(0, delta_hours))

def normalize_importance(score: int) -> float:
    return score / 10.0

# ==========================================
# 核心类：Memory Stream
# ==========================================
class MemoryStream:
    _journal = None
    _pending_tasks = set()
    _csv_log_path = None
    _db_path = None  # ★ 向量库路径 (每次运行独立，由 main.py 注入)
    _shared_scorer = None 
    # ★★★ 新增：类级变量记录当前天数 ★★★
    _current_day_index = 1
    def __init__(self, owner_id: str, profile: AgentProfile, *, enabled: bool = True):
        self.owner_id = owner_id
        self.profile = profile
        
        # ★ 记忆系统开关：disable_memory=True 时完全无记忆 (不加载向量模型/不检索/不写入)
        self.enabled = enabled and not CONFIG.ablation.disable_memory

        # 1. 向量数据库 (每次运行独立目录，避免跨运行累积/污染)
        if self.enabled:
            db_path = MemoryStream._db_path or CONFIG.paths.chroma_db
            self.store = ChromaMemoryStore(owner_id, db_path=db_path)
        else:
            self.store = None  # 无记忆模式：跳过向量模型加载，省启动时间
        
        # 2. 检索权重参数
        self.alpha_recency = CONFIG.memory.alpha_recency
        self.beta_importance = CONFIG.memory.beta_importance
        self.gamma_relevance = CONFIG.memory.gamma_relevance

        # 3. 缓存与阈值
        self.importance_buffer = 0
        self.REFLECTION_THRESHOLD = CONFIG.memory.reflection_threshold
        self.SNAPSHOT_STORAGE_THRESHOLD = CONFIG.memory.snapshot_storage_threshold  # ★ 新增：低分流水账不入库

        # ★ 修改：缓冲区现在存储 Pydantic 对象
        self.recent_memories_buffer = deque(maxlen=CONFIG.memory.recent_buffer_maxlen)
        
    @classmethod
    def set_journal(cls, journal):
        cls._journal = journal

    @classmethod
    async def drain_pending(cls):
        while cls._pending_tasks:
            tasks = tuple(cls._pending_tasks)
            cls._pending_tasks.difference_update(tasks)
            await asyncio.gather(*tasks)

    @classmethod
    def set_log_path(cls, path):
        cls._csv_log_path = path

    @classmethod
    def set_db_path(cls, path):
        """设置向量库路径 (每次运行独立，避免记忆跨运行累积与污染)。"""
        cls._db_path = str(path)

    # ★★★ 新增：设置天数的类方法 ★★★
    @classmethod
    def set_current_day(cls, day: int):
        cls._current_day_index = day

    def _calculate_importance(self, mem_type: str, content: Any) -> int:
        """
        [混合启发式打分] Hybrid Heuristic Scoring
        基于记忆类型、结构化评价和语义内容的综合打分。
        """
        # 1. 规则类：最高优先级
        if mem_type == "HEURISTIC":
            return 10
        
        # 2. 情节类：基于效用评价 (Utility-based)
        if mem_type == "EPISODE":
            # content 是 MemoryEpisode 对象
            eval_tag = getattr(content, "evaluation", "ACCEPTABLE")
            if eval_tag in ["FAILURE", "REGRET"]:
                return 9  # 创伤记忆
            elif eval_tag == "SUCCESS":
                return 7  # 成功经验
            else:
                return 5  # 普通经历
        
        # 3. 快照类：基于关键词 (Keyword-based)
        if mem_type == "SNAPSHOT":
            # content 是 MemorySnapshot 对象
            text = content.description.lower()
            # 危机/新闻
            if any(w in text for w in ['critical', 'panic', 'emergency', 'surge', 'fail']):
                return 8
            # 交易/排队
            if any(w in text for w in ['price', 'cost', 'queue', 'wait']):
                return 6
            # 琐事
            return 3
            
        return 3 # 默认兜底

    # ==========================================
    # ★ 新增/重构：特定的记忆添加接口
    # ==========================================
    
    def add_snapshot(self, description: str, importance: int = None, tags: Dict = None,
                     *, current_time: datetime.datetime = None):
        mem = MemorySnapshot(
            description=description,
            importance=0, # 占位
            context_tags=tags or {},
            created_at=current_time if current_time is not None else datetime.datetime.now(),
        )
        # 如果外部指定了（比如 News 明确是 Critical），就用外部的；否则自动算
        if importance is not None:
            mem.importance = importance
        else:
            mem.importance = self._calculate_importance("SNAPSHOT", mem)
            
        self._process_new_memory(mem)

    def add_episode(self, trigger: str, mental_state: str, decision: str, outcome: str, evaluation: str,
                    *, current_time: datetime.datetime = None):
        # 先创建对象，以便利用其字段
        mem = MemoryEpisode(
            trigger_event=trigger,
            mental_state=mental_state,
            decision=decision,
            outcome=outcome,
            evaluation=evaluation,
            importance=0,
            created_at=current_time if current_time is not None else datetime.datetime.now(),
            simulation_day=MemoryStream._current_day_index,
        )
        # 动态计算分数
        mem.importance = self._calculate_importance("EPISODE", mem)
        journal = MemoryStream._journal
        if journal and journal.protocol.get("log_episodes_without_memory") and not self.enabled:
            self._append_episode_to_csv(mem, MemoryStream._current_day_index,
                                        mem.created_at.strftime('%Y-%m-%d %H:%M:%S'))
            return
        self._process_new_memory(mem)

    def negative_episodes(self, day_index: int, current_time: datetime.datetime) -> List[str]:
        # Old captures used calendar dates and stored host-clock timestamps.
        legacy = MemoryStream._journal is not None and MemoryStream._journal.legacy_replay
        return [
            mem.get_semantic_content()
            for mem in self.recent_memories_buffer
            if mem.type == "EPISODE" and mem.evaluation in ("FAILURE", "REGRET")
            and (mem.created_at.date() == current_time.date() if legacy else mem.simulation_day == day_index)
        ]

    def add_heuristic(self, rule_text: str, day_index: int, *, current_time: datetime.datetime = None):
        """添加规则 (Type C)"""
        mem = MemoryHeuristic(
            rule_text=rule_text,
            derived_from_day=day_index,
            importance=10,
            created_at=current_time if current_time is not None else datetime.datetime.now(),
        )
        self._process_new_memory(mem)

    def add_memory(self, description: str, current_time: datetime.datetime, 
                   source: str = "Self", mental_state: str = "N/A", 
                   soc: float = -1.0, importance: int = None, 
                   context_tags: Dict[str, Any] = None):
        """
        [兼容性接口] 
        为了防止 core.py 在第一步重构时报错，保留旧接口。
        它内部会转化为一个 Snapshot。
        """
        # 将旧参数打包进 tags
        tags = context_tags or {}
        tags.update({"original_soc": soc, "original_mental": mental_state})
        
        mem = MemorySnapshot(
            description=description,
            importance=importance if importance else self._fast_evaluate_importance(description),
            source=source,
            created_at=current_time,
            context_tags=tags
        )
        self._process_new_memory(mem)

    # ==========================================
    # 内部处理管道
    # ==========================================

    def _process_new_memory(self, mem: MemoryBase):
        """统一处理：缓存 -> 触发反思 -> 异步存储"""
        if not self.enabled:
            return  # 无记忆模式：直接丢弃，不缓存/不写 CSV/不写向量库
        if MemoryStream._journal:
            MemoryStream._journal.memory_identity(self.owner_id, mem)
        # 1. 更新缓存
        self.recent_memories_buffer.append(mem)
        
        # 2. 累积重要性以触发反思
        self.importance_buffer += mem.importance
        if self.importance_buffer > self.REFLECTION_THRESHOLD:
            # 暂时重置，实际反思逻辑由 main.py 调度或这里异步触发
            self.importance_buffer = 0

        # 3. 异步持久化
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._persist_memory_task(mem, MemoryStream._current_day_index))
            MemoryStream._pending_tasks.add(task)
        except RuntimeError:
            asyncio.run(self._persist_memory_task(mem))

    async def _persist_memory_task(self, mem: MemoryBase, day_index=None):
        """
        后台任务：序列化 + 存储 (CSV + Vector DB)
        """
        # --- A. 智能门控 (保持不变) ---
        write_to_db = True
        if mem.type == "SNAPSHOT" and mem.importance < self.SNAPSHOT_STORAGE_THRESHOLD:
            write_to_db = False

        # --- B. 语义序列化 ---
        text_for_embedding = mem.get_semantic_content()

        # ==========================================
        # ★★★ 修复点：在此处调用 CSV 写入 ★★★
        # ==========================================
        # Buffered append is short and deterministic; vector I/O stays off-thread.
        self._append_to_csv(mem, text_for_embedding, day_index)

        # --- C. 写入 DB (保持不变) ---
        if write_to_db:
            metadata = {
                "created_at": mem.created_at.isoformat(),
                "importance": mem.importance,
                "source": mem.source,
                "type": mem.type,
                "evaluation": getattr(mem, "evaluation", "N/A"),
                "last_accessed": mem.created_at.isoformat() 
            }
            if hasattr(mem, "context_tags"):
                metadata.update(mem.context_tags)

            await asyncio.to_thread(
                self.store.add,
                documents=[text_for_embedding],
                metadatas=[metadata],
                ids=[mem.id]
            )

    # 修改 _append_to_csv，在写入时增加 Day 列
    def _append_to_csv(self, mem: MemoryBase, content_str: str, day_index=None):
        day = MemoryStream._current_day_index if day_index is None else day_index
        time_str = mem.created_at.strftime('%Y-%m-%d %H:%M:%S')
        if MemoryStream._csv_log_path:
            buffered_csv.append_row(MemoryStream._csv_log_path,
                [day, time_str, self.owner_id, mem.type, mem.source, mem.importance, content_str])
            if mem.type == 'EPISODE':
                self._append_episode_to_csv(mem, day, time_str)

    def _append_episode_to_csv(self, mem, day, time_str):
        if MemoryStream._csv_log_path:
            buffered_csv.append_row(Path(MemoryStream._csv_log_path).parent / 'episode_logs.csv',
                [day, time_str, self.owner_id, getattr(self.profile, 'role_type', 'Unknown'),
                 mem.trigger_event, mem.mental_state, mem.decision, mem.outcome,
                 mem.evaluation, mem.importance])
    # ==========================================
    # 检索与反思 (保持原逻辑，适配新结构)
    # ==========================================

    def retrieve(self, query: str, current_time: datetime.datetime, top_k: int = CONFIG.memory.default_top_k, metadata_filter: Dict = None) -> List[str]:
        """混合检索 (保持不变，底层依赖 store.query)"""
        if not self.enabled:
            return []  # 无记忆模式：无历史可召回
        if MemoryStream._journal:
            MemoryStream._journal.count_operation(MemoryStream._current_day_index, "local_memory_queries")
        n_candidates = top_k * 3
        results = self.store.query(query, n_results=n_candidates, where=metadata_filter)
        
        if not results or not results['documents'] or not results['documents'][0]:
            return []

        candidates = []
        ids = results['ids'][0]
        docs = results['documents'][0]
        metas = results['metadatas'][0]
        distances = results['distances'][0]
        
        for i in range(len(ids)):
            doc_text = docs[i]
            meta = metas[i]
            dist = distances[i]
            
            relevance = max(0.0, 1.0 - dist)
            try:
                last_accessed = datetime.datetime.fromisoformat(meta['last_accessed'])
            except:
                last_accessed = current_time
            recency = calculate_recency_score(last_accessed, current_time)
            importance = normalize_importance(meta['importance'])
            
            unbiased_episode = CONFIG.ablation.no_negative_bias and meta.get("type") == "EPISODE"
            total_score = relevance if unbiased_episode else (self.alpha_recency * recency +
                           self.beta_importance * importance +
                           self.gamma_relevance * relevance)
            
            candidates.append((total_score, doc_text, meta, ids[i]))

        candidates.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in candidates[:top_k]]

    def retrieve_relevant_rules(self, state_keywords: str, current_time: datetime.datetime) -> List[str]:
        """规则专用检索通道"""
        rule_query = f"Rules, advice, and lessons learned about: {state_keywords}"
        return self.retrieve(
            query=rule_query,
            current_time=current_time,
            top_k=CONFIG.memory.default_top_k,
            metadata_filter={"type": "HEURISTIC"}
        )
    
    def reflect(self, current_time: datetime.datetime):
        """反思逻辑"""
        if not self.enabled:
            return  # 无记忆模式：不反思
        # 适配新结构：从 Pydantic 对象中提取文本
        significant_memories = []
        for m in self.recent_memories_buffer:
            if m.importance > 5:
                content = m.get_semantic_content()
                significant_memories.append(content)
        
        if not significant_memories:
            return

        prompt = f"""
        System: You are {self.profile.name}.
        Task: Analyze recent memories and generate one high-level insight about your driving/charging habits.
        Memories: {json.dumps(significant_memories[-10:])}
        Output: A single sentence insight.
        """
        try:
            from src.utils.local_llm import complete_text
            insight = complete_text(prompt).strip()
            # 存为 Heuristic
            self.add_heuristic(insight, MemoryStream._current_day_index, current_time=current_time)
            print(f"💡 生成洞察: {insight}")
        except Exception as e:
            print(f"Reflect Error: {e}")

    # 简单的 query 包装
    def query(self, query_text: str, n_results: int = 5, where: Dict[str, Any] = None):
        if not self.enabled:
            return {"documents": [[]], "metadatas": [[]], "ids": [[]], "distances": [[]]}
        return self.store.query(query_text, n_results, where)
