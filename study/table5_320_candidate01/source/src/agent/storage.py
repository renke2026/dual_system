import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings
from typing import List, Dict, Any, Optional
import os
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
import numpy as np
from config import CONFIG
from runtime_support import cached_model_path
from collections import OrderedDict, Counter
from threading import RLock

# Cache embeddings for identical input batches, never memory search results.
# Whole-batch keys preserve the encoder's padding and numerical behavior.
_EMBEDDING_CACHE = OrderedDict()
_EMBEDDING_CACHE_LOCK = RLock()
EMBEDDING_CACHE_STATS = Counter()
_EMBEDDING_CACHE_SIZE = 2048
# ==========================================
# 1. 本地 Embedding 适配器 (免费、极速)
# ==========================================
_SHARED_SCORER_MODELS = {}
_SHARED_MODEL_INSTANCE = None
class LocalEmbeddingFunction(EmbeddingFunction):
    """
    使用 Sentence-Transformers (HuggingFace) 进行本地向量化。
    无需 API Key，无频率限制。
    """
    def __init__(self, model_name: str = CONFIG.storage.embedding_model):
        # print(f"📥 [Storage] 正在加载本地向量模型: {model_name} (首次运行需下载)...")
        # # 这会自动下载模型到本地缓存，约 80MB，非常小
        # self.model = SentenceTransformer(cached_model_path(model_name))
        # print("✅ [Storage] 本地模型加载完毕。")
        global _SHARED_MODEL_INSTANCE
        
        # 只有当全局变量为空时，才真正加载模型
        if _SHARED_MODEL_INSTANCE is None:
            print(f"📥 [Storage] 正在加载全局向量模型: {model_name} (只加载一次)...")
            _SHARED_MODEL_INSTANCE = SentenceTransformer(cached_model_path(model_name))
            print("✅ [Storage] 全局向量模型加载完毕。")
        
        # 引用全局实例
        self.model = _SHARED_MODEL_INSTANCE
    def __call__(self, input: Documents) -> Embeddings:
        # input 可能是 string 或 list[string]
        # model.encode 默认返回 numpy array，Chroma 需要 list
        if isinstance(input, str):
            input = [input]
        # 本地 CPU/GPU 计算，毫秒级返回
        if os.environ.get("DUALSYS_OPTIMIZE", "1") == "0":
            return self.model.encode(input).tolist()
        key = (self.model, tuple(input))
        with _EMBEDDING_CACHE_LOCK:
            if key in _EMBEDDING_CACHE:
                EMBEDDING_CACHE_STATS["hits"] += 1
                _EMBEDDING_CACHE.move_to_end(key)
                return [row.copy() for row in _EMBEDDING_CACHE[key]]
            EMBEDDING_CACHE_STATS["misses"] += 1
        embeddings = self.model.encode(input).tolist()
        with _EMBEDDING_CACHE_LOCK:
            _EMBEDDING_CACHE[key] = embeddings
            _EMBEDDING_CACHE.move_to_end(key)
            while len(_EMBEDDING_CACHE) > _EMBEDDING_CACHE_SIZE:
                _EMBEDDING_CACHE.popitem(last=False)
        return [row.copy() for row in embeddings]

# ==========================================
# 2. ChromaDB 存储管理类
# ==========================================

class ChromaMemoryStore:
    def __init__(self, agent_id: str, db_path: str = CONFIG.paths.chroma_db):
        self.agent_id = agent_id # 记录当前实例所属的 Agent ID
        if os.name == "nt":
            # Chroma appends a segment UUID and index filenames under the run directory.
            db_path = os.path.abspath(db_path)
            if not db_path.startswith("\\\\?\\"):
                db_path = ("\\\\?\\UNC\\" + db_path[2:] if db_path.startswith("\\\\") else "\\\\?\\" + db_path)
        self.client = chromadb.PersistentClient(path=db_path)
        self.ef = LocalEmbeddingFunction()
        
        # 【修改点：使用统一的全局集合名称】
        # 不再使用 f"agent_{agent_id}"，而是所有智能体共用一个 Collection
        SHARED_COLLECTION_NAME = CONFIG.storage.collection_name
        
        try:
            self.collection = self.client.get_or_create_collection(
                name=SHARED_COLLECTION_NAME,
                embedding_function=self.ef,
                metadata={"hnsw:space": CONFIG.storage.hnsw_space} # 使用余弦相似度
            )
        except Exception as e:
            print(f"❌ [Storage] Init Error: {e}")
            # 兼容性处理
            self.collection = self.client.get_or_create_collection(
                name=SHARED_COLLECTION_NAME,
                embedding_function=self.ef
            )

    def add(self, documents, metadatas, ids):
        """
        向全局表添加记忆，强制注入 agent_id
        """
        if not documents: return
        
        # 【修改点：在写入时为每一条记忆强制注入 agent_id 标签】
        for meta in metadatas:
            meta["agent_id"] = self.agent_id
            
        try:
            self.collection.add(documents=documents, metadatas=metadatas, ids=ids)
        except Exception as e:
            print(f"❌ [Storage] Add Error: {e}")

    def query(self, query_text, n_results=5, where: Optional[Dict] = None):
        """
        查询记忆，强制增加 agent_id 过滤
        """
        try:
            # 1. 定义基础过滤器
            agent_filter = {"agent_id": self.agent_id}
            
            # 2. 合并外部传入的 where 条件
            if where:
                # 情况 A: 如果传入的条件已经是 $and 结构
                if "$and" in where:
                    # 将 agent_filter 加入现有的 $and 列表
                    where["$and"].append(agent_filter)
                    final_where = where
                # 情况 B: 如果传入的是其他简单条件或 $or
                else:
                    # 构造新的 $and 结构，将 agent_filter 与原有条件组合
                    final_where = {"$and": [agent_filter, where]}
            else:
                # 情况 C: 没有外部条件，仅按 agent_id 过滤
                final_where = agent_filter

            # 3. 执行查询
            return self.collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=final_where,
                include=['documents', 'metadatas', 'distances']
            )
        except Exception as e:
            err_msg = str(e)
            if "Nothing found" in err_msg or "HNSW" in err_msg:
                return {"documents": [[]], "metadatas": [[]], "ids": [[]], "distances": [[]]}
            print(f"❌ [Storage] Query Error: {e}")
            return {"documents": [[]], "metadatas": [[]], "ids": [[]], "distances": [[]]}

    def count(self):
        """
        注意：这里的 count 返回的是全表的记忆总数
        如果需要获取单个 Agent 的记忆数，需要使用 get(where=...)
        """
        return self.collection.count(where={"agent_id": self.agent_id})

class LocalImportanceScorer:
    """
    使用本地 TinyBERT 模型对记忆重要性进行打分。
    替代昂贵的 LLM API 调用。
    """
    def __init__(self, model_name: str = CONFIG.storage.scorer_model):
        print(f"📥 [Scorer] 正在加载本地打分模型: {model_name}...")
        with _EMBEDDING_CACHE_LOCK:
            if model_name not in _SHARED_SCORER_MODELS:
                _SHARED_SCORER_MODELS[model_name] = CrossEncoder(cached_model_path(model_name))
            self.model = _SHARED_SCORER_MODELS[model_name]
        # 定义高重要性的基准语义
        self.benchmark_query = "This is a critical, dangerous, urgent, or highly emotional event."
        print("✅ [Scorer] 打分模型加载完毕。")

    def score(self, text: str) -> int:
        """
        输入文本，返回 1-10 的整数评分
        """
        try:
            # 计算 (基准句子, 记忆文本) 的相关性分数
            # 模型输出通常是一个 logit 值（可以是负数到正数）
            logit_score = self.model.predict([(self.benchmark_query, text)])[0]
            
            # 使用 Sigmoid 函数将 logit 映射到 0~1
            normalized_score = 1 / (1 + np.exp(-logit_score))
            
            # 映射到 1-10 并取整
            # 经验调整：TinyBERT 的分数通常比较保守，我们稍微放大一点
            final_score = int(normalized_score * 9) + 1
            
            # 简单的关键词增强 (Rule-based Boost)
            # 如果模型没识别出来，但包含关键敏感词，强制加分
            keywords = ["fail", "error", "critical", "panic", "low battery", "expensive"]
            if any(k in text.lower() for k in keywords):
                final_score = max(final_score, 8)
                
            return max(1, min(10, final_score))
            
        except Exception as e:
            print(f"❌ [Scorer] Error: {e}")
            return 5 # 兜底


# --- 测试代码 ---
if __name__ == "__main__":
    print("Testing ChromaStorage...")
    store = ChromaMemoryStore(agent_id="test_user_001")
    
    # 存
    store.add(
        documents=["I charged at Station A yesterday.", "I hate traffic jams."],
        metadatas=[{"time": "2025-05-20", "importance": 8}, {"time": "2025-05-21", "importance": 3}],
        ids=["mem_1", "mem_2"]
    )
    print(f"Stored {store.count()} memories.")
    
    # 查
    res = store.query("traffic condition", n_results=1)
    print("Query Result:", res['documents'][0])
