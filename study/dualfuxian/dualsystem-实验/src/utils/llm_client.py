import json
import os
from typing import List, Literal, Optional
from pydantic import BaseModel, Field
from pathlib import Path
from config import CONFIG

from src.utils.local_llm import complete_text

MODEL_NAME = CONFIG.local_llm.model_name

class RawActivity(BaseModel):
    """
    LLM 生成的行程单元
    每一项代表一段【移动 + 停留】
    """
    # ★★★ 关键修改 1：明确为出发时间 ★★★
    time: str = Field(..., description="Departure Time: The time to START driving from the Origin (HH:MM).")
    
    # ★★★ 关键修改 2：拆分出发地和目的地 ★★★
    origin_type: str = Field(..., description="Start Location Type: 'Home', 'Work', 'Relax', 'Other'")
    dest_type: str = Field(..., description="End Location Type: 'Home', 'Work', 'Relax', 'Other'")
    
    description: str = Field(..., description="Description of the trip purpose (e.g., 'Commute to work')")
    
    # 这里的 duration 指的是在【目的地】停留的时间
    duration_min: int = Field(..., description="How long to stay at the DESTINATION after arrival (minutes)")


class AgentArchetype(BaseModel):
    """
    Agent 原型：包含 3 个正交的实验维度 (2x2x2)
    """
    # 维度 1: 职业角色 (刚性约束)
    role_type: Literal["COMMUTER", "GIG_WORKER"] = Field(..., description="Occupational role determining schedule constraint.")
    
    # 维度 2: 价格敏感度 (经济偏好)
    price_trait: Literal["SENSITIVE", "INSENSITIVE"] = Field(..., description="Trait: Sensitivity to charging price.")
    
    # 维度 3: 里程焦虑 (心理偏好)
    anxiety_trait: Literal["ANXIOUS", "CALM"] = Field(..., description="Trait: Anxiety towards low battery.")
    
    # 描述性字段
    name_tag: str = Field(..., description="A short catchy name, e.g., 'The Panic Saver'")
    description: str = Field(..., description="A short persona summary combining these traits.")
    
    # 日程表
    daily_routine: List[RawActivity] = Field(..., description="Daily schedule. MUST start with a dummy 'Wake Up' at Home.")

class ArchetypeList(BaseModel):
    archetypes: List[AgentArchetype]

# ==========================================
# 3. LLM 工厂类 (本地 Qwen)
# ==========================================

class LLMFactory:
    def __init__(self):
        self.model_name = CONFIG.local_llm.model_name

    def generate_archetypes(self) -> List[AgentArchetype]:
        """
        生成严格的 8 组实验对照组原型
        """
        prompt = """
        You are a research scientist designing a Multi-Agent Simulation for Electric Vehicles.
        Your task is to generate exactly **8 distinct agent archetypes** corresponding to a 2x2x2 experimental design matrix.
        
        The 3 dimensions are:
        1. **Role**: COMMUTER (Fixed 9-5 schedule) vs GIG_WORKER (Flexible, high mileage).
        2. **Price Trait**: SENSITIVE (Frugal) vs INSENSITIVE (Wealthy/Urgent).
        3. **Anxiety Trait**: ANXIOUS (Risk-averse) vs CALM (Risk-taker).

        Please generate one archetype for EACH of the following 8 combinations:

        1. [COMMUTER, SENSITIVE, ANXIOUS]: The "Worried Saver". Fixed job, but constantly checks battery and looks for cheap slow chargers.
        2. [COMMUTER, SENSITIVE, CALM]: The "Strategic Optimizer". Fixed job, waits until the last minute to charge at the cheapest rate.
        3. [COMMUTER, INSENSITIVE, ANXIOUS]: The "Safety First". Fixed job, charges immediately upon arrival regardless of cost.
        4. [COMMUTER, INSENSITIVE, CALM]: The "Efficient Elite". Fixed job, only charges when necessary, prefers fast charging.
        5. [GIG_WORKER, SENSITIVE, ANXIOUS]: The "Grinding Panic". Drives all day, stressed about range, hunts for cheapest electrons.
        6. [GIG_WORKER, SENSITIVE, CALM]: The "Profit Maximizer". Drives until 5% battery, then finds the absolute cheapest spot.
        7. [GIG_WORKER, INSENSITIVE, ANXIOUS]: The "High-End Driver". High income, tops up constantly at Fast Chargers to avoid downtime.
        8. [GIG_WORKER, INSENSITIVE, CALM]: The "Volume Runner". Just drives. Charges at nearest fast charger only when empty.

        **CRITICAL Logic for 'daily_routine':**
        Each item in the routine is a **TRIP**.
        - `time`: When to START the car and leave `origin_type`.
        - `origin_type`: Where the car is currently parked.
        - `dest_type`: Where the car is going.
        - **Continuity Rule**: The `origin_type` of item N must match the `dest_type` of item N-1 (logically). 
        - **Start/End**: The first trip must start at 'Home', and the last trip must end at 'Home'.

        **Schedule Requirements (Crucial):**
        - **Activity.time** represents **DEPARTURE TIME** (When to start the car).
        - **COMMUTER**: 
            - **COMMUTER**: Must have 'Home' -> 'Work' (8h) -> 'Home'.
        - **GIG_WORKER**: 
            - Needs at least 7-8 trips (Home -> Work -> Work ... -> Home).
            - Spaced out departure times.
        - Ensure routine starts and ends at **Home**.

        **CRITICAL Rules for 'daily_routine':**
        1. **Synchronize Major Activities**: Ensure 'COMMUTER' starts around 08:00-09:00 and ends around 17:00-18:00 for Commuters to create congestion.
        2. **Chronological Order**: Times MUST increase from morning to night (e.g., 07:00 -> 08:30 -> 12:00 -> 18:00).
        3. **Single Day**: All times must be between 00:00 and 23:59 of the SAME day. Do NOT cross midnight (e.g., no 01:00 after 23:00).
        4. **Start/End**: Must start at 'Home' in the morning and end at 'Home' in the evening.
        5. **Format**: 'time' is HH:MM (24h format)
        Output valid JSON matching the schema.
         **JSON Output Template (Strictly follow this structure):**
        {{
            "archetypes": [
                {{
                    "role_type": "COMMUTER",
                    "price_trait": "SENSITIVE",
                    "anxiety_trait": "ANXIOUS",
                    "name_tag": "The Worried Saver",
                    "description": "...",
                    "daily_routine": [
                        {{
                            {"time": "HH:MM (e.g., '07:30')",
                            "origin_type": "String (Must be one of: 'Home', 'Work', 'Relax', 'Other')",
                            "dest_type": "String (Must be one of: 'Home', 'Work', 'Relax', 'Other')", 
                            "description": "String",
                            "duration_min": Integer
                        }},
                            .. (more activities to cover the day)
                    ]
                }},
                ... (7 more items)
            ]
        }}
        """
        
        print(f"🧠 [Local Qwen] 正在生成 8 组实验原型 (2x2x2 Matrix)...")
        
        try:
            text = complete_text(prompt, schema=ArchetypeList.model_json_schema())
            json_str = text
            
            # 解析
            data = json.loads(json_str)
            
            # 兼容性处理
            if isinstance(data, list):
                result_obj = ArchetypeList(archetypes=data)
            elif "archetypes" in data:
                result_obj = ArchetypeList(archetypes=data["archetypes"])
            else:
                result_obj = ArchetypeList(**data)
            
            if len(result_obj.archetypes) != 8:
                print(f"⚠️ 警告: LLM 生成了 {len(result_obj.archetypes)} 个原型，预期是 8 个。")
                
            return result_obj.archetypes

        except Exception as e:
            print(f"❌ 生成失败: {e}")
            return []

# ==========================================
# 4. 独立运行入口
# ==========================================
if __name__ == "__main__":
    # 1. 确定保存路径 (相对于当前文件位置找到 case 目录)
    current_file = Path(__file__).resolve()
    # src/utils/llm_client.py -> src/utils -> src -> root
    project_root = current_file.parent.parent.parent
    case_dir = project_root / "case"
    
    # 确保目录存在
    case_dir.mkdir(parents=True, exist_ok=True)
    output_path = case_dir / "archetypes.json"

    print(f"🚀 正在独立运行 LLM Client...")
    print(f"📂 目标路径: {output_path}")

    # 2. 实例化并生成
    # 注意：本地服务会按需启动，无需云端凭据
    try:
        factory = LLMFactory()
        archetypes = factory.generate_archetypes()

        # 3. 保存文件
        if archetypes:
            data = [a.model_dump(mode='json') for a in archetypes]
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"✅ 成功！文件已保存至: {output_path}")
            print(f"📊 生成了 {len(archetypes)} 个原型。")
        else:
            print("❌ 生成结果为空。")
            
    except Exception as e:
        print(f"❌ 运行出错: {e}")
        print("💡 提示: 请检查本地 Qwen 推理服务是否就绪。")
