import sys
import os
import json
import random
import datetime
import argparse
from pathlib import Path
from typing import List, Dict, Any
from copy import deepcopy

# ==========================================
# 1. 环境路径配置
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)
from config import CASE_REGISTRY, CONFIG

# 引入模块
from src.env.map import CityMap, Trip, Location, DailySchedule
from src.common import AgentProfile
from src.utils.llm_client import LLMFactory, AgentArchetype, RawActivity
import math
# ==========================================
# 2. 数值映射逻辑 (定性 -> 定量)
# ==========================================
def generate_numerical_traits(price_trait: str, anxiety_trait: str):
    """
    将 LLM 的标签映射为具体的物理参数 (0.0 - 1.0)
    """
    # 1. 价格敏感度
    if price_trait == "SENSITIVE":
        # 敏感组 (节约): 0.75 ~ 1.0
        p_val = random.uniform(*CONFIG.generation.sensitive_price_range)
    else:
        # 不敏感组 (土豪): 0.0 ~ 0.25
        p_val = random.uniform(*CONFIG.generation.insensitive_price_range)

    # 2. 里程焦虑
    if anxiety_trait == "ANXIOUS":
        # 焦虑组: 0.7 ~ 1.0
        a_val = random.uniform(*CONFIG.generation.anxious_range)
    else:
        # 淡定组: 0.0 ~ 0.3
        a_val = random.uniform(*CONFIG.generation.calm_range)
        
    return round(p_val, 2), round(a_val, 2)

# ==========================================
# 新增辅助函数：基于物理距离的非线性耗时估算
# ==========================================
def estimate_physics_duration(dist_km: float) -> int:
    """
    [科研级估算] 根据距离动态拟合城市平均车速。
    不再使用固定的 30km/h，而是模拟真实的交通物理特性：
    - 短途 (<3km): 拥堵、红绿灯多 -> 18 km/h
    - 中途 (3-15km): 城市主干道 -> 30 km/h
    - 长途 (>15km): 快速路/高速 -> 50 km/h
    并且增加高斯噪声模拟不确定性。
    """
    if dist_km <= 0.1: return 1 # 原地或极短

    # 1. 基础速度模型 (分段非线性)
    if dist_km < 3.0:
        # 短途：均速 15 ~ 20 km/h
        base_speed = 45.0 + (dist_km / 3.0) * 5.0 
    elif dist_km < 15.0:
        # 中途：均速 20 ~ 35 km/h
        base_speed = 50.0 + ((dist_km - 3.0) / 12.0) * 15.0
    else:
        # 长途：均速 35 ~ 55 km/h (边际效应递减)
        base_speed = 50.0 + (1 - math.exp(-0.05 * (dist_km - 15.0))) * 20.0

    # 2. 引入随机扰动 (Gaussian Noise)
    # 模拟真实路况的波动 (mu=0, sigma=3km/h)
    speed_noise = random.gauss(0, CONFIG.generation.speed_noise_sigma)
    final_speed = max(CONFIG.generation.speed_floor, base_speed + speed_noise) # 设定下限 10km/h 防止除零或过慢

    # 3. 计算耗时 (分钟)
    duration_min = int((dist_km / final_speed) * 60)
    
    # 4. 加上基础操作时间 (停车、启动等，约 2-5 分钟)
    overhead = random.randint(*CONFIG.generation.overhead_min)
    
    return duration_min + overhead

# ==========================================
# 核心修改：ground_schedule 函数
# ==========================================
def ground_schedule(agent_id: str, archetype: AgentArchetype, city_map: CityMap, base_date: datetime.date) -> DailySchedule:
    """
    将抽象的 Routine 转换为物理 Trips，并计算严谨的 [最新到达时间]。
    """
    trips: List[Trip] = []
    fixed_locations: Dict[str, Location] = {}

    def get_grounded_loc(loc_type: str) -> Location:
        if archetype.role_type == "GIG_WORKER" and loc_type == "Work":
            return city_map.get_random_location(None) 
        if loc_type in ["Home", "Work"]:
            if loc_type not in fixed_locations:
                fixed_locations[loc_type] = city_map.get_random_location(loc_type)
            return fixed_locations[loc_type]
        return city_map.get_random_location(loc_type)

    routine = list(archetype.daily_routine)

    # 强制闭环逻辑 (同原代码)
    if routine and routine[-1].dest_type != "Home":
        last_trip = routine[-1]
        home_trip = deepcopy(last_trip)
        home_trip.time = "22:00"
        home_trip.origin_type = last_trip.dest_type
        home_trip.dest_type = "Home"
        home_trip.description = "Return Home (Auto-added)"
        routine.append(home_trip)

    current_loc = get_grounded_loc(routine[0].origin_type)

    for i, act in enumerate(routine):
        origin = current_loc
        dest = get_grounded_loc(act.dest_type)

        # 1. 计算物理距离 (Dijkstra / Manhattan)
        if origin.edge_id == dest.edge_id:
            continue
            
        dist_km = city_map.get_route_distance(origin.edge_id, dest.edge_id)
        if not math.isfinite(dist_km):
            raise ValueError(f"{agent_id}: no route {origin.edge_id} -> {dest.edge_id}")

        # 2. 解析 LLM 决定的 [出发时间] (Departure Time - Action)
        try:
            target_h, target_m = map(int, act.time.split(':'))
            depart_dt = datetime.datetime.combine(base_date, datetime.time(target_h, target_m))
        except:
            depart_dt = datetime.datetime.combine(base_date, datetime.time(8, 0))

        # 3. 计算 [物理耗时] (Physics Duration)
        # 使用新的非线性模型，而非简单的除以30
        physics_duration_min = estimate_physics_duration(dist_km)

        # 4. 反推 [最晚到达时间] (Latest Arrival Time - Constraint)
        # 逻辑：LLM 之所以选择在这个时间出发，是因为它心里有一个 Deadline。
        # Deadline = 出发时间 + 物理耗时 + 心理安全缓冲 (Buffer)
        # 焦虑的人 (ANXIOUS) 通常预留更多缓冲，因此反推出来的 Deadline 应该更晚（或者说他出发得更早）。
        # 这里为了生成数据的合理性，我们设定：
        # - ANXIOUS: 预留 20分钟 Buffer -> 意味着他的 Deadline 比较宽松，但他选择了早走。
        # - CALM: 预留 5分钟 Buffer -> 意味着他的 Deadline 很紧，他是卡着点走的。
        
        if archetype.anxiety_trait == "ANXIOUS":
            safety_buffer = random.randint(*CONFIG.generation.anxious_safety_buffer)
        else:
            safety_buffer = random.randint(*CONFIG.generation.calm_safety_buffer)
            
        # 计算到达时刻
        arrival_dt = depart_dt + datetime.timedelta(minutes=physics_duration_min + safety_buffer)

        # 5. 创建 Trip 对象
        # 注意：这里需要确保 src/env/map.py 中的 Trip 类定义已经更新，
        # 将 expected_duration_min 替换为 latest_arrival_time (类型为 datetime)
        trip = Trip(
            trip_id=f"{agent_id}_t_{i}",
            origin_loc=origin,
            dest_loc=dest,
            depart_time=depart_dt,
            latest_arrival_time=arrival_dt,  # <--- ★★★ 关键修改：存入到达约束 ★★★
            distance_km=round(dist_km, 2)
        )
        trips.append(trip)
        current_loc = dest

    # 兜底 Trip
    if not trips:
        home = city_map.get_random_location("Home")
        # 虚拟行程：出发即到达
        dummy_time = datetime.datetime.combine(base_date, datetime.time(8, 0))
        trips.append(Trip(
            trip_id=f"{agent_id}_dummy",
            origin_loc=home,
            dest_loc=home,
            depart_time=dummy_time,
            latest_arrival_time=dummy_time + datetime.timedelta(minutes=10),
            distance_km=0
        ))

    return DailySchedule(
        agent_id=agent_id,
        trips=trips,
        initial_soc=round(random.uniform(CONFIG.generation.initial_soc_min, CONFIG.generation.initial_soc_max), 2)
    )

# ==========================================
# 4. 原型加载与管理
# ==========================================
def load_or_generate_archetypes(force_new: bool) -> List[AgentArchetype]:
    file_path = Path(CONFIG.paths.archetypes_file)
    
    # 1. 优先加载本地
    if file_path.exists() and not force_new:
        print(f"📂 加载本地原型库: {file_path}")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            # 校验数据是否符合 8 类标准
            if len(data) == 8:
                print("✅ 成功加载 8 组实验原型。")
                return [AgentArchetype(**item) for item in data]
            else:
                print(f"⚠️ 本地文件包含 {len(data)} 个原型，不符合 8 类实验要求，将重新生成。")
        except Exception as e:
            print(f"⚠️ 加载失败 ({e})，准备重新生成...")

    # 2. 调用 LLM 生成 (DeepSeek/Gemini)
    print("🧠 调用 LLM 生成新的实验原型...")
    llm = LLMFactory()
    archetypes = llm.generate_archetypes()
    
    # 3. 保存
    if archetypes:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, "w", encoding='utf-8') as f:
            data = [a.model_dump(mode='json') for a in archetypes]
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"💾 新原型已保存至 {file_path}")
    
    return archetypes

# ==========================================
# 5. 主程序 (含 7:3 分配逻辑)
# ==========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, help="Total vehicles across the eight archetypes")
    parser.add_argument("--output", type=Path, default=CASE_REGISTRY[CONFIG.paths.case_name]["agents_file"])
    parser.add_argument("--seed", type=int, default=CONFIG.generation.agents_seed)
    parser.add_argument("--force_new", action="store_true", help="Force regenerate archetypes from LLM")
    args = parser.parse_args()
    if args.count is not None and args.count < 1:
        parser.error("--count must be positive")

    random.seed(args.seed)
    
    print(f"🌍 加载地图数据...")
    city_map = CityMap(CONFIG.paths.net_file, CONFIG.paths.taz_file, CONFIG.paths.type_file)
    
    # 1. 获取原型 (8种)
    archetypes = load_or_generate_archetypes(args.force_new)
    if not archetypes or len(archetypes) != 8:
        print("❌ 错误：未能获取有效的 8 类原型。")
        return

    # ★★★ 分池逻辑 ★★★
    total = args.count if args.count is not None else len(archetypes) * CONFIG.generation.instances_per_archetype
    per_archetype, remainder = divmod(total, len(archetypes))
    agents_data = []
    base_date = CONFIG.simulation.base_date
    global_id_counter = 1
    for arch_idx, archetype in enumerate(archetypes):
        for instance_idx in range(per_archetype + (arch_idx < remainder)):
            agent_id = f"agent_{global_id_counter}_{archetype.role_type}_{archetype.price_trait}_{archetype.anxiety_trait}"
            
            # 2. 生成数值特征 (在原型基准上增加微小随机扰动，由 generate_numerical_traits 处理)
            p_val, a_val = generate_numerical_traits(archetype.price_trait, archetype.anxiety_trait)
            
            # 3. 构建 Profile
            profile = AgentProfile(
                agent_id=agent_id,
                name=f"{archetype.name_tag}_{instance_idx}", # 例如: The Worried Saver_0, The Worried Saver_1
                # 定性字段 (直接从 archetype 继承)
                role_type=archetype.role_type,
                price_trait=archetype.price_trait,
                anxiety_trait=archetype.anxiety_trait,
                # 描述与数值
                personality_traits=archetype.description,
                range_anxiety_level=a_val,
                price_sensitivity=p_val,
            )

        
            schedule = ground_schedule(agent_id, archetype, city_map, base_date)
            
            agent_json = {
                "id": agent_id,
                "type": "llm_generated",
                "profile": profile.model_dump(mode='json'),
                "schedule": schedule.model_dump(mode='json')
            }
            agents_data.append(agent_json)
            # 计数器自增
            global_id_counter += 1
    # 3. 写入文件
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding='utf-8') as f:
        json.dump(agents_data, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 生成完成！")
    print(f"   - 总数: {len(agents_data)}")
    print(f"   - 输出: {output_path}")

if __name__ == "__main__":
    main()
