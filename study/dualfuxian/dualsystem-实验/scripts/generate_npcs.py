import sys
import os
import json
import random
import argparse
from pathlib import Path

# 1. 环境路径配置
current_file = Path(__file__).resolve()
project_root = current_file.parent.parent
sys.path.insert(0, str(project_root))
from config import CASE_REGISTRY, CONFIG

from src.env.map import CityMap

def get_random_time_str(start_hour, end_hour, start_min=0, end_min=59):
    """生成 HH:MM 格式的随机时间"""
    start_total = start_hour * 60 + start_min
    end_total = end_hour * 60 + end_min
    
    random_total = random.randint(start_total, end_total)
    
    h = random_total // 60
    m = random_total % 60
    return f"{h:02d}:{m:02d}"

def main():
    parser = argparse.ArgumentParser(description="生成实验对照 NPC")
    parser.add_argument("--count", type=int, default=CONFIG.generation.npcs_count)
    parser.add_argument("--seed", type=int, default=CONFIG.generation.npcs_seed)
    parser.add_argument("--output", type=str, default=str(CASE_REGISTRY[CONFIG.paths.case_name]["npcs_file"]))
    parser.add_argument("--electric-count", type=int, help="Exact EV count for this scenario")
    args = parser.parse_args()
    electric_count = args.count if args.electric_count is None else args.electric_count
    if not 0 <= electric_count <= args.count:
        parser.error("Expected 0 <= electric-count <= count")
    ev_indices = set(random.Random(args.seed).sample(range(args.count), electric_count))

    random.seed(args.seed)
    
    # 加载地图
    print(f"🌍 Loading Map via CityMap...")
    city_map = CityMap(CONFIG.paths.net_file, CONFIG.paths.taz_file, CONFIG.paths.type_file)
    net = city_map.net # 直接获取 sumolib 的 net 对象

    print(f"🤖 正在生成 {args.count} 个 NPC (启用核武器级路径校验)...")
    npcs_data = []
    failed_count = 0
    
    for i in range(args.count):
        # 1. 属性分配
        role = "COMMUTER" if random.random() < CONFIG.generation.npc_commuter_ratio else "GIG_WORKER"
        strategy = "CHEAPEST" if random.random() < CONFIG.generation.npc_cheapest_ratio else "NEAREST"
        init_soc = round(random.uniform(CONFIG.generation.npc_soc_min, CONFIG.generation.npc_soc_max), 2)
        
        # 2. 选点与连通性校验 (最多尝试 50 次)
        valid_pair_found = False
        home_loc = None
        work_loc = None
        
        for _ in range(CONFIG.generation.npc_path_check_attempts):
            # A. 选点 (使用 map.py 的逻辑保证语义正确)
            home_loc = city_map.get_random_location("Home")
            
            if role == "COMMUTER":
                work_loc = city_map.get_random_location("Work")
                if work_loc.edge_id == home_loc.edge_id: continue
            else:
                # Gig Worker 随机选一个非 Home 点校验连通性
                work_loc = city_map.get_random_location("Work") 

            # C. ★★★ 核武器级校验：直接问底层 net，不接受估算 ★★★
            try:
                edge_from = net.getEdge(home_loc.edge_id)
                edge_to = net.getEdge(work_loc.edge_id)
                
                # 关键 1: vClass="passenger" (必须是私家车能走的)
                path, cost = net.getShortestPath(edge_from, edge_to, vClass="passenger")
                
                # 关键 2: 严格判断 path 是否存在
                # sumolib 如果找不到路，cost 会是 None 或者 path 是 None
                if path is None:
                    continue # 没路，重选
                
                # 关键 3: 双向校验 (防止回不去)
                path_back, cost_back = net.getShortestPath(edge_to, edge_from, vClass="passenger")
                if path_back is None:
                    continue

                # 通过所有考验
                valid_pair_found = True
                break
                
            except Exception:
                # 只要底层报错，就视为不通，绝对不回退到直线距离
                continue

        if not valid_pair_found:
            failed_count += 1
            # print(f"⚠️ 放弃生成 NPC_{i} (孤岛节点)")
            continue

        # ==========================================
        # ★★★ 修改：生成个性化时间表 ★★★
        # ==========================================
        first_trip_time = "08:00" # 默认值
        return_trip_time = None   # 默认值
        
        if role == "COMMUTER":
            # 通勤者：上班时间 07:00 - 09:00
            first_trip_time = get_random_time_str(*CONFIG.generation.npc_commuter_first_depart, 0, 59) # 7:00-8:59
            # 通勤者：下班时间 16:30 - 18:30
            return_trip_time = get_random_time_str(*CONFIG.generation.npc_commuter_return)
        else:
            # 网约车：早班出发 06:00 - 07:00
            first_trip_time = get_random_time_str(*CONFIG.generation.npc_gig_first_depart, 0, 59) # 6:00-6:59
            # 网约车没有固定下班时间，由 max_trips 或 22:00 强制收车控制
            return_trip_time = None

        # 3. 组装数据
        max_daily_trips = CONFIG.npc.max_daily_trips_default
        work_edge_id = None

        if role == "COMMUTER":
            work_edge_id = work_loc.edge_id
        else:
            max_daily_trips = random.randint(*CONFIG.generation.npc_gig_max_trips)
            work_edge_id = work_loc.edge_id

        npc_json = {
            "id": f"NPC_{i}_{role}",
            "is_electric": i in ev_indices,
            "role_type": role,
            "strategy": strategy,
            "initial_soc": init_soc,
            "initial_edge_id": home_loc.edge_id,
            "work_edge_id": work_edge_id,       
            "max_daily_trips": max_daily_trips,
            # ★★★ 写入新字段 ★★★
            "first_trip_time": first_trip_time,   # e.g. "07:43"
            "return_trip_time": return_trip_time, # e.g. "17:15" or null
            "consumption_rate": round(random.uniform(*CONFIG.generation.npc_consumption_rate), 4),
            "seed": random.randint(0, 1000000),
            "capacity": CONFIG.npc.capacity_kwh
        }
        npcs_data.append(npc_json)

    # ==========================================
    # 写入文件
    # ==========================================
    print(f"\n📊 最终报告: 成功生成 {len(npcs_data)} / 放弃 {failed_count}")
    
    if failed_count:
        raise ValueError(f"Generated only {len(npcs_data)} of {args.count} NPCs. Output was not written.")
    output_path = Path(project_root) / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding='utf-8') as f:
        json.dump(npcs_data, f, indent=2, ensure_ascii=False)
    print(f"✅ NPC 配置文件已保存: {output_path}")

if __name__ == "__main__":
    main()
