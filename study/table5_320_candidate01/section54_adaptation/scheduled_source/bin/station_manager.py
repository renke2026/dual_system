# station_manager.py
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple
from bin.station_lib import FCS, SCS, BaseStation

class CSManager:
    def __init__(self, fcs_file: str = "case/12nodes.fcs.xml", scs_file: str = "case/12nodes.scs.xml"):
        self.stations: Dict[str, BaseStation] = {}
        
        print("🔌 正在加载充电站数据...")
        # 1. 加载快充站
        self._load_stations_from_xml(fcs_file, station_type="FCS")
        # 2. 加载慢充站
        self._load_stations_from_xml(scs_file, station_type="SCS")
        
        print(f"✅ 充电站加载完成，共 {len(self.stations)} 个站点。")

    def _load_stations_from_xml(self, filename: str, station_type: str):
        """
        通用解析器：解析 .fcs.xml 或 .scs.xml
        """
        try:
            tree = ET.parse(filename)
            root = tree.getroot()
            
            # 标签名可能是 "fcs" 或 "scs"
            tag_name = station_type.lower()
            
            for elem in root.findall(tag_name):
                # 1. 提取基本属性
                s_id = elem.get('name')   # V2Sim 里 name 是 ID
                edge_id = elem.get('edge') # 所在道路
                slots = int(elem.get('slots', 10))
                
                # 2. 提取分时电价表 <pbuy>
                price_table = self._parse_price_table(elem.find('pbuy'))
                
                # 3. 创建对象
                if station_type == "FCS":
                    station = FCS(s_id, edge_id, slots, price_table)
                else:
                    station = SCS(s_id, edge_id, slots, price_table)
                
                self.stations[s_id] = station
                
        except FileNotFoundError:
            print(f"❌ 警告: 找不到文件 {filename}，跳过加载。")
        except Exception as e:
            print(f"❌ 解析错误 {filename}: {e}")

    def _parse_price_table(self, pbuy_elem) -> List[Tuple[int, float]]:
        """
        解析 <pbuy><item btime="0" price="1.0" />...</pbuy>
        返回: [(0, 1.0), (3600, 1.2)...]
        """
        table = []
        if pbuy_elem is None:
            return [(0, 1.0)] # 默认值
        
        for item in pbuy_elem.findall('item'):
            time = int(item.get('btime'))
            price = float(item.get('price'))
            table.append((time, price))
            
        # 确保按时间排序
        table.sort(key=lambda x: x[0])
        return table

    def get_station(self, station_id: str):
        return self.stations.get(station_id)

    def update_all(self, dt_minutes: int):
        """环境推演：更新所有站点的物理状态"""
        for station in self.stations.values():
            station.update(dt_minutes)

    def get_observation_data(self, current_time) -> List[dict]:
        """
        生成给 Agent 看的 Schema 数据
        这里对接你的 schema.py 中的 ChargingStationInfo
        """
        infos = []
        # 如果是长期仿真，这里可以传入绝对秒数
        seconds_from_midnight = current_time.hour * 3600 + current_time.minute * 60
        
        # 为了防止 Agent 看到太多信息，我们只返回附近的或者所有的
        # 这里返回所有，供 Planner 筛选
        for s in self.stations.values():
            # 获取当前时刻的电价
            current_price = s.get_price(seconds_from_midnight)
            
            # 简单的排队时间估算
            wait_min = (s.get_wait_count() / s.capacity) * 30 
            
            infos.append({
                "station_id": s.id,
                "distance_km": 0.0, # 暂时填0，后续结合 SUMO 算真实距离
                "price_per_kwh": current_price,
                "queue_length": s.get_wait_count(),
                "estimated_wait_time_min": int(wait_min)
            })
        return infos
    
# --- 测试代码 ---
if __name__ == "__main__":
    # 确保当前目录下有 xml 文件
    manager = CSManager()
    
    # 测试获取一个站点
    station_id = "CS1" # 这是 fcs.xml 里的一个站点
    s = manager.get_station(station_id)
    
    if s:
        print(f"📍 站点: {s.id}")
        print(f"   位置: {s.edge_id}")
        print(f"   桩数: {s.capacity}")
        print(f"   当前电价(0点): {s.get_price(0)}")
        print(f"   当前电价(12点): {s.get_price(12*3600)}")
    else:
        print(f"未找到站点 {station_id}")