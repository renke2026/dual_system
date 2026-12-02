from src.env.traci_backend import traci, active_vehicle_ids, pending_vehicle_ids
import math
import os
from pathlib import Path
from random import Random
from xml.etree import ElementTree
from config import CONFIG

from runtime_support import prepare_sumo, native_path, sumo_binary
prepare_sumo()

class SumoManager:
    def __init__(self, net_file: str, gui: bool = None, *, observation_dir: Path | None = None,
                 track_distance: bool = False):
        # gui 未显式传入时, 回退到 config 的默认值
        if gui is None:
            gui = CONFIG.simulation.sumo_gui
        abs_net_file = native_path(os.path.abspath(net_file))
        max_end_time = CONFIG.simulation.sumo_max_end_time
        # 定义日志文件路径 (放在当前目录下)
        log_path = observation_dir / "sumo.log" if observation_dir else Path(CONFIG.paths.sumo_log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = native_path(log_path.absolute())
        start_time_seconds = 0
        self.sumo_cmd = [
            sumo_binary(gui),
            "-n", abs_net_file,
            "--step-length", str(CONFIG.simulation.sumo_step_length), # 1秒一步
            "--threads", str(CONFIG.simulation.sumo_threads),
            "--begin", str(start_time_seconds),
            "--no-step-log", "true",
            "--waiting-time-memory", str(CONFIG.simulation.sumo_waiting_time_memory), # 防止死锁
            "--start", "true", # 自动开始，不需要点 Play
            "--quit-on-end", "false",
            "--log", log_file,
            "--message-log", log_file,
            "--error-log", log_file,
            "--end", str(max_end_time) # ★ 强制 SUMO 待命
        ]
        #  # 打印一下即将执行的命令，方便调试
        # print(f"DEBUG: 即将执行命令 -> {' '.join(self.sumo_cmd)}")
        self.started = False
        self._arrivals_subscribed = False
        self.observation_dir = observation_dir
        self.day = 1
        self.track_distance = track_distance
        self._odometer_m = {}
        self._retained_arrivals = frozenset()
        self.collision_removals = frozenset()
        self._deferred_departures = {}
        self._route_cache = {}
        self._route_cost_cache = {}
        self._background_vehicles = set()
        self._traffic_routes = {}
        self._traffic_route_interval = None
        self._route_serial = 0
        self.scheduled_legs = 0
        self._submitted_vehicles = set()

    def _run_args(self):
        args = self.sumo_cmd + ["--seed", str(CONFIG.generation.agents_seed)]
        if getattr(self, "track_distance", False):
            # One native step of retention makes the terminal odometer available.
            args += ["--keep-after-arrival", str(CONFIG.simulation.sumo_step_length),
                     "--time-to-teleport", "-1", "--collision.action", "remove"]
        if CONFIG.simulation.sumo_background_routing == "adaptive":
            interval = CONFIG.simulation.step_minutes * 60
            # Keep SUMO's native three-minute smoothing window while updating
            # travel-time weights at the controller's observation interval.
            args += ["--device.rerouting.adaptation-interval", str(interval),
                     "--device.rerouting.adaptation-steps", str(max(1, math.ceil(180 / interval)))]
        if self.observation_dir is None:
            return args

        self.observation_dir.mkdir(parents=True, exist_ok=True)
        day_tag = f"day_{self.day:02d}"
        definition = self.observation_dir / f"observations_{day_tag}.add.xml"
        root = ElementTree.Element("additional")
        ElementTree.SubElement(root, "edgeData", id="traffic", period="900", file=f"edge_data_{day_tag}.xml")
        ElementTree.ElementTree(root).write(definition, encoding="utf-8", xml_declaration=True)
        return args + [
            "--additional-files", native_path(definition),
            "--tripinfo-output", native_path(self.observation_dir / f"tripinfo_{day_tag}.xml"),
            "--tripinfo-output.write-unfinished", "true",
            "--tripinfo-output.write-undeparted", "true",
            "--statistic-output", native_path(self.observation_dir / f"statistics_{day_tag}.xml"),
        ]

    def close(self):
        traci.close()

    def step(self):
        traci.simulationStep()
        if self.track_distance:
            arrivals = self.get_arrived_vehicles()
            self._retained_arrivals = frozenset(arrivals)
            # SUMO reports collision removals among arrived IDs when collision.action=remove.
            self.collision_removals = (self._retained_arrivals.intersection(traci.simulation.getCollidingVehiclesIDList())
                                       if arrivals else frozenset())
            self._submitted_vehicles.difference_update(arrivals)
            for vehicle_id, edges in self._deferred_departures.items():
                self._insert_trip(vehicle_id, edges)
            self._deferred_departures.clear()
            return tuple(vehicle_id for vehicle_id in arrivals if vehicle_id not in self.collision_removals)

    def distance_since_checkpoint(self, vehicle_id: str, *, arrived: bool = False) -> float:
        total_m = traci.vehicle.getDistance(vehicle_id)
        if not math.isfinite(total_m) or total_m < 0:
            raise RuntimeError(f"SUMO odometer unavailable for {vehicle_id}: {total_m}")
        previous_m = self._odometer_m.get(vehicle_id, 0.0)
        if arrived:
            self._odometer_m.pop(vehicle_id, None)
        else:
            self._odometer_m[vehicle_id] = total_m
        return max(0.0, total_m - previous_m)

    def pending_trip_ids(self):
        pending = pending_vehicle_ids()
        return pending | self._deferred_departures.keys() if self.track_distance else pending

    def active_ids(self):
        return active_vehicle_ids()

    def vehicle_edge(self, vehicle_id):
        return traci.vehicle.getRoadID(vehicle_id)

    def edge_progress_m(self, vehicle_id):
        return traci.vehicle.getLanePosition(vehicle_id)

    def vehicle_position(self, vehicle_id):
        return traci.vehicle.getPosition(vehicle_id)

    def vehicle_speed(self, vehicle_id):
        return traci.vehicle.getSpeed(vehicle_id)

    def edge_mean_speed(self, edge_id):
        return traci.edge.getLastStepMeanSpeed(edge_id)

    def vehicle_delay_seconds(self, vehicle_id):
        return traci.vehicle.getTimeLoss(vehicle_id)

    def use_adaptive_background_routes(self, vehicle_ids):
        self._background_vehicles = set(vehicle_ids)

    def _find_anchored_route(self, origin, destination, **options):
        anchor = CONFIG.vehicle.length_m
        return traci.simulation.findRoute(
            origin, destination, vType="type_EV", departPos=anchor, arrivalPos=anchor, **options)

    def _road_route(self, origin: str, destination: str):
        key = (origin, destination)
        if key not in self._route_cache:
            # An activity location is anchored at the start of its directed edge.
            # The front bumper is one vehicle length in from both the entry and the exit.
            self._route_cache[key] = self._find_anchored_route(origin, destination)
        return self._route_cache[key]

    def _road_cost(self, origin, destination):
        if origin == destination:
            return 0.0, 0.0
        key = (origin, destination)
        if key not in self._route_cost_cache:
            stage = self._road_route(origin, destination)
            self._route_cost_cache[key] = (stage.length / 1000, stage.travelTime) if stage.edges else (math.inf, math.inf)
        return self._route_cost_cache[key]

    def route_length_km(self, origin: str, destination: str) -> float:
        return self._road_cost(origin, destination)[0]

    def route_time_seconds(self, origin: str, destination: str) -> float:
        return self._road_cost(origin, destination)[1]

    def _departure_edges(self, vehicle_id, origin, destination):
        if vehicle_id not in self._background_vehicles:
            return self._road_route(origin, destination).edges
        interval = int(traci.simulation.getTime() // (CONFIG.simulation.step_minutes * 60))
        if interval != self._traffic_route_interval:
            self._traffic_routes.clear()
            self._traffic_route_interval = interval
        key = (origin, destination)
        if key not in self._traffic_routes:
            stage = self._find_anchored_route(origin, destination, routingMode=traci.constants.ROUTING_MODE_AGGREGATED)
            self._traffic_routes[key] = stage.edges
        return self._traffic_routes[key]

    def remaining_distance_km(self, vehicle_id: str, destination: str, *, at_edge_end: bool = False) -> float:
        end_position = traci.lane.getLength(f"{destination}_0") if at_edge_end else CONFIG.vehicle.length_m
        distance_m = traci.vehicle.getDrivingDistance(vehicle_id, destination, end_position)
        return distance_m / 1000.0 if math.isfinite(distance_m) and distance_m >= 0 else math.inf

    def route_from_vehicle(self, vehicle_id, destination):
        """Compute the route used for both charger screening and execution from the front bumper."""
        try:
            origin = traci.vehicle.getRoadID(vehicle_id)
            if not origin or origin.startswith(":"):
                return None
            position = traci.vehicle.getLanePosition(vehicle_id)
            if origin == destination and position > CONFIG.vehicle.length_m:
                return None
            stage = traci.simulation.findRoute(
                origin, destination, vType="type_EV", departPos=position, arrivalPos=CONFIG.vehicle.length_m,
            )
            return stage if stage.edges and 0 <= stage.length < math.inf else None
        except traci.exceptions.TraCIException:
            return None

    def _insert_trip(self, vehicle_id: str, edges):
        self._route_serial += 1
        route_id = f"trip_{self._route_serial}"
        traci.route.add(route_id, edges)
        anchor = str(CONFIG.vehicle.length_m)
        traci.vehicle.add(vehicle_id, route_id, typeID="type_EV", departLane="best",
                          departPos=anchor, arrivalPos=anchor, departSpeed="0")
        # Sample each driver's factor from SUMO's passenger-car default distribution.
        rng = Random(f"sumo-driver:{CONFIG.generation.agents_seed}:{vehicle_id}")
        speed_factor = rng.gauss(1.0, 0.1)
        while not 0.2 <= speed_factor <= 2.0:
            speed_factor = rng.gauss(1.0, 0.1)
        traci.vehicle.setSpeedFactor(vehicle_id, speed_factor)
        traci.vehicle.setColor(vehicle_id, (255, 215, 0) if "NPC" in vehicle_id else (0, 255, 127))
        self._odometer_m.pop(vehicle_id, None)
        self.scheduled_legs += 1

    def _add_measured_trip(self, vehicle_id: str, origin: str, destination: str) -> bool:
        if not origin or not destination or origin == destination:
            return False
        if vehicle_id in self._submitted_vehicles:
            return self.change_target(vehicle_id, destination)
        try:
            edges = self._departure_edges(vehicle_id, origin, destination)
            if not edges:
                return False
            if vehicle_id in self._retained_arrivals:
                self._deferred_departures[vehicle_id] = edges
            else:
                self._insert_trip(vehicle_id, edges)
        except traci.exceptions.TraCIException as error:
            print(f"SUMO rejected trip {vehicle_id} {origin} -> {destination}: {error}")
            return False
        self._submitted_vehicles.add(vehicle_id)
        return True

    def add_vehicle_to_sumo(self, veh_id: str, start_edge: str, dest_edge: str):
        """
        让车在 SUMO 里重生/出生 (增强容错版)
        """
        # ★★★ 新增：空值防御 ★★★
        if self.track_distance:
            return self._add_measured_trip(veh_id, start_edge, dest_edge)
        if not start_edge or not dest_edge:
            # print(f"⚠️ [SUMO] 拒绝非法路径请求: '{start_edge}' -> '{dest_edge}'")
            return False
        # 1. 基础检查：如果起点终点相同，直接视为成功
        if start_edge == dest_edge:
            return True

        # 2. 生成唯一的 Route ID (增加随机数防止 ID 冲突)
        import random
        route_id = f"route_{veh_id}_{int(traci.simulation.getTime())}_{random.randint(1000,9999)}"
        
        try:
            # 3. 尝试寻找路径
            stage = traci.simulation.findRoute(start_edge, dest_edge)
            if not stage.edges:
                print(f"❌ SUMO 寻路失败: {start_edge} -> {dest_edge} (可能路网不通)")
                return False
            
            # ==========================================
            # ★★★ 核心修复：全状态查重 ★★★
            # ==========================================
            # 1. 正在跑的车
            running_list = traci.vehicle.getIDList()
            # 2. 正在排队进路网的车 (Insertion Backlog)
            pending_list = traci.simulation.getPendingVehicles()
            # 3. 已经加载但还没触发的车 (Loaded)
            loaded_list = traci.simulation.getLoadedIDList()
            
            # 只要车在任何一个列表里，都算“已存在”
            vehicle_exists = (veh_id in running_list) or (veh_id in pending_list) or (veh_id in loaded_list)

            if vehicle_exists:
                # --- 分支 A: 车已存在 (更新或重生) ---
                try:
                    curr_edge = traci.vehicle.getRoadID(veh_id)
                    
                    # ★★★ 核心修复：拦截空字符串 (Pending车辆) ★★★
                    # 如果 getRoadID 返回空，说明车还在排队，无法直接 setRoute。
                    # 必须抛出异常，强制进入下方的 except 块进行重生。
                    if not curr_edge or curr_edge.startswith(":"):
                        raise traci.exceptions.TraCIException("Vehicle is Pending or in Junction")

                    if curr_edge == dest_edge:
                        # print(f"✅ [SUMO] 车辆 {veh_id} 已经在目的地 {dest_edge}，跳过路由。")
                        return True
                    
                    # 重新寻路
                    stage = traci.simulation.findRoute(curr_edge, dest_edge)
                    if stage.edges:
                        traci.vehicle.setRoute(veh_id, stage.edges)
                        return True
                    else:
                        # 路不通，尝试强制瞬移（重生）
                        raise traci.exceptions.TraCIException("Route not found")
                    
                except traci.exceptions.TraCIException:
                    # 如果更新失败（比如卡在死路），则执行强制重生
                    try:
                        traci.vehicle.remove(veh_id)
                        traci.route.add(route_id, stage.edges)
                        traci.vehicle.add(
                            veh_id, 
                            route_id, 
                            typeID="type_EV", 
                            departPos="free", 
                            departSpeed="0" # 停车起步，防止追尾
                        )
                        # print(f"♻️ [SUMO] 车辆 {veh_id} 路由卡死，已强制重生: {start_edge} -> {dest_edge}")
                        # 设置颜色
                        if "NPC" in veh_id:
                            traci.vehicle.setColor(veh_id, (255, 215, 0))
                        else:
                            traci.vehicle.setColor(veh_id, (0, 255, 127))
                        return True
                    except Exception as e:
                        print(f"❌ [SUMO] 强制重生失败: {e}")
                        return False

            else:
                # --- 分支 B: 车不在路网上 ---
                # 尝试添加
                try:
                    stage = traci.simulation.findRoute(start_edge, dest_edge)
                    if not stage.edges: return False
                    
                    traci.route.add(route_id, stage.edges)
                    
                    # ★★★ 确保这里引用的是刚才定义的 "type_EV" ★★★
                    traci.vehicle.add(
                        veh_id, 
                        route_id, 
                        typeID="type_EV", # 必须与 start() 中定义的字符串完全一致
                        departPos="free", 
                        departSpeed=0
                    )
                    
                    # 设置颜色 (保持不变)
                    if "NPC" in veh_id:
                        traci.vehicle.setColor(veh_id, (255, 215, 0)) # 金色 NPC
                    else:
                        traci.vehicle.setColor(veh_id, (0, 255, 127)) # 春绿色 Agent
                        print(f"🚗 [SUMO] 车辆 {veh_id} 上路: {start_edge} -> {dest_edge}")
                    
                    return True
                except traci.exceptions.TraCIException as e:
                    # 只有当 vehicle.add 真的失败时（例如 ID 在 backlog 中但还没上路），才捕获异常
                    # 这种情况 SUMO 依然会报错，但这是无法避免的底层机制
                    print(f"⚠️ [SUMO] 添加车辆异常: {e}") 
                    return False
                        
        except Exception as e:
            print(f"❌ SUMO Add Error: {e}")
            return False

    def remove_vehicle_from_sumo(self, veh_id: str, *, stranded=False):
        """
        让车从 SUMO 里消失 (进入充电站)
        """
        if self.track_distance:
            self._odometer_m.pop(veh_id, None)
            self._submitted_vehicles.discard(veh_id)
            if self._deferred_departures.pop(veh_id, None) is not None:
                return
        try:
            # REMOVE_PARKING 表示这辆车是去停车了，不是跑完了
            # 这对 SUMO 的统计有帮助
            reason = traci.constants.REMOVE_VAPORIZED if stranded else traci.constants.REMOVE_PARKING
            traci.vehicle.remove(veh_id, reason=reason)
            # print(f"👻 [SUMO] 车辆 {veh_id} 消失 (进入虚拟空间)")
        except Exception as e:
            print(f"❌ SUMO Remove Error: {e}")

    def change_target(self, veh_id: str, new_dest_edge: str, *, route=None):
        """
        [增强版] 中途修改目的地
        """
        try:
            # 1. 检查车辆是否存在于【运行列表】中
            # 如果车在 Pending 列表里，getRoadID 会返回 ''，导致后续报错
            if veh_id not in active_vehicle_ids():
                return False
            
            # 2. 获取当前位置
            curr_edge = traci.vehicle.getRoadID(veh_id)
            
            # ★★★ 核心修复：拦截空字符串和内部路段 ★★★
            # 如果是空字符串 (Pending) 或 内部路段 (Intersection)，严禁调用 findRoute
            if not curr_edge or curr_edge.startswith(":"):
                # print(f"⚠️ [SUMO] 车辆 {veh_id} 位置无效 ({curr_edge})，无法改道。")
                return False 
            
            if self.track_distance:
                stage = route if route is not None else self.route_from_vehicle(veh_id, new_dest_edge)
                if stage is None or stage.edges[0] != curr_edge or stage.edges[-1] != new_dest_edge:
                    return False
                traci.vehicle.setRoute(veh_id, stage.edges)
                return True
            if curr_edge == new_dest_edge:
                return True

            # 3. 强力寻路
            # 只有当 curr_edge 有效时，这里才不会报错
            stage = traci.simulation.findRoute(curr_edge, new_dest_edge)
            
            if stage.edges:
                try:
                    traci.vehicle.setRoute(veh_id, stage.edges)
                    return True
                except traci.exceptions.TraCIException as e:
                    print(f"❌ SUMO setRoute 物理拒绝: {e}")
                    return False
            else:
                # print(f"❌ 路网拓扑不可达: {curr_edge} -> {new_dest_edge}")
                return False
                
        except Exception as e:
            print(f"❌ change_target 异常: {e}")
            return False

    def get_arrived_vehicles(self):
        """获取这一帧到达终点的车辆 ID 列表"""
        if self._arrivals_subscribed:
            results = traci.simulation.getSubscriptionResults()
            variable = traci.constants.VAR_ARRIVED_VEHICLES_IDS
            if results is not None and variable in results:
                return tuple(results[variable])
        return traci.simulation.getArrivedIDList()

    def _subscribe_arrivals(self):
        """Receive last-step arrivals with simulationStep, without another RPC.

        Keep every one-second step and its callback order. libsumo already reads
        this value in process, so subscriptions are enabled by default only for
        TraCI. Reloading SUMO clears subscriptions and must register them again.
        """
        self._arrivals_subscribed = False
        default = '1' if os.environ.get('DUALSYS_SUMO_BACKEND', 'traci') == 'traci' else '0'
        enabled = (os.environ.get('DUALSYS_OPTIMIZE', '1') != '0'
                   and os.environ.get('DUALSYS_ARRIVAL_SUBSCRIPTION', default) == '1')
        if enabled:
            existing = traci.simulation.getSubscriptionResults() or {}
            variables = list(existing)
            variable = traci.constants.VAR_ARRIVED_VEHICLES_IDS
            if variable not in variables:
                variables.append(variable)
            traci.simulation.subscribe(variables)
            self._arrivals_subscribed = True
    
    def get_active_vehicles(self):
        return traci.vehicle.getIDList()
    def reload(self):
        """重载路网，将时间重置为 0，且重置 SUMO 内部 RNG"""
        # 注意：traci.load 接受的是命令行参数列表（去掉可执行文件本身）
        # self.sumo_cmd[1:] 去掉了 'sumo-gui'
        try:
            self.day += 1
            traci.load(self._run_args()[1:])
            if getattr(self, "track_distance", False):
                self._odometer_m.clear()
                self._retained_arrivals = frozenset()
                self.collision_removals = frozenset()
                self._deferred_departures.clear()
                self._route_cache.clear()
                self._route_cost_cache.clear()
                self._traffic_routes.clear()
                self._traffic_route_interval = None
                self._submitted_vehicles.clear()
                self.scheduled_legs = 0
            print("✅ SUMO 仿真环境已重置为 T=0")
            
            # ★★★ 关键：重定义车辆类型 ★★★
            # 因为重载后，之前定义的 type_EV 会丢失，必须重新注册
            # 这里由于逻辑封装问题，建议把 define_vehicle_type 抽离出来
            self._define_vehicle_type()
            self._subscribe_arrivals() 
        except Exception as e:
            if self.observation_dir is not None:
                raise
            print(f"❌ SUMO 重载失败: {e}")

    # 将原 start 方法里的车型定义逻辑抽离出来
    def _define_vehicle_type(self):
        try:
            traci.vehicletype.copy("DEFAULT_VEHTYPE", "type_EV")
            traci.vehicletype.setLength("type_EV", CONFIG.vehicle.length_m)
            traci.vehicletype.setWidth("type_EV", CONFIG.vehicle.width_m)
            traci.vehicletype.setMinGap("type_EV", CONFIG.vehicle.min_gap_m)
            traci.vehicletype.setShapeClass("type_EV", "passenger")
            traci.vehicletype.setColor("type_EV", (0, 255, 0))
            if self.track_distance:
                traci.vehicletype.setSpeedDeviation("type_EV", 0.0)
        except:
            pass
            
    def start(self):
        if not self.started:
            traci.start(self._run_args())
            self.started = True
            self._define_vehicle_type()
            self._subscribe_arrivals() # 调用抽离的方法
