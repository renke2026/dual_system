from dataclasses import dataclass

from config import CONFIG


def can_reach_station(soc: float, distance_km: float, driving_soc_per_km: float, reserve: float) -> bool:
    return 0 <= distance_km < float("inf") and (
        distance_km == 0 or soc + 1e-12 >= distance_km * driving_soc_per_km + reserve
    )


def refill_target_soc(top, arrival, reference, drawdown_gain, minimum_added_soc=0.0):
    """Respond to the depth of discharge while leaving route safety to the caller."""
    target = top + drawdown_gain * (reference - arrival)
    if minimum_added_soc > 0.0:
        target = max(target, arrival + minimum_added_soc)
    return min(1.0, target)


@dataclass
class DailyChargingBill:
    bought_kwh: float = 0.0
    bought_cny: float = 0.0
    sold_kwh: float = 0.0
    sold_cny: float = 0.0


class ChargeableVehicle:
    """
    物理世界中的车辆替身。
    负责存储当前的物理状态（SoC、容量、功率限制）。
    """
    def __init__(self, 
                 vehicle_id: str, 
                 soc: float, 
                 capacity_kwh: float, 
                 role: str = "Unknown", # ★ 新增参数
                 max_charge_power_kw: float = 120.0, *, background: bool = False,
                 max_slow_power_kw: float = CONFIG.vehicle.max_slow_power_kw,
                 destination_charging: list[str] | None = None):
        """
        :param vehicle_id: Agent ID
        :param soc: 当前荷电状态 (0.0 - 1.0)
        :param capacity_kwh: 电池总容量
        :param max_charge_power_kw: 车辆支持的最大充电功率 (Tesla Model Y 约为 250kW)
        """
        self.id = vehicle_id
        self.soc = soc
        self.capacity = capacity_kwh
        self.max_charge_power_kw = max_charge_power_kw
        self.max_slow_power_kw = max_slow_power_kw
        self.destination_charging = frozenset(destination_charging or ())
        self.requested_charge_soc: float | None = None
        self.expected_disconnect_at = None
        self.destination_charge_plan = None
        self.declined_destination_charge = None
        self.last_charging_power_kw = 0.0 # 新增：记录瞬时功率
        self.role = role
        self.background = background
        # 物理状态: 
        # "Waiting" (排队中), 
        # "Charging" (充电中), 
        # "Done" (已充满), 
        # "Discharging" (V2G放电中 - 预留)
        self.status = "Waiting" 
        # ★ 新增：记录这次充电累计的真实花费
        self.incurred_cost = 0.0
        # ★ 新增：记录这次充电累计充入的电量 (用于计算平均功率)
        self.added_energy_kwh = 0.0
        self.start_billing_day()
        # ★ [阶段1 埋点] 微观充电事件字段：进站 SoC / 充电开始时刻 / 选站 ID
        self.entry_soc = None
        self.charge_start_time = None
        self.entry_station_id = None
        self.charging_arrival_time = None
        self.first_power_time = None
        self.active_charge_minutes = 0
        self.charge_started_before_window = False

    @property
    def driving_soc_per_km(self) -> float:
        return CONFIG.vehicle.driving_kwh_per_100km / (100.0 * self.capacity)

    def consume_driving_distance(self, distance_m: float) -> tuple[float, bool]:
        """Return battery energy used and whether the distance exceeded available energy."""
        demand_kwh = distance_m * CONFIG.vehicle.driving_kwh_per_100km / 100_000.0
        available_kwh = self.soc * self.capacity
        used_kwh = min(demand_kwh, available_kwh)
        self.soc = (available_kwh - used_kwh) / self.capacity
        return used_kwh, demand_kwh > available_kwh + 1e-9

    def start_billing_day(self):
        # A connection may cross midnight or finish after this observation window.
        self.daily_bill = DailyChargingBill()

    def record_grid_transfer(self, kwh: float, price_cny_per_kwh: float):
        amount = kwh * price_cny_per_kwh
        self.added_energy_kwh += kwh
        self.incurred_cost += amount
        if kwh >= 0:
            self.daily_bill.bought_kwh += kwh
            self.daily_bill.bought_cny += amount
        else:
            self.daily_bill.sold_kwh -= kwh
            self.daily_bill.sold_cny -= amount

    def reset_charging_session(self):
        """每次开始新充电前重置计数器"""
        self.incurred_cost = 0.0
        self.added_energy_kwh = 0.0
        # 进站字段在 on_arrive_at_charging_station 里重新赋值，这里只清空兜底
        self.entry_soc = None
        self.charge_start_time = None
        self.entry_station_id = None
        self.charging_arrival_time = None
        self.first_power_time = None
        self.active_charge_minutes = 0
        self.destination_charge_plan = None
        self.charge_started_before_window = False

    def begin_charging_session(self, station_id, current_time, *, started_before_window=False):
        self.reset_charging_session()
        self.charge_started_before_window = started_before_window
        self.charging_arrival_time = current_time
        self.entry_soc = self.soc
        self.entry_station_id = station_id
        if self.status == "Charging":
            self.charge_start_time = current_time

    def reset_physical_state(self, initial_soc: float):
        self.soc = initial_soc
        self.status = "Waiting"
        self.requested_charge_soc = None
        self.expected_disconnect_at = None
        self.declined_destination_charge = None
        self.last_charging_power_kw = 0.0
        self.reset_charging_session()
        
    def __repr__(self):
        return f"<Veh {self.id} SoC:{self.soc:.2f} Status:{self.status}>"
    


