# src/agent/baselines.py
"""
[Baseline B] 传统行为模型 (Conventional Behavioral Baseline)

基于效用公式 (时间成本 + 电费成本 + 距离) 的 Multinomial Logit (MNL) 离散选择模型，
作为完全非 LLM 的传统基准，用于回应审稿人 R2-1 (LLM 是否必要)。

效用: U_i = -β_time·时间_i - β_price·价格_i - β_distance·距离_i
  时间_i = 排队等待(min) + 行驶时间(distance / avg_speed * 60)
选站概率: P_i = softmax(U_i / temperature)，按概率采样一个站点。
"""
import math
import random


class MNLStationSelector:
    """MNL 离散选择选站器：对候选站点 softmax(效用) 采样，返回一个 station_id。"""

    def __init__(self, seed=None):
        # 每个 Agent 一个独立 Random 实例，seed 确定性派生保证实验可复现
        self.rng = random.Random(seed)

    def _utility(self, station, beta_time, beta_price, beta_distance, avg_speed_kmh):
        """计算单个站点的线性效用 (越大越优)。station 为 ChargingStationInfo。"""
        travel_min = station.distance_km / avg_speed_kmh * 60.0
        time_cost = travel_min + station.estimated_wait_time_min
        price = station.price_per_kwh
        dist = station.distance_km
        return -beta_time * time_cost - beta_price * price - beta_distance * dist

    def select(self, stations, beta_time, beta_price, beta_distance,
               avg_speed_kmh=30.0, temperature=1.0, *, soc=None, driving_soc_per_km=0.0,
               reserve_soc=0.0, low_energy_penalty=0.0, continue_utility=None):
        """Sample the feasible charging options and, where possible, continuing."""
        stations = [station for station in stations if station.estimated_wait_time_min is not None]
        options = []
        for station in stations:
            utility = self._utility(station, beta_time, beta_price, beta_distance, avg_speed_kmh)
            if soc is not None:
                arrival_soc = soc - station.distance_km * driving_soc_per_km
                utility -= low_energy_penalty * max(0.0, reserve_soc - arrival_soc) ** 2
            options.append((station.station_id, utility))
        if continue_utility is not None:
            options.append((None, continue_utility))
        if not options:
            return None
        max_utility = max(value for _, value in options)
        scale = 1.0 / max(temperature, 1e-6)
        weights = [math.exp((value - max_utility) * scale) for _, value in options]
        threshold = self.rng.random() * sum(weights)
        cumulative = 0.0
        for (option, _), weight in zip(options, weights):
            cumulative += weight
            if threshold <= cumulative:
                return option
        return options[-1][0]
