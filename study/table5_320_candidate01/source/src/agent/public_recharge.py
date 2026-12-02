"""Plan public charging within existing parking and travel constraints."""

from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import random

from config import CONFIG
from src.env.map import Location
from src.env.vehicle import can_reach_station, refill_target_soc


@dataclass(frozen=True)
class ParkingWindow:
    location: Location
    opens: datetime
    closes: datetime
    soc: float
    distance_until_next_charge_km: float
    dispatch_closes: datetime | None = None
    distance_to_slow_charge_km: float | None = None


@dataclass(frozen=True)
class ParkingRecharge:
    location: Location
    station_id: str
    dispatch_at: datetime
    return_by: datetime
    target_soc: float


def routine_recharge_departure(vehicle_id, now, departure, station, weights, *, until_charge_s, charge_min,
                               ready_s, step_s, price_sensitivity):
    """Choose among earlier starts that leave enough time to charge before a trip."""
    step = timedelta(seconds=step_s)
    latest = departure - timedelta(seconds=ready_s)
    slots = [now + index * step for index in range((latest - now) // step + 1)]
    midpoint_offset = timedelta(seconds=until_charge_s, minutes=charge_min / 2)
    midpoints = [slot + midpoint_offset for slot in slots]
    scores = [weights[time.hour] for time in midpoints]
    if price_sensitivity:
        prices = [station.get_price(time.hour * 3600 + time.minute * 60 + time.second) for time in midpoints]
        average = math.fsum(prices) / len(prices)
        if average > 0:
            lowest = min(prices)
            scores = [score * math.exp(-price_sensitivity * (quote - lowest) / average)
                      for score, quote in zip(scores, prices)]
    rng = random.Random(f"routine-recharge:{CONFIG.generation.agents_seed}:{vehicle_id}:{departure.time()}")
    return rng.choices(slots, weights=scores, k=1)[0] if any(scores) else slots[-1]


def choose_parking_recharge(vehicle, cycle, windows, cs_manager, road, weights, *, seed, step_minutes):
    """Sample a charging start only from feasible round trips with positive forecast need."""
    candidates, timing = [], []
    step = timedelta(minutes=step_minutes)
    rate = vehicle.driving_soc_per_km
    distance = road.route_length_km
    for window in windows:
        edge = window.location.edge_id
        if (window.opens >= window.closes or window.soc <= 0
                or window.soc >= cycle.reserve_soc + window.distance_until_next_charge_km * rate):
            continue
        recovery = cs_manager.recharge_distance_km(edge, vehicle, distance)
        options = []
        for station in cs_manager.fast_stations:
            out = distance(edge, station.edge_id)
            back = distance(station.edge_id, edge)
            return_distance = back + recovery
            survival = CONFIG.agent.survival_buffer
            if (not can_reach_station(window.soc, out, rate, survival)
                    or not can_reach_station(1.0, return_distance, rate, survival)):
                continue
            at_station = window.soc - out * rate
            if window.distance_to_slow_charge_km is None:
                preferred = refill_target_soc(cycle.top_soc, at_station, getattr(cycle, "refill_reference_soc", 0.0),
                                              getattr(cycle, "refill_drawdown_gain", 0.0),
                                              getattr(cycle, "minimum_refill_kwh", 0.0) / vehicle.capacity)
                target = max(preferred, cycle.reserve_soc + (back + window.distance_until_next_charge_km) * rate)
            else:
                # Use a short top-up to cover the remaining trip to the known slow connector.
                # Leave the shared parking option to meet the rest of the recharge goal.
                replace_travel = window.soc + (back + window.distance_to_slow_charge_km) * rate
                keep_reserve = cycle.reserve_soc + (back + window.distance_until_next_charge_km) * rate
                target = max(replace_travel, keep_reserve)
            # The station supplies the energy for the return leg.
            target = min(1.0, max(target, survival + return_distance * rate))
            if at_station >= target:
                continue
            wait = station.estimated_wait_minutes(window.opens)
            if wait is None:
                continue
            drive_out = road.route_time_seconds(edge, station.edge_id)
            drive_back = road.route_time_seconds(station.edge_id, edge)
            charge = station.estimate_charge_minutes(vehicle, at_station, target)
            until_power = drive_out + 60 * wait + step.total_seconds()
            occupied_seconds = until_power + 60 * charge + drive_back + step.total_seconds()
            if math.isfinite(occupied_seconds) and occupied_seconds <= (window.closes - window.opens).total_seconds():
                options.append((occupied_seconds, until_power, station.id, target))
        if not options:
            continue
        span, until_power, station_id, target_soc = min(options)
        latest_dispatch = window.closes - timedelta(seconds=span)
        if window.dispatch_closes is not None:
            # Allow a genuine overnight parking window, but start charging in the observed day.
            latest_dispatch = min(latest_dispatch, window.dispatch_closes - timedelta(seconds=until_power) - step)
        for i in range((latest_dispatch - window.opens) // step + 1):
            dispatch = window.opens + i * step
            first_power = dispatch + timedelta(seconds=until_power)
            candidates.append(ParkingRecharge(window.location, station_id, dispatch, window.closes, target_soc))
            timing.append(weights[first_power.hour])
    if not candidates:
        return None
    first = windows[0]
    rng = random.Random(f"parking-recharge:{seed}:{vehicle.id}:{first.location.edge_id}:{first.closes.time()}")
    return rng.choices(candidates, weights=timing, k=1)[0] if sum(timing) else rng.choice(candidates)


def forecast_later_recharge(vehicle, cycle, remaining_trips, first_daily_trip, origin, now,
                            cs_manager, road, weights, *, seed, step_minutes):
    """Find a later parking recharge using the driver's existing itinerary and constraints."""
    distance = road.route_length_km
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    next_day_departure = datetime.combine(midnight.date(), first_daily_trip.depart_time.time())
    soc = vehicle.soc
    ready_at = now
    windows = []
    for index, trip in enumerate(remaining_trips):
        dest = trip.dest_loc.edge_id
        travel_s = road.route_time_seconds(origin, dest)
        km = distance(origin, dest)
        required_soc = cs_manager.trip_required_soc(vehicle, origin, dest, distance)
        if not math.isfinite(travel_s) or soc + 1e-12 < required_soc:
            break
        arrival = max(ready_at, trip.depart_time) + timedelta(seconds=travel_s)
        if arrival > trip.latest_arrival_time or arrival >= midnight:
            break
        soc -= km * vehicle.driving_soc_per_km
        ready_at = trip.latest_arrival_time
        origin = dest
        final_leg = index + 1 == len(remaining_trips)
        subsequent = first_daily_trip if final_leg else remaining_trips[index + 1]
        if subsequent.origin_loc.edge_id != dest:
            break
        departure = next_day_departure if final_leg else subsequent.depart_time
        recovery = cs_manager.recharge_distance_km(subsequent.dest_loc.edge_id, vehicle, distance)
        next_km = distance(dest, subsequent.dest_loc.edge_id) + recovery
        windows.append((index + 1, ParkingWindow(trip.dest_loc, ready_at, departure, soc,
                                                 next_km, dispatch_closes=midnight)))

    for legs, window in reversed(windows):
        plan = choose_parking_recharge(vehicle, cycle, [window], cs_manager, road, weights,
                                       seed=seed, step_minutes=step_minutes)
        if plan is not None:
            return legs, window, plan
    return None
