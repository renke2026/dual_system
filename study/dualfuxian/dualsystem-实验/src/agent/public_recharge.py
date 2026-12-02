"""Plan public charging within existing parking and travel constraints."""

from dataclasses import dataclass, replace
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


@dataclass(frozen=True)
class ParkingRechargeQuote:
    trips_before_charge: int
    plan: ParkingRecharge
    arrival_soc: float
    first_power: datetime
    minutes: float
    energy_kwh: float
    fee: float
    expected_return: datetime
    return_soc: float


def distance_to_recharge_opportunity(vehicle, cycle, trips, stations, road, step_minutes):
    """Distance to a planned stop with time for the driver's usual minimum refill."""
    distance = road.route_length_km
    origin = trips[0].origin_loc.edge_id
    first_dest = trips[0].dest_loc.edge_id
    first_recovery = distance(origin, first_dest) + stations.recharge_distance_km(first_dest, vehicle, distance)
    refill = getattr(cycle, "minimum_refill_kwh", 0.0) / vehicle.capacity
    if not 0 < refill < 1:
        return first_recovery

    total = 0.0
    ready_at = trips[0].depart_time
    for index, trip in enumerate(trips):
        dest = trip.dest_loc.edge_id
        travel = road.route_time_seconds(origin, dest)
        km = distance(origin, dest)
        if trip.origin_loc.edge_id != origin or not math.isfinite(travel + km):
            break
        arrival = max(ready_at, trip.depart_time) + timedelta(seconds=travel)
        if arrival > trip.latest_arrival_time:
            break
        ready_at = arrival + timedelta(minutes=step_minutes)
        total += km
        origin = dest
        departure = (trips[index + 1].depart_time if index + 1 < len(trips)
                     else trips[0].depart_time + timedelta(days=1))
        dwell = (departure - ready_at).total_seconds() / 60
        if dwell <= step_minutes:
            continue

        local = stations.destination_station(dest, vehicle)
        projected = vehicle.soc - total * vehicle.driving_soc_per_km
        entry = min(1.0 - refill, max(CONFIG.agent.survival_buffer, projected))
        if local is not None:
            wait = local.estimated_wait_minutes(ready_at)
            if wait is not None and wait + local.estimate_charge_minutes(vehicle, entry, entry + refill) <= dwell - step_minutes:
                return total

        approaches = []
        for station in stations.fast_stations:
            out = distance(dest, station.edge_id)
            travel_minutes = (road.route_time_seconds(dest, station.edge_id)
                              + road.route_time_seconds(station.edge_id, dest)) / 60
            if not math.isfinite(out + travel_minutes):
                continue
            wait = station.estimated_wait_minutes(ready_at)
            if wait is None:
                continue
            at_station = min(1.0 - refill,
                             max(CONFIG.agent.survival_buffer, projected - out * vehicle.driving_soc_per_km))
            charging = station.estimate_charge_minutes(vehicle, at_station, at_station + refill)
            if travel_minutes + wait + charging + 2 * step_minutes <= dwell:
                approaches.append(out)
        if approaches:
            return total + min(approaches)

    return first_recovery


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


def _forecast_parking_candidates(vehicle, cycle, remaining_trips, first_daily_trip, origin, now,
                                 cs_manager, road, weights, *, seed, step_minutes, current_route,
                                 use_expected_arrival):
    distance = road.route_length_km
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
    next_day_departure = datetime.combine(midnight.date(), first_daily_trip.depart_time.time())
    soc = vehicle.soc
    ready_at = now
    control_step = timedelta(minutes=step_minutes)
    windows = []
    for index, trip in enumerate(remaining_trips):
        dest = trip.dest_loc.edge_id
        if index == 0 and current_route is not None:
            km, travel_s = current_route
            access = cs_manager.recharge_distance_km(dest, vehicle, distance)
            required_soc = (km + access) * vehicle.driving_soc_per_km + CONFIG.agent.survival_buffer
        else:
            travel_s = road.route_time_seconds(origin, dest)
            km = distance(origin, dest)
            required_soc = cs_manager.trip_required_soc(vehicle, origin, dest, distance)
        if not math.isfinite(travel_s) or soc + 1e-12 < required_soc:
            break
        arrival = max(ready_at, trip.depart_time) + timedelta(seconds=travel_s)
        if arrival > trip.latest_arrival_time or arrival >= midnight:
            break
        soc -= km * vehicle.driving_soc_per_km
        # The activity's deadline constrains arrival. The ETA determines when
        # parking starts, with one control step to observe the completed trip.
        ready_at = arrival + control_step if use_expected_arrival else trip.latest_arrival_time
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
            yield legs, window, plan


def forecast_later_recharge(vehicle, cycle, remaining_trips, first_daily_trip, origin, now,
                            cs_manager, road, weights, *, seed, step_minutes, current_route=None,
                            prefer_arrival_reserve=False, use_expected_arrival=False):
    """Find a later parking recharge using the driver's existing itinerary and constraints."""
    candidates = _forecast_parking_candidates(
        vehicle, cycle, remaining_trips, first_daily_trip, origin, now, cs_manager, road, weights,
        seed=seed, step_minutes=step_minutes, current_route=current_route, use_expected_arrival=use_expected_arrival,
    )
    if not prefer_arrival_reserve:
        return next(candidates, None)

    def reserve_error(candidate):
        _, window, plan = candidate
        station = cs_manager.get_station(plan.station_id)
        approach = road.route_length_km(window.location.edge_id, station.edge_id)
        return abs(window.soc - approach * vehicle.driving_soc_per_km - cycle.reserve_soc)

    return min(candidates, key=reserve_error, default=None)


def quote_parking_recharge_choices(vehicle, cycle, remaining_trips, first_daily_trip, origin, now,
                                   cs_manager, road, weights, *, seed, step_minutes, current_route=None):
    """Quote the usual refill and a cheaper start during the same parking stop, if feasible."""
    candidate = forecast_later_recharge(
        vehicle, cycle, remaining_trips, first_daily_trip, origin, now,
        cs_manager, road, weights, seed=seed, step_minutes=step_minutes, current_route=current_route,
        prefer_arrival_reserve=True, use_expected_arrival=True,
    )
    if candidate is None:
        return ()
    legs, window, plan = candidate
    edge = window.location.edge_id
    station = cs_manager.get_station(plan.station_id)
    rate = vehicle.driving_soc_per_km
    entry = window.soc - road.route_length_km(edge, station.edge_id) * rate
    energy_kwh = (plan.target_soc - entry) * vehicle.capacity
    minutes = station.estimate_charge_minutes(vehicle, entry, plan.target_soc)
    control_step = timedelta(minutes=step_minutes)
    first_power_offset = timedelta(
        seconds=road.route_time_seconds(edge, station.edge_id),
        minutes=station.estimated_wait_minutes(window.opens) + step_minutes,
    )
    power_to_return = timedelta(seconds=road.route_time_seconds(station.edge_id, edge),
                                 minutes=minutes + step_minutes)
    return_soc = plan.target_soc - road.route_length_km(station.edge_id, edge) * rate
    latest = window.closes - power_to_return - first_power_offset
    if window.dispatch_closes is not None:
        latest = min(latest, window.dispatch_closes - first_power_offset - control_step)

    def quote_at(dispatch):
        first_power = dispatch + first_power_offset
        fee = station.estimate_charge_cost(vehicle, entry, plan.target_soc, first_power)
        return ParkingRechargeQuote(
            legs, replace(plan, dispatch_at=dispatch), entry, first_power, minutes, energy_kwh, fee,
            first_power + power_to_return, return_soc,
        )

    preferred = quote_at(plan.dispatch_at)
    dispatch_times = {window.opens, plan.dispatch_at, latest}
    day_start = window.opens.replace(hour=0, minute=0, second=0, microsecond=0)
    for day_offset in range((window.closes.date() - day_start.date()).days + 1):
        day = day_start + timedelta(days=day_offset)
        for seconds in station.price_times:
            boundary = day + timedelta(seconds=seconds) - first_power_offset
            for dispatch in (boundary, boundary - timedelta(minutes=minutes)):
                if window.opens <= dispatch <= latest:
                    dispatch_times.add(dispatch)
    cheapest = min(
        map(quote_at, sorted(dispatch_times)),
        key=lambda quote: (round(quote.fee, 2), abs(quote.plan.dispatch_at - plan.dispatch_at)),
    )
    return (preferred, cheapest) if round(cheapest.fee, 2) < round(preferred.fee, 2) else (preferred,)


def accepted_parking_recharge(reply, plans):
    """Require an explicit choice whenever more than one schedule was quoted."""
    if not plans or reply.get("accept_recharge_window") is not True:
        return None
    index = reply.get("recharge_window_index")
    if index is None and len(plans) == 1:
        return plans[0]
    return plans[index - 1] if type(index) is int and 1 <= index <= len(plans) else None
