"""Physical edge detection and the rule-only charging baseline."""

from src.env.vehicle import can_reach_station


def describe_upcoming_schedule(trip, current_time):
    minutes = int((trip.depart_time - current_time).total_seconds() / 60)
    schedule = (f"NEXT_TRIP: To {trip.dest_loc.type}. Scheduled at {trip.depart_time:%H:%M} "
                f"(Now: {current_time:%H:%M}).")
    if minutes < 0:
        return f"{schedule} STATUS: LATE by {-minutes} mins."
    if minutes == 0:
        return f"{schedule} STATUS: ON TIME. Departure is due now."
    status = "TOO EARLY" if minutes > 15 else "EARLY"
    return f"{schedule} Buffer: {minutes} mins. STATUS: {status}."


def charging_decision_edge(agent, triggers, config):
    """Reconsider an in-progress charge when the conditions of its plan change."""
    now = triggers["current_time"]
    station, tariff, waiting, unavailable, deadline_conflict = triggers["charging_conditions"]
    # A deadline conflict can begin while the battery still prevents departure.
    # Reevaluate once when enough energy has been delivered to make departure an option.
    disruptions = (waiting, unavailable, deadline_conflict, bool(agent.feedback_buffer),
                   triggers["urgency"] == "CRITICAL", bool(triggers.get("deadline_departure_feasible")))
    planned_multiplier = triggers.get("scheduled_tariff_multiplier")
    signature = (now.date(), "CHARGING", station, tariff, disruptions, planned_multiplier)
    previous = getattr(agent, "_paper_event_signature", None)
    agent._paper_event_signature = signature
    same_session = previous is not None and len(previous) == len(signature) and previous[:3] == signature[:3]
    tariff_changed = same_session and previous[3] != tariff
    if tariff_changed:
        triggers["previous_charging_tariff"] = previous[3]
    # A published tariff step is already part of a scheduled parking charge.
    # A grid multiplier change can invalidate that plan and still triggers review.
    unexpected_price = tariff_changed and (planned_multiplier is None or previous[5] != planned_multiplier)
    changed = (
        unexpected_price or any(new and not old for new, old in zip(disruptions, previous[4]))
        if same_session else any(disruptions)
    )
    mode = getattr(agent, "baseline_mode", config.ablation.baseline_mode)
    timer = getattr(agent, "next_wake_up_time", None)
    timer_due = (mode not in ("event_llm", "mnl") and timer is not None
                 and agent.current_mental_state == "LIGHT_SLEEP" and now >= timer)
    offer = triggers.get("parking_refill_offer")
    if offer is not None and not changed and not triggers["has_news"] and not timer_due:
        triggers["parking_refill_only"] = True
    changed = changed or offer is not None
    if changed and triggers["urgency"] == "NONE":
        triggers["urgency"] = "DECISION_NEEDED"
    return changed or triggers["has_news"] or timer_due


def decision_edge(agent, triggers, grid, config):
    now = triggers["current_time"]
    foundation = getattr(agent, "_physical_stations", None) is not None
    if foundation and config.ablation.event_physical_protocol and "charging_conditions" in triggers:
        return charging_decision_edge(agent, triggers, config)
    ready_for_recharge = bool(triggers.get("scheduled_recharge_station"))
    if foundation and agent.state == "IDLE":
        trip = triggers["trip"]
        if trip is None or (now < trip.depart_time and not ready_for_recharge):
            # Open a pre-departure decision when a necessary recharge can fit the schedule.
            agent._paper_event_signature = None
            return triggers["has_news"]
    physical = config.ablation.event_physical_protocol
    if physical and "below_operating_reserve" in triggers:
        battery_band = triggers["recharge_needed"], triggers["below_operating_reserve"]
    else:
        thresholds = agent._calculate_dynamic_thresholds(triggers["remaining_dist"])
        battery_band = tuple(agent.avatar.soc < thresholds[key] for key in ("survival_soc", "panic_soc", "comfort_soc"))
    is_late = triggers["is_late"]
    delay_band = max(0, triggers["lateness_min"]) // config.agent.schedule_shift_unit_min
    if physical:
        # Use the existing two-decimal price signal and one-minute control step.
        price_band = round(grid.get_current_multiplier() * 100)
        if agent.state in ("DRIVING", "DRIVING_TO_CHARGE"):
            loss_s = triggers.get("traffic_time_loss_s")
            delay_band = int(loss_s // 60) if loss_s is not None else None
            is_late = False
    else:
        v_min = grid.min_voltage
        price_band = 0 if v_min >= config.grid.v_safe else 1 if v_min >= config.grid.v_critical else 2
    signature = (now.date(), agent.state, agent.current_trip_idx, is_late,
                 battery_band, price_band, delay_band, bool(agent.feedback_buffer))
    if physical:
        signature += (agent.state == "CHARGING" and agent.avatar.status == "Charging",)
    if foundation:
        signature += (triggers["urgency"], triggers["lateness_min"] >= config.agent.slight_late_min, ready_for_recharge)
    timer = getattr(agent, "next_wake_up_time", None)
    timer_due = timer is not None and agent.current_mental_state == "LIGHT_SLEEP" and now >= timer
    previous = getattr(agent, "_paper_event_signature", None)
    agent._paper_event_signature = signature
    if previous is None or previous[0] != signature[0] or len(previous) != len(signature):
        return (ready_for_recharge or triggers["urgency"] != "NONE" or is_late
                or triggers["has_news"] or (foundation and timer_due))
    if physical:
        delay_crossed = delay_band is not None and previous[6] is not None and delay_band > previous[6]
        new_feedback = signature[7] and not previous[7]
        if (signature[1:6] != previous[1:6] or delay_crossed or new_feedback
                or signature[8:] != previous[8:] or triggers["has_news"]):
            return True
        if getattr(agent, "baseline_mode", config.ablation.baseline_mode) in ("event_llm", "mnl"):
            return False
    elif signature != previous or triggers["has_news"]:
        return True
    return timer_due


def rule_action(state, urgency, observation, config, overdue, ready_to_depart, feedback, *,
                driving_soc_per_km=None):
    """Prioritize punctual departures and fast, reachable energy replenishment."""
    station = None
    if driving_soc_per_km is None:
        driving_soc_per_km = config.agent.consumption_per_km
    charger_reserve = getattr(observation, "charger_arrival_reserve_soc", None)
    if charger_reserve is None:
        charger_reserve = config.agent.survival_buffer
    proactive = (config.ablation.rule_proactive_charging and urgency == "DECISION_NEEDED"
                 and state in ("IDLE", "DRIVING"))
    if urgency == "CRITICAL" or proactive or (state == "IDLE" and overdue) or feedback:
        options = [s for s in observation.nearby_stations
                   if s.estimated_wait_time_min is not None
                   and can_reach_station(observation.soc, s.distance_km,
                                        driving_soc_per_km, charger_reserve)]
        station = min(options, key=lambda s: (s.station_type != "FCS",
                      s.estimated_wait_time_min + 60 * s.distance_km / 45.0, s.station_id), default=None)
    if state == "IDLE":
        # A scheduled departure which passes the shared System 1 readiness
        # check is already handled by the controller before this fallback.
        desired = "FIND_CHARGER" if station else "STAY_AND_WAIT"
    elif state == "DRIVING":
        desired = "REROUTE_TO_CHARGER" if station else "KEEP_ROUTE"
    elif state == "DRIVING_TO_CHARGE":
        desired = "CHANGE_STATION" if station else "CONTINUE_TO_STATION"
    else:
        desired = "UNPLUG_AND_LEAVE" if overdue and ready_to_depart else "CONTINUE_CHARGING"
    return dict(decision=desired, target_station_id=station.station_id if station else None,
                mental_state="ALERT", recheck_delay_min=None, target_soc=None, reasoning_summary="Rule-only policy")
