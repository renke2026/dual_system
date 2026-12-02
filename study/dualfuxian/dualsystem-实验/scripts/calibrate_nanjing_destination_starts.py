"""Fit private destination timing on logged feasible parking intervals."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from calibrate_nanjing_operating_tours import digest, inputs_for_run, read_json, write_agents
from distribution_metrics import hourly_share_fit


def charge_start_slots(window, midnight):
    """Return the feasible start times and their original selection probabilities."""
    planned = datetime.fromisoformat(window["planned_at"])
    start = (planned - midnight).total_seconds()
    if not 0 <= start < 86400:
        raise ValueError("The recorded eligibility time is outside the calibration day")
    if window["immediate"]:
        return np.array([start]), np.array([1.0])

    available = window["available_slots"]
    needed = window["slots_needed"]
    step = window["step_seconds"]
    seconds = start + step * np.arange(available)
    candidates = available - needed + 1
    hours = (seconds[:candidates] // 3600).astype(int) % 24
    weights = np.array(window["hourly_weights"])[hours]
    if window["prefer_low_tariff"]:
        stamp, tariff = np.array(window["tariffs"]).T
        indices = np.maximum(0, np.searchsorted(stamp, seconds % 86400, side="right") - 1)
        prices = tariff[indices]
        tariff_sum = np.append(0.0, np.cumsum(prices))
        last = np.arange(candidates) + needed - 1
        fraction = window["charge_minutes"] * 60 / step - (needed - 1)
        cost = tariff_sum[last] - tariff_sum[:candidates] + fraction * prices[last]
        sensitivity = window["price_sensitivity"]
        cheapest = cost.min()
        if sensitivity is None:
            eligible = np.isclose(cost, cheapest, rtol=1e-9, atol=1e-10)
            weights = np.where(eligible, weights, 0.0)
            if not weights.sum():
                weights = eligible.astype(float)
        elif np.abs(cost).mean() > 0:
            if not weights.sum():
                weights = np.ones(candidates)
            weights = weights * np.exp(-sensitivity * (cost - cheapest) / np.abs(cost).mean())
    if not weights.sum():
        weights = np.ones(candidates)
    return seconds[:candidates], weights / weights.sum()


def opportunity_distribution(window, midnight):
    """Return the existing slot probabilities by clock hour, retaining next-day options."""
    seconds, weights = charge_start_slots(window, midnight)
    hours = (seconds // 3600).astype(int) % 24
    current = seconds < 86400
    return (np.bincount(hours[current], weights[current], minlength=24),
            np.bincount(hours, weights, minlength=24))


def unmodeled_starts(events_path, evaluation_ids, windows):
    intervals = defaultdict(list)
    for window in windows:
        intervals[window["vehicle_id"], window["station_id"]].append((window["planned_at"], window["departure"]))
    counts = np.zeros(24)
    with events_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["Role"] != "COMMUTER" or row["ID"] in evaluation_ids or not row["First_Positive_Power"]
                    or row["Started_Before_Window"] == "1"):
                continue
            spans = intervals[row["ID"], row["Station_ID"]]
            if any(first <= row["Connected_At"] < end for first, end in spans):
                continue
            counts[datetime.fromisoformat(row["First_Positive_Power"]).hour] += 1
    return counts


def calibrated_weights(current, complete, fixed, observed):
    def forecast(log_factor):
        factor = np.exp(log_factor)
        return fixed + ((current * factor) / (complete @ factor)[:, None]).sum(axis=0)

    initial = np.zeros(24)
    prior = forecast(initial)
    desired = prior.sum() * observed / observed.sum()
    # Count-scaled residuals and a unit-scale prior on log factors limit movement in thin windows.
    width = np.sqrt(desired + 1)
    solution = least_squares(lambda x: np.concatenate(((forecast(x) - desired) / width, x)), initial)
    if not solution.success:
        raise ValueError(f"Timing calibration did not converge: {solution.message}")
    return np.exp(solution.x), prior, forecast(solution.x)


def fit(windows_path, reference_path, output):
    archive = read_json(windows_path)
    manifest = Path(archive["manifest"])
    run, inputs = inputs_for_run(manifest)
    original = inputs["agents_file"]
    if output.exists() or output.resolve() == original.resolve():
        raise ValueError("Write the adjusted fleet to a new file")
    evaluation_ids = set(run["decision_population"]["selected_vehicle_ids"])
    windows = [w for w in archive["windows"] if w["vehicle_id"] not in evaluation_ids]
    if not evaluation_ids or not windows:
        raise ValueError("The logged case must include separate training and evaluation vehicles")
    days = {datetime.fromisoformat(w["planned_at"]).date() for w in windows}
    if len(days) != 1:
        raise ValueError("Expected one calibration day")
    day, = days
    midnight = datetime.combine(day, datetime.min.time())
    current, full = (np.array(a) for a in zip(*(opportunity_distribution(w, midnight) for w in windows)))
    fixed = unmodeled_starts(manifest.parent / "charging_events.csv", evaluation_ids, windows)
    reference = read_json(reference_path)
    observed = np.asarray(reference["percent_by_hour"], dtype=float)
    if observed.shape != (24,) or not np.isfinite(observed).all() or (observed < 0).any() or not observed.sum():
        raise ValueError("The observation must contain a positive distribution across 24 clock hours")
    factors, before, after = calibrated_weights(current, full, fixed, observed)

    fleet = read_json(original)
    updated = 0
    for vehicle in fleet:
        profile = vehicle["profile"]
        if profile["role_type"] != "COMMUTER" or not profile.get("destination_charging"):
            continue
        for field in ("destination_charge_start_weights", "overnight_charge_start_weights"):
            if profile.get(field):
                weights = factors * np.asarray(profile[field])
                profile[field] = (weights / weights.sum()).tolist()
                updated += 1
    write_agents(fleet, original, output, {"feasible_window_timing_calibration": {
        "scope": "Apply the same clock-hour correction to private destination charging. Forecasts preserve "
                 "parking, tariff and post-midnight alternatives. Physical behavior must be verified in a rerun.",
        "source_manifest": str(manifest.resolve()), "source_agents_sha256": digest(original),
        "windows_sha256": digest(windows_path), "reference_sha256": digest(reference_path), "reference": reference,
        "calibration_opportunities": len(windows), "nonwindow_start_counts": fixed.tolist(),
        "excluded_evaluation_vehicle_count": len(evaluation_ids), "profiles_updated_fields": updated,
        "hourly_multiplier": factors.tolist(), "before_expected_start_counts": before.tolist(),
        "after_expected_start_counts": after.tolist(), "before_fit": hourly_share_fit(before, observed),
        "after_fit": hourly_share_fit(after, observed), "expected_post_midnight_before": float((full-current).sum()),
    }})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit(args.windows, args.reference, args.output)


if __name__ == "__main__":
    main()
