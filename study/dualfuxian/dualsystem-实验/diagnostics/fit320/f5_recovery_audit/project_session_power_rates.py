"""Check whether common fast-charge acceptance agrees with observed power classes."""

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np


AUDIT_DIR = Path(__file__).resolve().parent
FIT_DIR = AUDIT_DIR.parent
SOURCE_CONFIG = "f5_scheduled_tariffs"
ORIGINAL_FAST_RATE = 0.667
sys.path.insert(0, str(AUDIT_DIR.parents[2] / "scripts"))
from nanjing_observed_charging import NANJING_PASSENGER_REFERENCE


def sessions(policy):
    path = next((FIT_DIR / SOURCE_CONFIG / "runs" / policy).rglob("charging_events.csv"))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    day = datetime.fromisoformat("2025-05-20")
    close = day + timedelta(days=1)
    records = []
    for row in rows:
        if row["Role"] != "GIG_WORKER" or not row["First_Positive_Power"]:
            continue
        start = datetime.fromisoformat(row["First_Positive_Power"])
        minutes = float(row["Positive_Power_Min"])
        energy = float(row["Energy_kWh"])
        if day <= start < close and minutes > 0 and energy > 0:
            records.append(((start - day).total_seconds() / 60, minutes, energy, row["Station_Type"] == "FCS",
                            float(row["Duration_Min"]), row["Session_End_Status"] == "completed"))
    return np.asarray(records).T


def estimate_shares(data, rate):
    start, minutes, energy, fast, elapsed, completed = data
    ratio = np.where(fast, rate / ORIGINAL_FAST_RATE, 1.0)
    duration = minutes / ratio
    active_in_window = np.minimum(24 * 60 - start, duration)
    power_class = np.searchsorted([4.0, 20.0], 60 * energy / duration, side="right")
    weights = (active_in_window, active_in_window * energy / duration)
    proportions = np.asarray([np.bincount(power_class, weights=value, minlength=3) / value.sum()
                              for value in weights])
    fast_complete = fast.astype(bool) & completed.astype(bool)
    session_minutes = (duration + np.maximum(0, elapsed - minutes))[fast_complete]
    duration_band = ((session_minutes >= 20).astype(int) + (session_minutes > 90) + (session_minutes > 120))
    duration_counts = np.bincount(duration_band, minlength=4)
    return proportions, duration_counts / duration_counts.sum()


def main():
    with (AUDIT_DIR / "observed_taxi_power_level_audit.json").open(encoding="utf-8") as stream:
        observed = json.load(stream)
    reference = np.asarray([observed["observed_active_share"], observed["observed_energy_share"]])
    duration_counts = np.asarray([*NANJING_PASSENGER_REFERENCE["duration_counts"], 0])
    duration_reference = duration_counts / duration_counts.sum()
    data = {policy: sessions(policy) for policy in ("full", "rule", "mnl")}
    candidates = []
    for rate in np.arange(0.40, 0.801, 0.01):
        estimates = {policy: estimate_shares(records, rate) for policy, records in data.items()}
        power_errors = [np.abs(proportions - reference).sum(axis=1) / 2 for proportions, _ in estimates.values()]
        timing_errors = [np.abs(np.cumsum(timing - duration_reference)).max() for _, timing in estimates.values()]
        candidates.append({
            "fast_rate_per_hour": round(float(rate), 3),
            "mean_total_variation_power_exposure": float(np.mean(power_errors)),
            "mean_max_cdf_gap_duration": float(np.mean(timing_errors)),
            "joint_error": float((np.mean(power_errors) + np.mean(timing_errors)) / 2),
            "classes_by_policy": {policy: share.tolist() for policy, (share, _) in estimates.items()},
            "duration_shares_by_policy": {policy: shares.tolist() for policy, (_, shares) in estimates.items()},
        })
    candidates.sort(key=lambda item: item["joint_error"])
    report = {
        "scope": "Exploratory fixed-energy projection from first-day starts. Classify sessions by metered energy "
                 "divided by positive minutes. Retain existing SCS sessions and all start times. Rescale FCS "
                 "power and active duration only. Clip the contribution at midnight. Observed power classes "
                 "measure delivered power and do not identify connectors. Also compare the predicted FCS "
                 "duration CDF against Table 8. An extra bin tracks projected simulations over the 120 min screen. "
                 "Give the power and timing errors equal weight across all policies. This is a projection.",
        "reference": "https://doi.org/10.5281/zenodo.13852045",
        "source_config": SOURCE_CONFIG,
        "reference_active_and_energy_classes": reference.tolist(),
        "reference_duration": duration_reference.tolist(),
        "reference_duration_source": NANJING_PASSENGER_REFERENCE["source"],
        "old_fast_rate_per_hour": ORIGINAL_FAST_RATE,
        "candidates": candidates,
    }
    with (AUDIT_DIR / "session_power_rate_projection.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    for item in candidates[:4]:
        print(item["fast_rate_per_hour"], *(round(item[k], 4) for k in (
            "mean_total_variation_power_exposure", "mean_max_cdf_gap_duration", "joint_error")))
    for sample in (0.59, 0.67):
        item = next(item for item in candidates if item["fast_rate_per_hour"] == sample)
        print(sample, *(round(item[k], 4) for k in (
            "mean_total_variation_power_exposure", "mean_max_cdf_gap_duration", "joint_error")))


if __name__ == "__main__":
    main()
