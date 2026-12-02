"""Compare metered fast charging with an external public-session reference."""

import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from distribution_metrics import distribution_comparison, grouped_share_errors


BEIJING_SOURCE = "https://doi.org/10.6084/m9.figshare.31952289.v2"
SCOPE = "January 2025 public DC orders in Beijing, rated 60 to 180 kW"
NANJING_PASSENGER_REFERENCE = {
    "source": "https://doi.org/10.3390/su16114842",
    "scope": "Passenger-operating EV fast-charge orders, downtown Nanjing, March to August 2021",
    "duration_min_bands": ["<20", "20–90", ">90–120"],
    "duration_counts": [400127, 6647523, 1304983],  # Wu et al., Table 8
    "energy_kwh_bands": ["<10", "10–20", "20–40", "40–60", "60–90", ">90–200"],
    "energy_counts": [35243, 1416372, 3896355, 1707807, 1173346, 1185219],  # Table 9
}
PROBABILITIES = (0.25, 0.50, 0.75)
DURATION_CUTOFFS_MIN = (15, 30, 45, 60, 90)
ENERGY_CUTOFFS_KWH = (10, 20, 40)
START_WINDOW_HOURS = 4
PHYSICAL_SCREEN = """
    duration_min > 0 AND total_elec_kwh > 0
    AND abs(date_diff('millisecond', charge_start_time, charge_end_time) / 60000.0
            - duration_min) < 1.0 / 60
    AND total_elec_kwh <= 1.10 * rated_gun_power_kw * duration_min / 60 + 0.01
"""


def observed_orders(path):
    import duckdb

    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    with duckdb.connect() as db:
        db.from_parquet(str(path)).create_view("orders")
        db.execute("""
            CREATE VIEW comparable AS SELECT * FROM orders
            WHERE equipment_classification = '直流设备'
              AND rated_gun_power_kw BETWEEN 60 AND 180
        """)
        db.execute(f"CREATE VIEW valid AS SELECT * FROM comparable WHERE {PHYSICAL_SCREEN}")
        total, scope_size = db.execute("SELECT (SELECT count(*) FROM orders), count(*) FROM comparable").fetchone()
        count, durations, energy = db.execute("""
            SELECT count(*), quantile_cont(duration_min, [0.25, 0.5, 0.75]),
                             quantile_cont(total_elec_kwh, [0.25, 0.5, 0.75])
            FROM valid
        """).fetchone()
        binned = db.execute("""
            SELECT hour(charge_start_time),
                   list_count(list_filter(?, cutoff -> duration_min >= cutoff)),
                   list_count(list_filter(?, cutoff -> total_elec_kwh >= cutoff)), count(*)
            FROM valid GROUP BY 1, 2, 3
        """, [list(DURATION_CUTOFFS_MIN), list(ENERGY_CUTOFFS_KWH)]).fetchall()
    counts = session_histograms(binned)
    if not count or sum(counts["start_hour_counts"]) != count:
        raise ValueError("Valid order timestamps must cover the observed reference sample")
    return dict(source=BEIJING_SOURCE, scope=SCOPE, raw_sha256=checksum,
                all_orders=total, scoped_orders=scope_size, completed_sessions=count,
                duration_min_q25_q50_q75=durations, energy_kwh_q25_q50_q75=energy) | counts


def session_histograms(binned):
    hourly = np.zeros(24, dtype=int)
    duration = np.zeros(len(DURATION_CUTOFFS_MIN) + 1, dtype=int)
    by_window_and_energy = np.zeros((24 // START_WINDOW_HOURS, len(ENERGY_CUTOFFS_KWH) + 1), dtype=int)
    for hour, duration_bin, energy_bin, count in binned:
        hourly[hour] += count
        duration[duration_bin] += count
        by_window_and_energy[hour // START_WINDOW_HOURS, energy_bin] += count
    return dict(start_hour_counts=hourly.tolist(), duration_counts=duration.tolist(),
                energy_counts=by_window_and_energy.sum(axis=0).tolist(),
                start_window_by_energy_counts=by_window_and_energy.tolist())


def _nanjing_energy_bin(kwh):
    return sum(kwh >= cutoff for cutoff in (10, 20, 40, 60)) + int(kwh > 90)


def operating_vehicle_benchmark(sessions):
    operating = [row for row in sessions if row["Role"] == "GIG_WORKER"]
    duration = np.zeros(3, dtype=int)
    energy = np.zeros(6, dtype=int)
    for row in operating:
        minutes = float(row["Duration_Min"])
        kwh = float(row["Energy_kWh"])
        # The published tables use different upper screens and denominators.
        if minutes <= 120:
            duration[int(minutes >= 20) + int(minutes > 90)] += 1
        if kwh <= 200:
            energy[_nanjing_energy_bin(kwh)] += 1
    duration_n, energy_n = int(duration.sum()), int(energy.sum())
    return dict(completed_sessions=len(operating), duration_counts=duration.tolist(), energy_counts=energy.tolist(),
                duration_sample_n=duration_n, energy_sample_n=energy_n,
                short_duration_share=float(duration[0] / duration_n) if duration_n else None,
                duration_distribution_error=grouped_share_errors(duration,
                    NANJING_PASSENGER_REFERENCE["duration_counts"]),
                energy_distribution_error=grouped_share_errors(energy,
                    NANJING_PASSENGER_REFERENCE["energy_counts"]))


def _completion_mae_bounds(completed, feasible, observed):
    ongoing, bands = feasible.shape
    if not ongoing:
        point = grouped_share_errors(completed, observed)["mean_abs_share_error_pp"]
        return {"lower": point, "upper": point}
    scale = 100.0 / (sum(completed) + ongoing)
    delta = np.asarray(completed) * scale - 100 * np.asarray(observed) / sum(observed)

    # Each additional session in a bin has a nondecreasing incremental cost.
    # Assign sessions to those bin slots to minimize the grouped L1 error.
    increments = np.diff(np.abs(delta[:, None] + scale * np.arange(ongoing + 1)), axis=1)
    costs = np.where(np.repeat(feasible, ongoing, axis=1), increments.ravel(), np.inf)
    rows, slots = linear_sum_assignment(costs)
    minimum = (np.abs(delta).sum() + costs[rows, slots].sum()) / bands

    # The maximum L1 error is the largest signed sum. With a fixed sign
    # for each bin, every ongoing session can maximize the sum independently.
    signs = np.array(list(product((-1, 1), repeat=bands)))
    maxima = np.where(feasible[None, :, :], signs[:, None, :], -np.inf).max(axis=2)
    maximum = (signs @ delta + scale * maxima.sum(axis=1)).max() / bands
    return {"lower": float(max(0, minimum)), "upper": float(maximum)}


def operating_energy_censoring(events, capacity_kwh, completed_counts):
    """Bound Figure 5D for sessions already delivering energy at midnight."""
    ongoing = [row for row in events if row["Role"] == "GIG_WORKER"
               and row["Station_Type"] == "FCS" and row["Session_End_Status"] == "open_at_horizon"]
    positive = [row for row in ongoing if row["First_Positive_Power"]]
    possible = []
    for row in positive:
        # Allow for the printed precision of the metered kWh and entry SoC.
        low = max(0.0, float(row["Energy_kWh"]) - .005)
        entry = max(0.0, float(row["Entry_SoC"]) - .00005)
        high = capacity_kwh[row["ID"]] * (1.0 - entry)
        if low > high + 1e-9:
            raise ValueError("Metered fast-charge energy exceeds the battery headroom")
        possible.append((low, max(low, high)))

    observed = NANJING_PASSENGER_REFERENCE["energy_counts"]
    bounds = None
    # A session whose interval crosses the source's 200 kWh screen may change
    # the denominator, so fixed-denominator bounds do not apply in that case.
    if all(high <= 200 for _, high in possible):
        bands = np.arange(len(observed))
        feasible = np.array([(bands >= _nanjing_energy_bin(low)) & (bands <= _nanjing_energy_bin(high))
                             for low, high in possible], dtype=bool).reshape(len(possible), len(bands))
        bounds = _completion_mae_bounds(completed_counts, feasible, observed)
    return {
        "completed_sessions_in_reference_screen": int(sum(completed_counts)),
        "ongoing_with_positive_power": len(positive),
        "ongoing_before_first_power": len(ongoing) - len(positive),
        "completed_plus_ongoing_mae_pp": bounds,
    }


def fixed_arrival_energy_bound(operating_sessions, capacity_kwh):
    """Lower bound on the energy CDF gap when the observed fast-charge arrivals are fixed."""
    headroom = [
        capacity_kwh[row["ID"]] * (1.0 - max(0.0, float(row["Entry_SoC"]) - .00005))
        for row in operating_sessions if float(row["Energy_kWh"]) <= 200
    ]
    if not headroom:
        return None
    observed = NANJING_PASSENGER_REFERENCE["energy_counts"]
    bands = np.array([_nanjing_energy_bin(kwh) for kwh in headroom])
    # An arrival with a low maximum-energy bin must finish in that bin or an earlier one.
    minimum_cdf = np.array([(bands <= i).mean() for i in range(len(observed) - 1)])
    observed_cdf = np.cumsum(observed)[:-1] / sum(observed)
    return {
        "completed_arrivals_in_reference_screen": len(headroom),
        "largest_battery_headroom_kwh": max(headroom),
        "minimum_max_abs_cdf_gap_pp": 100 * max(0.0, float(np.max(minimum_cdf - observed_cdf))),
    }


def simulated_sessions(path, selected=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        fast = [row for row in csv.DictReader(stream)
                if row["Station_Type"] == "FCS" and row["First_Positive_Power"]
                and (selected is None or row["ID"] in selected)]
    sessions = [row for row in fast if row["Session_End_Status"] == "completed"]
    binned = Counter(
        (datetime.fromisoformat(row["First_Positive_Power"]).hour,
         int(np.searchsorted(DURATION_CUTOFFS_MIN, float(row["Duration_Min"]), side="right")),
         int(np.searchsorted(ENERGY_CUTOFFS_KWH, float(row["Energy_kWh"]), side="right")))
        for row in sessions
    )
    counts = session_histograms((*key, count) for key, count in binned.items())
    starts = Counter(datetime.fromisoformat(row["First_Positive_Power"]).hour for row in fast)
    counts["start_hour_counts"] = [starts[hour] for hour in range(24)]

    def quantiles(field):
        return np.quantile([float(row[field]) for row in sessions], PROBABILITIES).tolist() if sessions else None

    return dict(log=str(path.resolve()), started_sessions=len(fast), completed_sessions=len(sessions),
                censored_sessions=len(fast) - len(sessions),
                duration_min_q25_q50_q75=quantiles("Duration_Min"),
                energy_kwh_q25_q50_q75=quantiles("Energy_kWh"),
                arrival_soc_q25_q50_q75=quantiles("Entry_SoC"),
                nanjing_operating_vehicle_benchmark=operating_vehicle_benchmark(sessions)) | counts


def compare(simulated, observed):
    if not simulated["started_sessions"]:
        return None
    start = distribution_comparison(simulated["start_hour_counts"], observed["start_hour_counts"])
    timing = dict(start_hour_total_variation=1 - start["common_part"], start_hour_jsd_bits=start["jsd_bits"])
    if not simulated["completed_sessions"]:
        return timing
    return timing | dict(duration_jsd_bits=distribution_comparison(simulated["duration_counts"], observed["duration_counts"])["jsd_bits"],
                energy_jsd_bits=distribution_comparison(simulated["energy_counts"], observed["energy_counts"])["jsd_bits"],
                start_window_by_energy_cpc=distribution_comparison(simulated["start_window_by_energy_counts"],
                    observed["start_window_by_energy_counts"])["common_part"],
                duration_quantile_difference_min=(np.array(simulated["duration_min_q25_q50_q75"])
                    - observed["duration_min_q25_q50_q75"]).tolist(),
                energy_quantile_difference_kwh=(np.array(simulated["energy_kwh_q25_q50_q75"])
                    - observed["energy_kwh_q25_q50_q75"]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--session", type=Path, action="append", default=[])
    parser.add_argument("--matched-results", type=Path, help="Verified policy runs with the same assigned EV IDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    observed = observed_orders(args.parquet)
    simulations = [simulated_sessions(path) for path in args.session]
    if args.matched_results:
        runs = json.loads(args.matched_results.read_text(encoding="utf-8"))
        for arm, run in runs.items():
            path = Path(run["manifest"]).parent / "charging_events.csv"
            selected = (run.get("decision_population") or {}).get("selected_vehicle_ids")
            simulations.append(simulated_sessions(path) | {"scope": "all controlled EVs", "arm": arm})
            if selected is not None:
                simulations.append(simulated_sessions(path, set(selected)) | {"scope": "matched policy EVs", "arm": arm})
    payload = dict(reference=observed, nanjing_operating_vehicle_reference=NANJING_PASSENGER_REFERENCE,
                   bins=dict(duration_min_cutoffs=DURATION_CUTOFFS_MIN, energy_kwh_cutoffs=ENERGY_CUTOFFS_KWH,
                             start_window_hours=START_WINDOW_HOURS),
                   simulated=[run | {"difference": compare(run, observed)} for run in simulations])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"External reference: {observed['completed_sessions']:,} positive, consistent public DC orders")


if __name__ == "__main__":
    main()
