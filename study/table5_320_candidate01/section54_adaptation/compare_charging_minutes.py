"""Compare the occupied charging minutes of the same drivers on pairs of archived workdays."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import ARMS, MINUTES, checksum, read_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results_stability'
OUTPUT = OUT / 'ten_day_charging_overlap.json'
DAYS = range(1, 11)


def read_meter(folder, ids, expected_rows, driver_days):
    shape = len(DAYS), 1440, len(ids)
    readings = np.full(shape, -1, dtype=np.int8)
    energy = np.zeros((len(DAYS), len(ids)))
    columns = pd.Index(ids)
    rows = 0
    for part in pd.read_csv(folder/'agent_loads.csv', usecols=['Day','Time','Agent_ID','Load_kW'], chunksize=300_000):
        rows += len(part)
        pos = columns.get_indexer(part.Agent_ID)
        selected = pos >= 0
        pos = pos[selected]
        chosen = part.loc[selected]
        day = chosen.Day.to_numpy(dtype=int) - 1
        minute = chosen.Time.map(MINUTES)
        power = chosen.Load_kW.to_numpy()
        if minute.isna().any() or not np.isfinite(power).all() or (power < 0).any():
            raise ValueError('Invalid selected meter record')
        idx = np.ravel_multi_index((day, minute.to_numpy(dtype=int), pos), shape)
        if np.unique(idx).size != idx.size or np.any(readings.flat[idx] != -1):
            raise ValueError('Duplicate vehicle-minute in workday meter')
        readings.flat[idx] = power > 0
        energy += np.bincount(day * len(ids) + pos, weights=power/60, minlength=energy.size).reshape(energy.shape)
    if rows != expected_rows or readings.min() < 0:
        raise ValueError('Incomplete daily metering')
    ledger = driver_days.pivot(index='day', columns='driver', values='kwh').loc[DAYS,ids]
    np.testing.assert_allclose(energy, ledger, rtol=0, atol=1e-8)
    return readings.astype(bool)


def pair_counts(active):
    n = active.shape[-1]
    by_hour = active.reshape(len(DAYS),24,60,n)
    results = []
    for i, j in combinations(range(len(DAYS)),2):
        both = by_hour[i] & by_hour[j]
        either = by_hour[i] | by_hour[j]
        per_driver_union = either.sum(axis=(0,1))
        usable = per_driver_union > 0
        per_driver_iou = both.sum(axis=(0,1))[usable] / per_driver_union[usable]
        intersection = both.sum(axis=(1,2))
        union = either.sum(axis=(1,2))
        if not (intersection <= union).all() or union.sum() == 0:
            raise ValueError('Invalid overlap counts')
        results.append(dict(earlier=i+1, later=j+1, hourly_intersection=intersection.tolist(),
                            hourly_union=union.tolist(), intersection=int(intersection.sum()), union=int(union.sum()),
                            drivers_in_union=int(usable.sum()), driver_iou_sum=float(per_driver_iou.sum())))
    return results


def summarize_pairs(rows, condition):
    included = [row for row in rows if condition(row['earlier'], row['later'])]
    both = sum(row['intersection'] for row in included)
    either = sum(row['union'] for row in included)
    return dict(day_pairs=len(included), intersection=both, union=either, percent=100*both/either,
                driver_weighted_percent=100*sum(row['driver_iou_sum'] for row in included) /
                                        sum(row['drivers_in_union'] for row in included))


def main():
    previous = read_json(OUT/'figure6_ten_night_stability_data.json')
    switching = read_json(ROOT/'results_behavioral_stability/behavioral_stability.json')
    protocol = read_json(ROOT/'protocol_scheduled.json')
    if checksum(ROOT/'protocol_scheduled.json') != previous['protocol_sha256']:
        raise ValueError('Study protocol changed')
    early = protocol['early_adjacent_day_transitions']
    late = protocol['late_adjacent_day_transitions']
    windows = {'early_adjacent':lambda i,j: j==i+1 and j in early,
               'late_adjacent':lambda i,j: j==i+1 and j in late,
               'early_all_pairs':lambda i,j: early[0]-1 <= i < j <= early[-1],
               'late_all_pairs':lambda i,j: late[0]-1 <= i < j <= late[-1]}
    source = pd.read_csv(ROOT/'results_scheduled/driver_days.csv')
    arms, first_day = {}, None
    for arm in ARMS:
        p = Path(previous['arm_manifests'][arm]['path'])
        m = read_json(p)
        if (checksum(p) != previous['arm_manifests'][arm]['sha256'] or m['runtime']['seed'] != 42 or
                m['completed_steps'] != 14400 or m['status'] != 'completed'):
            raise ValueError('Unexpected simulation')
        ids = sorted(m['decision_population']['selected_vehicle_ids'])
        if len(ids) != 320:
            raise ValueError('Unexpected cohort')
        data = read_meter(p.parent, ids, 14400*sum(m['decision_population']['policies'].values()),
                          source.loc[source.arm.eq(arm)])
        if first_day is None:
            first_day, roster = data[0].copy(), ids
        elif roster != ids or not np.array_equal(first_day,data[0]):
            raise ValueError('The arms must share the same cohort and first-day trace')
        active_hours = data.reshape(10,24,60,320).any(axis=2)
        hour_switch = np.any(active_hours[1:] != active_hours[:-1], axis=1).sum(axis=1)
        np.testing.assert_array_equal(hour_switch, switching[arm]['all320']['daily_switches'])
        arms[arm] = {}
        for cohort, mask in [('all',np.ones(320,dtype=bool)), ('day1_chargers',first_day.any(axis=0))]:
            pairs = pair_counts(data[:,:,mask])
            arms[arm][cohort] = dict(drivers=int(mask.sum()), pairs=pairs,
                                     windows={k:summarize_pairs(pairs,test) for k,test in windows.items()})
        print(arm, arms[arm]['all']['windows'], flush=True)
    result = dict(protocol_sha256=previous['protocol_sha256'], sources=previous['arm_manifests'], arms=arms,
                  definition='For each day pair: count same-driver, same-clock minutes with metered power >0 on '
                             'both days or on either day. Their ratio is temporal Jaccard overlap. Negative or '
                             'missing power is an error. Minutes idle on both days never enter the denominator. '
                             'Window ratios pool counts. The driver-weighted check averages the ratio for each '
                             'vehicle-day pair with any positive minute. Zero-union hour cells are undefined. '
                             'Hour h covers the 60 minute-end readings after h:00, including 00:00 in hour 23. '
                             'This is retrospective, with day windows from the workday protocol.')
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False,indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
