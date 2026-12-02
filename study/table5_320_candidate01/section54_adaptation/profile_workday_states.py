"""Compare the same drivers at matched minutes of ten recorded workdays, in both arms."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import ARMS, DAYS, HERE, MINUTES, checksum, read_json


OUT = HERE / 'results_stability'


def load_states(folder, ids, fleet_count):
    # SoC has four reported decimal places. A unit in this array is 0.01 percentage points.
    shape = DAYS, 1440, len(ids)
    soc = np.full(shape, 65535, dtype=np.uint16)
    role = pd.Index(ids)
    rows = 0
    path = folder / 'agent_trajectories.csv'
    for chunk in pd.read_csv(path, usecols=['Day', 'Time', 'Agent_ID', 'SoC'], chunksize=300_000):
        rows += len(chunk)
        vehicle = role.get_indexer(chunk.Agent_ID)
        selected = vehicle >= 0
        v = vehicle[selected]
        minute = chunk.loc[selected, 'Time'].map(MINUTES)
        day = chunk.loc[selected, 'Day'].to_numpy(dtype=int) - 1
        value = chunk.loc[selected, 'SoC'].to_numpy() * 10000
        if (minute.isna().any() or not np.isfinite(value).all() or np.any((value < 0) | (value > 10000))
                or not np.allclose(value, np.rint(value), atol=1e-8, rtol=0)):
            raise ValueError(f'Invalid timestamp or SoC in {path}')
        ix = np.ravel_multi_index((day, minute.to_numpy(dtype=int), v), shape)
        if len(np.unique(ix)) != len(ix) or np.any(soc.flat[ix] != 65535):
            raise ValueError('Duplicated selected driver at a workday minute')
        soc.flat[ix] = np.rint(value).astype(np.uint16)
    if rows != DAYS * 1440 * fleet_count or np.any(soc == 65535):
        raise ValueError('Incomplete trajectories')
    state = pd.read_csv(folder / 'repeated_driver_states.csv')
    values = {k: state.loc[state.phase.eq(k)].pivot(index='day', columns='driver', values='soc')
              .loc[range(1, DAYS+1), ids].to_numpy() for k in ('opening', 'closing')}
    np.testing.assert_allclose(soc[:, -1, :] / 10000., values['closing'], rtol=0, atol=.000051)
    np.testing.assert_allclose(values['opening'], np.repeat(values['opening'][:1], DAYS, axis=0), rtol=0, atol=1e-12)
    return soc.astype(np.int16), values['opening']


def variation(soc, profile, early, late):
    n = soc.shape[-1]
    # Subtraction is safe in signed int16, since both inputs are in [0, 10000].
    hourly = soc.reshape(DAYS, 24, 60, n).mean(axis=(2, 3)) / 100.
    gap = np.abs(np.diff(soc, axis=0)).reshape(DAYS-1, 24, 60, n)
    adjacent_by_driver = gap.mean(axis=(1, 2)) / 100.
    hourly_gap = gap.mean(axis=(2, 3)) / 100.

    def block(days):
        # All six pairs within each four-day window, with no chosen reference day.
        first, last = days[0] - 2, days[-1] - 1
        pairs = [float(np.abs(soc[i] - soc[j]).mean()/100) for i, j in combinations(range(first, last+1), 2)]
        return dict(adjacent_pp=float(adjacent_by_driver[np.array(days)-2].mean()),
                    all_day_pairs_pp=float(np.mean(pairs)), daily_pair_values_pp=pairs)

    result = dict(vehicles=n, hourly_soc_percent=hourly.tolist(), hourly_adjacent_soc_gap_pp=hourly_gap.tolist(),
                  adjacent_pp=adjacent_by_driver.mean(axis=1).tolist(),
                  q25_adjacent_pp=np.quantile(adjacent_by_driver,.25,axis=1).tolist(),
                  q75_adjacent_pp=np.quantile(adjacent_by_driver,.75,axis=1).tolist(),
                  early=block(early), late=block(late))
    if profile.size:
        result['hourly_fleet_energy_kwh_per_ev'] = profile.tolist()
        result['daily_fleet_energy_mae_kwh_per_ev'] = np.abs(np.diff(profile, axis=0)).mean(axis=1).tolist()
    return result


def main():
    previous = read_json(OUT / 'figure6_ten_night_stability_data.json')
    protocol = HERE / 'protocol_scheduled.json'
    if checksum(protocol) != previous['protocol_sha256']:
        raise ValueError('Protocol does not match Figure 6')
    plan = read_json(protocol)
    early, late = (plan[p+'_adjacent_day_transitions'] for p in ('early','late'))
    assert early == [2,3,4] and late == [8,9,10]
    files = previous['arm_manifests']
    day1 = opening = cohort = None
    summary, records = {}, {}
    driver_days = pd.read_csv(HERE / 'results_scheduled/driver_days.csv')
    profiles = pd.read_csv(HERE / 'results_scheduled/hourly_profiles.csv')
    for arm in ARMS:
        mpath = Path(files[arm]['path'])
        m = read_json(mpath)
        if (checksum(mpath) != files[arm]['sha256'] or m['status'] != 'completed' or m['completed_steps'] != 14400
                or m['runtime']['seed'] != 42 or len(m['physical_days']) != 10):
            raise ValueError('Unexpected study run')
        ids = sorted(m['decision_population']['selected_vehicle_ids'])
        if len(ids) != 320 or (cohort is not None and cohort != ids):
            raise ValueError('Unequal driver rosters')
        cohort = ids
        arm_days = driver_days[driver_days.arm.eq(arm)]
        first = arm_days[arm_days.day.eq(1)].set_index('driver').loc[ids]
        active = first.kwh.gt(0).to_numpy()
        fleet_count = sum(m['decision_population']['policies'].values())
        values, initial = load_states(mpath.parent, ids, fleet_count)
        if day1 is None:
            day1, opening, active_reference = values[0].copy(), initial.copy(), active.copy()
        else:
            np.testing.assert_array_equal(day1, values[0])
            np.testing.assert_array_equal(opening, initial)
            np.testing.assert_array_equal(active_reference, active)
        samples = dict(all=np.ones(len(ids), dtype=bool), day1_chargers=active,
                       COMMUTER=first.role.eq('COMMUTER').to_numpy(), GIG_WORKER=first.role.eq('GIG_WORKER').to_numpy())
        summary[arm] = {}
        for name, members in samples.items():
            # The stored role curves exist only for the whole cohort and its two occupations.
            grp = profiles[profiles.arm.eq(arm) & profiles.role.eq(name)]
            energy_profile = (grp.pivot(index='day', columns='hour_start', values='mean_kwh_per_driver')
                              .loc[range(1,11), range(24)].to_numpy() if len(grp) else np.empty((10,0)))
            out = variation(values[:,:,members], energy_profile, early, late)
            day_table = arm_days[arm_days.driver.isin(first.index[members])]
            hourly_energy_gap = day_table.groupby('day').adjacent_hourly_mae_kwh.mean().loc[2:10].to_numpy()
            out['individual_hourly_energy_gap_kwh'] = hourly_energy_gap.tolist()
            summary[arm][name] = out
        records[arm] = {'manifest': str(mpath), 'manifest_sha256': checksum(mpath),
                        'trajectory': str(mpath.parent / 'agent_trajectories.csv'),
                        'vehicle_minutes': int(values.size)}
        print(arm, 'completed', flush=True)
    result = dict(seed=42, vehicles=len(cohort), days=DAYS, protocol_sha256=checksum(protocol),
                  arms=summary, sources=records, primary_cohort='all', early=early, late=late,
                  units='SoC percent for levels; percentage points for same-driver, same-minute absolute differences. '
                        'Each workday contains 1440 minute-end readings, 00:00 closes the last interval. '
                        'Percent is averaged across the 60 readings and all members, with equal weights. '
                        'The first workday has no preceding workday. Windows follow the existing protocol. '
                        'This analysis of SoC and the within-window pair checks are retrospective.')
    (OUT / 'ten_workday_state_profiles.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2),encoding='utf8')


if __name__ == '__main__':
    main()
