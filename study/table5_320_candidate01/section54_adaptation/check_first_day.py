"""Exercise the scoring pipeline on the actual first complete workday while the trial runs."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from analyze import HERE, read_json, score_arm, verify_nightly_costs


def day_one(source, dest):
    with source.open('rb') as data, dest.open('wb') as out:
        out.write(data.readline())
        for line in data:
            if not line.startswith(b'1,'):
                break
            out.write(line)


def main():
    batch = read_json(HERE / 'runs_scheduled/batch.json')['jobs']['full']
    path, = Path(batch['output']).glob('results/*/run_manifest.json')
    m = read_json(path)
    if not m.get('first_day_warmup'):
        raise RuntimeError('Day one has not been sealed')
    # The daytime checkpoint precedes night reflection. Midnight trip and open-session
    # records reach disk on the following controller flush, even after the checkpoint.
    grid_days = pd.read_csv(path.parent/'grid_intervals.csv', usecols=['Day']).Day
    if grid_days.max() < 2:
        raise RuntimeError('Waiting for the first day-two flush of the complete day-one session ledger')
    m['physical_days'] = m['physical_days'][:1]
    fleet = {v['id']: v for v in read_json(Path(m['inputs']['agents_file']['path']))}
    price = read_json(HERE / 'protocol_scheduled.json')['closing_battery_cny_per_kwh']
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for file in ('agent_loads.csv', 'charging_events.csv', 'grid_intervals.csv',
                     'activity_outcomes.csv', 'repeated_driver_states.csv'):
            day_one(path.parent / file, folder / file)
        # Reflections may contain quoted line breaks. Read the complete day-one
        # records only, while the second workday is still being written.
        with (path.parent/'raw_memories.csv').open(encoding='utf8',newline='') as src, (folder/'raw_memories.csv').open('w',encoding='utf8',newline='') as dest:
            reader=csv.DictReader(src)
            writer=csv.DictWriter(dest,fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                if row['Day']!='1':
                    break
                writer.writerow(row)
        df, hours = score_arm(folder, m, fleet, price, days=1)
        nightly=verify_nightly_costs(folder,df,m)
        raw = pd.read_csv(folder / 'charging_events.csv')
        matched = raw[raw.ID.isin(df.driver)]
        independent_paid = matched.Cost.sum()
        state = pd.read_csv(folder / 'repeated_driver_states.csv')
        stock = (state.soc * state.capacity_kwh).groupby(state.phase).sum()
        independently_adjusted = (independent_paid + price * (stock.opening - stock.closing))/len(df)
        if not np.isclose(df.adjusted_cost_cny.mean(), independently_adjusted, rtol=0, atol=1e-8):
            raise ValueError('Cost reconstructed in a different order does not agree')
        midnight_kw = pd.read_csv(folder / 'agent_loads.csv', usecols=['Time','Agent_ID','Load_kW'],
                                  chunksize=250_000)
        last_hour = sum(x.loc[x.Agent_ID.isin(df.driver) & (x.Time.gt('23:00')|x.Time.eq('00:00')), 'Load_kW'].sum()/60
                        for x in midnight_kw)
        if not np.isclose(hours[0,:,23].sum(), last_hour, rtol=0, atol=1e-8):
            raise ValueError('Midnight belongs to the last charged minute of this day')
        result = dict(scope='Common first workday, scoring verification only',
                      source_run=path.parent.name,seed=m['runtime']['seed'],
                      vehicles=len(df), scheduled=int(df.planned.sum()), completed=int(df.completed.sum()),
                      on_time=int(df.on_time.sum()), active=int(df.kwh.gt(0).sum()),
                      selected_hourly_meter_kwh=float(hours.sum()), billed_cny=float(independent_paid),
                      adjusted_cost_cny_per_driver=float(independently_adjusted),
                      last_hour_selected_kwh=float(last_hour), physical_first_day_steps=1440,
                      reflective_bills_checked=nightly['verified_driver_nights'],
                      with_positive_open_bill=nightly['with_positive_open_cost'],
                      already_incurred_open_cny=nightly['open_session_cost_cny'],
                      max_reflection_rounding_error_cny=nightly['rounding_error_max_cny'],
                      settled_market_purchase_cny_per_kwh=nightly['market_cny_per_kwh'][0])
    (HERE/'qa/scheduled_first_day_score.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
