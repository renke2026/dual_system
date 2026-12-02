"""Check the cost part of the station task on traces where every option meets the deadline."""
from math import ceil
from statistics import mean

from forecast_check import ARCHIVE, FOLDER, cluster_ci, deterministic, read, write_json


def score_cost(cases=None, folder=FOLDER):
    if cases is None:
        cases = read(ARCHIVE / 'contexts.json')
    scored = {row['id']: row for row in read(folder / 'paired_scores.json')}
    methods = ('sc_mnl', 'basic', 'rich', 'control', 'earliest')
    rows = []
    for c in cases:
        case_id = c['case_id']
        row = scored[case_id]
        if row['subset'] != 'all':
            continue
        choices = c['common_options']
        by_station = {o['station']: o for o in choices}
        fee_cents = {key: round(o['replay']['fee_cny'] * 100) for key, o in by_station.items()}
        minimum = min(fee_cents.values())
        assert all(o['replay']['arrival_activity_s'] <= c['deadlines_s']['original'] for o in choices)
        assert all(abs(o['replay']['terminal_soc'] - c['terminal_soc']) < 1e-8 for o in choices)
        first = min(choices, key=lambda o: (ceil(o['forecast']['arrival_activity_s']),
                                           round(o['forecast']['fee_cny'], 2)))['station']
        plans = {'sc_mnl': c['sc_mnl'], 'basic': {row['basic_choice']: 1},
                 'rich': {row['rich_choice']: 1}, 'control': deterministic(choices, c['deadlines_s']['original']),
                 'earliest': {first: 1}}
        outcome = {'id': case_id, 'vehicle': c['vehicle_id'], 'source': c['reference'],
                   'seed': c['reference_seed'], 'minimum_fee_cny': minimum / 100}
        for method, weights in plans.items():
            assert abs(sum(weights.values()) - 1) < 1e-9
            outcome[method] = sum(w * (fee_cents[s] - minimum) / 100 for s, w in weights.items())
            outcome[method + '_cheapest'] = sum(w for s, w in weights.items() if fee_cents[s] == minimum)
        rows.append(outcome)
    statistics = {m: {'mean_excess_fee_cny': mean(x[m] for x in rows),
                      'cheapest_share': mean(x[m + '_cheapest'] for x in rows)} for m in methods}
    report = {'definition': 'All original cases in the archived sweep where every offered branch reaches '
              'the following activity on time and with the same battery level. Currency rounded to cents '
              'in the trace replay. Cost in excess of the least costly branch. No shifted deadlines.',
              'n': len(rows), 'vehicles': len({r['vehicle'] for r in rows}), 'methods': statistics,
              'forecast_minus_basic_vehicle_cluster_ci95_cny': cluster_ci(rows, 'rich', 'basic'),
              'forecast_minus_sc_mnl_vehicle_cluster_ci95_cny': cluster_ci(rows, 'rich', 'sc_mnl'),
              'rows': rows}
    write_json(folder / 'service_cost.json', report)
    print({k: v for k, v in report.items() if k != 'rows'})


if __name__ == '__main__':
    score_cost()
