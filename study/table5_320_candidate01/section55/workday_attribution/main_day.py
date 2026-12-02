"""Compile Section 5.5 from the pre-existing main workday (42) only."""
from collections import Counter
import json
from math import comb
from pathlib import Path

from capture import HERE, original, read, sha
from closed_loop_result import aggregate
from forecast_check import assess
from model_choices import signature
from service_cost import score_cost
from summarize_choices import report
from branch_replay import write_json


MAIN = 42
OUTPUT = HERE / 'main_day_42'


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def schedule_evidence():
    bank = HERE / 'original_schedule'
    folder = OUTPUT / 'scheduled_stops'
    folder.mkdir(exist_ok=True)
    cases = [c for c in read(bank/'contexts.json') if c['reference_seed'] == MAIN]
    ids = {c['case_id'] for c in cases}
    requests = [r for r in read(bank/'requests.json') if int(r['key'].split('/')[0]) in ids]
    signatures = {r['key']: signature(r) for r in requests}
    replies = [r for r in lines(bank/'qwen.jsonl') if r['key'] in signatures]
    if (len(replies) != 2*len(ids) or {r['key'] for r in replies} != set(signatures)
            or any(r['request_hash'] != signatures[r['key']] for r in replies)):
        raise ValueError('Incomplete main-day station alternatives')
    source = read(bank/'bank/protocol.json')
    refs = [r for r in source['reference_runs'] if r['seed']==MAIN]
    if len(refs)!=2 or any(sha(Path(r['manifest'])) != r['manifest_sha256'] for r in refs):
        raise ValueError('Invalid reference for the main day')
    flow = Counter()
    for r in refs:
        flow.update(r['flow'])
    if flow['qualified'] != len(cases):
        raise ValueError('Main-day sampling flow is inconsistent')
    write_json(folder/'contexts.json', cases)
    write_json(folder/'requests.json', requests)
    with (folder/'qwen.jsonl').open('w', encoding='utf-8') as stream:
        for row in replies:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    assess(cases, folder)
    score_cost(cases, folder)
    return {'visits': sum(flow.values()), 'flow': dict(flow), 'cases': len(cases),
            'vehicles': len({c['vehicle_id'] for c in cases}), 'source_runs': refs}


def native_schedule_matrix(run):
    source = lines(run/'native_paired_inputs.jsonl')
    answers = {r['index']: r for r in lines(run/'native_paired_responses.jsonl')}
    first = {}
    for idx, row in enumerate(source):
        if '[Scheduled later charge] After' in row['user']:
            first.setdefault(row['owner'], (idx, row))
    counts = [[0, 0], [0, 0]]
    pairs = []
    for driver, (idx, row) in first.items():
        answer = answers[idx]
        if row['original'] != answer['original'] or driver != answer['owner']:
            raise ValueError('Driver or matched request changed')
        actions = [answer[arm] for arm in ('omitted','visible')]
        disposition = []
        for action in actions:
            if action and action[0] == 'FIND_CHARGER' and action[1]:
                disposition.append(0)
            elif action and action[0]=='STAY_AND_WAIT' and action[2] is True:
                disposition.append(1)
            else:
                raise ValueError('A native first offer has a third outcome; report it separately')
        counts[disposition[0]][disposition[1]] += 1
        pairs.append({'vehicle': driver, 'index': idx, 'prompt_hash': row['original'],
                      'original_inference_seed': row['seed'], 'omitted': actions[0], 'visible': actions[1]})
    switch = counts[0][1] + counts[1][0]
    p_exact = min(1,2*sum(comb(switch,i) for i in range(min(counts[0][1],counts[1][0])+1))/2**switch) if switch else 1
    return {'frame':'First actually offered later-charge plan per driver on the main-day forecast-omission trace. '
            'The original native request is evaluated with and without its station forecast lines on the same '
            'state, using the paired inference key of the main day. One response per condition is scored.',
            'axes': 'Rows omitted, columns visible. 0=seek a charger now, 1=accept the offered later-charge plan.',
            'vehicles': len(first), 'counts': counts, 'paired_exact_mcnemar_p_two_sided': p_exact, 'pairs': pairs}


def main():
    OUTPUT.mkdir(exist_ok=True)
    station_choices = report((MAIN,))
    write_json(OUTPUT/'station_choices.json', station_choices)
    whole = aggregate((MAIN,))
    daily = whole['per_seed'][str(MAIN)]
    (proof,) = (HERE/'closed_loop'/f'full_{MAIN}').glob('attempt_*/verified.json')
    snapshots = {}
    for arm in ('full','sc_mnl'):
        (r,) = (HERE/'captures'/f'{arm}_{MAIN}').glob('attempt_*/verified.json')
        snapshots[arm] = read(r)
        if not all(snapshots[arm]['matched'].values()):
            raise ValueError('Reference trajectory is not reproducible')
    sources = [original(MAIN,'full'), original(MAIN,'sc_mnl'), Path(read(proof)['manifest'])]
    manifests = [read(p) for p in sources]
    if (any(m['runtime']['seed'] != MAIN or m['completed_steps'] != 1440 or
            m['distribution_network']['days'][0]['solver_steps'] != {'optimal':1440} for m in manifests)
            or len({tuple(sorted(m['decision_population']['selected_vehicle_ids'])) for m in manifests}) != 1
            or len({signature({k:v['sha256'] for k,v in m['inputs'].items()}) for m in manifests}) != 1):
        raise ValueError('The three arms must use the same completed main workday')
    matrix = native_schedule_matrix(proof.parent)
    write_json(OUTPUT/'native_first_offers.json', matrix)
    scheduled = schedule_evidence()
    write_json(OUTPUT/'results.json', {'simulation_seed': MAIN, 'simulated_hours':24,
               'same_320_vehicles':len(manifests[0]['decision_population']['selected_vehicle_ids']),
               'manifests':[str(p) for p in sources], 'exact_capture_checks':snapshots,
               'new_closed_loop_run':read(proof), 'whole_day':daily, 'native_proposals':whole['native_proposals'],
               'native_controls':whole['native_controls'], 'station_consequence_sample':scheduled,
               'native_first_offer_matrix':matrix['counts'], 'first_offer_p':matrix['paired_exact_mcnemar_p_two_sided']})
    print('Main-day workday checks passed:', MAIN, station_choices['all']['events'], scheduled['cases'], matrix['counts'])


if __name__=='__main__':
    main()
