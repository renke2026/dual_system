"""Repeat actual native offers on matched inputs to measure the direction of a decision change."""
import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

from capture import HERE, SEEDS, read
from detour_intervention import HEADINGS
from model_choices import signature
from branch_replay import load_runtime, write_json
from forecast_check import cluster_ci


BASE = HERE / 'closed_loop'
ARMS = ('visible', 'omitted')


def records(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def design(seed):
    (proof,) = (BASE / f'full_{seed}').glob('attempt_*/verified.json')
    folder = proof.parent
    exposed = records(folder / 'native_paired_inputs.jsonl')
    first = {}
    for index, r in enumerate(exposed):
        if '[Scheduled later charge] After' in r['user']:
            first.setdefault(r['owner'], (index, r))
    jobs = []
    for owner, (index, r) in first.items():
        omitted = ''.join(line for line in r['user'].splitlines(keepends=True)
                          if not line.lstrip().startswith(HEADINGS))
        if omitted == r['user'] or '[Scheduled later charge] After' not in omitted:
            raise ValueError('The same later option must remain available')
        for rep in range(2):
            digest = hashlib.sha256(f'offer-repeat|{seed}|{owner}|{r["original"]}|{rep}'.encode()).digest()
            paired_seed = int.from_bytes(digest[:4], 'big') % (2**31-1)
            for arm in ARMS:
                user = r['user'] if arm == 'visible' else omitted
                jobs.append(dict(key=f'{index}/{rep}/{arm}', owner=owner, index=index, rep=rep, arm=arm,
                                 seed=paired_seed, system=r['system'], user=user))
    random.Random(3301 + seed).shuffle(jobs)
    return folder, jobs


async def collect_repeats(seed):
    folder, jobs = design(seed)
    profile = read(HERE.parent / 'workday_station_benchmark_final/run_status.json')['model']
    load_runtime(profile)
    from config import CONFIG
    from openai import APIConnectionError, APIStatusError
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server
    if ensure_local_server() != profile:
        raise ValueError('Local model profile differs')
    source = read(Path(read(folder / 'verified.json')['manifest']))['scientific_settings']
    settings = sampling_parameters()
    if (any(getattr(CONFIG.local_llm, k) != source['local_llm'][k]
            for k in ('top_p', 'top_k', 'repeat_penalty', 'max_new_tokens'))
            or CONFIG.llm.deepseek_temperature != source['llm']['deepseek_temperature']):
        raise ValueError('Use the sampling settings from the source run')
    ledger = folder / 'offer_repeats.jsonl'
    previous = {r['key']: r for r in records(ledger)} if ledger.exists() else {}
    signatures = {j['key']: signature(j) for j in jobs}
    if any(signatures[k] != r['request_hash'] for k, r in previous.items()):
        raise ValueError('A stored trial refers to a different prompt')
    gate = asyncio.Semaphore(2)
    async with make_async_client() as client:
        with ledger.open('a', encoding='utf-8', buffering=1) as log:
            async def request(j):
                if j['key'] in previous:
                    return
                async with gate:
                    for attempt in range(3):
                        try:
                            out = await client.chat.completions.create(
                                model=profile['model'], seed=j['seed'], response_format={'type': 'json_object'},
                                messages=[{'role': 'system', 'content': j['system']}, {'role': 'user', 'content': j['user']}],
                                temperature=source['llm']['deepseek_temperature'], **settings, timeout=180)
                            break
                        except (APIConnectionError, APIStatusError) as exc:
                            status = getattr(exc, 'status_code', None)
                            if attempt == 2 or status is not None and status < 500 and status not in (408, 429):
                                raise
                            await asyncio.sleep(2 ** attempt)
                (choice,) = out.choices
                result = {k: j[k] for k in ('key', 'owner', 'index', 'rep', 'arm', 'seed')}
                result.update(request_hash=signatures[j['key']], raw=choice.message.content,
                              finish=choice.finish_reason, tokens=out.usage.model_dump())
                log.write(json.dumps(result, ensure_ascii=False) + '\n')
            await asyncio.gather(*(request(j) for j in jobs))
    actual = records(ledger)
    if len(actual) != len(jobs) or {r['key'] for r in actual} != set(signatures):
        raise ValueError('Incomplete or repeated trial')
    print(seed, len(jobs)//4, 'first offers,', len(jobs), 'responses', flush=True)


def assess():
    profile = read(HERE.parent / 'workday_station_benchmark_final/run_status.json')['model']
    load_runtime(profile)
    from src.agent.planner import ActionOutput
    from closed_loop_result import compact
    events = []
    changes = Counter()
    totals = Counter()
    for seed in SEEDS:
        folder, jobs = design(seed)
        responses = {r['key']: r for r in records(folder/'offer_repeats.jsonl')}
        if len(jobs) != len(responses) or any(responses[j['key']]['request_hash'] != signature(j) for j in jobs):
            raise ValueError('Invalid request pairing')
        offers = defaultdict(dict)
        for j in jobs:
            r = responses[j['key']]
            action = compact(ActionOutput.parse_response, r['raw']) if r['finish'] == 'stop' else None
            if action is not None and action[0] not in ('START_TRIP', 'FIND_CHARGER', 'STAY_AND_WAIT'):
                action = None
            offers[(r['owner'], r['index'])][r['arm'], r['rep']] = action
            totals['calls'] += 1
            totals['tokens'] += r['tokens']['total_tokens']
            totals[r['arm']+'_calls'] += 1
            totals[r['arm']+'_invalid'] += int(action is None)
            totals[r['arm']+'_accepted'] += int(action is not None and action[0]=='STAY_AND_WAIT' and action[2])
        for (vehicle, index), actions in offers.items():
            totals['eligible_offers'] += 1
            if any(a is None for a in actions.values()):
                totals['offers_with_invalid'] += 1
                continue
            scored = {'vehicle': vehicle, 'seed': seed, 'index': index}
            for arm in ARMS:
                a = [actions[arm, i] for i in range(2)]
                scored[arm] = mean(int(v[0] == 'STAY_AND_WAIT' and v[2]) for v in a)
                scored[arm+'_immediate'] = mean(int(v[0] == 'FIND_CHARGER') for v in a)
                changes[arm+'_retake_diff'] += int(a[0] != a[1])
            events.append(scored)
    by_seed = {}
    for seed in SEEDS:
        group = [r for r in events if r['seed'] == seed]
        by_seed[str(seed)] = {'offers': len(group), **{a: mean(r[a] for r in group) for a in ARMS}}
    lower = {arm: totals[arm+'_accepted']/totals[arm+'_calls'] for arm in ARMS}
    upper = {arm: (totals[arm+'_accepted']+totals[arm+'_invalid'])/totals[arm+'_calls'] for arm in ARMS}
    summary = {'offers': len(events), 'unique_vehicles': len({r['vehicle'] for r in events}),
               'per_seed_offers': dict(Counter(r['seed'] for r in events)), 'usage': dict(totals),
               'accept_later_by_seed': by_seed,
               'accept_later': {a: mean(r[a] for r in events) for a in ARMS},
               'accept_difference_bounds_with_invalid_outputs': [lower['visible']-upper['omitted'],
                                                                 upper['visible']-lower['omitted']],
               'choose_immediate': {a: mean(r[a+'_immediate'] for r in events) for a in ARMS},
               'accept_later_visible_minus_omitted_ci95': cluster_ci(events, 'visible', 'omitted'),
               'choose_immediate_visible_minus_omitted_ci95': cluster_ci(events, 'visible_immediate', 'omitted_immediate'),
               'repeat_disagreement_counts': dict(changes), 'rows': events}
    write_json(HERE/'offer_response.json', summary)
    print({k: v for k, v in summary.items() if k != 'rows'})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, choices=SEEDS)
    args = p.parse_args()
    if args.seed is None:
        assess()
    else:
        asyncio.run(collect_repeats(args.seed))
