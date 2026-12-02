"""Run independent experiments in separate processes with a shared API budget.

Plan by default. A job JSON is a list of objects with name, seed, days, case,
baseline_mode, memory, compact_replies, start_hour and end_hour (only name is required).
Repeating the same command skips completed jobs and resumes interrupted prefixes.
"""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_support import ABLATION_OVERRIDES, CASE_INPUT_OVERRIDES, PAPER_ABLATION_FLAGS

JOB_VALUE_OPTIONS = ('seed', 'days', 'case', 'baseline_mode', 'start_hour', 'end_hour',
                     'workday_departures',
                     'scs_power_kw', 'day_boundary', 'input_set', 'policy_vehicles', 'policy_cohort_seed', 'traffic_engine',
                     'sumo_background_routing', *CASE_INPUT_OVERRIDES)
BATCH_ABLATION_FLAGS = (*PAPER_ABLATION_FLAGS, 'uniform_persona', 'uniform_numeric_params')
JOB_BOOL_OPTIONS = ('memory', 'compact_replies', *BATCH_ABLATION_FLAGS)


def process_alive(pid):
    if os.name == 'nt':
        # os.kill(pid, 0) is not a safe existence test on Windows.
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


async def run(args, jobs, state):
    from config import CONFIG
    from src.utils.run_record import source_fingerprints

    slots = asyncio.Semaphore(args.workers)
    budget = state['effective_api_budget']
    fingerprints = source_fingerprints(ROOT)

    async def one(job):
        item = state['jobs'][job['name']]
        if item['status'] == 'completed':
            return
        async with slots:
            previous = Path(item['output']) if item.get('output') else None
            item['attempt'] = item.get('attempt', 0) + 1
            output = args.output / job['name'] / f'attempt_{item["attempt"]}'
            output.mkdir(parents=True, exist_ok=False)
            command = [str(ROOT / '.venv/Scripts/python.exe'), str(ROOT / 'scripts/run_local.py'),
                       '--concurrency', str(budget), '--torch-threads', '4', '--output', str(output),
                       '--precision', state['precision']]
            for key in JOB_VALUE_OPTIONS:
                if key in job:
                    command += ['--' + key.replace('_', '-'), str(job[key])]
            if 'memory' in job:
                command.append('--memory' if job['memory'] else '--no-memory')
            if 'compact_replies' in job:
                command.append('--compact-replies' if job['compact_replies'] else '--no-compact-replies')
            resumed = False
            if previous:
                manifests = list(previous.glob('results/*/run_manifest.json'))
                if len(manifests) == 1:
                    source = json.loads(manifests[0].read_text(encoding='utf-8'))
                    incomplete_warmup = source.get('shared_day_one') and not source.get('first_day_warmup')
                    matches_parent = True
                    if job.get('warmup_job'):
                        prior_parent = (source.get('shared_day_one') or {}).get('source')
                        parent_output = Path(state['jobs'][job['warmup_job']]['output']).resolve()
                        matches_parent = bool(prior_parent and Path(prior_parent).resolve().parent.parent == parent_output)
                    if (source['kind'] in ('live_llm', 'live_llm_continuation')
                            and source['source_sha256'] == fingerprints
                            and not incomplete_warmup and matches_parent
                            and source['runtime']['concurrency'] <= budget):
                        command += ['--resume-from', str(manifests[0].parent)]
                        resumed = True
            if not resumed and job.get('warmup_job'):
                reference = state['jobs'][job['warmup_job']]
                if reference['status'] == 'completed':
                    manifests = list(Path(reference['output']).glob('results/*/run_manifest.json'))
                    if len(manifests) == 1:
                        source = json.loads(manifests[0].read_text(encoding='utf-8'))
                        if (source['kind'] in ('live_llm', 'live_llm_continuation') and source.get('first_day_warmup')
                                and source['source_sha256'] == fingerprints
                                and source['runtime']['concurrency'] == budget):
                            command += ['--warmup-from', str(manifests[0].parent)]
                            item['warmup_from'] = str(manifests[0].parent)
                if '--warmup-from' not in command:
                    item.update(status='blocked', reason='The required matching first workday is unavailable.')
                    save(args.output / 'batch.json', state)
                    return
            item.update(status='running', output=str(output), started_at=time.time())
            save(args.output / 'batch.json', state)
            env = os.environ.copy()
            env['PYTHONHASHSEED'] = str(job.get('seed', CONFIG.generation.agents_seed))
            env['PYTHONIOENCODING'] = 'utf-8'
            env['DUALSYS_BATCH_SLOT_DIR'] = str(args.output / '.llm_slots')
            env['DUALSYS_BATCH_API_BUDGET'] = str(budget)
            for field in BATCH_ABLATION_FLAGS:
                if field in job:
                    env[ABLATION_OVERRIDES[field]] = str(int(job[field]))
            for key in ('DUALSYS_REPLAY_FROM', 'DUALSYS_RESUME_FROM', 'DUALSYS_WARMUP_FROM'):
                env.pop(key, None)
            with (output / 'stdout.log').open('wb') as stdout, (output / 'stderr.log').open('wb') as stderr:
                process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
                item['pid'] = process.pid
                save(args.output / 'batch.json', state)
                try:
                    code = await process.wait()
                except BaseException:
                    if process.returncode is None:
                        if os.name == 'nt':
                            subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'], capture_output=True,
                                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                        else:
                            process.terminate()
                        await process.wait()
                    item['status'] = 'interrupted'
                    save(args.output / 'batch.json', state)
                    raise
            manifests = list(output.glob('results/*/run_manifest.json'))
            complete = len(manifests) == 1 and json.loads(manifests[0].read_text(encoding='utf-8'))['status'] == 'completed'
            item.update(status='completed' if code == 0 and complete else 'failed', exit_code=code, finished_at=time.time())
            save(args.output / 'batch.json', state)
            print(job['name'] + ': ' + item['status'], flush=True)

    async def run_after_reference(job, reference):
        if reference is not None:
            await reference
            if state['jobs'][job['warmup_job']]['status'] != 'completed':
                state['jobs'][job['name']].update(status='blocked', reason='The reference job did not complete.')
                save(args.output / 'batch.json', state)
                return
        await one(job)

    scheduled = {}
    for job in jobs:
        reference = scheduled.get(job.get('warmup_job'))
        scheduled[job['name']] = asyncio.create_task(run_after_reference(job, reference))
    await asyncio.gather(*scheduled.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--api-budget', type=int, default=4)
    p.add_argument('--server-slots', type=int)
    p.add_argument('--context-per-slot', type=int)
    p.add_argument('--precision', choices=['Q8_0', 'Q4_K_M'])
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    for arg, variable in [('server_slots', 'SERVER_SLOTS'), ('context_per_slot', 'CONTEXT_PER_SLOT'),
                          ('precision', 'QWEN_PRECISION')]:
        value = getattr(args, arg)
        if value is not None:
            os.environ['DUALSYS_' + variable] = str(value)
    if not 1 <= args.workers <= 8 or not 1 <= args.api_budget <= 256:
        p.error('workers=1..8; API budget=1..256')
    jobs = json.loads(args.jobs.read_text(encoding='utf-8'))
    allowed = {'name', 'warmup_job', *JOB_VALUE_OPTIONS, *JOB_BOOL_OPTIONS}
    if not isinstance(jobs, list) or not jobs or not all(isinstance(job, dict) for job in jobs):
        p.error('The job file must be a nonempty JSON list of objects')
    names = set()
    for job in jobs:
        if set(job) - allowed or not re.fullmatch(r'[A-Za-z0-9_-]+', job.get('name', '')) or job['name'] in names:
            p.error('Each job needs a unique ASCII name and only documented fields')
        for key in JOB_BOOL_OPTIONS:
            if key in job and not isinstance(job[key], bool):
                p.error(f'{key} must be a JSON boolean')
        if 'warmup_job' in job and (not isinstance(job['warmup_job'], str) or job['warmup_job'] not in names):
            p.error('warmup_job must name an earlier job in the list')
        names.add(job['name'])
    args.output = args.output.resolve()
    args.output.mkdir(exist_ok=True, parents=True)
    signature = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
    state_path = args.output / 'batch.json'
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding='utf-8'))
        if state['jobs_sha256'] != signature:
            p.error('This output directory belongs to a different immutable job list')
        # Avoid starting a second coordinator against the same result directory.
        if state.get('coordinator_pid'):
            if process_alive(state['coordinator_pid']):
                p.error('The existing batch coordinator is still running')
    else:
        state = dict(jobs_sha256=signature, jobs={job['name']: dict(status='pending') for job in jobs})
    from config import CONFIG
    precision = CONFIG.local_llm.precision
    if 'DUALSYS_QWEN_PRECISION' not in os.environ:
        if state_path.exists():
            precision = state.get('precision', 'Q8_0')
        elif any(job.get('case', CONFIG.paths.case_name) != '12nodes' for job in jobs):
            precision = 'Q8_0'
    if state_path.exists() and state.get('precision', 'Q8_0') != precision:
        p.error('This batch directory uses a different quantization. Choose a fresh output directory.')
    budget = min(args.api_budget, CONFIG.local_llm.server_slots)
    print(json.dumps(dict(jobs=len(jobs), workers=args.workers, requested_api_budget=args.api_budget,
                          shared_api_budget=budget, server_slots=CONFIG.local_llm.server_slots,
                          precision=precision, output=str(args.output)), ensure_ascii=False), flush=True)
    if not args.run:
        return 0
    state['coordinator_pid'] = os.getpid()
    state['api_budget'] = args.api_budget
    state['effective_api_budget'] = budget
    state['precision'] = precision
    save(state_path, state)
    try:
        asyncio.run(run(args, jobs, state))
    finally:
        state['coordinator_pid'] = None
        save(state_path, state)
    return 0 if all(j['status'] == 'completed' for j in state['jobs'].values()) else 1


if __name__ == '__main__':
    raise SystemExit(main())
