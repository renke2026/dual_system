"""Repeat a completed trajectory using captured replies, with zero LLM requests."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import datetime as dt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace-directory', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--backend', choices=['traci', 'libsumo'])
    p.add_argument('--sumo-threads', type=int, help='Override the captured thread count for an equivalence check')
    p.add_argument('--concurrency', type=int)
    p.add_argument('--preserve-delay', action='store_true')
    p.add_argument('--disable-optimizations', action='store_true')
    args = p.parse_args()
    source = args.trace_directory
    if source is None:
        candidates = []
        for root in (ROOT / 'results', ROOT / 'diagnostics'):
            for path in root.rglob('run_manifest.json'):
                metadata = json.loads(path.read_text(encoding='utf-8'))
                if metadata['status'] == 'completed' and metadata['kind'] in ('live_llm', 'live_llm_continuation'):
                    candidates.append(path)
        if not candidates:
            p.error('No completed real capture; run main.py first, or give --trace-directory')
        source = max(candidates, key=lambda path: path.stat().st_mtime).parent
    source = source.resolve()
    manifest = json.loads((source / 'run_manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'completed':
        p.error('Replay requires a completed capture')
    runtime, science = manifest['runtime'], manifest['scientific_settings']
    simulation, local = science['simulation'], science['local_llm']
    concurrency = args.concurrency or runtime['concurrency']
    if concurrency < runtime['concurrency']:
        p.error('Replay concurrency must cover the original cap to preserve reply completion order')
    output = args.output or ROOT / 'diagnostics' / ('replay_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    env = os.environ.copy()
    for name in ('DUALSYS_RESUME_FROM', 'DUALSYS_WARMUP_FROM', 'DUALSYS_BATCH_SLOT_DIR', 'DUALSYS_BATCH_API_BUDGET'):
        env.pop(name, None)
    env.update(DUALSYS_REPLAY_FROM=str(source), DUALSYS_REPLAY_DELAY_SCALE='1' if args.preserve_delay else '0',
               DUALSYS_NO_MEMORY=str(int(science['ablation']['disable_memory'])),
               DUALSYS_BASELINE=science['ablation']['baseline_mode'],
               DUALSYS_QWEN_GGUF=local['gguf_file'],
               DUALSYS_COMPACT_REPLIES=str(int(manifest.get('protocol', {}).get('compact_replies', False))),
               PYTHONIOENCODING='utf-8')
    for key, variable in {'baseline_no_cognitive_state': 'NO_COG', 'disable_pydantic_validation': 'NO_PYDANTIC',
                           'disable_fsm_intercept': 'NO_FSM', 'uniform_persona': 'UNIFORM_PERSONA',
                           'uniform_numeric_params': 'UNIFORM_PARAMS'}.items():
        env['DUALSYS_' + variable] = str(int(science['ablation'][key]))
    command = [str(ROOT / '.venv/Scripts/python.exe'), str(ROOT / 'scripts/run_local.py'),
               '--days', str(simulation['days']), '--case', runtime['case'], '--seed', str(runtime['seed']),
               '--traffic-engine', runtime.get('traffic_engine', 'sumo'),
               '--start-hour', str(simulation['start_hour']), '--end-hour', str(simulation['end_hour']),
               '--step-minutes', str(simulation['step_minutes']), '--sumo-step-length', str(simulation['sumo_step_length']),
               '--server-slots', str(local['server_slots']), '--context-per-slot', str(local['context_per_slot']),
               '--precision', local['precision'],
               '--speculative', local.get('speculative', 'none'),
               '--concurrency', str(concurrency), '--torch-threads', str(runtime['torch_threads']),
               '--backend', args.backend or runtime.get('sumo_backend', runtime['backend']),
               '--output', str(output.resolve())]
    if args.sumo_threads is not None:
        command += ['--sumo-threads', str(args.sumo_threads)]
    if simulation.get('policy_vehicles') is not None:
        command += ['--policy-vehicles', str(simulation['policy_vehicles'])]
    if simulation.get('policy_cohort_seed') is not None:
        command += ['--policy-cohort-seed', str(simulation['policy_cohort_seed'])]
    if args.disable_optimizations:
        command.append('--disable-optimizations')
    print('Development replay: captured replies; zero new API requests.', flush=True)
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == '__main__':
    raise SystemExit(main())
