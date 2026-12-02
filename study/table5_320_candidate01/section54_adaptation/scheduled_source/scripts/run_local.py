"""Fast default experiment launcher; preserves config.py's scientific choices."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_support import (
    ABLATION_OVERRIDES, BASELINE_MODES, CASE_INPUT_OVERRIDES, NON_LLM_MODES, PAPER_ABLATION_FLAGS,
    TRAFFIC_ENGINES,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=['fast', 'baseline'])
    p.add_argument('--backend', choices=['libsumo', 'traci'])
    p.add_argument('--traffic-engine', choices=TRAFFIC_ENGINES, help='Road traffic engine (default: sumo)')
    p.add_argument('--sumo-background-routing', choices=['static', 'adaptive'],
                   help='Select SUMO routes for traffic-only vehicles at departure')
    p.add_argument('--sumo-threads', type=int, help='Threads for the SUMO microscopic engine (default: 1)')
    p.add_argument('--days', type=int)
    p.add_argument('--policy-vehicles', type=int, help='Apply the chosen policy to this many stratified EVs; the rest use rules')
    p.add_argument('--policy-cohort-seed', type=int, help='Keep the policy vehicle selection fixed across execution seeds')
    p.add_argument('--case', choices=['12nodes', 'nanjing'])
    p.add_argument('--input-set', choices=['foundation', 'legacy'])
    p.add_argument('--day-boundary', choices=['continuous', 'reset'],
                   help='Reset physical conditions daily by default or carry them continuously')
    p.add_argument('--workday-departures', choices=['fixed', 'adaptive'],
                   help='Keep input trip appointments or allow nightly departure-time replanning')
    for field in CASE_INPUT_OVERRIDES:
        p.add_argument('--' + field.replace('_', '-'), type=Path)
    p.add_argument('--scs-power-kw', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--concurrency', type=int)
    p.add_argument('--torch-threads', type=int)
    p.add_argument('--request-interval', type=float)
    p.add_argument('--api-timeout', type=float)
    p.add_argument('--start-hour', type=int)
    p.add_argument('--end-hour', type=int)
    p.add_argument('--step-minutes', type=int)
    p.add_argument('--sumo-step-length', type=float)
    p.add_argument('--server-slots', type=int)
    p.add_argument('--context-per-slot', type=int)
    p.add_argument('--precision', choices=['Q8_0', 'Q4_K_M'])
    p.add_argument('--speculative', choices=['none', 'ngram-simple'])
    p.add_argument('--compact-replies', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--output', type=Path)
    capture = p.add_mutually_exclusive_group()
    capture.add_argument('--resume-from', type=Path)
    capture.add_argument('--warmup-from', type=Path,
                         help='Share the first daytime trajectory before a night-learning ablation')
    p.add_argument('--baseline-mode', choices=BASELINE_MODES)
    for field in PAPER_ABLATION_FLAGS:
        p.add_argument('--' + field.replace('_', '-'), action='store_true')
    p.add_argument('--disable-optimizations', action='store_true')
    p.add_argument('--gui', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--memory', dest='memory', action='store_true', default=None)
    group.add_argument('--no-memory', dest='memory', action='store_false')
    p.add_argument('--plan', action='store_true', help='Show public settings without making API calls')
    p.add_argument('--measure', action='store_true', help='Run with method timers in addition to the manifest')
    args = p.parse_args()
    trace_directory = args.resume_from or args.warmup_from or os.environ.get('DUALSYS_REPLAY_FROM')
    if trace_directory:
        source = json.loads((Path(trace_directory) / 'run_manifest.json').read_text(encoding='utf-8'))
        if args.traffic_engine is None:
            args.traffic_engine = source['runtime'].get('traffic_engine', 'sumo')
        if args.input_set is None:
            args.input_set = source['runtime'].get('input_set', 'legacy')
        if args.day_boundary is None:
            args.day_boundary = source['scientific_settings']['simulation'].get('day_boundary', 'reset')
        if args.workday_departures is None:
            args.workday_departures = source['scientific_settings']['simulation'].get('workday_departures', 'adaptive')
        if args.sumo_threads is None:
            args.sumo_threads = source['runtime'].get('sumo_threads', 1)
        if args.sumo_background_routing is None:
            args.sumo_background_routing = source['scientific_settings']['simulation'].get('sumo_background_routing', 'static')
        if args.resume_from and source.get('shared_day_one') and not source.get('first_day_warmup'):
            p.error('The shared first day was interrupted. Use --warmup-from with the original full-model run.')
        os.environ.setdefault('DUALSYS_SCS_POWER_KW', str(source['scientific_settings']['station']['scs_max_power_kw']))
        for field, env in CASE_INPUT_OVERRIDES.items():
            path = Path(source['inputs'][field]['path'])
            if path.is_file():
                os.environ.setdefault(env, str(path))
        for field, env in ABLATION_OVERRIDES.items():
            os.environ.setdefault(env, str(int(source['scientific_settings']['ablation'].get(field, False))))
    if args.resume_from or args.warmup_from:
        science, runtime = source['scientific_settings'], source['runtime']
        local = science['local_llm']
        os.environ.setdefault('DUALSYS_QWEN_GGUF', local['gguf_file'])
        defaults = dict(days=science['simulation']['days'], case=runtime['case'], seed=runtime['seed'],
                        start_hour=science['simulation']['start_hour'], end_hour=science['simulation']['end_hour'],
                        step_minutes=science['simulation']['step_minutes'],
                        sumo_step_length=science['simulation']['sumo_step_length'],
                        server_slots=local['server_slots'], context_per_slot=local['context_per_slot'],
                        precision=local['precision'],
                        speculative=local.get('speculative', 'none'),
                        compact_replies=source.get('protocol', {}).get('compact_replies', False),
                        concurrency=runtime['concurrency'], torch_threads=runtime['torch_threads'],
                        profile=runtime['profile'], backend=runtime.get('sumo_backend', runtime['backend']),
                        request_interval=runtime['request_interval_s'],
                        policy_vehicles=science['simulation'].get('policy_vehicles'),
                        policy_cohort_seed=science['simulation'].get('policy_cohort_seed'),
                        baseline_mode=science['ablation']['baseline_mode'],
                        memory=not science['ablation']['disable_memory'])
        for name, value in defaults.items():
            if getattr(args, name) is None:
                setattr(args, name, value)
    if args.seed is not None and not 0 <= args.seed < 2 ** 32:
        p.error('seed must be 0..2^32-1')
    if args.policy_vehicles is not None and args.policy_vehicles < 0:
        p.error('policy vehicles must be nonnegative')
    if args.policy_cohort_seed is not None and not 0 <= args.policy_cohort_seed < 2 ** 32:
        p.error('policy cohort seed must be 0..2^32-1')
    if args.days is not None and args.days < 1:
        p.error('days must be positive')
    if args.sumo_threads is not None and args.sumo_threads < 1:
        p.error('SUMO thread count must be positive')
    if args.torch_threads is not None and not 1 <= args.torch_threads <= (os.cpu_count() or 1):
        p.error('torch threads must be within the logical CPU count')
    if args.api_timeout is not None and not 0 < args.api_timeout < float('inf'):
        p.error('API timeout must be positive and finite')
    mapping = {'profile': 'RUNTIME_PROFILE', 'backend': 'SUMO_BACKEND', 'sumo_threads': 'SUMO_THREADS', 'days': 'DAYS',
               'traffic_engine': 'TRAFFIC_ENGINE',
               'sumo_background_routing': 'SUMO_BACKGROUND_ROUTING',
               'case': 'CASE', 'seed': 'SEED', 'concurrency': 'CONCURRENCY',
               'input_set': 'INPUT_SET', 'day_boundary': 'DAY_BOUNDARY',
               'workday_departures': 'WORKDAY_DEPARTURES',
               'torch_threads': 'TORCH_THREADS', 'request_interval': 'REQUEST_INTERVAL_S',
               'api_timeout': 'API_TIMEOUT', 'start_hour': 'START_HOUR', 'end_hour': 'END_HOUR',
               'step_minutes': 'STEP_MINUTES', 'sumo_step_length': 'SUMO_STEP_LENGTH',
               'server_slots': 'SERVER_SLOTS', 'context_per_slot': 'CONTEXT_PER_SLOT', 'speculative': 'SPECULATIVE',
               'precision': 'QWEN_PRECISION',
               'scs_power_kw': 'SCS_POWER_KW',
               'output': 'OUTPUT_ROOT', 'resume_from': 'RESUME_FROM', 'warmup_from': 'WARMUP_FROM',
               'baseline_mode': 'BASELINE', 'policy_vehicles': 'POLICY_VEHICLES',
               'policy_cohort_seed': 'POLICY_COHORT_SEED'}
    for attr, variable in CASE_INPUT_OVERRIDES.items():
        mapping[attr] = variable.removeprefix('DUALSYS_')
    for attr, variable in mapping.items():
        value = getattr(args, attr)
        if value is not None:
            os.environ['DUALSYS_' + variable] = str(value.resolve() if isinstance(value, Path) else value)
    if args.memory is not None:
        os.environ['DUALSYS_NO_MEMORY'] = str(int(not args.memory))
    for field in PAPER_ABLATION_FLAGS:
        if getattr(args, field):
            os.environ[ABLATION_OVERRIDES[field]] = '1'
    if args.compact_replies is not None:
        os.environ['DUALSYS_COMPACT_REPLIES'] = str(int(args.compact_replies))
    if args.disable_optimizations:
        os.environ['DUALSYS_OPTIMIZE'] = '0'
    if args.gui:
        os.environ['DUALSYS_GUI'] = '1'
    sources = ('DUALSYS_REPLAY_FROM', 'DUALSYS_RESUME_FROM', 'DUALSYS_WARMUP_FROM')
    if sum(bool(os.environ.get(name)) for name in sources) > 1:
        p.error('Select one replay, resume, or shared warm-up source')
    if os.environ.get('DUALSYS_TRAFFIC_ENGINE') == 'uxsim':
        # Independent batch workers should not exhaust native solver threads
        # during import. Local inference still uses DUALSYS_TORCH_THREADS.
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.chdir(ROOT)
    from config import CONFIG
    executable = ROOT / '.venv/Scripts/python.exe'
    if not executable.exists():
        raise RuntimeError('Missing isolated environment; run setup.ps1 first')
    seed = CONFIG.generation.agents_seed
    env = os.environ.copy()
    env.update(PYTHONHASHSEED=str(seed), PYTHONIOENCODING='utf-8')
    if Path(sys.executable).resolve() != executable.resolve() or os.environ.get('PYTHONHASHSEED') != str(seed):
        return subprocess.run([str(executable), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT, env=env).returncode
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    from src.utils.run_record import runtime_settings
    print(json.dumps(runtime_settings(CONFIG), ensure_ascii=False, indent=2), flush=True)
    if args.plan:
        return 0
    if (CONFIG.ablation.baseline_mode not in NON_LLM_MODES and not CONFIG.llm.use_mock_llm
            and not os.environ.get("DUALSYS_REPLAY_FROM")):
        from src.utils.local_server import ensure_local_server
        ensure_local_server()
    import numpy as np
    import torch
    torch.set_num_threads(int(os.environ['DUALSYS_TORCH_THREADS']))
    random.seed(seed)
    np.random.seed(seed)
    if args.measure:
        from scripts import profile_runtime
        sys.argv = ['profile_runtime.py', '--output', str(Path(CONFIG.paths.results_dir).parent / 'runtime.json')]
        profile_runtime.main()
    else:
        from scripts.main import MultiAgentSimulation
        initialized = time.perf_counter()
        simulation = MultiAgentSimulation()
        simulation.recorder.manifest['world_init_s'] = time.perf_counter() - initialized
        started = time.perf_counter()
        asyncio.run(simulation.run())
        simulation.recorder.manifest['controller_wall_s'] = time.perf_counter() - started
        simulation.recorder.save()
        print(f'Run manifest: {simulation.recorder.manifest_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
