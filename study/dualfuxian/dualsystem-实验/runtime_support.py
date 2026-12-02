"""Runtime-only controls shared by IDE, CLI, TraCI and libsumo launches."""

import os
from pathlib import Path
import shutil
import hashlib
import subprocess

ROOT = Path(__file__).resolve().parent
PRESETS = {
    'fast': {'concurrency': 4, 'request_interval_s': 0.0, 'backend': 'libsumo'},
    'baseline': {'concurrency': 5, 'request_interval_s': 0.1, 'backend': 'traci'},
}
CASE_INPUT_OVERRIDES = {
    'agents_file': 'DUALSYS_AGENTS_FILE',
    'grid_file': 'DUALSYS_GRID_FILE',
    'net_file': 'DUALSYS_NET_FILE',
    'npcs_file': 'DUALSYS_NPCS_FILE',
    'station_file': 'DUALSYS_STATION_FILE',
    'taz_file': 'DUALSYS_TAZ_FILE',
    'type_file': 'DUALSYS_TYPE_FILE',
}
ABLATION_OVERRIDES = {
    'baseline_no_cognitive_state': 'DUALSYS_NO_COG',
    'disable_pydantic_validation': 'DUALSYS_NO_PYDANTIC',
    'disable_fsm_intercept': 'DUALSYS_NO_FSM',
    'uniform_persona': 'DUALSYS_UNIFORM_PERSONA',
    'uniform_numeric_params': 'DUALSYS_UNIFORM_PARAMS',
    'disable_memory': 'DUALSYS_NO_MEMORY',
    'no_negative_bias': 'DUALSYS_NO_NEGATIVE_BIAS',
    'fixed_personality': 'DUALSYS_FIXED_PERSONALITY',
    'no_distillation': 'DUALSYS_NO_DISTILLATION',
    'freeze_nightly_learning': 'DUALSYS_FREEZE_NIGHTLY_LEARNING',
    'reset_cross_day_cognition': 'DUALSYS_RESET_CROSS_DAY_COGNITION',
    'disable_curtailment': 'DUALSYS_DISABLE_CURTAILMENT',
    'paper_event_gate': 'DUALSYS_PAPER_EVENT_GATE',
    'event_physical_protocol': 'DUALSYS_EVENT_PHYSICAL_PROTOCOL',
    'seed_local_inference': 'DUALSYS_SEED_LOCAL_INFERENCE',
    'enforce_station_occupancy': 'DUALSYS_ENFORCE_STATION_OCCUPANCY',
    'rule_fcs_complete': 'DUALSYS_RULE_FCS_COMPLETE',
    'rule_proactive_charging': 'DUALSYS_RULE_PROACTIVE_CHARGING',
    'workplace_preferred_fill': 'DUALSYS_WORKPLACE_PREFERRED_FILL',
    'workplace_dwell_fill': 'DUALSYS_WORKPLACE_DWELL_FILL',
    'enforce_action_constraints': 'DUALSYS_ENFORCE_ACTION_CONSTRAINTS',
    'correct_schedule_context': 'DUALSYS_CORRECT_SCHEDULE_CONTEXT',
    'case_incremental_charge_delay': 'DUALSYS_CASE_INCREMENTAL_CHARGE_DELAY',
}
PAPER_ABLATION_FLAGS = ('no_negative_bias', 'fixed_personality', 'no_distillation', 'paper_event_gate',
                        'event_physical_protocol', 'seed_local_inference', 'enforce_station_occupancy', 'rule_fcs_complete',
                        'rule_proactive_charging', 'workplace_preferred_fill', 'workplace_dwell_fill',
                        'enforce_action_constraints',
                        'correct_schedule_context',
                        'case_incremental_charge_delay', 'freeze_nightly_learning', 'reset_cross_day_cognition',
                        'disable_curtailment')
BASELINE_MODES = ('full', 'event_llm', 'mnl', 'pure_rule', 'continuous_llm')
NON_LLM_MODES = ('mnl', 'pure_rule')
TRAFFIC_ENGINES = ('sumo', 'uxsim')


def runtime_preset(name=None):
    name = name or os.environ.get('DUALSYS_RUNTIME_PROFILE', 'fast')
    if name not in PRESETS:
        raise ValueError('DUALSYS_RUNTIME_PROFILE must be fast or baseline')
    return dict(PRESETS[name])


def configure_runtime(config):
    preset = runtime_preset()
    config.runtime_profile = os.environ.get('DUALSYS_RUNTIME_PROFILE', 'fast')
    config.simulation.max_api_concurrency = int(os.environ.get('DUALSYS_CONCURRENCY', preset['concurrency']))
    config.llm.deepseek_request_interval_s = float(os.environ.get('DUALSYS_REQUEST_INTERVAL_S', preset['request_interval_s']))
    if not 1 <= config.simulation.max_api_concurrency <= 256:
        raise ValueError('Concurrency must be 1..256')
    if not 0 <= config.llm.deepseek_request_interval_s < float('inf'):
        raise ValueError('Request interval must be finite and nonnegative')
    backend = os.environ.get('DUALSYS_SUMO_BACKEND', preset['backend'])
    if config.simulation.sumo_gui:
        backend = 'traci'
    if backend not in ('traci', 'libsumo'):
        raise ValueError('Backend must be traci or libsumo')
    os.environ['DUALSYS_SUMO_BACKEND'] = backend
    config.simulation.traffic_engine = os.environ.get('DUALSYS_TRAFFIC_ENGINE', config.simulation.traffic_engine)
    if config.simulation.traffic_engine not in TRAFFIC_ENGINES:
        raise ValueError('Traffic engine must be sumo or uxsim')
    if config.simulation.traffic_engine == 'uxsim' and config.simulation.sumo_gui:
        raise ValueError('The traffic GUI is available with --traffic-engine sumo')
    config.simulation.sumo_threads = int(os.environ.get('DUALSYS_SUMO_THREADS', config.simulation.sumo_threads))
    if config.simulation.sumo_threads < 1:
        raise ValueError('SUMO thread count must be positive')
    config.simulation.sumo_background_routing = os.environ.get(
        'DUALSYS_SUMO_BACKGROUND_ROUTING', config.simulation.sumo_background_routing)
    if config.simulation.sumo_background_routing not in ('static', 'adaptive'):
        raise ValueError('SUMO background routing must be static or adaptive')
    for field, env in CASE_INPUT_OVERRIDES.items():
        if env in os.environ:
            path = Path(os.environ[env]).resolve(strict=True)
            if not path.is_file():
                raise ValueError(f'{env} must identify a regular input file')
            setattr(config.paths, field, str(path))
    scs_default = 10.0 if config.paths.case_name == 'nanjing' else config.station.scs_max_power_kw
    config.station.scs_max_power_kw = float(os.environ.get('DUALSYS_SCS_POWER_KW', scs_default))
    if not 0 < config.station.scs_max_power_kw < float('inf'):
        raise ValueError('SCS power must be positive and finite')
    if os.environ.get('DUALSYS_OUTPUT_ROOT'):
        directory = Path(os.environ['DUALSYS_OUTPUT_ROOT']).resolve()
        config.paths.results_dir = str(directory / 'results')
        config.paths.sumo_log = str(directory / 'sumo.log')
        directory.mkdir(parents=True, exist_ok=True)
    for attr, env in [('start_hour', 'DUALSYS_START_HOUR'), ('end_hour', 'DUALSYS_END_HOUR'),
                      ('step_minutes', 'DUALSYS_STEP_MINUTES')]:
        if env in os.environ:
            setattr(config.simulation, attr, int(os.environ[env]))
    if 'DUALSYS_SUMO_STEP_LENGTH' in os.environ:
        config.simulation.sumo_step_length = float(os.environ['DUALSYS_SUMO_STEP_LENGTH'])
    # Validate the clock before launching SUMO or the model server.
    sim = config.simulation
    sim.day_boundary = os.environ.get('DUALSYS_DAY_BOUNDARY', sim.day_boundary)
    sim.workday_departures = os.environ.get('DUALSYS_WORKDAY_DEPARTURES', sim.workday_departures)
    if sim.workday_departures not in ('fixed', 'adaptive'):
        raise ValueError('Workday departures must be fixed or adaptive')
    if 'DUALSYS_POLICY_VEHICLES' in os.environ:
        sim.policy_vehicles = int(os.environ['DUALSYS_POLICY_VEHICLES'])
    if 'DUALSYS_POLICY_COHORT_SEED' in os.environ:
        sim.policy_cohort_seed = int(os.environ['DUALSYS_POLICY_COHORT_SEED'])
        if not 0 <= sim.policy_cohort_seed < 2 ** 32:
            raise ValueError('Policy cohort seed must be 0..2^32-1')
    if sim.day_boundary not in ('continuous', 'reset'):
        raise ValueError('Day boundary must be continuous or reset')
    if sim.days < 1:
        raise ValueError('Days must be positive')
    _ = sim.steps_per_day, sim.traffic_ticks_per_step
    for day in range(sim.days):
        sim.steps_in_window(*sim.day_window(day, sim.days))
    config.compact_replies = os.environ.get('DUALSYS_COMPACT_REPLIES', '0') == '1'
    for name, value in {
        'HF_HOME': str(ROOT / '.cache/huggingface'), 'HF_HUB_DISABLE_XET': '1',
        'ANONYMIZED_TELEMETRY': 'False', 'DUALSYS_TORCH_THREADS': '4',
        'DUALSYS_OPTIMIZE': '1', 'DUALSYS_API_TIMEOUT': '180',
        'DUALSYS_SDK_RETRIES': '0', 'DUALSYS_STRICT_API': '1', 'DUALSYS_ENFORCE_API_CONCURRENCY': '1',
    }.items():
        os.environ.setdefault(name, value)
    local = config.local_llm
    precision = os.environ.get('DUALSYS_QWEN_PRECISION')
    if precision is None and config.paths.case_name == '12nodes' and config.runtime_profile == 'fast':
        precision = 'Q4_K_M'
    if precision is not None:
        local.precision = precision
    if local.precision not in ('Q8_0', 'Q4_K_M'):
        raise ValueError('Local Qwen precision must be Q8_0 or Q4_K_M')
    if precision is not None:
        local.gguf_file = str(ROOT / f'.cache/local_models/{local.model_name}.{local.precision}.gguf')
    for attribute, name in [('base_url', 'DUALSYS_LLM_BASE_URL'), ('source_model_dir', 'DUALSYS_QWEN_SOURCE'),
                            ('gguf_file', 'DUALSYS_QWEN_GGUF'), ('speculative', 'DUALSYS_SPECULATIVE')]:
        if name in os.environ:
            setattr(local, attribute, os.environ[name])
    for attribute, name in [('server_slots', 'DUALSYS_SERVER_SLOTS'), ('context_per_slot', 'DUALSYS_CONTEXT_PER_SLOT')]:
        if name in os.environ:
            setattr(local, attribute, int(os.environ[name]))
    if not 1 <= local.server_slots <= 256 or local.context_per_slot < 1:
        raise ValueError('Local server slots must be 1..256 with a positive context per slot')
    if local.speculative not in ('none', 'ngram-simple'):
        raise ValueError('Speculative mode must be none or ngram-simple')
    config.llm.deepseek_model = local.model_name  # compatibility for existing analysis scripts
    config.llm.gemini_model = local.model_name
    config.memory.reflect_model = local.model_name



def native_path(path):
    """Use the same existing file via its NTFS alias for SUMO's native reader."""
    value = os.fspath(path)
    if os.name != 'nt' or value.isascii():
        return value
    import ctypes
    target = Path(value).resolve()
    existing = target if target.exists() else target.parent
    buffer = ctypes.create_unicode_buffer(32768)
    count = ctypes.windll.kernel32.GetShortPathNameW(str(existing), buffer, len(buffer))
    if count and count < len(buffer):
        result = Path(buffer.value) if target.exists() else Path(buffer.value) / target.name
        if str(result).isascii():
            return str(result)
    # Some D: volumes disable NTFS short names. An ASCII junction addresses
    # exactly the same files, without copying or moving the user's project.
    try:
        relative = target.relative_to(ROOT.resolve())
    except ValueError as error:
        raise OSError(f'SUMO path is outside the project and has no ASCII alias: {target}') from error
    parent = next((p for p in ROOT.parents if str(p).isascii()), None)
    if parent is None:
        raise OSError('Cannot find an ASCII parent directory for the SUMO alias')
    alias = parent / ('.sumo_' + hashlib.sha256(str(ROOT).encode()).hexdigest()[:10])
    if alias.exists():
        if alias.resolve() != ROOT.resolve():
            raise OSError(f'Existing SUMO alias points elsewhere: {alias}')
    else:
        env = os.environ | {'DUALSYS_NATIVE_ALIAS': str(alias), 'DUALSYS_NATIVE_ROOT': str(ROOT)}
        command = 'New-Item -ItemType Junction -Path $env:DUALSYS_NATIVE_ALIAS -Target $env:DUALSYS_NATIVE_ROOT | Out-Null'
        subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                       env=env, check=True, capture_output=True,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if alias.resolve() != ROOT.resolve():
            raise OSError('The created SUMO alias does not resolve to the project')
    result = alias / relative
    if not str(result).isascii():
        raise OSError(f'SUMO filename itself must be ASCII: {relative}')
    return str(result)


def prepare_sumo():
    executable = 'sumo.exe' if os.name == 'nt' else 'sumo'
    configured = Path(os.environ['SUMO_HOME']) if os.environ.get('SUMO_HOME') else None
    if configured is None or not (configured / 'bin' / executable).is_file():
        import sumo
        os.environ['SUMO_HOME'] = str(Path(sumo.__file__).parent)
    os.environ['SUMO_HOME'] = native_path(os.environ['SUMO_HOME'])
    binary = str(Path(os.environ['SUMO_HOME']) / 'bin')
    if binary not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = binary + os.pathsep + os.environ.get('PATH', '')


def sumo_binary(gui=False):
    prepare_sumo()
    result = shutil.which('sumo-gui' if gui else 'sumo')
    if result is None:
        raise FileNotFoundError('SUMO is unavailable; run setup.ps1')
    return native_path(result)


def cached_model_path(name):
    """Avoid Hub HEAD requests when the same complete model is already local."""
    supplied = Path(name)
    if supplied.is_dir():
        return str(supplied.resolve())
    repo = name if '/' in name else 'sentence-transformers/' + name
    base = Path(os.environ.get('HF_HOME', ROOT / '.cache/huggingface')) / 'hub' / ('models--' + repo.replace('/', '--'))
    ref = base / 'refs/main'
    snapshots = [base / 'snapshots' / ref.read_text(encoding='utf-8').strip()] if ref.is_file() else sorted((base / 'snapshots').glob('*'))
    for path in snapshots:
        weights = any((path / f).is_file() for f in ('model.safetensors', 'pytorch_model.bin'))
        tokenizer = any((path / f).is_file() for f in ('tokenizer.json', 'vocab.txt'))
        pooling = 'sentence-transformers/' not in repo or (path / 'modules.json').is_file() and (path / '1_Pooling/config.json').is_file()
        if (path / 'config.json').is_file() and weights and tokenizer and pooling:
            return str(path.resolve())
    return name
