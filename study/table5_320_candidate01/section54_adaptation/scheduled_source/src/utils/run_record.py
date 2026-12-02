"""Capture real replies; replay/resume only identical inputs and prompt hashes."""

import asyncio
from collections import Counter, defaultdict, deque
import csv
from dataclasses import asdict
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import time

from src.utils.llm_slots import SharedLLMSlots
from runtime_support import ABLATION_OVERRIDES, NON_LLM_MODES

NIGHT_LEARNING_ABLATIONS = ('fixed_personality', 'no_distillation', 'freeze_nightly_learning',
                            'reset_cross_day_cognition')


class ReplayMismatch(BaseException):
    """Never let a regression mismatch be converted to an agent fallback."""


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def prompt_digest(system, user):
    return digest(system + '\0' + user)


def scientific_settings(config):
    groups = ('vehicle', 'station', 'grid', 'solver', 'agent', 'npc', 'memory',
              'storage', 'generation', 'pricing', 'ablation', 'mnl', 'local_llm')
    result = {key: asdict(getattr(config, key)) for key in groups}
    result['simulation'] = {k: v for k, v in asdict(config.simulation).items()
                            if k not in ('max_api_concurrency', 'sumo_gui', 'sumo_threads')}
    result['llm'] = {k: v for k, v in asdict(config.llm).items()
                     if k not in ('deepseek_retries', 'deepseek_request_interval_s', 'deepseek_backoff_base_s')}
    return json.loads(json.dumps(result, default=str))


def capture_science(manifest):
    science = {**manifest['scientific_settings']}
    if 'simulation' in science:
        science['simulation'] = {'day_boundary': 'reset', 'policy_vehicles': None, 'policy_cohort_seed': None,
                                 'workday_departures': 'adaptive',
                                 'traffic_engine': 'sumo', 'sumo_background_routing': 'static',
                                 **science['simulation']}
    if 'local_llm' in science:
        science['local_llm'] = {'speculative': 'none', **science['local_llm']}
    if 'ablation' in science:
        science['ablation'] = {**dict.fromkeys(ABLATION_OVERRIDES, False), **science['ablation']}
    return science


def input_fingerprints(config):
    result = {}
    for key in ('net_file', 'taz_file', 'type_file', 'station_file', 'grid_file', 'agents_file', 'npcs_file'):
        path = Path(getattr(config.paths, key)).resolve()
        result[key] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return result


def source_fingerprints(root):
    paths = [*sorted((root / 'src').rglob('*.py')),
             root / 'scripts/main.py', root / 'runtime_support.py', root / 'config.py']
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def runtime_settings(config):
    engine = config.simulation.traffic_engine
    sumo_backend = os.environ['DUALSYS_SUMO_BACKEND']
    return dict(profile=config.runtime_profile, backend=sumo_backend if engine == 'sumo' else engine,
                traffic_engine=engine, traffic_step_seconds=config.simulation.traffic_step_seconds,
                sumo_backend=sumo_backend,
                sumo_background_routing=config.simulation.sumo_background_routing,
                sumo_threads=config.simulation.sumo_threads,
                concurrency=config.simulation.max_api_concurrency,
                request_interval_s=config.llm.deepseek_request_interval_s,
                torch_threads=int(os.environ['DUALSYS_TORCH_THREADS']),
                optimize=os.environ.get('DUALSYS_OPTIMIZE', '1') != '0',
                seed=config.generation.agents_seed, case=config.paths.case_name, input_set=config.paths.input_set,
                day_boundary=config.simulation.day_boundary,
                scs_power_kw=config.station.scs_max_power_kw,
                memory_enabled=not config.ablation.disable_memory,
                steps_per_day=config.simulation.steps_in_window(*config.simulation.day_window(0, config.simulation.days)),
                sumo_ticks_per_step=config.simulation.sumo_ticks_per_step if engine == 'sumo' else None,
                compact_replies=config.compact_replies,
                model=config.local_llm.model_name, provider='local_qwen', precision=config.local_llm.precision,
                server_slots=config.local_llm.server_slots, context_per_slot=config.local_llm.context_per_slot,
                speculative=config.local_llm.speculative,
                local_endpoint=config.local_llm.base_url, api_timeout_s=float(os.environ['DUALSYS_API_TIMEOUT']),
                sdk_retries=int(os.environ['DUALSYS_SDK_RETRIES']))


class ReplySource:
    def __init__(self, directory, resume=False, delay_scale=0., share_day_one=False):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'run_manifest.json').read_text(encoding='utf-8'))
        if self.manifest['kind'] not in ('live_llm', 'live_llm_continuation'):
            raise ReplayMismatch('Source must contain actual LLM replies')
        if not resume and self.manifest['status'] != 'completed':
            raise ReplayMismatch('Development replay requires a completed capture')
        if (resume and not share_day_one and self.manifest.get('shared_day_one')
                and not self.manifest.get('first_day_warmup')):
            raise ReplayMismatch('The shared daytime prefix was interrupted; restart from its original capture')
        self.resume, self.delay_scale = resume, delay_scale
        self.warmup = None
        self.warmup_finished = not share_day_one
        self.records = []
        for line in (self.directory / 'api_replies.jsonl').read_text(encoding='utf-8').splitlines():
            if line.strip():
                self.records.append(json.loads(line))
        memory_path = self.directory / 'memory_identities.jsonl'
        self.memories = [json.loads(line) for line in memory_path.read_text(encoding='utf-8').splitlines()] if memory_path.exists() else []
        if share_day_one:
            self.warmup = self.manifest.get('first_day_warmup')
            if (not self.warmup or not resume or self.manifest['kind'] != 'live_llm'
                    or self.manifest['status'] != 'completed'
                    or self.warmup['steps'] != self.manifest['runtime']['steps_per_day']
                    or not 0 < self.warmup['replies'] <= len(self.records)
                    or not 0 <= self.warmup['memories'] <= len(self.memories)):
                raise ReplayMismatch('Shared warm-up requires the daytime boundary of a completed live run')
            self.records = self.records[:self.warmup['replies']]
            self.memories = self.memories[:self.warmup['memories']]
        self.by_key = defaultdict(deque)
        for rank, record in enumerate(self.records):
            self.by_key[(record['agent_id'], record['prompt_sha256'])].append((rank, record))
        self.cursor, self.memory_cursor = 0, 0
        self.condition = asyncio.Condition()

    def validate(self, config, root):
        if config.simulation.max_api_concurrency < self.manifest['runtime']['concurrency']:
            raise ReplayMismatch('Concurrency must cover the captured cap to preserve completion order')
        if (self.resume and config.simulation.traffic_engine == 'sumo'
                and config.simulation.sumo_threads != self.manifest['runtime'].get('sumo_threads', 1)):
            raise ReplayMismatch('Resume requires the captured SUMO thread count')
        science = scientific_settings(config)
        expected = capture_science(self.manifest)
        if "driving_kwh_per_100km" not in expected.get("vehicle", {}):
            science["vehicle"].pop("driving_kwh_per_100km")
        if self.warmup:
            base, branch = expected['ablation'], science['ablation']
            flags = {key: branch[key] for key in NIGHT_LEARNING_ABLATIONS}
            if (base['baseline_mode'] != 'full' or base['disable_memory']
                    or any(base[key] for key in flags) or sum(flags.values()) != 1
                    or expected['simulation']['days'] < 2
                    or config.simulation.max_api_concurrency != self.manifest['runtime']['concurrency']
                    or runtime_settings(config)['backend'] != self.manifest['runtime']['backend']):
                raise ReplayMismatch('A day-one prefix is shared only across the supported night-learning ablations')
            expected['ablation'] = base | flags
        differences = [k for k, v in expected.items() if science.get(k) != v]
        if differences:
            raise ReplayMismatch('Scientific configuration differs: ' + ', '.join(differences))
        inputs = input_fingerprints(config)
        if any(value['sha256'] != inputs[key]['sha256'] for key, value in self.manifest['inputs'].items()):
            raise ReplayMismatch('Case inputs differ from the source capture')
        if self.resume and self.manifest['source_sha256'] != source_fingerprints(root):
            raise ReplayMismatch('Resume requires the same simulator source; use a fresh run after code changes')

    async def reply(self, agent_id, system, user):
        if self.cursor == len(self.records) and self.resume:
            if not self.warmup_finished:
                raise ReplayMismatch('The daytime prefix ran out before the night-learning boundary')
            return None
        key = (agent_id, prompt_digest(system, user))
        if not self.by_key[key]:
            # A phase can contain a new request while a different agent still
            # has saved replies. It must wait; no new API calls race the prefix.
            if self.resume and self.warmup_finished and not any(
                    queue for (owner, _), queue in self.by_key.items() if owner == agent_id):
                async with self.condition:
                    try:
                        await asyncio.wait_for(self.condition.wait_for(lambda: self.cursor == len(self.records)), 60)
                    except TimeoutError as error:
                        raise ReplayMismatch('Cannot finish the saved prefix before a new request') from error
                return None
            raise ReplayMismatch(f'Prompt mismatch for {agent_id}: {key[1]}')
        rank, record = self.by_key[key].popleft()
        if self.delay_scale:
            await asyncio.sleep(self.delay_scale * record['latency_ms'] / 1000)
        async with self.condition:
            try:
                await asyncio.wait_for(self.condition.wait_for(lambda: self.cursor == rank), 60)
            except TimeoutError as error:
                raise ReplayMismatch(f'Captured completion order cannot progress at reply {rank}') from error
            self.cursor += 1
            self.condition.notify_all()
        return record

    def memory_identity(self, owner, mem):
        if self.memory_cursor == len(self.memories):
            if self.resume and self.warmup_finished:
                return
            raise ReplayMismatch('Replay generated more memories than the source')
        record = self.memories[self.memory_cursor]
        if record['owner'] != owner or record['content_sha256'] != digest(mem.get_semantic_content()):
            raise ReplayMismatch(f'Memory creation order/content differs for {owner}')
        mem.id = record['id']
        mem.created_at = dt.datetime.fromisoformat(record['created_at'])
        self.memory_cursor += 1


class RunRecorder:
    def __init__(self, directory, config, root):
        self.directory, self.config = Path(directory), config
        self.manifest_path = self.directory / 'run_manifest.json'
        self.source = None
        warmup_dir = os.environ.get('DUALSYS_WARMUP_FROM')
        source_dir = os.environ.get('DUALSYS_REPLAY_FROM') or os.environ.get('DUALSYS_RESUME_FROM') or warmup_dir
        is_replay = bool(os.environ.get('DUALSYS_REPLAY_FROM'))
        if source_dir:
            self.source = ReplySource(source_dir, resume=not is_replay,
                                      delay_scale=float(os.environ.get('DUALSYS_REPLAY_DELAY_SCALE', '0')),
                                      share_day_one=bool(warmup_dir))
            self.source.validate(config, root)
        protocol = dict(memory_clock='simulation', skip_empty_schedule=True,
                        compact_replies=config.compact_replies, guarded_execution=True,
                        charge_departure_commitment=True, use_remaining_route=True, timed_charge_recheck=True,
                        log_episodes_without_memory=True, price_window_per_step=True,
                        metered_physical_intervals=True, metered_release_wording=True,
                        fast_charge_visit_attribution=True, home_required_charge_window=True)
        protocol['sumo_odometer_energy' if config.simulation.traffic_engine == 'sumo'
                 else 'road_odometer_energy'] = True
        self.legacy_replay = is_replay and 'protocol' not in self.source.manifest
        if is_replay:
            protocol = self.source.manifest.get('protocol', dict(
                memory_clock='host', skip_empty_schedule=False, compact_replies=False))
        elif self.source and self.source.manifest.get('protocol') != protocol:
            raise ReplayMismatch('Resume requires the same experiment protocol')
        self.protocol = protocol
        self.llm_slots = SharedLLMSlots.from_environment()
        self.empty_schedules_skipped = 0
        self.decision_validation_errors = Counter()
        self.operations_by_day = defaultdict(Counter)
        self.count = self.reused = self.memory_count = 0
        self.started = time.perf_counter()
        sim = config.simulation
        self.expected_steps = sum(sim.steps_in_window(*sim.day_window(day, sim.days)) for day in range(sim.days))
        self.manifest = dict(schema='dualsys.acceleration.v1', status='running',
             kind='development_replay' if is_replay else config.ablation.baseline_mode
             if config.ablation.baseline_mode in NON_LLM_MODES else 'mock' if config.llm.use_mock_llm
             else 'live_llm_continuation' if self.source else 'live_llm',
             created_at=dt.datetime.now().isoformat(), runtime=runtime_settings(config), protocol=protocol,
             scientific_settings=scientific_settings(config), inputs=input_fingerprints(config),
             source_sha256=source_fingerprints(root), expected_steps=self.expected_steps,
             shortened_validation_window=(sim.start_hour, sim.end_hour) !=
             ((6, 24) if config.paths.input_set == 'legacy' and sim.day_boundary == 'reset' else (0, 24)),
             replay_source=str(self.source.directory) if self.source else None,
             memory_visibility='physical-and-cognitive-phase barriers',
             trace_scope='Replay is a development regression; a resumed prefix belongs to the same scientific sample.')
        self.manifest['runtime']['compact_replies'] = protocol['compact_replies']
        if self.source and self.source.warmup:
            self.manifest['shared_day_one'] = {'source': str(self.source.directory), **self.source.warmup}
        elif self.source and 'shared_day_one' in self.source.manifest:
            self.manifest['shared_day_one'] = self.source.manifest['shared_day_one']
        if self.llm_slots:
            self.manifest['runtime']['batch_api_budget'] = self.llm_slots.limit
        if is_replay:
            for key in ('effective_local_server', 'local_model_provenance'):
                if key in self.source.manifest:
                    self.manifest[key] = self.source.manifest[key]
        elif self.manifest['kind'] in ('live_llm', 'live_llm_continuation'):
            from src.utils.local_server import ensure_local_server
            effective = ensure_local_server()
            if self.source and self.source.manifest.get('effective_local_server') != effective:
                raise ReplayMismatch('Resume requires the same effective local model and server profile')
            self.manifest['effective_local_server'] = effective
            model = Path(effective['model_file'])
            model_manifest = model.with_suffix('.manifest.json')
            if not model_manifest.exists():
                model_manifest = model.parent / 'qwen_manifest.json'
            if model_manifest.exists():
                provenance = json.loads(model_manifest.read_text(encoding='utf-8'))
                if (Path(provenance['gguf']).resolve() == model
                        and provenance['gguf_size'] == effective['model_size']):
                    self.manifest['local_model_provenance'] = provenance
        self.stream = (self.directory / 'api_replies.jsonl').open('x', encoding='utf-8')
        self.memory_stream = (self.directory / 'memory_identities.jsonl').open('x', encoding='utf-8')
        self.save()

    def save(self):
        self.manifest_path.write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding='utf-8')

    def memory_identity(self, owner, mem):
        if self.source:
            self.source.memory_identity(owner, mem)
        self.memory_stream.write(json.dumps(dict(owner=owner, id=mem.id, created_at=mem.created_at.isoformat(),
                    content_sha256=digest(mem.get_semantic_content()), replies_seen=self.count), ensure_ascii=False) + '\n')
        self.memory_count += 1

    async def saved_reply(self, planner, system, user):
        if self.source is None:
            return None
        record = await self.source.reply(planner.profile.agent_id, system, user)
        if record is None:
            return None
        planner.returned_model = record.get('returned_model')
        self.reused += 1
        return record['content'], record['usage'], 0.

    def record(self, planner, system, user, result):
        content, usage, latency = result
        row = dict(agent_id=planner.profile.agent_id, prompt_sha256=prompt_digest(system, user),
                   content=content, usage=usage, latency_ms=latency,
                   requested_model=planner.model_name, returned_model=getattr(planner, 'returned_model', None))
        self.stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.stream.flush()
        self.memory_stream.flush()
        self.count += 1

    def flush(self):
        self.stream.flush()
        self.memory_stream.flush()

    def count_operation(self, day, name, quantity=1):
        self.operations_by_day[day][name] += quantity

    def mark_first_day_warmup(self, steps):
        checkpoint = dict(steps=steps, replies=self.count, memories=self.memory_count)
        if self.source and self.source.warmup:
            if checkpoint != self.source.warmup or self.reused != self.count:
                raise ReplayMismatch('The shared daytime run did not reach the captured boundary')
            self.source.warmup_finished = True
        self.flush()
        self.manifest['first_day_warmup'] = checkpoint
        self.save()

    def finish(self, error=None):
        self.flush()
        self.stream.close()
        self.memory_stream.close()
        path = self.directory / 'network_traffic.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            steps = sum(1 for row in csv.DictReader(stream))
        if error is None and self.source:
            if self.source.cursor != len(self.source.records) or self.source.memory_cursor != len(self.source.memories):
                error = ReplayMismatch('The source reply/memory prefix was not fully consumed')
        complete = error is None and steps == self.expected_steps
        self.manifest.update(status='completed' if complete else 'failed_or_interrupted',
            finished_at=dt.datetime.now().isoformat(), wall_s=time.perf_counter() - self.started,
            completed_steps=steps, recorded_replies=self.count, reused_replies=self.reused,
            new_remote_calls=0,
            new_local_calls=0 if self.manifest['kind'] in ('development_replay', 'mock', *NON_LLM_MODES)
            else self.count - self.reused,
            empty_schedules_skipped=self.empty_schedules_skipped,
            decision_validation_errors=dict(self.decision_validation_errors),
            operations_by_day={day: dict(counts) for day, counts in self.operations_by_day.items()},
            memory_identities=self.memory_count, error_type=type(error).__name__ if error else None)
        from src.env.traci_backend import CACHE
        from src.agent.storage import EMBEDDING_CACHE_STATS
        self.manifest.update(traci_cache_stats=dict(CACHE.stats) if CACHE else {},
                             embedding_cache_stats=dict(EMBEDDING_CACHE_STATS))
        self.save()
        if error:
            raise error
        if not complete:
            raise RuntimeError(f'Incomplete run: {steps}/{self.expected_steps} controller steps')
