"""Start one resident CUDA model service shared by all simulation processes."""

import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.parse import urlsplit
import urllib.request

from filelock import FileLock
import psutil
from config import CONFIG
from runtime_support import ROOT, native_path

_effective_profile = None
SERVER_METADATA = ROOT / '.cache/local_server/server.json'


def endpoint_json(path, timeout=2):
    from src.utils.local_llm import local_base_url, local_api_key
    base = local_base_url().removesuffix('/v1')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(base + path, headers={'Authorization': 'Bearer ' + local_api_key()})
    with opener.open(request, timeout=timeout) as response:
        return json.load(response)


def available():
    try:
        if endpoint_json('/health').get('status') != 'ok':
            return False
        models = endpoint_json('/v1/models').get('data', [])
        return CONFIG.local_llm.model_name in {item['id'] for item in models}
    except Exception:
        return False


def project_server_process():
    metadata = json.loads(SERVER_METADATA.read_text(encoding='utf-8'))
    process = psutil.Process(metadata['pid'])
    if (process.create_time() != metadata.get('process_created_at')
            or Path(process.exe()).resolve() != Path(metadata['command'][0]).resolve()):
        raise RuntimeError('PID ownership changed. Inspect the resident local service.')
    return process


def server_profile():
    props = endpoint_json('/props')
    slots = endpoint_json('/slots')
    speculative_slots = sum(bool(slot['speculative']) for slot in slots)
    speculative = 'none'
    if speculative_slots:
        # b12556's /props builds its default task without the server's spec types.
        # /slots confirms activation and the running project's process supplies its mode.
        try:
            command = project_server_process().cmdline()
            speculative = command[command.index('--spec-type') + 1]
        except (OSError, psutil.Error, RuntimeError, KeyError, IndexError, ValueError):
            speculative = 'unverified'
    ftype = props['model_ftype']
    return dict(
        model=props['model_alias'], model_file=props['model_path'],
        precision='Q4_K_M' if ftype == 'Q4_K - Medium' else ftype,
        build=props['build_info'], server_slots=props['total_slots'],
        slot_contexts=[slot['n_ctx'] for slot in slots],
        speculative=speculative, speculative_slots=speculative_slots,
    )


def verified_server_profile():
    try:
        result = server_profile()
        actual_file = Path(result['model_file'])
        model = Path(CONFIG.local_llm.gguf_file)
        same_model = model.samefile(actual_file)
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise RuntimeError('Cannot verify the running local service model and slots. Inspect scripts/local_model.py.') from error
    config = CONFIG.local_llm
    expected = dict(model=config.model_name, precision=config.precision, server_slots=config.server_slots,
                    slot_contexts=[config.context_per_slot] * config.server_slots, speculative=config.speculative,
                    speculative_slots=config.server_slots if config.speculative != 'none' else 0)
    differences = [f'{key}={result[key]} (requested {value})'
                   for key, value in expected.items() if result[key] != value]
    if not same_model:
        differences.append(f'model_file={actual_file} (requested {model})')
    if result['build'].partition('-')[0] != config.runtime_tag:
        differences.append(f"build={result['build']} (requested {config.runtime_tag})")
    if differences:
        raise RuntimeError('Running Qwen profile differs: ' + ', '.join(differences)
                           + '. Use the resident profile or stop the project service and start the requested profile.')
    stat = model.stat()
    result.update(model_file=str(model.resolve()), model_size=stat.st_size, model_mtime_ns=stat.st_mtime_ns,
                  context_per_slot=config.context_per_slot)
    return result


def effective_server_profile():
    return _effective_profile


def ensure_local_server():
    global _effective_profile
    if _effective_profile is not None:
        return _effective_profile
    cache = ROOT / '.cache/local_server'
    cache.mkdir(exist_ok=True, parents=True)
    with FileLock(str(cache / 'startup.lock'), timeout=300):
        if available():
            _effective_profile = verified_server_profile()
            return _effective_profile
        config = CONFIG.local_llm
        if not config.auto_start:
            raise RuntimeError('The configured local Qwen server is not ready')
        model = Path(config.gguf_file)
        if not model.is_file():
            raise RuntimeError('Missing local GGUF; run .venv/Scripts/python.exe scripts/prepare_local_qwen.py')
        runtime = ROOT / '.cache/llama.cpp' / config.runtime_tag / 'bin'
        matches = list(runtime.rglob('llama-server.exe'))
        if len(matches) != 1:
            raise RuntimeError('Missing/ambiguous native llama-server; run prepare_local_qwen.py')
        executable = matches[0]
        from src.utils.local_llm import local_base_url
        parsed = urlsplit(local_base_url())
        host, port = parsed.hostname, parsed.port or 80
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex((host, port)) == 0:
                raise RuntimeError(f'Port {port} is occupied by a different or still-loading service; inspect it before restarting')
        command = [str(executable), '--model', native_path(model), '--alias', config.model_name,
                   '--host', host, '--port', str(port), '--n-gpu-layers', '99', '--fit', 'off',
                   '--ctx-size', str(config.server_slots * config.context_per_slot),
                   '--parallel', str(config.server_slots), '--flash-attn', 'on',
                   '--threads', '4', '--threads-batch', '8', '--cache-ram', '2048',
                   '--metrics', '--slots', '--no-context-shift', '--check-tensors',
                   '--spec-type', config.speculative]
        log = cache / 'server.log'
        env = os.environ.copy()
        from src.utils.local_llm import local_api_key
        env['LLAMA_API_KEY'] = local_api_key()
        env['PATH'] = str(executable.parent) + os.pathsep + env.get('PATH', '')
        with log.open('ab') as stream:
            process = subprocess.Popen(command, cwd=executable.parent, env=env, stdout=stream, stderr=stream,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), close_fds=True)
        metadata = dict(pid=process.pid, command=command, model=str(model), precision=config.precision,
                        runtime_tag=config.runtime_tag, slots=config.server_slots, context_per_slot=config.context_per_slot,
                        speculative=config.speculative,
                        started_at=time.time(), log=str(log))
        metadata['process_created_at'] = psutil.Process(process.pid).create_time()
        SERVER_METADATA.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'Local Qwen server exited with {process.returncode}; see {log}')
            if available():
                _effective_profile = verified_server_profile()
                return _effective_profile
            time.sleep(.5)
        raise RuntimeError(f'Local model is still not ready; inspect {log}')
