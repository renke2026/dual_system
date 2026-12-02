"""Install a pinned native llama.cpp runtime and convert the existing local Qwen.

Original safetensors are read-only. Each derived GGUF is stored separately.
No model weights are downloaded; runtime/source archives come from upstream.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TAG = 'b12556'
RUNTIME = ROOT / '.cache/llama.cpp' / TAG


def file_digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def download_extract(url, destination):
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / url.rsplit('/', 1)[-1]
    marker = destination / (archive.name + '.extracted.json')
    if marker.exists():
        return json.loads(marker.read_text(encoding='utf-8'))
    if not archive.is_file():
        partial = archive.with_suffix('.partial')
        print('Downloading runtime/source: ' + archive.name, flush=True)
        with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as stream:
            while chunk := response.read(4 * 1024 * 1024):
                stream.write(chunk)
        partial.replace(archive)
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if '/archive/' in url:
            # Only the converter and its Python modules are needed. Skipping
            # the web UI also avoids Windows MAX_PATH in upstream UI filenames.
            members = [item for item in members if len(Path(item.filename).parts) > 1 and
                       Path(item.filename).parts[1] in ('convert_hf_to_gguf.py', 'conversion', 'gguf-py')]
        for item in members:
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise RuntimeError('Archive member escapes the runtime directory')
        bundle.extractall(destination, members=members)
    record = {'url': url, 'sha256': file_digest(archive)}
    marker.write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


def prepare_weights(source, precision, converter_python, records):
    method = f'native_bf16_to_{precision.lower()}'
    destination = ROOT / f'.cache/local_models/Qwen2.5-7B-Instruct.{precision}.gguf'
    manifest_path = destination.parent / 'qwen_manifest.json' if precision == 'Q8_0' else destination.with_suffix('.manifest.json')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(destination.with_suffix('.prepare.lock'), timeout=300):
        if destination.exists():
            previous = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
            if previous.get('conversion_method') != method:
                if precision != 'Q8_0':
                    raise RuntimeError(f'The existing derived model has no matching conversion record: {destination}')
                # Preserve the older diagnostic direct-Python quantization separately.
                diagnostic = destination.with_name('Qwen2.5-7B-Instruct.direct_python_diagnostic.gguf')
                if diagnostic.exists():
                    raise RuntimeError('A diagnostic artifact already exists; use a fresh derived-model path')
                destination.replace(diagnostic)
            elif Path(previous['source']).resolve() != source:
                raise RuntimeError(f'{destination} was prepared from a different model directory')
        converting = not destination.exists()
        temporary = destination.with_suffix('.native_partial.gguf')
        float_input = destination.with_suffix('.source_BF16.gguf')
        try:
            if converting:
                converter = next((RUNTIME / 'source').rglob('convert_hf_to_gguf.py'))
                executable = converter_python if converter_python.exists() else Path(sys.executable)
                command = [str(executable), str(converter), str(source), '--outtype', 'bf16',
                           '--outfile', str(float_input), '--model-name', 'Qwen2.5-7B-Instruct']
                subprocess.run(command, check=True, cwd=converter.parent)
                # Generate each precision from BF16 to avoid quantizing already rounded weights.
                quantizer = next((RUNTIME / 'bin').rglob('llama-quantize.exe'))
                from runtime_support import native_path
                subprocess.run([str(quantizer), native_path(float_input), native_path(temporary), precision, '8'],
                               check=True, cwd=quantizer.parent)
            model_file = temporary if converting else destination
            manifest = dict(model='Qwen2.5-7B-Instruct', source=str(source), precision=precision,
                            gguf=str(destination), gguf_size=model_file.stat().st_size, gguf_sha256=file_digest(model_file),
                            runtime_tag=TAG, downloads=records, conversion_method=method,
                            source_metadata_sha256={name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                              for name in ['config.json', 'tokenizer_config.json', 'model.safetensors.index.json']})
            pending = manifest_path.with_suffix('.tmp')
            pending.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            pending.replace(manifest_path)
            if converting:
                temporary.replace(destination)
        finally:
            if converting:
                temporary.unlink(missing_ok=True)
                float_input.unlink(missing_ok=True)
    return destination


def main():
    from config import CONFIG

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-directory', type=Path, default=Path('D:/llm_model_qwen2.5'))
    p.add_argument('--runtime-only', action='store_true')
    p.add_argument('--convert-only', action='store_true')
    p.add_argument('--precision', choices=['Q8_0', 'Q4_K_M'], default=CONFIG.local_llm.precision)
    p.add_argument('--converter-python', type=Path, default=ROOT / '.convert-venv/Scripts/python.exe')
    args = p.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    source = args.model_directory.resolve()
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    if config.get('model_type') != 'qwen2' or config.get('hidden_size') != 3584 or config.get('num_hidden_layers') != 28:
        p.error('The source is not the expected Qwen2.5-7B architecture')
    records = []
    if not args.convert_only:
        prefix = f'https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/'
        for name in [f'llama-{TAG}-bin-win-cuda-13.5-x64.zip', 'cudart-llama-bin-win-cuda-13.5-x64.zip']:
            records.append(download_extract(prefix + name, RUNTIME / 'bin'))
        records.append(download_extract(f'https://github.com/ggml-org/llama.cpp/archive/refs/tags/{TAG}.zip', RUNTIME / 'source'))
        (RUNTIME / 'runtime_manifest.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    elif (RUNTIME / 'runtime_manifest.json').exists():
        records = json.loads((RUNTIME / 'runtime_manifest.json').read_text(encoding='utf-8'))
    if args.runtime_only:
        return 0
    destination = prepare_weights(source, args.precision, args.converter_python, records)
    print('Local Qwen model ready: ' + str(destination), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
