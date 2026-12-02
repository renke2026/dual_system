"""Acquire the exact inference weights specified in the release's model requirements."""
from http.client import HTTPException
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

from evidence import ROOT, digest, read, require, save_json

MAIN = "Qwen2.5-7B-Instruct"
ALTERNATIVES = ("Qwen2.5-3B-Instruct", "Llama-3.1-8B-Instruct")
INFERENCE_WORK = ROOT.with_name(ROOT.name + "-runtime")


def model_file(runtime, model=MAIN):
    return runtime / ".cache/local_models" / f"{model}.Q4_K_M.gguf"


def check_file(path, spec):
    require(path.is_file() and path.stat().st_size == spec["bytes"] and digest(path) == spec["sha256"],
            f"Expected {spec['bytes']} bytes and SHA-256 {spec['sha256']}: {path}")


def receive(url, partial, size):
    start = partial.stat().st_size if partial.exists() else 0
    end = min(size, start + 64 * 2**20) - 1
    headers = {"User-Agent": "Nanjing-study-model-reproduction/1.0", "Accept-Encoding": "identity"}
    if end + 1 < size or start:
        headers["Range"] = f"bytes={start}-{end}"
        # A cached Hugging Face redirect may have a signature for a different byte range.
        url += ("&" if "?" in url else "?") + f"dual_range={start}-{end}"
    with urlopen(Request(url, headers=headers), timeout=90) as response:
        if response.status == 206:
            require(response.headers.get("Content-Range") == f"bytes {start}-{end}/{size}",
                    f"Unexpected byte range for {partial.name}")
            count = end - start + 1
        else:
            require(response.status == 200, f"Unexpected HTTP status {response.status}")
            start, count = 0, size
        with partial.open("ab" if start else "wb") as stream:
            remaining = count
            while remaining:
                chunk = response.read(min(remaining, 2**20))
                if not chunk:
                    raise OSError(f"Download ended early for {partial.name}")
                stream.write(chunk)
                remaining -= len(chunk)


def fetch(url, path, spec):
    if path.exists():
        check_file(path, spec)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    print(f"Fetching {path.name} ({spec['bytes']:,} bytes)", flush=True)
    for attempt in range(4):
        try:
            while not partial.exists() or partial.stat().st_size < spec["bytes"]:
                receive(url, partial, spec["bytes"])
            break
        except (OSError, HTTPException) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    try:
        check_file(partial, spec)
    except ValueError:
        partial.unlink(missing_ok=True)
        raise
    os.replace(partial, path)
    return path


def extract(archive, destination, selected=None):
    with zipfile.ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist() if selected is None or selected(name)]
        require(members and all((destination / name).resolve().is_relative_to(destination.resolve())
                                for name in members), f"Invalid ZIP contents: {archive.name}")
        bundle.extractall(destination, members)


def native_archive(item):
    archive = ROOT / "environment" / item["url"].rsplit("/", 1)[-1]
    require(archive.is_file() and digest(archive) == item["sha256"],
            f"Missing or damaged runtime archive: {archive.name}. Run git lfs pull.")
    return archive


def install_native(runtime):
    require(os.name == "nt", "The archived inference runtime requires Windows x64.")
    record = read(ROOT / "metadata/models" / f"{MAIN}.Q4_K_M.manifest.json")
    binaries = runtime / ".cache/llama.cpp" / record["runtime_tag"] / "bin"
    for item in record["downloads"][:2]:
        extract(native_archive(item), binaries)


def build_main(target, spec, cache, original):
    require(os.name == "nt" and sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32,
            "The verified conversion uses the Windows x64 Python 3.11 release environment.")
    build = spec["build"]
    checkpoint = cache / build["source_directory_name"]
    for name, item in build["checkpoint"].items():
        fetch(build["source_base_url"] + name, checkpoint / name, item)
    converter = build["converter_source"]
    source_zip = fetch(converter["url"], cache / converter["filename"], converter)
    extra = build["converter_extra"]
    wheel = fetch(extra["url"], cache / extra["filename"], extra)
    with tempfile.TemporaryDirectory(prefix=".qwen-build-", dir=target.parent) as folder:
        stage = Path(folder)
        top = "llama.cpp-" + build["llama_cpp_tag"]
        tree = stage / top
        include = (top + "/conversion/", top + "/gguf-py/")
        extract(source_zip, stage, lambda n: n == top + "/convert_hf_to_gguf.py" or n.startswith(include))
        extract(wheel, stage / "converter-extra")
        binaries = stage / "native"
        files = set(build["quantizer_files"])
        extract(native_archive(original["downloads"][0]), binaries, lambda name: name in files)
        require(all((binaries / name).is_file() for name in files), "Incomplete pinned CPU quantizer")
        env = dict(os.environ, PYTHONPATH=str(stage / "converter-extra"), PYTHONNOUSERSITE="1",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        env.pop("NO_LOCAL_GGUF", None)
        env.pop("GGML_BACKEND_PATH", None)
        bf16 = stage / "source-BF16.gguf"
        subprocess.run([sys.executable, str(tree / "convert_hf_to_gguf.py"), str(checkpoint),
                        "--outtype", build["outtype"], "--outfile", str(bf16), "--model-name", build["model_name"]],
                       cwd=tree, env=env, check=True)
        check_file(bf16, build["intermediate"])
        quantized = stage / target.name
        # Native model arguments stay ASCII even when the working directory contains other characters.
        subprocess.run([str(binaries / "llama-quantize.exe"), bf16.name, quantized.name,
                        build["quantization"], str(build["threads"])], cwd=stage, env=env, check=True)
        check_file(quantized, spec)
        os.replace(quantized, target)


def prepare_models(runtime, models, *, offline=False, install_engine=False):
    from filelock import FileLock

    specs = read(ROOT / "model-requirements.json")["models"]
    cache = runtime.parent / "model-downloads"
    directory = model_file(runtime).parent
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".prepare-models.lock")):
        if install_engine:
            install_native(runtime)
        for model in models:
            target = model_file(runtime, model)
            spec = specs[model]
            original = read(ROOT / "metadata/models" / target.with_suffix(".manifest.json").name)
            require((spec["filename"], spec["bytes"], spec["sha256"]) ==
                    (target.name, original["gguf_size"], original["gguf_sha256"]),
                    f"Requirements disagree with the original experiment: {model}")
            if target.exists():
                check_file(target, spec)
            elif offline:
                raise FileNotFoundError(f"Prepare the weights first in this work directory: "
                                        f'python tools/simulate.py models --all-models --work "{runtime.parent}"')
            elif "url" in spec:
                fetch(spec["url"], target, spec)
            else:
                build_main(target, spec, cache, original)
            save_json(target.with_suffix(".manifest.json"), original | {"gguf": str(target)})
            print(f"Verified {target.name}  {spec['sha256']}", flush=True)
