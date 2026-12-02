"""Serve the alternative GGUFs on a separate port and run matched workdays."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from filelock import FileLock
import psutil

from queue_days import submit
from run_day import HERE, LEASE, MODELS, SEEDS, SOURCE


WEIGHTS = {
    MODELS[1]: ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf",
                 "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d", 99),
    MODELS[2]: ("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
                 "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c", 16),
}


def register_weight(model):
    repo, file_name, digest, _ = WEIGHTS[model]
    gguf = SOURCE / ".cache/local_models" / f"{model}.Q4_K_M.gguf"
    with gguf.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"GGUF bytes do not match the published artifact: {gguf}")
    meta = dict(model=model, gguf=str(gguf.resolve(strict=True)), gguf_size=gguf.stat().st_size, gguf_sha256=digest,
                precision="Q4_K_M", source=f"https://huggingface.co/{repo}/blob/main/{file_name}",
                mirror=f"https://modelscope.cn/models/{repo}/resolve/master/{file_name}", runtime_tag="b12556")
    gguf.with_suffix(".manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return gguf


@contextmanager
def serve(model, weights, port, slots=4, gpu_layers=None):
    sys.path.insert(0, str(SOURCE))
    from runtime_support import native_path

    cache = SOURCE / ".cache"
    key = (cache / "local_server/api_key.txt").read_text(encoding="utf-8").strip()
    binary, = (cache / "llama.cpp/b12556/bin").rglob("llama-server.exe")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"Port {port} already has a listener")
    requested_layers = WEIGHTS[model][-1] if gpu_layers is None else gpu_layers
    command = [str(binary), "--model", native_path(weights), "--alias", model, "--host", "127.0.0.1",
               "--port", str(port), "--n-gpu-layers", str(requested_layers), "--fit", "off",
               "--ctx-size", str(8192 * slots), "--parallel", str(slots), "--flash-attn", "on", "--threads", "8",
               "--threads-batch", "8", "--cache-ram", "0", "--metrics", "--slots", "--no-context-shift",
               "--check-tensors", "--spec-type", "none"]
    env = os.environ | {"LLAMA_API_KEY": key, "PATH": str(binary.parent) + os.pathsep + os.environ["PATH"]}
    log = HERE / "cross_model" / model / "server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out:
        process = subprocess.Popen(command, cwd=binary.parent, env=env, stdout=out, stderr=out,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            request = urllib.request.Request(f"http://127.0.0.1:{port}/health",
                                            headers={"Authorization": "Bearer " + key})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"{model} service exited ({process.returncode}). See {log}")
                try:
                    with opener.open(request, timeout=2) as health:
                        if json.load(health)["status"] == "ok":
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f"{model} was not ready. See {log}")
            print(f"Ready {model} on {port} (PID {process.pid})", flush=True)
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


def pure_probe(root, model, port):
    folder = root / "pure_probe"
    estimates = list(folder.glob("attempt_*/estimate.json"))
    if estimates:
        return
    folder.mkdir(exist_ok=True, parents=True)
    attempt = folder / f"attempt_{len(list(folder.glob('attempt_*'))) + 1}"
    env = os.environ | {"PYTHONHASHSEED": "42", "PYTHONIOENCODING": "utf-8"}
    with attempt.with_suffix(".stdout.log").open("xb") as out, attempt.with_suffix(".stderr.log").open("xb") as err:
        subprocess.run([sys.executable, str(HERE / "probe_pure.py"), "--model", model,
                        "--port", str(port), "--output", str(attempt)], env=env, stdout=out, stderr=err, check=True)
    print(f"Completed the 192-request Pure-LLM probe for {model}", flush=True)


def work_pending(root, seed, first_seed):
    manifests = (root / "reference" / f"seed{seed}").glob("attempt_*/results/*/run_manifest.json")
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["status"] == "completed" and manifest["completed_steps"] == 1440:
            return seed == first_seed and not any((root / "pure_probe").glob("attempt_*/estimate.json"))
    return True


def interrupted_prefix(folder, slots):
    captures = []
    for path in folder.glob("attempt_*/results/*/run_manifest.json"):
        m = json.loads(path.read_text(encoding="utf-8"))
        if (m["status"] == "failed_or_interrupted" and m["error_type"] == "ExperimentAPIError"
                and m["runtime"]["model"] == MODELS[2] and m["runtime"]["server_slots"] == slots
                and m["expected_steps"] == 1440 and m["recorded_replies"] > 0):
            captures.append((m["recorded_replies"], m["finished_at"], path.parent))
    return max(captures)[-1] if captures else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=list(WEIGHTS), default=list(WEIGHTS))
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--port", type=int, default=18182)
    p.add_argument("--finish-unleased-pid", type=int)
    p.add_argument("--llama-slots", choices=(1, 2, 4), type=int, default=4)
    p.add_argument("--llama-gpu-layers", type=int)
    p.add_argument("--resume-interrupted-llama", action="store_true")
    args = p.parse_args()
    with FileLock(str(HERE / "cross_models.lock"), timeout=0):
        weights = {model: register_weight(model) for model in args.models}
        for seed in args.seeds:
            with FileLock(str(LEASE)):
                if args.finish_unleased_pid is not None:
                    try:
                        prior = psutil.Process(args.finish_unleased_pid)
                        if not any(str(HERE / "run_day.py").casefold() == arg.casefold() for arg in prior.cmdline()):
                            raise RuntimeError("The prior process is not the designated appendix simulation")
                        print(f"Waiting for the already-running simulation (PID {prior.pid})", flush=True)
                        prior.wait()
                    except psutil.NoSuchProcess:
                        pass
                    args.finish_unleased_pid = None
                os.environ["APPENDIX_CD_PARENT_LEASE"] = "1"
                for model, gguf in weights.items():
                    root = HERE / "cross_model" / model
                    if not work_pending(root, seed, args.seeds[0]):
                        continue
                    slots = args.llama_slots if model == MODELS[2] else 4
                    gpu_layers = args.llama_gpu_layers if model == MODELS[2] else None
                    os.environ["APPENDIX_CD_MODEL_SLOTS"] = str(slots)
                    prefix = (interrupted_prefix(root / "reference" / f"seed{seed}", slots)
                              if model == MODELS[2] and args.resume_interrupted_llama else None)
                    with serve(model, gguf, args.port, slots, gpu_layers):
                        submit(root, seed, model, args.port, "reference", True, resume_from=prefix)
                        if seed == args.seeds[0]:
                            pure_probe(root, model, args.port)
            time.sleep(3)


if __name__ == "__main__":
    main()
