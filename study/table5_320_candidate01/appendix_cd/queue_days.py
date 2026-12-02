"""Run paired full-day Appendix C/D cases in separate simulation processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from filelock import FileLock
from run_day import HERE, MODELS, SEEDS, TIERS


def submit(root, seed, model, port, tier, audit, *, resume_from=None):
    label = root / tier / f"seed{seed}"
    label.mkdir(parents=True, exist_ok=True)
    with FileLock(str(label / ".run.lock"), timeout=0):
        for path in label.glob("attempt_*/results/*/run_manifest.json"):
            m = json.loads(path.read_text(encoding="utf-8-sig"))
            if m["status"] == "completed" and m["completed_steps"] == m["expected_steps"] == 1440:
                if m["runtime"]["model"] != model or m["runtime"]["seed"] != seed:
                    raise ValueError(f"Unexpected completed run {path}")
                print(f"Already complete: {path.relative_to(HERE)}", flush=True)
                return
        attempt = label / f"attempt_{len(list(label.glob('attempt_*'))) + 1}"
        attempt.mkdir()
        command = [sys.executable, "-u", "-X", "faulthandler", str(HERE / "run_day.py"), "--seed", str(seed), "--model", model,
                   "--port", str(port), "--tier", tier, "--output", str(attempt)]
        if audit:
            command.append("--audit")
        if resume_from is not None:
            command += ["--resume-from", str(resume_from)]
        env = os.environ | {"PYTHONHASHSEED": str(seed), "PYTHONIOENCODING": "utf-8"}
        with (attempt / "stdout.log").open("xb") as out, (attempt / "stderr.log").open("xb") as err:
            child = subprocess.Popen(command, env=env, stdout=out, stderr=err)
            (attempt / "process.json").write_text(json.dumps({"pid": child.pid, "args": command}), encoding="utf-8")
            print(f"Started {attempt.relative_to(HERE)} (PID {child.pid})", flush=True)
            code = child.wait()
        if code != 0:
            raise RuntimeError(f"Run exited with {code}: {attempt}")
        manifest, = attempt.glob("results/*/run_manifest.json")
        m = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if m["status"] != "completed" or m["completed_steps"] != 1440:
            raise RuntimeError(f"Run did not finish a full day: {manifest}")
        print(f"Completed {attempt.relative_to(HERE)} in {m['wall_s']/60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("nominal", "cross_model"))
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--model", choices=MODELS, default=MODELS[0])
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = p.parse_args()
    if args.group == "nominal":
        if args.model != MODELS[0]:
            p.error("Appendix C uses the main-text model")
        root = HERE / "nominal"
        tiers = list(TIERS)[1:]
    else:
        root = HERE / "cross_model" / args.model
        tiers = ["reference"]
    for seed in args.seeds:
        for tier in tiers:
            submit(root, seed, args.model, args.port, tier, args.group == "cross_model")


if __name__ == "__main__":
    main()
