"""Seed-42, complete-workday scaling for the Candidate 01 fleet."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CASE = ROOT.parent
SOURCE = CASE / "source"
SIZES = (64, 160, 320, 640, 1024)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_plan(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"The existing experiment plan differs: {path}")
        return
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    run = parser.parse_args().run
    archived, = (CASE / "runs/seed42").glob("*/results/*/run_manifest.json")
    reference = read(archived)
    for key, digest in reference["source_sha256"].items():
        if sha(SOURCE / key) != digest:
            raise ValueError(f"Candidate 01 source differs: {key}")
    for entry in reference["inputs"].values():
        if sha(Path(entry["path"])) != entry["sha256"]:
            raise ValueError("An archived physical input has changed")
    original, = [r for r in read(CASE / "jobs.json") if r["name"] == "seed42"]
    # Only policy coverage changes. Zero is the same physical fleet under pure rules.
    jobs = [dict(original, name=f"n{n:04d}", policy_vehicles=n) for n in (64, 1024, 160, 640, 0)]
    write_plan(ROOT / "jobs.json", jobs)
    write_plan(ROOT / "protocol.json", {
        "sizes": list(SIZES), "seed": 42, "physical_fleet": {"ev": 1111, "road_only": 8653},
        "day": "00:00–24:00, 1-second SUMO, 1440 one-minute grid solves and learning at day end",
        "design": "Fixed physical fleet, demand, physical constraints, inference server and model. "
                  "The cohort selector takes nested prefixes of the same eight-strata ordering. "
                  "Each nonselected EV keeps the rule policy. One run per scale; no between-seed intervals.",
        "archived_full_320": str(archived), "reference_sha256": sha(archived),
        "timing": "Report measured manifest wall_s with world setup plus the full simulation controller. "
                  "Also report controller_wall_s for comparability to Table 5. Warm local model server. "
                  "All decision and reflection calls in the timed simulations are live.",
        "behaviour": "At every positive N compare selected EVs' full-day hourly charging energy and "
                     "private-car charging starts against the Figure 5 observation curves with the same "
                     "24 one-hour bins using MAE of percentage shares. Preserve Figure 5 stratification "
                     "for the energy curve, and report private start counts and fleet-size limits. "
                     "Both reference curves are calibration/plausibility references.",
        "baselines": "N=0 all-rule physical floor is measured. Existing 320-vehicle seed-42 event-LLM "
                     "full-day observations can be used without new event-LLM or Pure-LLM full-day runs. "
                     "Keep projections explicitly separate from measurements.",
    })
    if run:
        cmd = [str(SOURCE / ".venv/Scripts/python.exe"), "-u", "scripts/run_batch.py", "--jobs",
               str(ROOT / "jobs.json"), "--output", str(ROOT / "runs"), "--workers", "1",
               "--api-budget", "4", "--server-slots", "4", "--context-per-slot", "8192",
               "--precision", "Q4_K_M", "--run"]
        env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="42",
                   DUALSYS_QWEN_GGUF=reference["effective_local_server"]["model_file"])
        return subprocess.call(cmd, env=env, cwd=SOURCE)
    return 0


if __name__ == "__main__":
    sys.exit(main())
