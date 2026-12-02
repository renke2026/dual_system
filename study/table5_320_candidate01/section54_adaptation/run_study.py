"""Reproduce the seed-42 paired closed-loop trial with the archived local Qwen weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs_scheduled')
    args = parser.parse_args()
    jobs = ROOT / 'jobs_scheduled.json'
    plan = json.loads((ROOT/'protocol_scheduled.json').read_text(encoding='utf8'))
    if hashlib.sha256(jobs.read_bytes()).hexdigest() != plan['jobs_sha256']:
        raise ValueError('The job file differs from the registered trial.')
    reference, = (ROOT.parent/'runs/seed42/attempt_1/results').glob('*/run_manifest.json')
    model = json.loads(reference.read_text(encoding='utf8'))['effective_local_server']['model_file']
    env = dict(os.environ,DUALSYS_QWEN_GGUF=model,DUALSYS_MEASURE_REPEATED_WORKDAY='1',
               PYTHONHASHSEED='42',PYTHONUTF8='1')
    python = ROOT/'scheduled_source/.venv/Scripts/python.exe'
    return subprocess.call([str(python),'-u','scripts/run_batch.py','--jobs',str(jobs),
                            '--output',str(args.output.resolve()),'--workers','1','--api-budget','4',
                            '--server-slots','4','--context-per-slot','8192','--precision','Q4_K_M','--run'],
                           env=env, cwd=ROOT/'scheduled_source')


if __name__=='__main__':
    raise SystemExit(main())
