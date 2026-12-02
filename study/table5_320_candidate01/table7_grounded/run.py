"""Run the common 37-node protocol with metered reflection and live travel quotes."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from filelock import FileLock

from observations import install


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("recurrent_runner", HERE.parent / "table7_recurrent/run.py")
runner = module_from_spec(spec)
spec.loader.exec_module(runner)
runner.HERE = HERE
runner.install = install
original_omission = runner.apply_component_intervention.__globals__["omit_archived_rules"]


def omit_night_rules(replay, trace, digest):
    with (trace / "raw_memories.csv").open(encoding="utf-8-sig", newline="") as stream:
        if not any(row["Day"] == "1" and row["Type"] == "HEURISTIC" for row in csv.DictReader(stream)):
            return 0
    return original_omission(replay, trace, digest)


runner.apply_component_intervention.__globals__["omit_archived_rules"] = omit_night_rules


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["training", *runner.ARMS])
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    destination = HERE / "runs" / args.arm / f"attempt_{args.attempt}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock", timeout=0):
        if destination.exists():
            raise FileExistsError("Use a new attempt folder")
        raise SystemExit(runner.run(args.arm, destination))
