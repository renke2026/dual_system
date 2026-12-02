"""Evaluate the charging detour check on the shared full-day SUMO protocol."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from filelock import FileLock

from observations import install


HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("grounded_deadline_runner", HERE.parent / "table7_grounded/run.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
runner = previous.runner
runner.HERE = HERE
runner.install = install
original_unique_manifest = runner.unique_manifest


def unique_manifest(directory):
    if directory == HERE / "runs/training":
        return Path(runner.load_json(HERE / "protocol.json")["shared_history"])
    return original_unique_manifest(directory)


runner.unique_manifest = unique_manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=list(runner.ARMS))
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    destination = HERE / "runs" / args.arm / f"attempt_{args.attempt}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock", timeout=0):
        if destination.exists():
            raise FileExistsError("Use a new attempt folder")
        raise SystemExit(runner.run(args.arm, destination))
