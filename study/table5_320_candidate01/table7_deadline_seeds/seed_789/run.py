"""Run the existing Table 7 experiment on each archived Candidate 01 seed."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from filelock import FileLock


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DEADLINE = BASE / "table7_deadline"


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"The recorded experiment input differs: {path}")
        return
    with path.open("xb") as stream:
        stream.write(content)


def freeze_json(path, data):
    freeze(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def prepare():
    original_protocol_path = DEADLINE / "protocol.json"
    original = read_json(original_protocol_path)
    table_five = BASE / "table5_data.json"
    seed_rows = read_json(table_five)["seeds"]
    seeds = [row["seed"] for row in seed_rows]
    if len(seeds) < 2 or len(seeds) != len(set(seeds)) or original["seed"] not in seeds:
        raise ValueError("The Candidate 01 roster must contain distinct seeds, including the Table 7 reference")
    reference = read_json(Path(original["reference"]))
    shared = {
        **original["archive_sha256"],
        str(original_protocol_path): digest(original_protocol_path),
        str(DEADLINE / "observations.py"): digest(DEADLINE / "observations.py"),
        str(DEADLINE / "run.py"): digest(DEADLINE / "run.py"),
        str(table_five): digest(table_five),
        str(Path(__file__).resolve()): digest(Path(__file__).resolve()),
    }
    for row in seed_rows:
        seed = row["seed"]
        archive = Path(row["manifest"])
        run = read_json(archive)
        comparable = (run["inputs"] == reference["inputs"]
                      and run["source_sha256"] == reference["source_sha256"]
                      and run["effective_local_server"] == reference["effective_local_server"])
        if (not comparable or run["status"] != "completed" or run["completed_steps"] != 1440
                or run["runtime"]["seed"] != seed or run["runtime"]["case"] != reference["runtime"]["case"]):
            raise ValueError(f"The seed {seed} reference is not from the matched Candidate 01 setup")
        if seed == original["seed"]:
            continue
        directory = HERE / f"seed_{seed}"
        directory.mkdir(exist_ok=True)
        protocol = {key: value for key, value in original.items() if key != "shared_history"}
        protocol.update(seed=seed, reference=str(archive), archive_sha256=shared | {str(archive): digest(archive)})
        freeze_json(directory / "protocol.json", protocol)
        # The runner records these fingerprints alongside each raw result. Analysis imports
        # the recorded deadline adapter from its original location to keep its dependencies.
        freeze(directory / "run.py", Path(__file__).read_bytes())
        freeze(directory / "observations.py", (DEADLINE / "observations.py").read_bytes())
    freeze_json(HERE / "seeds.json", {"seeds": seeds, "existing_seed": original["seed"], "arms": original["variants"]})
    print(f"Frozen seed roster: {seeds}. Existing matched evaluation: {original['seed']}.")


def run(seed, arm, attempt):
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        raise ValueError(f"Start a fresh process with PYTHONHASHSEED={seed}")
    directory = HERE / f"seed_{seed}"
    roster = read_json(HERE / "seeds.json")
    if seed not in roster["seeds"] or seed == roster["existing_seed"] or not directory.is_dir():
        raise ValueError(f"Seed {seed} is not a pending seed in this batch")
    if arm not in ("training", *roster["arms"]):
        raise ValueError(f"Unknown arm: {arm}")
    sys.path.insert(0, str(DEADLINE))
    import run as deadline_runner

    runner = deadline_runner.runner
    runner.HERE = directory
    # New seeds obtain their own completed learning day under the same observation model.
    runner.unique_manifest = deadline_runner.original_unique_manifest
    for snapshot, source in ((directory / "run.py", Path(__file__)),
                             (directory / "observations.py", DEADLINE / "observations.py")):
        if digest(snapshot) != digest(source):
            raise ValueError(f"The archived adapter changed: {snapshot}")
    destination = directory / "runs" / arm / f"attempt_{attempt}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination) + ".lock", timeout=0):
        if destination.exists():
            raise FileExistsError(f"Use a fresh attempt path: {destination}")
        return runner.run(arm, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm")
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.seed is None or args.arm is None:
        parser.error("A run requires --seed and --arm")
    else:
        raise SystemExit(run(args.seed, args.arm, args.attempt))
