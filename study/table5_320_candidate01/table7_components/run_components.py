"""Run the four memory and learning ablations from the archived Candidate 01 first day."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import os
from pathlib import Path
import sys

from filelock import FileLock


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / "source"
SEED = 42
ARMS = ("no_retrieval", "no_negative_bias", "fixed_personality", "no_distillation")

sys.path.insert(0, str(BASE / "table7_behavioral"))
sys.path.insert(0, str(SOURCE))

from run_variant import configure_shared_first_day, load_json


def omit_archived_rules(replay, trace, digest):
    with (trace / "raw_memories.csv").open(encoding="utf-8-sig", newline="") as stream:
        rule_identities = Counter((row["Agent_ID"], digest(row["Content_Str"]))
                                  for row in csv.DictReader(stream) if row["Day"] == "1" and row["Type"] == "HEURISTIC")
    prefix = replay.memories[:replay.memory_cursor]
    omitted = sum(rule_identities.values())
    for record in replay.memories[replay.memory_cursor:]:
        key = (record["owner"], record["content_sha256"])
        if rule_identities[key]:
            rule_identities[key] -= 1
        else:
            prefix.append(record)
    if not omitted or any(rule_identities.values()):
        raise ValueError("Could not match every omitted distilled rule to the archived night")
    replay.memories = prefix
    return omitted


def apply_component_intervention(arm, config, memory_stream, recorder_type, trace, digest):
    if arm == "no_retrieval":
        original_retrieve = memory_stream.retrieve

        def retrieve(stream, *args, **kwargs):
            if stream.enabled and memory_stream._current_day_index == 2:
                memory_stream._journal.count_operation(2, "table7_withheld_memory_queries")
                return []
            return original_retrieve(stream, *args, **kwargs)

        memory_stream.retrieve = retrieve
        return

    original_boundary = recorder_type.mark_first_day_warmup

    def mark_boundary(recorder, steps):
        original_boundary(recorder, steps)
        # The full first day is verified. Nighttime prompts can now use the same original replies.
        setattr(config.ablation, arm, True)
        if arm == "no_distillation":
            count = omit_archived_rules(recorder.source, trace, digest)
            recorder.count_operation(1, "table7_omitted_distilled_rules", count)

    recorder_type.mark_first_day_warmup = mark_boundary


def run(arm, output):
    from scripts.paper_action_validity import configure_capture_replay
    from scripts import run_local

    day1, = (row for row in load_json(BASE / "table5_data.json")["seeds"] if row["seed"] == SEED)
    trace = Path(day1["manifest"]).parent.resolve()
    source = load_json(trace / "run_manifest.json")
    if (source["kind"], source["status"], source["completed_steps"]) != ("live_llm", "completed", 1440):
        raise ValueError("The archived first-day reference must be a completed live Qwen run")
    if source["runtime"]["local_endpoint"] != "http://127.0.0.1:18080/v1":
        raise ValueError("Expected the recorded local Qwen endpoint")
    configure_capture_replay(trace, output)
    os.environ.pop("DUALSYS_REPLAY_FROM")
    os.environ.update(
        DUALSYS_DAYS="2", DUALSYS_RESUME_FROM=str(trace),
        DUALSYS_LLM_BASE_URL=source["runtime"]["local_endpoint"],
        DUALSYS_BATCH_SLOT_DIR=str(HERE / "llm_slots"),
        DUALSYS_BATCH_API_BUDGET=str(source["runtime"]["server_slots"]), PYTHONIOENCODING="utf-8",
    )

    from config import CONFIG
    from src.agent.core import SimulationAgent
    from src.agent.memory import MemoryStream
    from src.utils.local_server import ensure_local_server
    from src.utils.run_record import ReplySource, RunRecorder, digest, source_fingerprints

    if (source_fingerprints(SOURCE) != source["source_sha256"]
            or ensure_local_server() != source["effective_local_server"]):
        raise ValueError("The simulator and model must match the archived reference")
    configure_shared_first_day("full_day2", CONFIG, SimulationAgent, RunRecorder, ReplySource, trace)
    apply_component_intervention(arm, CONFIG, MemoryStream, RunRecorder, trace, digest)
    original_init = RunRecorder.__init__

    def initialize(recorder, directory, config, root):
        original_init(recorder, directory, config, root)
        recorder.manifest["table7_components"] = dict(
            variant=arm, common_first_day=str(trace), shared_night_replies=True,
            runner_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        recorder.save()

    RunRecorder.__init__ = initialize
    # Reuse the standard launcher for the runtime, random seeds, and complete-day simulator loop.
    sys.argv = [str(SOURCE / "scripts/run_local.py")]
    if Path(sys.executable).resolve() != (SOURCE / ".venv/Scripts/python.exe").resolve():
        raise ValueError("Use the Candidate 01 Python environment")
    return run_local.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    directory = HERE / "runs" / args.arm / f"attempt_{args.attempt}"
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock", timeout=0):
        if directory.exists():
            raise ValueError("Use a fresh attempt directory")
        raise SystemExit(run(args.arm, directory))
