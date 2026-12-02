"""Build the paired primary-seed context set and verify the Table 6 results."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PAIR_FILE = HERE / "paired_contexts.json"
MEASUREMENT = HERE / "measurement"
EXPANDED_PAIR_FILE = HERE / "paired_contexts_192.json"
FREE_DECODER = HERE / "free_decoder"
EXPANDED_RUN = HERE / "free_decoder_192"
STATES = ("IDLE", "DRIVING", "HUNTING", "CHARGING")
ARMS = ("raw", "prompt_masking", "prompt_pydantic", "dual_system")
EVENT_CUTOFF = "08:00"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def minutes(clock):
    hour, minute = map(int, clock.split(":"))
    return hour * 60 + minute or 1440


def read_capture(arm, directory, source, before=None):
    replay_path, = directory.glob("context_replay/results/*/run_manifest.json")
    replay = read_json(replay_path)
    original = read_json(source)
    capture = read_json(directory / "contexts.json")
    if (Path(capture["trace"]).resolve() != source.parent.resolve()
            or Path(replay["replay_source"]).resolve() != source.parent.resolve()
            or replay["kind"] != "development_replay"
            or original["status"] != "completed" or original["kind"] != "live_llm"
            or original["completed_steps"] != 1440
            or replay["new_local_calls"] or replay["new_remote_calls"]
            or original["runtime"]["seed"] != 42 or original["runtime"]["case"] != "nanjing"
            or replay["decision_population"] != original["decision_population"]
            or replay["source_sha256"] != original["source_sha256"]
            or replay["inputs"] != original["inputs"]):
        raise ValueError(f"Unverified seed-42 source replay: {directory}")
    if before is None:
        if (replay["status"] != "completed" or replay["completed_steps"] != 1440
                or replay["reused_replies"] != original["recorded_replies"]):
            raise ValueError(f"The full-day replay is incomplete: {directory}")
    elif (capture.get("capture_before_time") != before or replay["error_type"] != "EndOfContextWindow"
            or replay["reused_replies"] != len(capture["contexts"])):
        raise ValueError(f"The intended morning replay did not reach {before}: {directory}")

    def earlier_rows(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return [r for r in csv.DictReader(stream) if minutes(r["Time"]) < minutes(before)]

    for filename in ("grid_stats.csv", "network_traffic.csv"):
        replay_log = replay_path.with_name(filename)
        original_log = source.with_name(filename)
        if before is None:
            matches = digest(replay_log) == digest(original_log)
        else:
            rows = earlier_rows(replay_log)
            matches = len(rows) == minutes(before) - 1 and rows == earlier_rows(original_log)
        if not matches:
            raise ValueError(f"The replay changed the physical trace: {replay_path.with_name(filename)}")

    with source.with_name("llm_usage.csv").open(encoding="utf-8-sig", newline="") as stream:
        decisions = Counter((r["Agent_ID"], r["Time"]) for r in csv.DictReader(stream)
                            if r["Call_Type"] == "decision" and (before is None or minutes(r["Time"]) < minutes(before)))
    rows = capture["contexts"]
    if Counter((r["agent"], r["observation"]["current_time"][11:16]) for r in rows) != decisions:
        raise ValueError(f"Capture and original decision log differ: {directory}")
    members = set(original["decision_population"]["selected_vehicle_ids"])
    if any(not r["allowed"] or r["state"] not in STATES or r["agent"] not in members for r in rows):
        raise ValueError(f"Invalid context or cohort in {directory}")
    return [r | {"source_policy": arm, "source_context_index": r["index"]} for r in rows]


def identity(row):
    return row["observation"]["current_time"], row["agent"], row["state"]


def evenly_spaced(rows, n):
    if n > len(rows):
        raise ValueError(f"Requested {n} contexts from a pool of {len(rows)}")
    return [rows[(len(rows) - 1) * i // max(1, n - 1)] for i in range(n)]


def prepare():
    table5 = read_json(BASE / "table5_data.json")
    dual, = (r for r in table5["seeds"] if r["seed"] == 42)
    sources = {"dual_system": Path(dual["manifest"]), "event_triggered": Path(table5["event_triggered"]["manifest"])}
    manifests = {key: read_json(path) for key, path in sources.items()}
    full, event = manifests.values()
    selected_ids = full["decision_population"]["selected_vehicle_ids"]
    if (len(selected_ids) != 320 or selected_ids != event["decision_population"]["selected_vehicle_ids"]
            or full["inputs"] != event["inputs"] or full["source_sha256"] != event["source_sha256"]):
        raise ValueError("The two seed-42 traces must share the Candidate 01 input and 320-vehicle cohort")
    captures = {
        "dual_system": read_capture("dual_system", HERE / "dual_replay_completed", sources["dual_system"]),
        "event_triggered": read_capture("event_triggered", HERE / "event_early_replay",
                                        sources["event_triggered"], before=EVENT_CUTOFF),
    }
    selected = []
    per_state = {}
    for state in STATES:
        dual_pool = [row for row in captures["dual_system"] if row["state"] == state]
        event_pool = [row for row in captures["event_triggered"] if row["state"] == state]
        from_dual = evenly_spaced(dual_pool, min(6, len(dual_pool)))
        taken = {identity(row) for row in from_dual}
        remaining_event = [row for row in event_pool if identity(row) not in taken]
        from_event = evenly_spaced(remaining_event, 12 - len(from_dual))
        selected.extend(from_dual + from_event)
        per_state[state] = dict(available_dual=len(dual_pool), available_event=len(event_pool),
                                sampled_dual=len(from_dual), sampled_event=len(from_event))
    if len({identity(row) for row in selected}) != len(selected) or len(selected) != 48:
        raise ValueError("Expected 48 distinct, matched decision contexts")
    selected.sort(key=identity)
    for index, row in enumerate(selected):
        row["index"] = index
    vocabulary = sorted({command for pool in captures.values() for row in pool for command in row["allowed"]})
    write_json(PAIR_FILE, dict(seed=42, policy_vehicles=320,
                              source_manifests={k: str(p.resolve()) for k, p in sources.items()},
                              event_contexts_before=EVENT_CUTOFF, stratum_counts=per_state,
                              action_vocabulary=vocabulary, contexts=selected))
    print(json.dumps(per_state, indent=2))


def expand():
    """Add 36 matched contexts per state and reuse only identical inference inputs."""
    if EXPANDED_PAIR_FILE.exists() or EXPANDED_RUN.exists():
        raise ValueError("The expanded Table 6 experiment already exists")
    paired = read_json(PAIR_FILE)
    source = {key: Path(path) for key, path in paired["source_manifests"].items()}
    dual = read_capture("dual_system", HERE / "dual_replay_completed", source["dual_system"])
    event = read_capture("event_triggered", HERE / "event_early_replay",
                         source["event_triggered"], before=EVENT_CUTOFF)
    original = paired["contexts"]
    spec = read_json(FREE_DECODER / "spec.json")
    replies_file = FREE_DECODER / "replies.jsonl"
    replies = [json.loads(line) for line in replies_file.read_text(encoding="utf-8").splitlines()]
    expected = {(42, row["index"], arm) for row in original for arm in ("raw", "masked")}
    observed = {(reply["seed"], reply["context"], reply["prompt"]) for reply in replies}
    if (spec["context_sha256"] != digest(PAIR_FILE) or spec["structured_decoding"]
            or spec["seeds"] != [42] or spec["limit"] != 48 or not spec["shared_context"]
            or len(original) != 48 or observed != expected or len(replies) != len(expected)):
        raise ValueError("The 48-context free-decoder control is incomplete or has different settings")

    additional = []
    used = {identity(row) for row in original}
    for state in STATES:
        original_dual = sum(row["state"] == state and row["source_policy"] == "dual_system"
                            for row in original)
        # Parked events are scarce. Keep their observed range and fill the remainder with full-day decisions.
        pools = ((event, 36), (dual, 36)) if state == "IDLE" else ((dual, 24 - original_dual), (event, 36))
        remaining = 36
        for pool, quota in pools:
            unique = {identity(row): row for row in pool if row["state"] == state and identity(row) not in used}
            eligible = [unique[key] for key in sorted(unique)]
            new = evenly_spaced(eligible, min(quota, remaining, len(eligible)))
            additional.extend(new)
            used.update(identity(row) for row in new)
            remaining -= len(new)
        if remaining:
            raise ValueError(f"Insufficient distinct matched contexts in {state}")

    additional.sort(key=identity)
    for index, row in enumerate(additional, start=len(original)):
        row["index"] = index
    contexts = original + additional
    if len(used) != 192 or Counter(row["state"] for row in contexts) != dict.fromkeys(STATES, 48):
        raise ValueError("Expected 192 distinct contexts, 48 per physical state")
    counts = {state: dict(Counter(row["source_policy"] for row in contexts if row["state"] == state))
              for state in STATES}
    write_json(EXPANDED_PAIR_FILE, paired | {
        "contexts": contexts, "stratum_counts": counts, "initial_contexts_sha256": digest(PAIR_FILE),
        "initial_free_decoder_replies_sha256": digest(replies_file),
    })
    EXPANDED_RUN.mkdir()
    write_json(EXPANDED_RUN / "spec.json", spec | {"context_sha256": digest(EXPANDED_PAIR_FILE), "limit": 192})
    (EXPANDED_RUN / "replies.jsonl").write_bytes(replies_file.read_bytes())
    print(json.dumps(counts, indent=2))


def summarize():
    sys.path.insert(0, str(BASE / "source"))
    from scripts.paper_action_validity import reevaluate, summarize_experiment

    capture = read_json(PAIR_FILE)
    contexts = capture["contexts"]
    indexed = {row["index"]: row for row in contexts}
    spec = read_json(MEASUREMENT / "spec.json")
    stored = read_json(MEASUREMENT / "metrics.json")
    replies_file = MEASUREMENT / "replies.jsonl"
    rows = [json.loads(line) for line in replies_file.read_text(encoding="utf-8").splitlines()]
    expected = {(42, index, prompt) for index in indexed for prompt in ("raw", "masked")}
    got = {(row["seed"], row["context"], row["prompt"]) for row in rows}
    source = read_json(Path(capture["source_manifests"]["dual_system"]))
    if (got != expected or len(rows) != len(expected) or len(indexed) != 48
            or spec["seeds"] != [42] or spec["context_sha256"] != digest(PAIR_FILE)
            or spec["profile"] != source["effective_local_server"]
            or not spec["structured_decoding"] or not spec["shared_context"]):
        raise ValueError("Inference replies or model settings do not match the paired primary-seed experiment")
    reevaluate(rows, indexed)
    result = summarize_experiment(rows, contexts, [42])
    if result["overall"] != stored["overall"]:
        raise ValueError("The captured responses do not reproduce the reported metrics")
    write_json(HERE / "table6_data.json", result | {
        "inference_replies": len(rows), "pure_llm": "Estimated from the same 48 contexts without state-specific action masking or post-processing",
        "stratum_counts": capture["stratum_counts"], "source_manifests": capture["source_manifests"],
        "event_contexts_before": capture["event_contexts_before"],
        "context_sha256": spec["context_sha256"], "scorer_sha256": digest(BASE / "source/scripts/paper_action_validity.py"),
    })

    lines = [
        "# Table 6. Ablation of constraint mechanisms on action validity", "",
        "候选 01 的 37 节点 SUMO 场景，320 辆策略车，主种子 42。",
        "四列共用 48 个实测决策情境。停车、行驶、赴桩和充电各 12 个。",
        f"每种状态最多从双系统整日轨迹取 6 个，其余从事件触发轨迹 {capture['event_contexts_before']} 前的核验窗口补齐。",
        "在各轨迹各状态内按时间等距抽样。", "",
        "| 指标 | Pure-LLM（短测估计） | Prompt Masking | Prompt + Pydantic | Dual System |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| **生成错误** | | | | |",
    ]
    metrics = [
        ("Invalid JSON", "invalid_json"), ("Invalid action fields", "invalid_schema"),
        ("Invalid Station ID", "invalid_station"), ("Physically Infeasible Action", "infeasible_action"),
        ("Overall Flawed Output", "raw_flawed"), ("**约束校验**", None),
        ("Auto-Repaired by Pydantic", "pydantic_repairs"), ("Rejected by Pydantic", "pydantic_rejections"),
        ("Intercepted by FSM", "fsm_intercepts"), ("**Final Illegal Action**", "final_illegal"),
    ]
    for label, field in metrics:
        cells = [label]
        for arm in ARMS:
            data = result["overall"][arm]
            count = data["raw_errors"].get(field, data.get(field))
            n = data["n"]
            cells.append("" if field is None else "—" if count is None else f"{100 * count / n:.2f}% ({count}/{n})")
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(["", "四列共用物理观测、全局动作词表和 JSON 输出契约。只有后三列收到当前情境的可行动作清单。",
                  "未掩码和有掩码各实际生成 48 条回复。后三列逐层评分同一批有掩码回复。",
                  "Pure-LLM 的比例估计对应表中的均衡测试情境。",
                  "Pydantic 修复只计把有缺陷的回复恢复为可执行动作。结构拒绝单列计数。",
                  "各类生成错误可以重叠。总体缺陷率按有任一错误的回复计数。", ""])
    (HERE / "table6.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "expand", "summarize"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "expand":
        expand()
    else:
        summarize()
