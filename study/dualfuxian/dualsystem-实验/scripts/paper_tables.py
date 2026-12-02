"""Build seed plans and compute the three manuscript tables from verified outputs."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sqlite3
from statistics import mean, stdev


SEEDS = (42, 123, 456, 789, 1024)
ARMS = {
    "pure_llm": ("Pure-LLM (no System 1)", {"baseline_mode": "continuous_llm", "memory": False}),
    "no_system1_memory": ("No System 1 (w/ memory)", {"baseline_mode": "continuous_llm"}),
    "event": ("Event-Triggered LLM", {"baseline_mode": "event_llm"}),
    "no_memory": ("No Memory", {"memory": False}),
    "pure_rule": ("Pure-Rule", {"baseline_mode": "pure_rule", "memory": False}),
    "full": ("Full Model", {}),
    "no_bias": ("No Neg.-Utility Bias", {"no_negative_bias": True}),
    "fixed": ("Fixed Personality", {"fixed_personality": True}),
    "no_reflection": ("No Reflection", {"no_distillation": True}),
}
TABLE5 = ("pure_llm", "no_system1_memory", "event", "no_memory", "pure_rule", "full")
TABLE7 = ("full", "event", "no_memory", "no_bias", "fixed", "no_reflection", "pure_rule", "pure_llm")
LEARNED_ARMS = ("full", "fixed", "no_reflection")
TABLE7_FIRST_DAY = tuple(arm for arm in TABLE7 if arm not in LEARNED_ARMS[1:])
RATE_COUNTS = {"regret_pct": ("regret_n", "episode_n"),
               "emergency_pct": ("survival_n", "model_decisions")}
SUITES = {
    "day": tuple(dict.fromkeys((*TABLE5, *TABLE7))),
    "learned": LEARNED_ARMS,
}


def build_plan(path, agents, suite, seeds, only, controller_options, share_day_one=False, *, case="12nodes"):
    arms = tuple(only or SUITES[suite])
    if not set(arms) <= set(SUITES[suite]):
        raise ValueError(f"Use stages from the {suite} suite")
    if share_day_one:
        if suite != "learned" or "full" not in arms:
            raise ValueError("A shared day one needs the Full Model in the learned suite")
        arms = ("full", *(arm for arm in arms if arm != "full"))
    cohort = json.loads(agents.read_text(encoding="utf-8-sig"))
    if case == "12nodes" and len(cohort) != 16:
        raise ValueError("The published 12-node tables have 16 LLM agents")
    if case == "nanjing" and (len(cohort) < 16 or not {"net_file", "npcs_file"} <= controller_options.keys()):
        raise ValueError("The Nanjing experiment requires its road graph, background demand and at least 16 controlled EVs")
    jobs = []
    for seed in seeds:
        for arm in arms:
            job = dict(name=f"{arm}_{suite}_{seed}", seed=seed, case=case,
                       days=1 if suite == "day" else 2, start_hour=0 if case == "nanjing" else 6, end_hour=24,
                       scs_power_kw=7, agents_file=str(agents.resolve()), memory=True,
                       baseline_mode="full", compact_replies=False, paper_event_gate=True,
                       seed_local_inference=True, no_negative_bias=False, fixed_personality=False,
                       no_distillation=False)
            if case == "nanjing":
                job.update(input_set="foundation", traffic_engine="sumo", day_boundary="reset",
                           sumo_background_routing="static", policy_vehicles=16, policy_cohort_seed=42)
            job.update(controller_options)
            job.update(ARMS[arm][1])
            if share_day_one and arm in ("fixed", "no_reflection"):
                job["warmup_job"] = f"full_{suite}_{seed}"
            jobs.append(job)
    payload = json.dumps(jobs, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != jobs:
        raise ValueError("Choose a new plan path for a different job list")
    path.write_text(payload, encoding="utf-8")
    print(f"{len(jobs)} jobs -> {path.resolve()}")


def read_rows(folder, name, day=None):
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if day is None or int(row["Day"]) == day]


def validate_persisted_memory(folder, manifest):
    settings = manifest.get("scientific_settings", {}).get("memory", {})
    threshold = settings.get("snapshot_storage_threshold")
    if threshold is None:
        return
    expected = Counter(
        (row["Agent_ID"], row["Content_Str"]) for row in read_rows(folder, "raw_memories")
        if row["Type"] != "SNAPSHOT" or int(row["Importance"]) >= threshold
    )
    database = folder / "chroma_db" / "chroma.sqlite3"
    stored = Counter()
    if database.is_file():
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            stored.update(connection.execute("""
                SELECT owner.string_value, document.string_value
                FROM embedding_metadata AS owner
                JOIN embedding_metadata AS document
                  ON document.id = owner.id AND document.key = 'chroma:document'
                WHERE owner.key = 'agent_id'
            """))
    if stored != expected:
        missing = (expected - stored).total()
        extra = (stored - expected).total()
        raise ValueError(f"Persistent memory differs from the run log ({missing} missing, {extra} extra): {folder}")


def validate_reply_trace(folder, manifest):
    csv_calls = Counter((r["Agent_ID"], int(r["Prompt_Tokens"] or 0), int(r["Completion_Tokens"] or 0))
                        for r in read_rows(folder, "llm_usage"))
    captured = Counter()
    with (folder / "api_replies.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            reply = json.loads(line)
            usage = reply["usage"] or {}
            captured[reply["agent_id"], usage.get("prompt_tokens") or 0, usage.get("completion_tokens") or 0] += 1
    count = captured.total()
    if (csv_calls != captured or manifest["recorded_replies"] != count or manifest["new_remote_calls"]
            or manifest["new_local_calls"] + manifest["reused_replies"] != count):
        raise ValueError(f"Model reply capture and usage log differ: {folder}")
    validate_persisted_memory(folder, manifest)
    shared = manifest.get("shared_day_one")
    if shared:
        source = Path(shared["source"])
        reference = json.loads((source / "run_manifest.json").read_text(encoding="utf-8"))
        checkpoint = {key: shared[key] for key in ("steps", "replies", "memories")}
        source_hashes = {key: value["sha256"] for key, value in reference["inputs"].items()}
        run_hashes = {key: value["sha256"] for key, value in manifest["inputs"].items()}
        if (reference["status"] != "completed" or reference["kind"] != "live_llm"
                or reference["first_day_warmup"] != checkpoint or manifest["first_day_warmup"] != checkpoint
                or manifest["reused_replies"] < shared["replies"] or source_hashes != run_hashes):
            raise ValueError(f"Unverified shared daytime provenance: {folder}")
        for filename, prefix_size in (("api_replies.jsonl", shared["replies"]),
                                      ("memory_identities.jsonl", shared["memories"])):
            streams = []
            for path in (source, folder):
                with (path / filename).open(encoding="utf-8") as handle:
                    streams.append([{k: v for k, v in json.loads(line).items() if k != "latency_ms"}
                                    for line in islice(handle, prefix_size)])
            if len(streams[0]) != prefix_size or streams[0] != streams[1]:
                raise ValueError(f"Shared daytime records differ in {filename}: {folder}")


def planned_trip_coverage(manifest, trips, day, selected=None):
    reference = manifest.get("inputs", {}).get("agents_file")
    if reference is None:
        return {}
    source = Path(reference["path"])
    if not source.is_file():
        return {}
    payload = source.read_bytes()
    if sha256(payload).hexdigest() != reference["sha256"]:
        return {}
    agents = json.loads(payload.decode("utf-8-sig"))
    offset = timedelta(days=day - 1)
    planned = {(agent["id"], trip["trip_id"]): datetime.fromisoformat(trip["latest_arrival_time"]) + offset
               for agent in agents if selected is None or agent["id"] in selected for trip in agent["schedule"]["trips"]}
    if not planned:
        return {}
    completed = {}
    for row in trips:
        key = row["Agent_ID"], row["Trip_ID"]
        if key in planned:
            if key in completed or row["Planned_Arr_Time"] != planned[key].strftime("%H:%M"):
                raise ValueError(f"Unexpected arrival deadline or duplicate completion for {key} on day {day}")
            completed[key] = max(0, int(row["Delay_Min"]))
    matched = planned.keys() & completed.keys()
    simulation = manifest["scientific_settings"]["simulation"]
    cutoff = datetime.fromisoformat(simulation["base_date"]) + offset + timedelta(hours=simulation["end_hour"])
    missing = planned.keys() - matched
    censored_lateness = sum(max(0, (cutoff - planned[trip]).total_seconds() / 60) for trip in missing)
    return dict(planned_trips=len(planned), scheduled_trips_completed=len(matched),
                scheduled_trip_completion_pct=100 * len(matched) / len(planned),
                unfinished_scheduled_trips=len(missing),
                late_if_unfinished_arrived_at_close=(sum(completed[trip] for trip in matched) + censored_lateness)
                / len(planned))


def mean_delay_excluding_carryover(trips, start_hour):
    arrivals = defaultdict(list)
    for row in trips:
        hour, minute = map(int, row["Actual_Arr_Time"][:5].split(":"))
        clock = hour * 60 + minute
        if clock == 0 and start_hour > 0:
            clock = 1440
        arrivals[row["Agent_ID"]].append((clock, max(0, int(row["Delay_Min"]))))
    total = 0
    for journey in arrivals.values():
        previous = start_hour * 60
        for clock, late in sorted(journey, key=lambda item: item[0]):
            total += min(late, max(0, clock - previous))
            previous = clock
    return total / len(trips) if trips else None


def day_metrics(folder, manifest, day):
    trips = read_rows(folder, "trips", day)
    grid = read_rows(folder, "grid_stats", day)
    slots = [(r["Time"], r["Agent_ID"]) for r in read_rows(folder, "agent_trajectories", day)]
    grid_times = {r["Time"] for r in grid}
    agents = {agent for _, agent in slots}
    simulation = manifest["scientific_settings"]["simulation"]
    steps = (simulation["end_hour"] - simulation["start_hour"]) * 60 // simulation["step_minutes"]
    population = manifest.get("decision_population") or {}
    expected_agents = sum(population["policies"].values()) if "policies" in population else 16
    selected = set(population.get("selected_vehicle_ids", agents))
    if (len(grid) != steps or len(grid_times) != steps or {clock for clock, _ in slots} != grid_times
            or len(agents) != expected_agents
            or len(set(slots)) != len(slots) or len(slots) != steps * expected_agents or not selected <= agents):
        raise ValueError(f"Incomplete day coverage: {folder}")
    calls = read_rows(folder, "llm_usage", day)
    decision_rows = [r for r in calls if r["Call_Type"] == "decision"]
    decisions = len(decision_rows)
    trips = [r for r in trips if r["Agent_ID"] in selected]
    episodes = [r for r in read_rows(folder, "episode_logs", day) if r["Agent_ID"] in selected]
    costs = [r for r in read_rows(folder, "charging_events", day)
             if r["ID"] in selected and float(r["Energy_kWh"] or 0) > 0]
    energy = sum(float(r["Energy_kWh"]) for r in costs)
    expense = sum(float(r["Cost"]) for r in costs)
    negative = sum(r["Evaluation"] in ("FAILURE", "REGRET") for r in episodes)
    episode_outcomes_by_trigger = defaultdict(Counter)
    for episode in episodes:
        episode_outcomes_by_trigger[episode["Trigger"]][episode["Evaluation"]] += 1
    operations = manifest.get("operations_by_day", {}).get(str(day), {})
    overrides = operations.get("survival_overrides", 0)
    if overrides > decisions:
        raise ValueError(f"Invalid intervention counts: {folder}")
    discarded_input = operations.get("discarded_prompt_tokens", 0)
    discarded_output = operations.get("discarded_completion_tokens", 0)
    input_tokens = sum(int(r["Prompt_Tokens"] or 0) for r in calls) + discarded_input
    output_tokens = sum(int(r["Completion_Tokens"] or 0) for r in calls) + discarded_output
    configuration = manifest["scientific_settings"]["ablation"]["baseline_mode"]
    source_files = manifest.get("source_sha256")
    source_version = sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest() if source_files else None
    if configuration == "continuous_llm" and (
            decisions != steps * len(selected)
            or {(r["Time"], r["Agent_ID"]) for r in decision_rows}
            != {(clock, agent) for clock, agent in slots if agent in selected}):
        raise ValueError(f"Expected one call per agent-minute: {folder}")
    if configuration == "pure_rule" and calls:
        raise ValueError(f"Pure rule made an LLM call: {folder}")
    uninterrupted = manifest["reused_replies"] == 0
    api_attempts = operations.get("api_attempts", 0) if uninterrupted else None
    retrievals = operations.get("local_memory_queries", 0)
    if api_attempts is not None and api_attempts < len(calls):
        raise ValueError(f"The attempt count is lower than the reply count: {folder}")
    full_day_timing = uninterrupted and manifest["scientific_settings"]["simulation"]["days"] == 1
    trip_coverage = planned_trip_coverage(manifest, trips, day, selected)
    return dict(
        source=str(folder.resolve()), source_version_sha256=source_version, seed=manifest["runtime"]["seed"], day=day,
        case=manifest["runtime"]["case"], policy_vehicles=len(selected),
        station_occupancy=manifest["scientific_settings"]["ablation"].get("enforce_station_occupancy", False),
        rule_fcs_complete=manifest["scientific_settings"]["ablation"].get("rule_fcs_complete", False),
        rule_proactive_charging=manifest["scientific_settings"]["ablation"].get("rule_proactive_charging", False),
        event_physical_protocol=manifest["scientific_settings"]["ablation"].get("event_physical_protocol", False),
        correct_schedule_context=manifest["scientific_settings"]["ablation"].get("correct_schedule_context", False),
        enforce_action_constraints=manifest["scientific_settings"]["ablation"].get("enforce_action_constraints", False),
        case_incremental_charge_delay=manifest["scientific_settings"]["ablation"].get("case_incremental_charge_delay", False),
        hours=manifest["controller_wall_s"] / 3600 if full_day_timing else None,
        api_calls=len(calls), api_attempts=api_attempts,
        model_calls_by_type=dict(Counter(row["Call_Type"] for row in calls)),
        model_decisions=decisions, retrievals=retrievals,
        decisions_with_retrieved_memory=sum(
            bool((row.get("Retrieved_Memories") or "").strip()) for row in decision_rows
        ),
        inference_and_lookup_operations=api_attempts + retrievals if api_attempts is not None else None,
        edge_candidates=operations.get("decision_edges", 0),
        edge_suppressed=operations.get("edge_suppressed_by_filter", 0),
        edge_preempted_by_rule=operations.get("edge_preempted_by_rule"),
        edge_suppressed_by_state={state: operations[f"edge_suppressed_in_{state.lower()}"]
                                  for state in ("ALERT", "LIGHT_SLEEP", "COMMITTED", "DEEP_FOCUS")
                                  if f"edge_suppressed_in_{state.lower()}" in operations},
        fcs_completion_overrides=operations.get("fcs_completion_overrides", 0),
        shared_day_one=manifest.get("shared_day_one"),
        prompt_tokens=input_tokens, completion_tokens=output_tokens, total_tokens=input_tokens + output_tokens,
        length_limited_replies=operations.get("length_limited_replies", 0),
        discarded_prompt_tokens=discarded_input, discarded_completion_tokens=discarded_output,
        trips=len(trips), late=mean(max(0, int(row["Delay_Min"])) for row in trips) if trips else None,
        late_excluding_carryover=mean_delay_excluding_carryover(
            trips, manifest["scientific_settings"]["simulation"]["start_hour"]),
        raw_cost_per_kwh=expense / energy if energy else None, energy_kwh=energy, raw_charging_cost=expense,
        regret_n=negative, episode_n=len(episodes),
        episode_outcomes_by_trigger=dict(episode_outcomes_by_trigger),
        regret_pct=100 * negative / len(episodes) if episodes and configuration != "pure_rule" else None,
        survival_n=overrides, emergency_pct=100 * overrides / decisions if decisions else 0.0 if configuration == "pure_rule" else None,
        **trip_coverage,
    )


def observed_night_learning(folder, manifest, day):
    updates = read_rows(folder, "agent_evolution", day)
    memories = read_rows(folder, "raw_memories", day)
    changes = [
        row["Agent_ID"]
        for row in updates
        if float(row["Old_Anxiety"]) != float(row["New_Anxiety"])
        or float(row["Old_PriceSens"]) != float(row["New_PriceSens"])
    ]
    flags = manifest["scientific_settings"]["ablation"]
    if flags["fixed_personality"] and changes:
        raise ValueError(f"Recorded personality changed in the fixed-personality condition: {folder}")
    if flags["no_distillation"] and any(row["Type"] == "HEURISTIC" for row in memories):
        raise ValueError(f"Recorded distilled rules in the no-reflection condition: {folder}")
    selected = (manifest.get("decision_population") or {}).get("selected_vehicle_ids")
    if selected is not None:
        selected = set(selected)
        updates = [row for row in updates if row["Agent_ID"] in selected]
        changes = [agent for agent in changes if agent in selected]
        memories = [row for row in memories if row["Agent_ID"] in selected]
    memory_types = Counter(row["Type"] for row in memories)
    return dict(personality_updates_logged=len(updates), agents_with_personality_change=len(changes),
                rules_recorded=memory_types["HEURISTIC"], episodes_recorded=memory_types["EPISODE"])


def load_results(batches):
    measurements = defaultdict(list)
    signatures = set()
    occupancy_modes = set()
    rule_policies = set()
    event_policies = set()
    decision_protocols = set()
    charge_attribution = set()
    cohorts = set()
    for batch in batches:
        batch_file = batch if batch.is_file() else batch / "batch.json"
        state = json.loads(batch_file.read_text(encoding="utf-8"))
        for name, item in state["jobs"].items():
            if item["status"] != "completed":
                continue
            arm, suite, seed = name.rsplit("_", 2)
            if arm not in ARMS or suite not in SUITES:
                raise ValueError(f"Unknown paper ablation {name}")
            source, = Path(item["output"]).glob("results/*/run_manifest.json")
            manifest = json.loads(source.read_text(encoding="utf-8"))
            if (manifest["status"] != "completed" or manifest["kind"] not in ("live_llm", "live_llm_continuation", "pure_rule")
                    or manifest["scientific_settings"]["station"]["scs_max_power_kw"] != 7
                    or manifest["runtime"]["seed"] != int(seed)):
                raise ValueError(f"Unexpected run provenance: {source}")
            settings = manifest["scientific_settings"]
            simulation, ablation = settings["simulation"], settings["ablation"]
            expected = {"baseline_mode": "full", "no_negative_bias": False, "fixed_personality": False,
                        "no_distillation": False, "memory": True} | ARMS[arm][1]
            for key in ("baseline_mode", "no_negative_bias", "fixed_personality", "no_distillation"):
                if ablation[key] != expected[key]:
                    raise ValueError(f"Configuration mismatch for {key} in {source}")
            case = manifest["runtime"]["case"]
            start = 0 if case == "nanjing" else 6
            if ablation["disable_memory"] == expected["memory"] or (simulation["start_hour"], simulation["end_hour"],
                    simulation["step_minutes"], simulation["sumo_step_length"]) != (start, 24, 1, 1):
                raise ValueError(f"Memory configuration or physical clock differs in {source}")
            population = manifest.get("decision_population") or {}
            selected = tuple(sorted(population.get("selected_vehicle_ids", ())))
            if case == "nanjing" and (len(set(selected)) != 16 or manifest["runtime"].get("traffic_engine") != "sumo"):
                raise ValueError(f"The Nanjing ablations require the matched 16-vehicle SUMO cohort: {source}")
            cohorts.add((case, selected))
            validate_reply_trace(source.parent, manifest)
            occupancy_modes.add(ablation.get("enforce_station_occupancy", False))
            decision_protocols.add((ablation.get("correct_schedule_context", False),
                                    ablation.get("enforce_action_constraints", False)))
            if arm == "pure_rule":
                rule_policies.add((ablation.get("rule_fcs_complete", False), ablation.get("rule_proactive_charging", False)))
            if arm in ("event", "full", "no_memory", "no_bias", "fixed", "no_reflection"):
                event_policies.add(ablation.get("event_physical_protocol", False))
            if arm != "pure_rule":
                charge_attribution.add(ablation.get("case_incremental_charge_delay", False))
            signatures.add(tuple((k, v["sha256"]) for k, v in sorted(manifest["inputs"].items())))
            for day in range(1, manifest["scientific_settings"]["simulation"]["days"] + 1):
                sample = day_metrics(source.parent, manifest, day)
                if suite == "learned" and day == 1:
                    sample.update(observed_night_learning(source.parent, manifest, day))
                group = measurements[(arm, suite, day)]
                if any(row["seed"] == sample["seed"] for row in group):
                    raise ValueError(f"Repeated seed {seed} for {arm}/{suite}/day {day}")
                group.append(sample)
    if len(signatures) > 1:
        raise ValueError("Report experiments with different physical or agent inputs separately")
    if len(cohorts) > 1:
        raise ValueError("Report ablations for the same policy cohort and scenario")
    if len(occupancy_modes) > 1:
        raise ValueError("Report the station occupancy variants separately")
    if len(rule_policies) > 1:
        raise ValueError("Report the pure-rule charging policies separately")
    if len(event_policies) > 1:
        raise ValueError("Report the event-trigger protocols separately")
    if len(decision_protocols) > 1:
        raise ValueError("Report the differing schedule context and action constraint protocols separately")
    if len(charge_attribution) > 1:
        raise ValueError("Report the different charge episode delay definitions separately")
    return measurements


def aggregate(rows, column, decimals):
    values = [r[column] for r in rows if r.get(column) is not None]
    if not values:
        return "—"
    answer = f"{mean(values):,.{decimals}f}"
    return f"{answer} ± {stdev(values):,.{decimals}f}" if len(values) > 1 else answer


def table(measurements, order, suite, day, fields):
    columns = ["配置", "种子数", *(label for label, _, _ in fields)]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |"]
    for arm in order:
        rows = measurements.get((arm, suite, day), [])
        values = [ARMS[arm][0], str(len(rows))]
        for _, key, places in fields:
            value = aggregate(rows, key, places)
            if key in RATE_COUNTS:
                numerator_key, denominator_key = RATE_COUNTS[key]
                available = [row for row in rows if row.get(key) is not None]
                denominator = sum(row[denominator_key] for row in available)
                if denominator:
                    numerator = sum(row[numerator_key] for row in available)
                    value += f" ({numerator:,}/{denominator:,})"
            values.append(value)
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def validity_table(path):
    columns = ["指标", "Pure LLM", "Prompt Masking", "Prompt + Pydantic", "Dual System"]
    group_order = ("raw", "prompt_masking", "prompt_pydantic", "dual_system")
    lines = ["| " + " | ".join(columns) + " |", "|---|---:|---:|---:|---:|"]
    records = json.loads(path.read_text(encoding="utf-8"))
    sample_counts = [sum(seed[arm]["n"] for seed in records["by_seed"].values()) for arm in group_order]
    lines.append("| 实际评测样本数 | " + " | ".join(map(str, sample_counts)) + " |")
    for label, key in (("原始回复无法直接解析为 JSON 对象", "invalid_json"), ("动作字段缺失或类型错误", "invalid_schema"),
                       ("站点不在真实候选内", "invalid_station"),
                       ("物理不可行", "infeasible_action"), ("生成阶段有缺陷", "raw_flawed"),
                       ("达到输出 token 上限", "truncated_replies"),
                       ("Pydantic 补全或标准化", "pydantic_repairs"), ("FSM 拦截", "fsm_intercepts"),
                       ("最终非法", "final_illegal")):
        values = [label]
        for arm in group_order:
            items = []
            for seed in records["by_seed"].values():
                data = seed[arm]
                count = data["raw_errors"].get(key, data.get(key))
                if data["n"] and count is not None:
                    items.append({"percent": 100 * count / data["n"]})
            values.append(aggregate(items, "percent", 2))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def validity_protocol(path):
    stamp = path.with_name("spec.json")
    if not stamp.is_file():
        return ""
    protocol = json.loads(stamp.read_text(encoding="utf-8"))
    results = json.loads(path.read_text(encoding="utf-8"))
    decoding = protocol.get("structured_decoding")
    sample_count = results.get("contexts")
    available_count = results.get("available_contexts")
    selection = ""
    if available_count is not None and sample_count == available_count:
        selection = f"纳入回放捕获的全部 {sample_count} 个模型决策情境。"
    elif available_count is not None and sample_count is not None:
        selection = (f"在回放捕获的 {available_count} 个模型决策情境中，依物理状态分配样本，"
                     f"在各状态内按原顺序等距取样，共 {sample_count} 个。")
    states = "、".join(f"{state} {count} 个" for state, count in sorted(results.get("distribution", {}).items()))
    notes = [
        selection,
        f"各组使用相同情境，物理状态为 {states}。" if states else "",
        {True: "API 约束为 JSON 对象。", False: "接口采用自由生成。"}.get(decoding, ""),
        "JSON 格式错误按整条回复直接解析计数，包含用 Markdown 代码块包裹的对象。",
        "两个提示组共用输出字段与全局动作表。" if protocol.get("common_action_contract") else "",
        "两个提示组共用观测，只有掩码组收到当前可行动作清单。" if protocol.get("shared_context") else "",
        "按执行器的约束重评，当前无行程的停车情境中发车属于不可行。"
        if path.name == "schedule_feasibility.json" else "",
    ]
    return "".join(notes) + f" [评测设置](<{stamp.resolve().as_posix()}>)"


def report(batches, output, validity):
    measurements = load_results(batches)
    overhead = (("API Calls", "api_attempts", 0), ("Input Tokens", "prompt_tokens", 0),
                ("Output Tokens", "completion_tokens", 0), ("Total Tokens", "total_tokens", 0), ("Wall Time (h)", "hours", 3))
    first = next((row for group in measurements.values() for row in group), None)
    nanjing = first is not None and first["case"] == "nanjing"
    cost_label = "Avg. Cost (CNY/kWh)" if nanjing else "Avg. Cost"
    behaviors = (("Avg. Delay (min)", "late", 2), (cost_label, "raw_cost_per_kwh", 3),
                 ("后悔率 %", "regret_pct", 2), ("紧急干预率 %", "emergency_pct", 2))
    completion = (("计划行程", "planned_trips", 1), ("按日完成率 %", "scheduled_trip_completion_pct", 2),
                  ("全体计划行程迟到下界", "late_if_unfinished_arrived_at_close", 2),
                  ("扣除上一趟传递迟到", "late_excluding_carryover", 2))
    title = "# 消融实验"
    if first is not None:
        title = "# 南京 SUMO 消融实验" if nanjing else "# 12 节点消融实验"
    paragraphs = [title, "额定慢充 7 kW。按种子报告均值 ± 样本标准差。一个种子时展示实测值。"]
    versions = {row["source_version_sha256"] for group in measurements.values()
                for row in group if row["source_version_sha256"]}
    if len(versions) > 1:
        paragraphs.append(f"本表包含 {len(versions)} 个模拟器源码版本。每个种子的来源和源码指纹见 per_seed.json。")
    if first is not None:
        occupancy_label = "同步版本" if first["station_occupancy"] else "原始版本"
        paragraphs.append(f"站点排队和进离站采用{occupancy_label}。")
        if first["correct_schedule_context"]:
            paragraphs.append("动作观测采用校正后的出发时序。")
        if first["enforce_action_constraints"]:
            paragraphs.append("启用结构化动作修复和状态、站点及电量检查。")
    rule_runs = measurements.get(("pure_rule", "day", 1), [])
    if rule_runs:
        departure_label = "完成快充并达到设置阈值" if rule_runs[0]["rule_fcs_complete"] else "满足出发电量"
        paragraphs.append(f"纯规则在{departure_label}时离开快充站。")
        if rule_runs[0]["rule_proactive_charging"]:
            paragraphs.append("纯规则在停车或在途出现舒适阈值或恐慌阈值信号时也可选择充电。")
    if any(row["event_physical_protocol"] for group in measurements.values() for row in group):
        paragraphs.append("完整模型与事件基线共享真实交通延误、充电连接和全网电价倍率的分档信号。"
                          "在途累计交通时间损失每跨过一个整分钟可触发重评。"
                          "事件基线保留日程与充电的自动物理规则，内部认知计时器只用于完整系统。")
    if any(row["case_incremental_charge_delay"] for group in measurements.values() for row in group):
        paragraphs.append("充电经历使用该次会话新增的逾期时间评价。")
    paragraphs.extend(["## Table 5 计算开销", table(measurements, TABLE5, "day", 1, overhead),
                       "报告本地 Qwen 推理请求次数，含额外重试。耗时采用完整实时运行的控制时间，"
                       "token 包含有用量记录的截断回复。本地记忆查询次数见 per_seed.json。"])
    if validity:
        protocol = validity_protocol(validity)
        paragraphs.extend(["## Table 6 动作有效性", validity_table(validity),
                           "比例单位为百分比。Masking、Pydantic 与 FSM 使用配对的同一批模型回复，生成阶段统计因此一致。",
                           protocol])
    paragraphs.extend(["## Table 7 行为消融",
                       "### A. 首日策略与记忆检索",
                       table(measurements, TABLE7_FIRST_DAY, "day", 1, behaviors),
                       "### B. 次日人格演化与规则提炼",
                       table(measurements, LEARNED_ARMS, "learned", 2, behaviors),
                       "次日完整模型提供同日参照。首日轨迹来源与首夜干预见 per_seed.json。",
                       "迟到采用逐趟 max(0, 实际到达减最晚到达)。费用为计量充电费与电量之比。"
                       "后悔率为各策略实际生成的可评价经历中标为失败或后悔的比例。紧急干预率分母为模型动作回复。"
                       "括号报告原始计数，多种子时合计计数。",
                       "### 首日行程完成诊断",
                       table(measurements, TABLE7_FIRST_DAY, "day", 1, completion),
                       "### 次日行程完成诊断",
                       table(measurements, LEARNED_ARMS, "learned", 2, completion),
                       "按输入文件的计划行程统计。未完成的行程按日末到达推算迟到下界。"
                       "右列按已完成行程统计，仅计入上一趟到达后新增的逾期分钟。"])
    if any(measurements.get((arm, "learned", 1)) for arm in LEARNED_ARMS):
        observed_learning = (("人格演化记录", "personality_updates_logged", 0),
                             ("参数改变的智能体", "agents_with_personality_change", 0),
                             ("写入规则", "rules_recorded", 0),
                             ("写入经历", "episodes_recorded", 0))
        paragraphs.extend([
            "### 第一晚的消融核验",
            table(measurements, LEARNED_ARMS, "learned", 1, observed_learning),
            "按纳入比较的决策车队核验。参数变化由首夜演化日志中的更新前后数值计算，"
            "规则和经历计数取第一日所属的写入记录。",
        ])
    output.mkdir(parents=True, exist_ok=True)
    (output / "tables.md").write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    payload = {"/".join(map(str, k)): v for k, v in measurements.items()}
    (output / "per_seed.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    plan = modes.add_parser("plan")
    plan.add_argument("--case", choices=("12nodes", "nanjing"), default="12nodes")
    plan.add_argument("--agents-file", type=Path, required=True)
    plan.add_argument("--net-file", type=Path)
    plan.add_argument("--npcs-file", type=Path)
    plan.add_argument("--station-file", type=Path)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--suite", choices=SUITES, default="day")
    plan.add_argument("--seeds", type=int, nargs="+", default=(SEEDS[0],))
    plan.add_argument("--only", choices=ARMS, nargs="+")
    plan.add_argument("--enforce-station-occupancy", action="store_true")
    plan.add_argument("--correct-schedule-context", action="store_true")
    plan.add_argument("--enforce-action-constraints", action="store_true")
    plan.add_argument("--event-physical-protocol", action="store_true")
    plan.add_argument("--rule-fcs-complete", action="store_true")
    plan.add_argument("--case-incremental-charge-delay", action="store_true")
    plan.add_argument("--share-day-one", action="store_true",
                      help="In the learned suite, share daytime replies with the full model before the first night")
    write = modes.add_parser("report")
    write.add_argument("--batch", type=Path, action="append", default=[], help="Batch output directory or its batch.json")
    write.add_argument("--validity", type=Path)
    write.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        if len(set(args.seeds)) != len(args.seeds) or len(set(args.only or ())) != len(args.only or ()):
            parser.error("Seeds and configurations must be unique")
        options = {key: True for key in ("enforce_station_occupancy", "correct_schedule_context",
                                         "enforce_action_constraints", "event_physical_protocol",
                                         "rule_fcs_complete", "case_incremental_charge_delay") if getattr(args, key)}
        for key in ("net_file", "npcs_file", "station_file"):
            path = getattr(args, key)
            if path is not None:
                options[key] = str(path.resolve(strict=True))
        build_plan(args.output, args.agents_file, args.suite, args.seeds, args.only, options, args.share_day_one,
                   case=args.case)
    else:
        report(args.batch, args.output, args.validity)


if __name__ == "__main__":
    main()
