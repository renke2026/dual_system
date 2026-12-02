"""Freeze the matched five-seed Table 6 panel and summarize all completed replies."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from table6_audit import read_records, score_seed
from table6_report import (
    BASE, EVENT_CUTOFF, EXPANDED_PAIR_FILE, EXPANDED_RUN, HERE,
    digest, identity, read_capture, read_json, write_json,
)


SEEDS = (42, 123, 456, 789, 1024)
OUTPUT = HERE.parent / "table6_five_seeds"
PANEL = OUTPUT / "paired_contexts.json"
MEASUREMENT = OUTPUT / "measurement"
LABELS = ("Unmasked LLM（短测估计）", "Prompt Masking", "Prompt + Pydantic", "Dual System")


def has_station_boundary(row):
    from src.agent.planner import Planner
    from src.common import EnvironmentObservation

    options = sorted(set(row["allowed"]) & set(Planner.NEED_TARGET_DECISIONS))
    if not options:
        return False
    observation = EnvironmentObservation.model_validate(row["observation"])
    return not observation.nearby_stations or any(
        Planner.action_feasibility_errors(
            {"decision": options[0], "target_station_id": station.station_id}, row["allowed"], observation,
        )
        for station in observation.nearby_stations
    )


def prepare():
    if OUTPUT.exists():
        raise ValueError("The five-seed panel has already been prepared")
    if tuple(row["seed"] for row in read_json(BASE / "table5_data.json")["seeds"]) != SEEDS:
        raise ValueError("Expected the five manuscript execution seeds")
    prior = read_json(EXPANDED_PAIR_FILE)
    spec = read_json(EXPANDED_RUN / "spec.json")
    prior_ledger = EXPANDED_RUN / "replies.jsonl"
    audited = read_json(HERE / "table6_audited_data.json")["free_decoder_192"]
    if (spec["context_sha256"] != digest(EXPANDED_PAIR_FILE) or spec["structured_decoding"]
            or not spec["shared_context"] or spec["seeds"] != [42] or spec["limit"] != 192
            or digest(prior_ledger) != audited["reply_sha256"]):
        raise ValueError("The verified reference panel and seed-42 replies must match")

    source = {key: Path(path) for key, path in prior["source_manifests"].items()}
    pools = (
        read_capture("dual_system", HERE / "dual_replay_completed", source["dual_system"]),
        read_capture("event_triggered", HERE / "event_early_replay", source["event_triggered"], before=EVENT_CUTOFF),
    )
    original = prior["contexts"]
    seen = {identity(row) for row in original}
    boundary = []
    # Eligibility uses available actions and the simulator's station reachability check only.
    for pool in pools:
        for row in pool:
            key = identity(row)
            if key not in seen and has_station_boundary(row):
                boundary.append(row)
                seen.add(key)
    boundary.sort(key=identity)
    for index, row in enumerate(boundary, start=len(original)):
        row["index"] = index
    contexts = original + boundary
    by_state = dict(Counter(row["state"] for row in contexts))
    if len(original) != 192 or len(contexts) != len(seen) or len(boundary) != 24:
        raise ValueError("The reference and station-boundary panel sizes do not match")

    MEASUREMENT.mkdir(parents=True)
    design = dict(seeds=SEEDS, reference_contexts=len(original), added_boundary_contexts=len(boundary),
                  states=by_state, reused_reference_replies=2 * len(original),
                  boundary_rule="Captured context permits an action requiring a station, with no listed station or at least one listed station rejected by the runtime feasibility check.",
                  reference_context_sha256=spec["context_sha256"], reference_ledger_sha256=digest(prior_ledger))
    write_json(PANEL, prior | {"contexts": contexts, "design": design})
    write_json(MEASUREMENT / "spec.json", spec | {"limit": len(contexts), "seeds": SEEDS, "context_sha256": digest(PANEL)})
    (MEASUREMENT / "replies.jsonl").write_bytes(prior_ledger.read_bytes())
    print(f"Frozen {len(contexts)} contexts per seed, including {len(boundary)} additional station-boundary cases")


def metric_counts(score):
    raw, masked = score["raw"], score["masked"]
    generation_fields = (
        ("Invalid JSON format", "invalid_json"),
        ("Invalid action fields", "invalid_schema"),
        ("Unknown action", "unknown_action"),
        ("Invalid station ID", "invalid_station"),
        ("Physically infeasible action", "infeasible_action"),
    )
    result = {label: [raw["raw_errors"][field]] + [masked["raw_errors"][field]] * 3
              for label, field in generation_fields}
    return result | {
        "Overall flawed output": [raw["raw_flawed"]] + [masked["raw_flawed"]] * 3,
        "Auto-repaired by Pydantic": [None, None] + [masked["pydantic_repaired"]] * 2,
        "Rejected by Pydantic": [None, None] + [masked["pydantic_rejected"]] * 2,
        "Intercepted by FSM": [None, None, None, masked["fsm_intercepted"]],
        "Final illegal or unusable output": score["final_illegal"],
    }


def audit_checks(score):
    raw, masked = score["raw"], score["masked"]
    final = score["final_illegal"]
    return dict(
        json_errors_in_both_prompt_arms=all(arm["raw_errors"]["invalid_json"] > 0 for arm in (raw, masked)),
        pydantic_repairs_observed=masked["pydantic_repaired"] > 0,
        physical_differs_from_overall=all(arm["raw_errors"]["infeasible_action"] != arm["raw_flawed"]
                                          for arm in (raw, masked)),
        only_dual_has_zero_final=all(final[:3]) and final[3] == 0,
    )


def aggregate(scores):
    metrics = [metric_counts(score) for score in scores.values()]
    rates = {}
    for label in metrics[0]:
        columns = []
        for column in range(len(LABELS)):
            counts = [metric[label][column] for metric in metrics]
            if counts[0] is None:
                if any(count is not None for count in counts):
                    raise ValueError(f"Inconsistent metric eligibility for {label}")
                columns.append(None)
            else:
                values = [100 * count / score["contexts"] for count, score in zip(counts, scores.values(), strict=True)]
                columns.append(dict(mean=mean(values), sd=stdev(values)))
        rates[label] = columns
    return rates


def render(data):
    n = data["contexts_per_seed"]
    lines = [
        "# Table 6. Ablation of constraint mechanisms on action validity", "",
        f"37 节点 SUMO，候选 01，320 辆策略电动车，本地 Qwen2.5-7B-Instruct。五个随机种子各使用 {n} 个配对情境。",
        "固定情境沿用种子 42 单种子表的清单，涉及 100 辆车。双系统整日轨迹提供 80 个，事件触发轨迹 08:00 前提供 112 个。"
        "按来源和物理状态分层，从各层按时间排序后等距选取，停车、行驶、赴桩、充电各 48 个。"
        "以时间、车辆 ID 和物理状态去重。赴桩情境来自事件触发轨迹。",
        "五个种子分别控制模型解码。两组提示共用观测、全局动作词表和 JSON 字段要求，关闭接口 JSON 强制。"
        "Prompt Masking 增加当前可用动作列表。后三列处理同一批带掩码回复。",
        f"下表按种子计算百分比，再取五个种子的均值 ± 样本标准差。各列分母均为每种子的 {n} 个情境。", "",
        "| Evaluation metric (%) | " + " | ".join(LABELS) + " |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, columns in data["mean_and_sample_sd"].items():
        values = ["—" if cell is None else f"{cell['mean']:.2f} ± {cell['sd']:.2f}" for cell in columns]
        lines.append("| " + " | ".join([label] + values) + " |")
    lines += [
        "", "Invalid JSON format 统计无法直接解析为裸 JSON 对象的原始回复。可提取的围栏对象继续核对动作。"
        "物理不可行统计已知动作违反状态许可或续航可达性，生成缺陷统计含任一问题的回复。",
        "Pydantic 修复按格式或字段是否被恢复计数，拒绝另计。最终行在结构校验前包含无法直接下发的格式或字段缺陷，"
        "结构校验后统计已放行的非法动作。FSM 拦截后的回退动作使用原有状态和可达性检查。",
        "", "## 逐种子核对", "",
        "| 种子 | JSON 不合规（无掩码 / 有掩码） | Pydantic 修复 | 物理不可行 / 生成缺陷（无掩码） |"
        " 物理不可行 / 生成缺陷（有掩码） | 最终非法或不可下发（四列顺序） | 四项均满足 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for seed, score in data["by_seed"].items():
        raw, masked = score["raw"], score["masked"]
        errors = "/".join(str(arm["raw_errors"]["invalid_json"]) for arm in (raw, masked))
        repairs = masked["pydantic_repaired"]
        raw_physical = f"{raw['raw_errors']['infeasible_action']}/{raw['raw_flawed']}"
        masked_physical = f"{masked['raw_errors']['infeasible_action']}/{masked['raw_flawed']}"
        final = " / ".join(str(value) for value in score["final_illegal"])
        passed = "是" if all(score["checks"].values()) else "否"
        lines.append(f"| {seed} | {errors} | {repairs} | {raw_physical} | {masked_physical} | {final} | {passed} |")
    lines += ["", f"逐种子表以条数表示，分母均为 {n}。原始回复与推理设置见 `measurement`，逐种子详细统计见 `table6_data.json`。"
              f"推理日志还包含 {data['run_contexts_per_seed'] - n} 个扩展边界情境。正式表按原情境清单匹配。", ""]
    return "\n".join(lines)


def report():
    capture = read_json(PANEL)
    reference_panel = read_json(EXPANDED_PAIR_FILE)
    reference = reference_panel["contexts"]
    contexts = {row["index"]: row for row in reference}
    run_contexts = {row["index"] for row in capture["contexts"]}
    spec = read_json(MEASUREMENT / "spec.json")
    prior_spec = read_json(EXPANDED_RUN / "spec.json")
    if (spec != prior_spec | {"limit": len(run_contexts), "seeds": list(SEEDS), "context_sha256": digest(PANEL)}
            or capture["contexts"][:len(reference)] != reference or len(contexts) != prior_spec["limit"]
            or capture["action_vocabulary"] != reference_panel["action_vocabulary"]):
        raise ValueError("The stored inference inputs do not match the frozen design")
    ledger = MEASUREMENT / "replies.jsonl"
    if not ledger.read_bytes().startswith((EXPANDED_RUN / "replies.jsonl").read_bytes()):
        raise ValueError("The seed-42 reference replies changed")
    records = read_records(ledger)
    expected = {(seed, index, arm) for seed in SEEDS for index in run_contexts for arm in ("raw", "masked")}
    observed = {(row["seed"], row["context"], row["prompt"]) for row in records}
    if observed != expected or len(records) != len(expected):
        raise ValueError("The five-seed inference log is incomplete or contains duplicates")
    grouped = defaultdict(list)
    for row in records:
        if row["context"] in contexts:
            grouped[row["seed"]].append(row)
    vocabulary = set(capture["action_vocabulary"])
    by_seed = {seed: score_seed(grouped[seed], contexts, vocabulary, seed) for seed in SEEDS}
    for result in by_seed.values():
        result["checks"] = audit_checks(result)
    data = dict(seeds=SEEDS, contexts_per_seed=len(contexts), inference_replies=sum(map(len, grouped.values())),
                run_contexts_per_seed=len(run_contexts), run_replies=len(records),
                stratum_counts=reference_panel["stratum_counts"], mean_and_sample_sd=aggregate(by_seed), by_seed=by_seed,
                contexts_sha256=digest(EXPANDED_PAIR_FILE), run_contexts_sha256=digest(PANEL),
                reply_sha256=digest(ledger), model_settings=spec)
    write_json(OUTPUT / "table6_data.json", data)
    manuscript_table = render(data)
    (OUTPUT / "table6.md").write_text(manuscript_table, encoding="utf-8")
    print(manuscript_table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "report"))
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    else:
        report()
