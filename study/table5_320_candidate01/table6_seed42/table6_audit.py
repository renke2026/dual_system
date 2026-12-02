"""Report the expanded action ablation with distinct generation and dispatch metrics."""

from collections import Counter
from pathlib import Path
import sys

from table6_report import (
    BASE, EXPANDED_PAIR_FILE, EXPANDED_RUN, FREE_DECODER, HERE, MEASUREMENT,
    PAIR_FILE, digest, read_json, write_json,
)

sys.path.insert(0, str(BASE / "source"))
sys.path.insert(0, str(HERE / "protocol_check"))

from run_protocol_check import read_records
from score_protocol_check import audit_live_day, evaluate, summarize


def score_probe(context_file, folder, expected_spec):
    capture = read_json(context_file)
    contexts = {row["index"]: row for row in capture["contexts"]}
    spec = read_json(folder / "spec.json")
    if spec != expected_spec | {"limit": len(contexts), "context_sha256": digest(context_file)}:
        raise ValueError(f"Changed inference inputs in {folder}")
    ledger = folder / "replies.jsonl"
    seed, = spec["seeds"]
    return score_seed(read_records(ledger), contexts, set(capture["action_vocabulary"]), seed) | dict(
        contexts_sha256=digest(context_file), reply_sha256=digest(ledger), ledger=str(ledger.resolve()),
    )


def score_seed(rows, contexts, vocabulary, seed):
    expected = {(seed, index, arm) for index in contexts for arm in ("raw", "masked")}
    observed = {(row["seed"], row["context"], row["prompt"]) for row in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError(f"Incomplete matched experiment for seed {seed}")
    outcomes = {"raw": [], "masked": []}
    intercepted = []
    for row in rows:
        context = contexts[row["context"]]
        outcome = evaluate(row["content"], context, vocabulary)
        if (row["state"] != context["state"] or outcome["fsm_intercepted"] != row["fsm_intercepted"]
                or outcome["pydantic_rejected"] != row["schema_rejected"]):
            raise ValueError(f"Mismatch with the runtime guards for seed {seed}, context {row['context']}")
        outcomes[row["prompt"]].append(outcome | {"finish_reason": row["finish_reason"]})
        if row["prompt"] == "masked" and outcome["fsm_intercepted"]:
            intercepted.append({"context": row["context"], "state": row["state"],
                                "time": context["observation"]["current_time"], "allowed": context["allowed"],
                                "decision": outcome["raw_decision"], "station_id": outcome["raw_station_id"],
                                "issues": outcome["pydantic_errors"], "fallback": outcome["final_decision"]})
    scores = {arm: summarize(arm_outcomes) for arm, arm_outcomes in outcomes.items()}
    n = len(contexts)
    raw, masked = scores["raw"], scores["masked"]
    return dict(contexts=n, vehicles=len({row["agent"] for row in contexts.values()}),
                states=dict(Counter(row["state"] for row in contexts.values())),
                raw=raw, masked=masked, intercepted=intercepted,
                final_illegal=[raw["raw_flawed"], masked["raw_flawed"], masked["after_pydantic"], masked["after_fsm"]])


def percent(count, denom):
    return "—" if count is None else f"{100 * count / denom:.2f}%（{count}/{denom}）"


def render(result):
    main = result["free_decoder_192"]
    raw, masked = main["raw"], main["masked"]
    n = main["contexts"]
    lines = ["# Table 6. Ablation of constraint mechanisms on action validity", "",
             f"37 节点 SUMO、候选 01、320 辆策略电动车、本地 Qwen2.5-7B-Instruct、主种子 42。"
             f"四组共用 {n} 个决策情境，涉及 {main['vehicles']} 辆车。停车、行驶、赴桩、充电各 48 个。",
             "情境从双系统整日轨迹和事件触发轨迹 08:00 前的核验窗口按状态及时间抽取，并保留原 48 个情境。赴桩情境来自事件触发轨迹。",
             "", "| 指标 | Pure LLM（短测估计） | Prompt Masking | Prompt + Pydantic | Dual System |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, field in [("原始无效 JSON 格式", "invalid_json"), ("原始字段不合规", "invalid_schema"),
                        ("原始未知动作", "unknown_action"), ("原始无效站点标识", "invalid_station"),
                        ("原始物理不可行动作", "infeasible_action")]:
        counts = [raw["raw_errors"][field]] + [masked["raw_errors"][field]] * 3
        lines.append("| " + " | ".join([name] + [percent(count, n) for count in counts]) + " |")
    for name, counts in [
        ("原始生成缺陷（去重）", [raw["raw_flawed"]] + [masked["raw_flawed"]] * 3),
        ("Pydantic 自动修复", [None, None] + [masked["pydantic_repaired"]] * 2),
        ("Pydantic 拒绝", [None, None] + [masked["pydantic_rejected"]] * 2),
        ("FSM 拦截", [None, None, None, masked["fsm_intercepted"]]),
        ("**最终非法或不可下发**", main["final_illegal"]),
    ]:
        lines.append("| " + " | ".join([name] + [percent(count, n) for count in counts]) + " |")
    lines += ["",
              "两种提示共用观测、全局动作词表和 JSON 字段要求。有掩码提示额外列出各情境的可用动作。"
              "接口层关闭 JSON 强制。Pure LLM 列估计同一批情境下的无掩码表现。后三列复用同一批带掩码的原始回复。",
              "无效 JSON 指原回复无法直接解析为裸 JSON 对象。可提取的围栏对象仍核对字段、动作和站点。"
              "物理不可行只评价已知动作是否违反当前状态许可或续航可达性。生成缺陷按含任一问题的回复去重。",
              "Pydantic 自动修复计恢复格式或必填字段，以及纠正不合规的显式字段值。"
              "通过结构校验的回复仍可能含有非法动作。结构校验拒绝的回复计入拒绝行。"
              "最终行在结构校验前包含无法直接送入动作接口的回复，结构校验后计已放行的非法动作。所有比例以每列的情境总数为分母。",
              f"无掩码和有掩码组分别检出 {raw['envelopes']} 和 {masked['envelopes']} 条 Markdown 围栏格式回复。"
              f"两组分别有 {n - raw['extracted']} 和 {n - masked['extracted']} 条回复无法提取 JSON 对象。",
              "", "## 同一批 48 情境的接口开关对照", "",
              "| 接口 JSON 强制 | 无掩码无效 JSON | 有掩码无效 JSON | 有掩码 Pydantic 修复 | Pydantic 后非法动作 | FSM 后非法动作 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, key in [("关闭", "free_decoder_48"), ("开启", "structured_48")]:
        score = result[key]
        a, b = score["raw"], score["masked"]
        counts = [a["raw_errors"]["invalid_json"], b["raw_errors"]["invalid_json"], b["pydantic_repaired"],
                  b["after_pydantic"], b["after_fsm"]]
        lines.append("| " + " | ".join([label] + [percent(count, score["contexts"]) for count in counts]) + " |")
    live = result["live_day"]
    lines += ["", "## 双系统整日运行复核", "",
              f"从整日 API 日志核对 {live['n']} 条完整动作回复。原始无效 JSON {percent(live['raw_errors']['invalid_json'], live['n'])}，"
              f"Pydantic 自动修复 {percent(live['pydantic_repaired'], live['n'])}，FSM 拦截 {percent(live['fsm_intercepted'], live['n'])}，"
              f"最终非法动作 {percent(live['after_fsm'], live['n'])}。",
              "原稿公开了各层职责及整日默认使用的结构化解码。表 6 没有交代逐列的返回格式、情境数或分母。"
              "本次使用分层抽样的主种子结果，比例描述抽样情境中的动作校验表现。", ""]
    return "\n".join(lines)


def main():
    baseline = read_json(MEASUREMENT / "spec.json")
    capture = read_json(EXPANDED_PAIR_FILE)
    manifest_file = Path(capture["source_manifests"]["dual_system"])
    manifest = read_json(manifest_file)
    if baseline["profile"] != manifest["effective_local_server"] or not baseline["structured_decoding"]:
        raise ValueError("The Table 6 probe must use the Candidate 01 model settings")
    if (capture["initial_contexts_sha256"] != digest(PAIR_FILE)
            or capture["initial_free_decoder_replies_sha256"] != digest(FREE_DECODER / "replies.jsonl")
            or capture["contexts"][:48] != read_json(PAIR_FILE)["contexts"]
            or not (EXPANDED_RUN / "replies.jsonl").read_bytes().startswith((FREE_DECODER / "replies.jsonl").read_bytes())):
        raise ValueError("The expanded probe must retain the 48 verified context-reply pairs")
    free = baseline | {"structured_decoding": False}
    _, live = audit_live_day(manifest_file.parent, manifest, set(capture["action_vocabulary"]))
    result = dict(seed=42, vehicles_in_source=320, stratum_counts=capture["stratum_counts"],
                  structured_48=score_probe(PAIR_FILE, MEASUREMENT, baseline),
                  free_decoder_48=score_probe(PAIR_FILE, FREE_DECODER, free),
                  free_decoder_192=score_probe(EXPANDED_PAIR_FILE, EXPANDED_RUN, free),
                  live_day=live, scorer_sha256=digest(HERE / "protocol_check/score_protocol_check.py"))
    write_json(HERE / "table6_audited_data.json", result)
    report = render(result)
    (HERE / "table6_audited.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
