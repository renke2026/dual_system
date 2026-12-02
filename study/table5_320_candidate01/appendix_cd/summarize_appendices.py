"""Verify the live-run evidence and assemble Appendix C.1 and D.3 tables."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from run_day import CASE_ROOT, HERE, MODELS, SEEDS, TIERS


OUT = HERE / "results"
NOMINAL_COLUMNS = ["peak_load_mw", "min_voltage_pu", "peak_price_multiplier", "llm_requests"]
CROSS_COLUMNS = ["invalid_json_pct", "hallucinated_station_pct", "final_illegal_pct",
                 "total_tokens_m", "token_reduction_pct"]
MODEL_FIELDS = {
    "memory": {"reflect_model"},
    "llm": {"deepseek_model", "gemini_model"},
    "local_llm": {"model_name", "base_url", "gguf_file", "auto_start", "server_slots"},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def log(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def completed(root):
    directories = list(root.glob("attempt_*/results/*/run_manifest.json"))
    candidates = []
    for path in directories:
        try:
            m = read(path)
        except (OSError, json.JSONDecodeError):
            continue
        if m["status"] == "completed":
            candidates.append((path, m))
    if len(candidates) > 1:
        raise ValueError(f"Multiple completed repetitions of the same sample: {root}")
    return candidates[0] if candidates else None


def require_day(path, m, seed, model, base=None, *, probe=False, allow_resume=False):
    runtime = m["runtime"]
    network = m["distribution_network"]
    settings = m["scientific_settings"]
    if (m["status"] != "completed" or m["expected_steps"] != 1440 or m["completed_steps"] != 1440
            or (not allow_resume and (m["reused_replies"] or m["replay_source"])) or m["new_remote_calls"]
            or runtime["seed"] != seed or runtime["model"] != model or runtime["traffic_engine"] != "sumo"
            or runtime["precision"] != "Q4_K_M" or runtime["day_boundary"] != "reset"
            or runtime["server_slots"] not in ((1, 2, 4) if model == MODELS[2] else (4,))
            or runtime["context_per_slot"] != 8192
            or runtime["speculative"] != "none" or runtime["compact_replies"] or runtime["scs_power_kw"] != 7
            or settings["llm"]["deepseek_temperature"] != .7 or not settings["ablation"]["enforce_action_constraints"]
            or settings["ablation"]["disable_fsm_intercept"] or settings["ablation"]["disable_pydantic_validation"]
            or settings["ablation"]["baseline_mode"] != ("continuous_llm" if probe else "full")
            or len(set(m["decision_population"]["selected_vehicle_ids"])) != 320
            or not m["local_model_provenance"]["gguf_sha256"]
            or network["slack_voltage_pu"] != {"b1": 1.0}
            or sum(network["days"][0]["solver_steps"].values()) != 1440
            or not set(network["days"][0]["solver_steps"]) <= {"optimal", "optimal_inaccurate"}):
        raise ValueError(f"Nominal run is incomplete or has incompatible settings: {path}")
    if m["effective_local_server"]["model"] != model:
        raise ValueError(f"Unexpected effective model in {path}")
    if base is not None and (m["source_sha256"] != base["source_sha256"] or m["inputs"] != base["inputs"]
            or m["decision_population"]["selected_vehicle_ids"] != base["decision_population"]["selected_vehicle_ids"]
            or m["physical_days"][0]["start"] != base["physical_days"][0]["start"]):
        raise ValueError(f"Run does not match the frozen physical inputs: {path}")


def verify_live_prefixes(path, manifest, replies):
    """Check the native continuation consumed only previously returned live replies."""
    chain = [manifest]
    visited = {path.resolve()}
    segment_path = path
    while manifest["replay_source"] is not None:
        source = (Path(manifest["replay_source"]) / "run_manifest.json").resolve(strict=True)
        if source in visited or source.parents[3] != path.resolve().parents[3]:
            raise ValueError(f"Continuation crosses capture lineages: {path}")
        original = read(source)
        if (manifest["kind"] != "live_llm_continuation" or original["status"] != "failed_or_interrupted"
                or original["new_remote_calls"] or original["recorded_replies"] != manifest["reused_replies"]
                or not 0 < original["recorded_replies"] <= manifest["recorded_replies"]
                or any(original[k] != manifest[k] for k in ("source_sha256", "scientific_settings", "inputs",
                                                            "protocol", "effective_local_server", "expected_steps"))):
            raise ValueError(f"Incompatible original live capture: {source}")
        prior_replies = log(source.parent / "api_replies.jsonl")
        if len(prior_replies) != original["recorded_replies"]:
            raise ValueError(f"Incomplete prefix reply ledger: {source}")
        for old, restored in zip(prior_replies, replies[:len(prior_replies)], strict=True):
            if ({k: v for k, v in old.items() if k != "latency_ms"}
                    != {k: v for k, v in restored.items() if k != "latency_ms"}):
                raise ValueError(f"Live continuation changed an archived reply: {path}")
        for name in ("network_traffic.csv", "grid_intervals.csv", "grid_bus_intervals.csv", "memory_identities.jsonl"):
            captured = (source.parent / name).read_text(encoding="utf-8-sig")
            restored = (segment_path.parent / name).read_text(encoding="utf-8-sig")
            if not restored.startswith(captured):
                raise ValueError(f"Live continuation changed the captured prefix of {name}: {path}")
        chain.append(original)
        visited.add(source)
        manifest, replies = original, prior_replies
        segment_path = source
    if manifest["kind"] != "live_llm" or manifest["reused_replies"] or manifest["new_remote_calls"]:
        raise ValueError(f"The initial segment must be an original live run: {path}")
    return chain


def ledger(path, manifest):
    rows = pd.read_csv(path.parent / "llm_usage.csv", keep_default_na=False)
    replies = log(path.parent / "api_replies.jsonl")
    expected = Counter((r["agent_id"], int(r["usage"]["prompt_tokens"]), int(r["usage"]["completion_tokens"]))
                       for r in replies)
    actual = Counter((r.Agent_ID, int(r.Prompt_Tokens), int(r.Completion_Tokens)) for r in rows.itertuples())
    model = manifest["effective_local_server"]["model"]
    if (len(replies) != manifest["recorded_replies"] or actual != expected
            or manifest["new_local_calls"] + manifest["reused_replies"] != len(replies)
            or not rows.Total_Tokens.eq(rows.Prompt_Tokens + rows.Completion_Tokens).all()
            or not rows.Model.eq(model).all() or not all(r["returned_model"] == model for r in replies)):
        raise ValueError(f"Usage and complete model receipts differ: {path}")
    chain = verify_live_prefixes(path, manifest, replies)
    discarded = sum(op.get("discarded_prompt_tokens", 0) + op.get("discarded_completion_tokens", 0)
                    for segment in chain for op in segment["operations_by_day"].values())
    return rows, replies, discarded


def measurement(path, manifest):
    base = path.parent
    power = pd.read_csv(base / "grid_intervals.csv")
    volt = pd.read_csv(base / "grid_bus_intervals.csv")
    prices = pd.read_csv(base / "grid_stats.csv")
    if (len(power) != 1440 or power.End.nunique() != 1440 or len(prices) != 1440
            or len(volt) != 1440 * 33 or volt.Bus_ID.nunique() != 33
            or volt.duplicated(["End", "Bus_ID"]).any()):
        raise ValueError(f"Incomplete grid logs: {path}")
    np.testing.assert_allclose(volt.groupby("End").Load_MW.sum().reindex(power.End), power.Total_Load_MW, atol=5.e-8)
    day = manifest["distribution_network"]["days"][0]
    voltage = volt.Voltage_pu.min()
    np.testing.assert_allclose(voltage, day["min_voltage_pu"], atol=1.e-9, rtol=0)
    usage, _, _ = ledger(path, manifest)
    return dict(peak_load_mw=power.Total_Load_MW.max(), min_voltage_pu=voltage,
                peak_price_multiplier=prices.Price_Multiplier.max(),
                llm_requests=manifest["operations_by_day"]["1"]["api_attempts"],
                daytime_decisions=int(usage.Call_Type.eq("decision").sum()),
                curtailed_kwh=power.Curtailed_Charging_kWh.sum(),
                below_critical_minutes=day["steps_below_curtailment_threshold"], manifest=str(path))


def append_c(references):
    rows, missing = [], []
    for seed, (baseline_path, baseline) in references.items():
        for tier, changes in TIERS.items():
            run = (baseline_path, baseline) if tier == "reference" else completed(HERE / "nominal" / tier / f"seed{seed}")
            if run is None:
                missing.append(f"C.1/{tier}/{seed}")
                continue
            path, manifest = run
            require_day(path, manifest, seed, MODELS[0], baseline)
            old = baseline["scientific_settings"]
            new = manifest["scientific_settings"]
            expected = old | {name: old[name] | values for name, values in changes.items()}
            # The wrapper uses a prestarted server, with the same weight bytes and generation settings.
            vary_local = {"gguf_file", "auto_start", "base_url"}
            for group in old:
                keys = set(old[group]) - vary_local if group == "local_llm" else set(old[group])
                if any(new[group][key] != expected[group][key] for key in keys):
                    raise ValueError(f"Unmatched scientific settings ({group}) in {path}")
            if manifest["local_model_provenance"]["gguf_sha256"] != baseline["local_model_provenance"]["gguf_sha256"]:
                raise ValueError(f"Unexpected substitute weights for {path}")
            rows.append(dict(tier=tier, seed=seed, threshold_pu=new["grid"]["v_critical"],
                             **measurement(path, manifest)))
    return pd.DataFrame(rows), missing


def probe_values(model, base):
    if model == MODELS[0]:
        estimate = read(CASE_ROOT / "pure_llm_estimate.json")
    else:
        root = HERE / "cross_model" / model / "pure_probe"
        candidates = list(root.glob("attempt_*/estimate.json"))
        if not candidates:
            return None
        path, = candidates
        estimate = read(path)
    path = Path(estimate["source_manifest"])
    m = read(path)
    require_day(path, m, 42, model, probe=True)
    if m["source_sha256"] != base["source_sha256"] or m["inputs"] != base["inputs"]:
        raise ValueError(f"Pure-LLM probe input files differ: {path}")
    reference_probe = read(Path(read(CASE_ROOT / "pure_llm_estimate.json")["source_manifest"]))
    if (m["pure_llm_probe"] != reference_probe["pure_llm_probe"]
            or m["decision_population"]["selected_vehicle_ids"] != base["decision_population"]["selected_vehicle_ids"]):
        raise ValueError("The model's probe uses different vehicles or query times")
    use, _, discarded = ledger(path, m)
    model_token_count = int(use.Total_Tokens.sum()) + discarded
    if (len(use) != 192 or not use.Call_Type.eq("decision").all()
            or estimate["estimated_daily_api_calls"] != 320*1440
            or model_token_count*2400 != estimate["estimated_total_tokens"]):
        raise ValueError(f"Unreconciled Pure-LLM token extrapolation: {path}")
    return model_token_count*2400, path


def require_archived_audit(audit, manifest):
    provenance = read(audit.with_name("provenance.json"))
    if (Path(provenance["manifest"]).resolve() != manifest.resolve()
            or sha(manifest) != provenance["manifest_sha256"]):
        raise ValueError(f"Archived action audit refers to another source day: {audit}")
    if "contexts" in provenance:
        evidence = {Path(provenance["contexts"]): provenance["contexts_sha256"]}
    else:
        evidence = {manifest.parent / "api_replies.jsonl": provenance["api_replies_sha256"],
                    manifest.parent / "llm_usage.csv": provenance["llm_usage_sha256"]}
    if any(sha(path) != digest for path, digest in evidence.items()):
        raise ValueError(f"An archived action audit input changed: {audit}")


def append_d(references):
    missing, values, probes = [], [], {}
    for model in MODELS:
        probe = probe_values(model, references[42][1])
        if probe is None:
            missing.append(f"D.3/{model}/pure_probe")
            probe_manifest = None
        else:
            probes[model] = probe
            probe_manifest = read(probe[1])
        for seed, (base_path, base) in references.items():
            if model == MODELS[0]:
                path, m = base_path, base
                audit = HERE / "cross_model" / "reference_audit" / f"seed{seed}" / "action_validity.jsonl"
            else:
                run = completed(HERE / "cross_model" / model / "reference" / f"seed{seed}")
                if run is None:
                    missing.append(f"D.3/{model}/{seed}")
                    continue
                path, m = run
                audit = path.parents[2] / "action_validity.jsonl"
            if not audit.is_file():
                missing.append(f"D.3/{model}/{seed}/audit")
                continue
            require_day(path, m, seed, model, base, allow_resume=model == MODELS[2])
            if model == MODELS[0]:
                require_archived_audit(audit, path)
            for group, settings in base["scientific_settings"].items():
                paired = m["scientific_settings"][group]
                model_fields = MODEL_FIELDS.get(group, set())
                if ({k: v for k, v in settings.items() if k not in model_fields}
                        != {k: v for k, v in paired.items() if k not in model_fields}):
                    raise ValueError(f"Unmatched cross-model settings in {group}: {path}")
            artifact = m["local_model_provenance"]["gguf_sha256"]
            if probe_manifest is not None and (
                    probe_manifest["local_model_provenance"]["gguf_sha256"] != artifact
                    or probe_manifest["runtime"]["server_slots"] != m["runtime"]["server_slots"]
                    or probe_manifest["scientific_settings"]["local_llm"] != m["scientific_settings"]["local_llm"]):
                raise ValueError(f"The workday and Pure-LLM probe must use the same local model configuration: {path}")
            usage, replies, discarded = ledger(path, m)
            actions = log(audit)
            notes = usage[usage.Call_Type.eq("decision")]
            expected = Counter(zip(notes.Agent_ID, notes.Time, notes.Validated_Decision))
            if (Counter((a["agent"], a["time"][11:16], a["final_decision"]) for a in actions) != expected
                    or Counter((a["agent"], a["prompt_sha256"]) for a in actions)
                       - Counter((r["agent_id"], r["prompt_sha256"]) for r in replies)):
                raise ValueError(f"Action audit does not match full decisions and receipts: {path}")
            n = len(actions)
            sent = sum(a["issued"] for a in actions)
            if (not 0 < sent <= n or any((a["final_decision"] != "ERROR") != a["issued"] for a in actions)):
                raise ValueError(f"Inconsistent accounting of forwarded actions: {audit}")
            raw_bad = sum(a["malformed"] for a in actions)
            stations_bad = sum(a["invalid_station"] for a in actions)
            illegal = sum(bool(a["final_errors"]) for a in actions if a["issued"])
            tokens = int(usage.Total_Tokens.sum()) + discarded
            values.append(dict(model=model, seed=seed, server_slots=m["runtime"]["server_slots"],
                               api_timeout_s=m["runtime"]["api_timeout_s"], gguf_sha256=artifact,
                               decision_responses=n, forwarded_actions=sent,
                               invalid_json=raw_bad, hallucinated_station=stations_bad, final_illegal=illegal,
                               total_tokens=tokens, discarded_tokens=discarded, resumed_reply_count=m["reused_replies"],
                               invalid_json_pct=100*raw_bad/n,
                               hallucinated_station_pct=100*stations_bad/n, final_illegal_pct=100*illegal/sent,
                               total_tokens_m=tokens/1e6, pure_llm_estimated_tokens=probe[0] if probe else None,
                               token_reduction_pct=100*(1-tokens/probe[0]) if probe else None,
                               manifest=str(path), action_audit=str(audit)))
    columns = ["model", "seed", "server_slots", "api_timeout_s", "gguf_sha256", "decision_responses", "forwarded_actions", "invalid_json", "hallucinated_station",
               "final_illegal", "total_tokens", "discarded_tokens", "resumed_reply_count", *CROSS_COLUMNS,
               "pure_llm_estimated_tokens", "manifest", "action_audit"]
    return pd.DataFrame(values, columns=columns), missing, probes


def by_cell(data, group, metrics):
    summary = data.groupby(group, sort=False)[metrics].agg(["mean", "std", "count"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Export only verified completed rows")
    args = parser.parse_args()
    baseline = {seed: completed(CASE_ROOT / "runs" / f"seed{seed}") for seed in SEEDS}
    if not all(baseline.values()):
        raise ValueError("The five main-text reference days are required")
    for source in baseline[42][1]["inputs"].values():
        if sha(Path(source["path"])) != source["sha256"]:
            raise ValueError("A frozen scenario file was changed")
    net = ET.parse(baseline[42][1]["inputs"]["net_file"]["path"]).getroot()
    junctions = {j.attrib["id"] for j in net.findall("junction")}
    if not {f"node{i}" for i in range(1, 38)} <= junctions:
        raise ValueError("Cannot identify the original 37 road junctions")
    c, c_missing = append_c(baseline)
    d, d_missing, probes = append_d(baseline)
    missing = c_missing + d_missing
    if missing and not args.partial:
        raise SystemExit(f"The source runs are incomplete ({len(missing)} entries):\n" + "\n".join(missing))
    OUT.mkdir(exist_ok=True)
    c.to_csv(OUT / "table_c1_by_seed.csv", index=False, float_format="%.9f")
    by_cell(c, "tier", NOMINAL_COLUMNS).to_csv(OUT / "table_c1_summary.csv", float_format="%.9f")
    d.to_csv(OUT / "table_d3_by_seed.csv", index=False, float_format="%.9f")
    by_cell(d, "model", CROSS_COLUMNS).to_csv(OUT / "table_d3_summary.csv", float_format="%.9f")
    meta = dict(complete=not missing, missing=missing, seeds=list(SEEDS),
                table_c1_completed_rows=len(c), table_d3_completed_rows=len(d),
                pure_llm={key: {"estimated_tokens": n, "manifest": str(p)} for key, (n, p) in probes.items()})
    (OUT / "table_c1_d3_status.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Verified nominal rows: {len(c)}; cross-model rows: {len(d)}; missing items: {len(missing)}")


if __name__ == "__main__":
    main()
