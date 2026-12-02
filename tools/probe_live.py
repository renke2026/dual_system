"""Repeat a fixed eight-call panel from Table 7 with the fingerprinted local GGUF."""
import argparse
import asyncio
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import socket
import sys

from evidence import CASE, ROOT, Evidence, digest, read, require, save_json
from model_weights import INFERENCE_WORK, model_file

MEASUREMENT = CASE + "table6_five_seeds/measurement/"
PROFILE_FIELDS = ("model", "precision", "build", "server_slots", "slot_contexts",
                  "speculative", "speculative_slots", "context_per_slot", "model_size")


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stop_probe_server(metadata, runtime, port):
    import psutil
    if not metadata.exists():
        return
    info = read(metadata)
    try:
        process = psutil.Process(info["pid"])
        command = process.cmdline()
        require(process.create_time() == info["process_created_at"]
                and Path(process.exe()).resolve().is_relative_to(runtime)
                and "--port" in command and command[command.index("--port") + 1] == str(port),
                "The recorded process is not the service started by this probe.")
        process.terminate()
        process.wait(timeout=30)
    except psutil.NoSuchProcess:
        pass
    metadata.unlink()


async def generate(contexts, specification, profile, output):
    from config import CONFIG
    from scripts.paper_action_validity import probe_prompt
    from src.utils.local_llm import make_async_client, sampling_parameters

    sampling = sampling_parameters() | {"max_tokens": 512}
    require(specification["sampling"] == sampling and not specification["structured_decoding"]
            and specification["shared_context"] and specification["temperature"] == CONFIG.llm.deepseek_temperature,
            "Sampling settings do not match the archived protocol.")
    gate = asyncio.Semaphore(min(CONFIG.simulation.max_api_concurrency, profile["server_slots"]))
    async with make_async_client() as client:
        with output.open("x", encoding="utf-8", buffering=1) as stream:
            async def query(context, arm):
                async with gate:
                    messages = [{"role": "system", "content": specification["common_action_contract"]},
                                {"role": "user", "content": probe_prompt(context, arm, shared_context=True)}]
                    request_seed = (42 * 65537 + context["index"]) % (2**31 - 1)
                    response = await client.chat.completions.create(
                        model=profile["model"], messages=messages, response_format=None,
                        temperature=specification["temperature"], seed=request_seed, **sampling)
                    choice = response.choices[0]
                    record = dict(seed=42, context=context["index"], state=context["state"], prompt=arm,
                                  request_seed=request_seed, system_sha256=text_hash(messages[0]["content"]),
                                  user_sha256=text_hash(messages[1]["content"]), content=choice.message.content or "",
                                  finish_reason=choice.finish_reason, usage=response.usage.model_dump())
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")

            await asyncio.gather(*(query(context, arm) for context in contexts for arm in ("raw", "masked")))


def compare(output, contexts, evidence):
    from scripts.paper_action_validity import evaluate

    def key(row):
        return row["seed"], row["context"], row["prompt"]

    fresh = [json.loads(line) for line in (output / "replies.jsonl").read_text("utf-8").splitlines()]
    required = {(42, row["index"], arm) for row in contexts for arm in ("raw", "masked")}
    require(len(fresh) == len(required) == 8 and {key(row) for row in fresh} == required,
            "The prescribed eight new calls did not complete.")
    with evidence.path(MEASUREMENT + "replies.jsonl").open(encoding="utf-8") as stream:
        archived = {key(row): row for row in map(json.loads, stream) if key(row) in required}
    require(set(archived) == required, "Missing comparison record in the original panel.")
    by_context = {row["index"]: row for row in contexts}
    rows = []
    for row in sorted(fresh, key=key):
        original = archived[key(row)]
        scored = evaluate(row["content"], by_context[row["context"]])
        decision = scored["applied"]["decision"]
        original_decision = original["applied"]["decision"]
        rows.append(dict(seed=42, context=row["context"], state=row["state"], arm=row["prompt"],
                         fresh_content_sha256=text_hash(row["content"]), archived_content_sha256=text_hash(original["content"]),
                         exact_text=row["content"] == original["content"], fresh_decision=decision,
                         archived_decision=original_decision, same_applied_decision=decision == original_decision,
                         fresh_raw_errors=scored["raw_errors"], archived_raw_errors=original["raw_errors"],
                         same_raw_errors=sorted(scored["raw_errors"]) == sorted(original["raw_errors"])))
    result = dict(panel="Original selector, limit 4, both prompt arms, seed 42", new_requests=len(rows),
                  exact_text=sum(r["exact_text"] for r in rows), same_decision=sum(r["same_applied_decision"] for r in rows),
                  same_raw_error_set=sum(r["same_raw_errors"] for r in rows), rows=rows)
    save_json(output / "comparison.json", result)
    print(f"New requests {len(rows)}, exact text {result['exact_text']}, same applied decision {result['same_decision']}.")
    print("Comparison:", output / "comparison.json")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, default=INFERENCE_WORK)
    args = cli.parse_args()
    work = args.work.resolve()
    runtime = work / "simulator"
    model = model_file(runtime)
    model_metadata = read(ROOT / "metadata/models" / model.with_suffix(".manifest.json").name)
    require(model.is_file() and digest(model) == model_metadata["gguf_sha256"], "Run setup in this work directory first.")
    server_metadata = runtime / ".cache/local_server/server.json"
    require(not server_metadata.exists(), "Use a dedicated setup directory without an existing server.")
    if "DUAL_PROBE_PORT" in os.environ:
        port = int(os.environ["DUAL_PROBE_PORT"])
    else:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

    for name in list(os.environ):
        if name.startswith("DUALSYS_"):
            del os.environ[name]
    os.environ.update(DUALSYS_QWEN_GGUF=str(model), DUALSYS_QWEN_PRECISION="Q4_K_M",
                      DUALSYS_LLM_BASE_URL=f"http://127.0.0.1:{port}/v1", HF_HUB_OFFLINE="1",
                      HF_HOME=str(runtime / ".cache/huggingface"), TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(runtime))
    from scripts.paper_action_validity import select_contexts
    from src.utils.local_server import ensure_local_server

    out = work / "probes" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    contexts_file = ROOT / "study" / CASE / "table6_five_seeds/paired_contexts.json"
    with Evidence(work) as evidence:
        specification = read(evidence.path(MEASUREMENT + "spec.json"))
        require(digest(contexts_file) == specification["context_sha256"], "Wrong frozen contexts.")
        contexts = select_contexts(read(contexts_file)["contexts"], 4)
        try:
            profile = ensure_local_server()
            for field in PROFILE_FIELDS:
                require(profile[field] == specification["profile"][field], f"Different native model profile: {field}")
            public_spec = {k: specification[k] for k in ("context_sha256", "temperature", "sampling",
                           "structured_decoding", "validation", "common_action_contract", "shared_context")}
            public_spec.update(profile={k: profile[k] for k in PROFILE_FIELDS}, seeds=[42], limit=4,
                               selected_context_ids=[r["index"] for r in contexts], model_sha256=model_metadata["gguf_sha256"])
            save_json(out / "spec.json", public_spec)
            asyncio.run(generate(contexts, specification, profile, out / "replies.jsonl"))
        finally:
            stop_probe_server(server_metadata, runtime, port)
        # The memory-intensive scorer and original reply ledger are opened after generation.
        compare(out, contexts, evidence)


if __name__ == "__main__":
    main()
