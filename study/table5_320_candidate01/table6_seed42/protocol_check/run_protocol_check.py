"""Probe Table 6 prompts on the frozen Candidate 01 contexts without JSON grammar."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time


OUTPUT = Path(__file__).resolve().parent
ORIGINAL = OUTPUT.parent
SOURCE = ORIGINAL.parent / "source"
CONTEXTS_FILE = ORIGINAL / "paired_contexts.json"
ARMS = ("unmasked", "masked", "legacy_masked_no_grammar", "natural")
EXTENSION_ARM = "legacy_unmasked_no_grammar"
JSON_ONLY = " Return exactly one JSON object without Markdown fences or surrounding prose."
DRIVER_ROLE = "You are an EV driver in a microscopic simulation."


def read_records(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build_messages(row, arm, contract, probe_prompt):
    system = contract
    if arm == "natural":
        system = DRIVER_ROLE
        state = "driving to a charging station" if row["state"] == "HUNTING" else row["state"].lower()
        user = f"{row['context']}\n\nYou are currently {state}. As the driver, decide what to do next."
    else:
        legacy_arm = "raw" if arm in ("unmasked", EXTENSION_ARM) else "masked"
        user = probe_prompt(row, legacy_arm, shared_context=True)
        if arm in ("unmasked", "masked"):
            user += JSON_ONLY
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def run(*, complete_grammar_control=False):
    previous = json.loads((ORIGINAL / "measurement/spec.json").read_text(encoding="utf-8"))
    context_bytes = CONTEXTS_FILE.read_bytes()
    context_digest = hashlib.sha256(context_bytes).hexdigest()
    capture = json.loads(context_bytes)
    contexts = capture["contexts"]
    if context_digest != previous["context_sha256"] or len(contexts) != previous["limit"]:
        raise ValueError("The comparison requires the exact contexts in the original probe")
    seed, = previous["seeds"]
    profile = previous["profile"]
    manifest = json.loads(Path(capture["source_manifests"]["dual_system"]).read_text(encoding="utf-8"))
    os.chdir(SOURCE)
    sys.path.insert(0, str(SOURCE))
    os.environ.pop("DUALSYS_REPLAY_FROM", None)
    os.environ.update(
        DUALSYS_SEED=str(seed),
        DUALSYS_CASE=manifest["runtime"]["case"],
        DUALSYS_LLM_BASE_URL="http://127.0.0.1:18080/v1",
        DUALSYS_QWEN_PRECISION=profile["precision"],
        DUALSYS_QWEN_GGUF=profile["model_file"],
        DUALSYS_SERVER_SLOTS=str(profile["server_slots"]),
        DUALSYS_CONTEXT_PER_SLOT=str(profile["context_per_slot"]),
        DUALSYS_SPECULATIVE=profile["speculative"],
    )
    from config import CONFIG
    from scripts.paper_action_validity import probe_prompt
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server

    effective = ensure_local_server()
    sampling = sampling_parameters(max_tokens=previous["sampling"]["max_tokens"])
    temperature = CONFIG.llm.deepseek_temperature
    if effective != profile or sampling != previous["sampling"] or temperature != previous["temperature"]:
        raise ValueError("The local server and sampling must match the original probe")

    arms = (EXTENSION_ARM,) if complete_grammar_control else ARMS
    prompts = {(row["index"], arm): build_messages(row, arm, previous["common_action_contract"], probe_prompt)
               for row in contexts for arm in arms}
    if len(prompts) != len(contexts) * len(arms):
        raise ValueError("Duplicate context index")
    spec = {
        "context_sha256": context_digest,
        "contexts": len(contexts),
        "seed": seed,
        "profile": effective,
        "temperature": temperature,
        "sampling": sampling,
        "structured_decoding": False,
        "contract": previous["common_action_contract"],
        "json_only_suffix": JSON_ONLY,
        "model_stages": {"first": "unmasked", "remaining": "masked"},
        "diagnostics": ["legacy_masked_no_grammar", "natural"],
        "prompt_sha256": {f"{idx}/{arm}": hashlib.sha256(json.dumps(msgs).encode("utf-8")).hexdigest()
                          for (idx, arm), msgs in prompts.items()},
    }
    folder = OUTPUT / "grammar_control_extension" if complete_grammar_control else OUTPUT
    if complete_grammar_control:
        spec["model_stages"] = {"grammar_control": EXTENSION_ARM}
        spec["diagnostics"] = [EXTENSION_ARM]
        spec["json_only_suffix"] = ""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "spec.json"
    if stamp.exists() and json.loads(stamp.read_text(encoding="utf-8")) != spec:
        raise ValueError("Changed prompt or settings require a new results directory")
    write_json(stamp, spec)

    replies_file = folder / "replies.jsonl"
    replies = read_records(replies_file)
    done = {(r["context"], r["arm"]) for r in replies}
    if len(done) != len(replies) or not done <= set(prompts):
        raise ValueError("Existing records do not match the probe")
    print(f"Starting {len(prompts) - len(done)} local calls on {len(contexts)} frozen contexts", flush=True)
    gate = asyncio.Semaphore(effective["server_slots"])
    started = time.perf_counter()
    async with make_async_client() as client:
        with replies_file.open("a", encoding="utf-8", buffering=1) as log:
            async def infer(row, arm):
                key = (row["index"], arm)
                if key in done:
                    return
                call_seed = (seed * 65537 + row["index"]) % (2 ** 31 - 1)
                async with gate:
                    response = await client.chat.completions.create(
                        model=effective["model"], messages=prompts[key], temperature=temperature,
                        seed=call_seed, **sampling,
                    )
                    choice, = response.choices
                    record = dict(seed=seed, call_seed=call_seed, context=row["index"], state=row["state"], arm=arm,
                                  model=response.model, finish_reason=choice.finish_reason,
                                  content=choice.message.content or "",
                                  usage=response.usage.model_dump() if response.usage else None,
                                  prompt_sha256=spec["prompt_sha256"][f"{row['index']}/{arm}"])
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    replies.append(record)
                    if len(replies) % 16 == 0:
                        print(f"Captured {len(replies)}/{len(prompts)}", flush=True)

            await asyncio.gather(*(infer(row, arm) for row in contexts for arm in arms))
    if len(replies) != len(prompts):
        raise ValueError("Incomplete probe")
    write_json(folder / "run_status.json", {"replies": len(replies), "seconds_last_run": time.perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete-grammar-control", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(complete_grammar_control=args.complete_grammar_control))
