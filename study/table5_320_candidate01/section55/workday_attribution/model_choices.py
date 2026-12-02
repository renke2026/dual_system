"""Record genuine local Qwen choices, with the exact requests and token counts."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

from capture import HERE, read

sys.path.insert(0, str(HERE.parent))
from branch_replay import load_runtime, write_json


def signature(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


async def collect(folder, requests):
    model_ref = read(HERE.parent / "workday_station_benchmark_final/run_status.json")["model"]
    load_runtime(model_ref)
    from config import CONFIG
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server

    model = ensure_local_server()
    if model != model_ref:
        raise RuntimeError("The Qwen model or server settings changed")
    token_settings = sampling_parameters(32)
    spec = {"model": model, "sampling": token_settings, "temperature": CONFIG.llm.deepseek_temperature}
    file = folder / "model.json"
    if file.exists() and read(file) != spec:
        raise ValueError("Incompatible inference settings")
    write_json(file, spec)
    path = folder / "qwen.jsonl"
    old = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    keys = {item["key"]: signature(item) for item in requests}
    if len(keys) != len(requests):
        raise ValueError("Duplicate request keys")
    done = set()
    for item in old:
        key = item["key"]
        if key in done or item["request_hash"] != keys[key]:
            raise ValueError("Duplicate or changed request")
        done.add(key)
    gate = asyncio.Semaphore(model["server_slots"])
    started = perf_counter()
    async with make_async_client() as client:
        with path.open("a", encoding="utf-8", buffering=1) as out:
            async def run(req):
                key = req["key"]
                if key in done:
                    return
                schema = {"type": "object", "properties": {"station": {"type": "string", "enum": req["ids"]}},
                          "additionalProperties": False, "required": ["station"]}
                async with gate:
                    before = perf_counter()
                    reply = await client.chat.completions.create(
                        model=model["model"], messages=req["messages"], seed=req["seed"],
                        temperature=spec["temperature"], **token_settings,
                        response_format={"type": "json_schema", "json_schema": {
                            "name": "station_choice", "strict": True, "schema": schema}})
                    elapsed = perf_counter() - before
                answer, = reply.choices
                try:
                    selected = json.loads(answer.message.content)["station"]
                except (TypeError, ValueError, KeyError):
                    selected = None
                item = dict(key=key, request_hash=keys[key], station=selected if selected in req["ids"]
                            and answer.finish_reason == "stop" else None, raw=answer.message.content,
                            finish=answer.finish_reason, model=reply.model,
                            tokens=reply.usage.model_dump(), latency_s=elapsed)
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
                done.add(key)
                if len(done) % 100 == 0 or len(done) == len(requests):
                    print(f"Collected {len(done)}/{len(requests)} model replies", flush=True)

            await asyncio.gather(*(run(req) for req in requests))
    if done != set(keys):
        raise RuntimeError("Incomplete model responses")
    write_json(folder / "run.json", dict(total=len(done), new_calls=len(done)-len(old),
                                        wall_seconds=perf_counter()-started,
                                        requests_sha256=signature(requests)))
