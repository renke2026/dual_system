"""Change only verbal price and range preferences in native, matched workday decisions."""
import argparse
import asyncio
from collections import Counter
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import random
import sys


OUT = Path(__file__).resolve().parent
CASE = OUT.parent
SOURCE = CASE / "source"
CAPTURE = CASE / "table6_seed42/dual_replay_completed/contexts.json"
WORKDAY = CASE / "section55/workday_policy_swap/workday_results.json"
ARMS = tuple(product(("SENSITIVE", "INSENSITIVE"), ("ANXIOUS", "CALM")))
CONTROL = "repeat"
CHARGE = {"IDLE": "FIND_CHARGER", "DRIVING": "REROUTE_TO_CHARGER", "CHARGING": "CONTINUE_CHARGING"}
sys.path.insert(0, str(SOURCE))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def user_text(context):
    return context["context"] + "\n\n" + context["instruction"]


def prepare():
    source = read(WORKDAY)["arms"]["dual"]
    path = Path(source["manifest"])
    m = read(path)
    capture = read(CAPTURE)
    if (digest(path) != source["manifest_sha256"] or path.parent != Path(capture["trace"])
            or m["runtime"]["seed"] != 42 or m["completed_steps"] != 1440 or m["status"] != "completed"
            or m["protocol"]["compact_replies"] or not m["scientific_settings"]["ablation"]["enforce_action_constraints"]):
        raise ValueError("Unexpected source workday or action protocol")
    for name in ("src/common.py", "src/agent/planner.py"):
        if digest(SOURCE / name) != m["source_sha256"][str(Path(name))]:
            raise ValueError(f"Archived source differs for {name}")
    os.environ.update(DUALSYS_CASE=m["runtime"]["case"], DUALSYS_SEED="42",
                      DUALSYS_QWEN_GGUF=m["effective_local_server"]["model_file"],
                      DUALSYS_SERVER_SLOTS=str(m["runtime"]["server_slots"]),
                      DUALSYS_CONTEXT_PER_SLOT=str(m["runtime"]["context_per_slot"]),
                      DUALSYS_QWEN_PRECISION=m["runtime"]["precision"],
                      DUALSYS_SPECULATIVE=m["runtime"]["speculative"])
    from src.common import AgentProfile
    from src.utils.run_record import prompt_digest

    selected = set(m["decision_population"]["selected_vehicle_ids"])
    fleet_path = Path(m["inputs"]["agents_file"]["path"])
    if len(selected) != 320 or digest(fleet_path) != m["inputs"]["agents_file"]["sha256"]:
        raise ValueError("Cohort or input fleet differs from the source")
    profiles = {v["id"]: AgentProfile.model_validate(v["profile"]) for v in read(fleet_path) if v["id"] in selected}
    with (path.parent / "llm_usage.csv").open(encoding="utf-8-sig", newline="") as stream:
        decisions = Counter((r["Agent_ID"], r["Time"]) for r in csv.DictReader(stream) if r["Call_Type"] == "decision")
    receipts = Counter((r["agent_id"], r["prompt_sha256"]) for r in
                       map(json.loads, (path.parent / "api_replies.jsonl").read_text(encoding="utf-8").splitlines()))
    moments = Counter()
    prompts = {}
    records = []
    for row in capture["contexts"]:
        agent = row["agent"]
        profile = profiles[agent]
        user = user_text(row)
        orig = row["system_prompt"]
        key = (agent, prompt_digest(orig, user))
        if key not in receipts or receipts[key] < 1 or orig != profile.get_system_prompt():
            raise ValueError(f"Unauthenticated native prompt {row['index']}")
        receipts[key] -= 1
        moments[agent, row["observation"]["current_time"][11:16]] += 1
        if len(row["allowed"]) == 1:
            continue
        if len(row["allowed"]) != 2 or CHARGE[row["state"]] not in row["allowed"]:
            raise ValueError(f"Unexpected decision pair in context {row['index']}")
        idx = row["index"]
        native_seed_key = "\0".join(("42", agent, orig, user))
        seed = int.from_bytes(hashlib.sha256(native_seed_key.encode()).digest()[:4], "big") % (2**31 - 1)
        for price, anxiety in ARMS:
            # Keep the role, deadlines and destination charge target. Remove the archetype-specific
            # free-text sentence in every arm so it cannot contradict a crossed preference label.
            v = profile.model_copy(update=dict(personality_traits="", price_trait=price, anxiety_trait=anxiety))
            sys_text = v.get_system_prompt()
            prompts[idx, price + "_" + anxiety] = (sys_text, user)
        repeat_of = profile.price_trait + "_" + profile.anxiety_trait
        prompts[idx, CONTROL] = prompts[idx, repeat_of]
        records.append(dict(index=idx, agent=agent, state=row["state"], repeat_of=repeat_of, seed=seed))
    if moments != decisions or len(capture["contexts"]) != len({r["index"] for r in capture["contexts"]}) or len(profiles) != 320:
        raise ValueError("Capture does not cover the full workday decision ledger")
    spec = dict(manifest=str(path), manifest_sha256=digest(path), capture=str(CAPTURE),
                capture_sha256=digest(CAPTURE), selected=320, seed=42, total_decisions=sum(decisions.values()),
                all_deciding_vehicles=len({a for a,t in decisions}), discretionary=len(records),
                discretionary_vehicles=len({r["agent"] for r in records}), records=records,
                endpoints={"IDLE+DRIVING": "attempt to go to a charger", "CHARGING": "continue charging"},
                comparison="Cross price and range instructions within context. Hold occupational text, observation, "
                           "numeric thresholds, memories, action set, grammar and sampling seed fixed. Remove the "
                           "original free-text sentence in all arms. Repeat one identical prompt per context. "
                           "Count validated action codes, separate invalid replies, and report all four conditions.",
                prompt_sha256={f"{idx}/{arm}": prompt_digest(*text) for (idx,arm),text in prompts.items()},
                effective_local_server=m["effective_local_server"], temperature=m["scientific_settings"]["llm"]["deepseek_temperature"])
    return spec, prompts


async def run(spec, prompts):
    from src.utils.local_llm import make_async_client, sampling_parameters
    from src.utils.local_server import ensure_local_server

    profile = ensure_local_server()
    if profile != spec["effective_local_server"]:
        raise ValueError("Model or server differs from the workday")
    sampling = sampling_parameters()
    spec.update(sampling=sampling, response_format="json_object")
    stamp = OUT / "replay_protocol.json"
    if stamp.exists() and read(stamp) != spec:
        raise ValueError("The frozen protocol changed")
    if not stamp.exists():
        stamp.write_text(json.dumps(spec, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    ledger = OUT / "persona_replies.jsonl"
    old = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()] if ledger.exists() else []
    done = {(r["index"],r["arm"]) for r in old}
    if len(done) != len(old) or not done <= set(prompts):
        raise ValueError("Unexpected or duplicate response")
    state = {r["index"]:r for r in spec["records"]}
    order = list(prompts)
    random.Random(spec["seed"]).shuffle(order)
    gate = asyncio.Semaphore(profile["server_slots"])
    print(f"{len(order)} matched requests at {len(state)} choice opportunities; {len(done)} already recorded.",flush=True)
    async with make_async_client() as client, asyncio.TaskGroup() as tasks:
        with ledger.open("a", encoding="utf-8", buffering=1) as writer:
            async def request(key):
                idx,arm = key
                system,user = prompts[key]
                async with gate:
                    result = await client.chat.completions.create(
                        model=profile["model"], messages=[{"role":"system","content":system},{"role":"user","content":user}],
                        response_format={"type":"json_object"}, temperature=spec["temperature"],
                        seed=state[idx]["seed"], **sampling)
                choice, = result.choices
                entry = dict(index=idx,arm=arm,seed=state[idx]["seed"],model=result.model,
                             input_hash=spec["prompt_sha256"][f"{idx}/{arm}"],finish=choice.finish_reason,
                             content=choice.message.content, tokens=result.usage.total_tokens)
                writer.write(json.dumps(entry,ensure_ascii=False)+"\n")
                done.add(key)
                if len(done) % 80 == 0 or len(done)==len(order):
                    print(f"{len(done)}/{len(order)}",flush=True)
            pending = [tasks.create_task(request(key)) for key in order if key not in done]
            await asyncio.gather(*pending)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    spec,prompts=prepare()
    print({k:spec[k] for k in ("selected","total_decisions","all_deciding_vehicles","discretionary","discretionary_vehicles")},flush=True)
    if args.run:
        asyncio.run(run(spec,prompts))
