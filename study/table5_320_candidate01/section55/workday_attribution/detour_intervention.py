"""Omit only the program-generated per-station detour forecasts from live Qwen requests."""
from collections import defaultdict, deque
from contextvars import ContextVar
from functools import wraps
import hashlib
import json


HEADINGS = ("Estimated fast-charge detours with current queues and charger power:",
            "Estimated slow-charge detours with current queues and charger power:")


def install(simulation, run, original_manifest, seed):
    from openai.resources.chat.completions import AsyncCompletions
    from src.utils.run_record import prompt_digest
    archive = defaultdict(deque)
    for line in (original_manifest.parent/"api_replies.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        archive[(row["agent_id"],row["prompt_sha256"])].append(row)
    out = (run/"forecast_exposure.jsonl").open("x",encoding="utf-8",buffering=1)
    probes = (run/"native_paired_inputs.jsonl").open("x",encoding="utf-8",buffering=1)
    live_seed = ContextVar("unabridged_request_seed", default=None)
    old_create = AsyncCompletions.create

    @wraps(old_create)
    async def with_paired_seed(client, *args, **kwargs):
        paired = live_seed.get()
        if paired is not None:
            if "seed" not in kwargs:
                raise ValueError("Seeded local inference is required")
            kwargs["seed"] = paired
        return await old_create(client, *args, **kwargs)

    AsyncCompletions.create = with_paired_seed
    native = simulation.Planner._safe_api_call

    def action(text):
        if not text:
            return None
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            return None
        if not isinstance(data, dict) or "decision" not in data:
            return None
        return {k:data.get(k) for k in ("decision","target_station_id","accept_recharge_window","target_soc")}

    @wraps(native)
    async def omit(self, system_prompt, user_prompt, *args, **kwargs):
        # Each heading introduces exactly one generated line. Preserve all other bytes,
        # including station attributes, next-trip facts, the later-charge plan and memory.
        lines = user_prompt.splitlines(keepends=True)
        removed = [line for line in lines if line.lstrip().startswith(HEADINGS)]
        modified = "".join(line for line in lines if not line.lstrip().startswith(HEADINGS)) if removed else user_prompt
        if any(h in modified for h in HEADINGS):
            raise ValueError("Unrecognised layout for a per-station forecast")
        owner = self.profile.agent_id
        original_hash = prompt_digest(system_prompt, user_prompt)
        saved = archive[(owner, original_hash)]
        ref = saved.popleft() if saved else None
        salt = f"{seed}\0{owner}\0{system_prompt}\0{user_prompt}"
        paired = int.from_bytes(hashlib.sha256(salt.encode("utf-8")).digest()[:4],"big") % (2**31-1)
        token = live_seed.set(paired if removed else None)
        try:
            result = await native(self, system_prompt, modified, *args, **kwargs)
        finally:
            live_seed.reset(token)
        out.write(json.dumps(dict(owner=owner, original=original_hash, sent=prompt_digest(system_prompt,modified),
                                  forecast_lines=len(removed), paired_seed=paired if removed else None,
                                  archived_match=ref is not None, original_action=action(ref["content"]) if ref else None,
                                  live_action=action(result[0])),ensure_ascii=False)+"\n")
        if removed:
            if kwargs.get("response_schema") is not None or kwargs.get("json_mode",True) is not True:
                raise ValueError("Unexpected decision format for a forecast-bearing prompt")
            probes.write(json.dumps(dict(owner=owner,original=original_hash,seed=paired,system=system_prompt,
                                         user=user_prompt,without=result[0],archived=ref["content"] if ref else None,
                                         archive_tokens=ref["usage"] if ref else None),ensure_ascii=False)+"\n")
        return result

    simulation.Planner._safe_api_call=omit
