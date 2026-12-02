"""One workday, one policy slot. The published SC-MNL is the unmodified reference."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
import hashlib
import importlib.abc
import importlib.machinery
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workday_attribution"))
from capture import ROOT, SOURCE, original, read, sha

SEED = 42
SYSTEM = (
    "Choose the next action for one electric-car driver from the listed feasible alternatives. "
    "The driver balances four burdens: time, charging tariff, extra distance and insufficient battery reserve. "
    "The table gives the quantities used in this decision, and the driver's coefficients. "
    "Lower burdens are preferred. Weight each of the first three columns by its coefficient; "
    "the last coefficient applies to the square of the fractional reserve shortfall. "
    "Choose one listed alternative using this driver's preferences and the supplied facts."
)


def put(path, record):
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prior_choices(name):
    directory=HERE/(name+"_42")
    check=read(directory/"verified.json")
    path=directory/"choices.jsonl"
    if sha(path)!=check["ledger_sha256"] or check["seed"]!=SEED:
        raise ValueError("Source decisions for the timing control changed")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class TimingShuffle:
    """Shuffle each driver's observed advice while keeping the feasible menu and station rule live."""
    def __init__(self):
        self.driver=defaultdict(list)
        self.role=defaultdict(list)
        self.position=Counter()
        self.deck={}
        for row in prior_choices("qwen_timing"):
            if row["tokens"]>0:
                take=row["chosen"] is not None
                self.driver[row["agent"]].append(take)
                self.role[row["role"]].append(take)

    def draw(self, driver, role):
        pool=self.driver.get(driver)
        source="driver" if pool else "role"
        if not pool:
            pool=self.role[role]
        if not pool:
            raise ValueError("No source preferences in this role")
        block,index=divmod(self.position[driver],len(pool))
        if index==0:
            deck=list(pool)
            key=hashlib.sha256(f"{SEED}/timing/{driver}/{block}".encode()).digest()
            random.Random(int.from_bytes(key[:8],"big")).shuffle(deck)
            self.deck[driver]=deck
        self.position[driver]+=1
        return self.deck[driver][index],dict(source=source,block=block,index=index,length=len(pool),positives=sum(pool))


def options_for(agent, stations, beta_time, beta_price, beta_distance, avg_speed, soc, rate, reserve,
                penalty, continue_utility):
    def make(sid, time, price, detour, travelled):
        shortfall = max(0., reserve - (soc - rate * travelled))
        return dict(station=sid, time_min=time, tariff=price, extra_km=detour, reserve_gap=shortfall,
                    utility=-beta_time*time - beta_price*price - beta_distance*detour - penalty*shortfall**2)

    context = agent._mnl_selector.section55_context
    entries = []
    for station in stations:
        if station.estimated_wait_time_min is None:
            continue
        km = station.distance_km
        t = km / avg_speed * 60 + station.estimated_wait_time_min
        entry = make(station.station_id, t, station.price_per_kwh, km, km)
        native = agent._mnl_selector._utility(station, beta_time, beta_price, beta_distance, avg_speed)
        if not math.isclose(entry["utility"], native - penalty*entry["reserve_gap"]**2, abs_tol=1e-10):
            raise ValueError("Station attributes differ from Chapter 4")
        entries.append(entry)
    if continue_utility is not None:
        km = context["remaining_km"]
        entry = make(None, 60*km / avg_speed, 0., 0., km)
        if not math.isclose(continue_utility, entry["utility"], abs_tol=1e-10):
            raise ValueError("Continuation attributes differ from Chapter 4")
        entries.append(entry)
    return entries


def install(module, arm, out, stack):
    from config import CONFIG
    from src.agent.baselines import MNLStationSelector
    from src.utils.local_llm import make_sync_client, sampling_parameters
    cls = module.SimulationAgent
    prepare = cls._mnl_select_station
    choose = MNLStationSelector.select
    ledger = stack.enter_context((out / "choices.jsonl").open("x", encoding="utf-8", buffering=1))
    checked = read(original(SEED, "full"))["effective_local_server"]
    model = None
    with_model = arm in ("qwen","qwen_timing")
    timing_arm = arm in ("qwen_timing","permuted_timing")
    if with_model:
        from src.utils.local_server import ensure_local_server
        model = ensure_local_server()
        if model != checked:
            raise RuntimeError("The matched Qwen is unavailable")
        client = stack.enter_context(make_sync_client())
    replies={}
    if arm=="qwen_timing":
        replies={(row["agent"],row["time"],row["index"]):row for row in prior_choices("qwen") if row["tokens"]}
    shuffle=TimingShuffle() if arm=="permuted_timing" else None
    inference_description={
        "native":"Original Chapter 4 SC-MNL sampling and random number generator; no model calls.",
        "mode":"Choose the highest existing Chapter 4 utility directly; no model calls.",
        "qwen":"One synchronous local Qwen completion per nontrivial choice. A seed derived from the driver, "
               "time and decision index fixes local sampling. All replies are newly generated.",
        "qwen_timing":"Execute Qwen's charge/continue advice. If the driver, time, index, full prompt, "
                      "request seed and option labels match the previous Qwen day, reuse its recorded reply. "
                      "Other prompts receive a fresh completion. Charge destinations follow Chapter 4 station ranking.",
        "permuted_timing":"No online model calls. Shuffle each driver's charge/continue advice from qwen_timing. "
                          "Record use of role fallback, block renewal and truncation under closed-loop operation.",
    }
    event_counts = Counter()
    put(out / "protocol.json", dict(
        arm=arm, seed=SEED, source_manifest=str(original(SEED, "sc_mnl")), program_sha256=sha(Path(__file__)),
        model=model, prompt=SYSTEM if with_model else None,
        endpoints=["24 hourly metered-energy shares, weighted by the existing fleet-to-sample ratios in eight strata (Pearson r)",
                   "24 hourly shares of private-car starts (Pearson r)", "planned trips arriving on time",
                   "on-line decision calls and tokens"],
        coverage="Every native SC-MNL choice in the main workday. All common feasible actions, including continuing. "
                 "Zero or one feasible action requires no Qwen inference. All other activities use the same controller.",
        sensitivity="mode selects the maximum of the original utilities, for the auxiliary sampling check only.",
        timing_control=("The two timing arms select the highest Chapter 4 utility among reachable stations whenever "
                        "charging is chosen. When both continuing and charging are feasible, qwen_timing follows "
                        "the Qwen advice; permuted_timing takes the same driver's binary advice in shuffled blocks. "
                        "The day evolves freely. Block truncation or renewal may change realized counts. "
                        "No observed outcome is used to construct or shuffle the advice."),
        inference=inference_description[arm],
        reference_evaluation="All 320 designated vehicles for every arm, 00:00 to 24:00, fixed external benchmarks; "
                             "no bedtime or next-day consequences included."))
    @wraps(prepare)
    def attach(self, obs, *, remaining_km=None, required_soc=None):
        if self.baseline_mode != "mnl":
            raise RuntimeError("Policy substitution escaped the controlled population")
        self._mnl_selector.section55_context = dict(agent=self, at=obs.current_time.isoformat(),
                                                    remaining_km=remaining_km, required_soc=required_soc)
        try:
            return prepare(self, obs, remaining_km=remaining_km, required_soc=required_soc)
        finally:
            del self._mnl_selector.section55_context

    @wraps(choose)
    def select(self, stations, beta_time, beta_price, beta_distance, avg_speed_kmh=30., temperature=1.,
               *, soc=None, driving_soc_per_km=0., reserve_soc=0., low_energy_penalty=0., continue_utility=None):
        ctx = self.section55_context
        agent = ctx["agent"]
        opts = options_for(agent, stations, beta_time, beta_price, beta_distance, avg_speed_kmh, soc,
                           driving_soc_per_km, reserve_soc, low_energy_penalty, continue_utility)
        key = (agent.id, ctx["at"])
        index = event_counts[key]
        event_counts[key] += 1
        digest = hashlib.sha256(f"{SEED}/{agent.id}/{ctx['at']}/{index}".encode()).hexdigest()
        record = dict(agent=agent.id, time=ctx["at"], state=agent.state, role=agent.profile.role_type,
                      index=index, options=opts, weights=[beta_time,beta_price,beta_distance,low_energy_penalty],
                      tokens=0)
        stations_only=[o for o in opts if o["station"] is not None]
        timing_choice=bool(stations_only) and any(o["station"] is None for o in opts)
        if arm == "native":
            result = choose(self, stations, beta_time, beta_price, beta_distance, avg_speed_kmh, temperature,
                            soc=soc, driving_soc_per_km=driving_soc_per_km, reserve_soc=reserve_soc,
                            low_energy_penalty=low_energy_penalty, continue_utility=continue_utility)
        elif len(opts) < 2 or arm == "mode" or (timing_arm and not timing_choice):
            result = max(opts, key=lambda o:o["utility"])["station"] if opts else None
        elif arm=="permuted_timing":
            charge, deck=shuffle.draw(agent.id,agent.profile.role_type)
            result=max(stations_only,key=lambda o:o["utility"])["station"] if charge else None
            record["deck"]=deck
        else:
            order = list(range(len(opts)))
            random.Random(int(digest[8:24],16)).shuffle(order)
            labels = {f"O{i+1}":opts[j] for i,j in enumerate(order)}
            lines = ["Coefficients in column order: " + ", ".join(map(str,record["weights"])),
                     "ID | action | time (min) | tariff (CNY/kWh) | extra distance (km) | reserve shortfall (fraction)"]
            for label, option in labels.items():
                kind = "continue without charging" if option["station"] is None else "go to charging station"
                values = (option[k] for k in ("time_min","tariff","extra_km","reserve_gap"))
                lines.append(f"{label} | {kind} | " + " | ".join(map(str,values)))
            prompt = "\n".join(lines)
            schema = dict(type="object", additionalProperties=False, required=["choice"],
                          properties={"choice":{"type":"string","enum":list(labels)}})
            request_seed = int(digest[:8],16) % 2147483647
            aliases={k:v["station"] for k,v in labels.items()}
            prior=replies.get((agent.id,ctx["at"],index))
            matched=bool(prior and prior["prompt"]==prompt and prior["seed"]==request_seed and prior["aliases"]==aliases)
            if matched:
                raw,usage,latency=prior["raw"],prior["usage"],prior["latency_s"]
            else:
                then = perf_counter()
                reply = client.chat.completions.create(
                    model=model["model"], messages=[dict(role="system",content=SYSTEM),dict(role="user",content=prompt)],
                    temperature=CONFIG.llm.deepseek_temperature, seed=request_seed, **sampling_parameters(32),
                    response_format={"type":"json_schema","json_schema":{"name":"action","strict":True,"schema":schema}})
                answer, = reply.choices
                if answer.finish_reason != "stop":
                    raise RuntimeError("Incomplete local choice")
                raw,usage,latency=answer.message.content,reply.usage.model_dump(),perf_counter()-then
            proposal=labels[json.loads(raw)["choice"]]["station"]
            result=proposal
            if timing_arm and proposal is not None:
                result=max(stations_only,key=lambda o:o["utility"])["station"]
            record.update(prompt=prompt,aliases=aliases,seed=request_seed,raw=raw,usage=usage,tokens=usage["total_tokens"],
                          latency_s=latency,exact_reply_reused=matched,proposal=proposal)
        if opts and result not in {o["station"] for o in opts}:
            raise ValueError("Unlisted alternative executed")
        record["chosen"] = result
        ledger.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+"\n")
        return result

    cls._mnl_select_station = attach
    MNLStationSelector.select = select


def run(arm, out):
    sys.path.insert(0, str(SOURCE))
    from scripts.run_batch import BATCH_ABLATION_FLAGS, JOB_VALUE_OPTIONS
    from runtime_support import ABLATION_OVERRIDES
    from scripts import run_local

    job, = [j for j in read(HERE.parent/"shared_baseline/jobs.json") if j["seed"] == SEED]
    if os.environ.get("PYTHONHASHSEED") != str(SEED):
        raise RuntimeError("Launch with PYTHONHASHSEED=42 to retain the original process hash seed")
    for key in ("DUALSYS_REPLAY_FROM","DUALSYS_RESUME_FROM","DUALSYS_WARMUP_FROM"):
        os.environ.pop(key,None)
    for k in BATCH_ABLATION_FLAGS:
        if k in job:
            os.environ[ABLATION_OVERRIDES[k]] = str(int(job[k]))
    os.environ["DUALSYS_BATCH_API_BUDGET"] = "4"
    sys.argv = ["run_local.py","--concurrency","4","--torch-threads","4","--precision","Q4_K_M","--output",str(out)]
    for k in JOB_VALUE_OPTIONS:
        if k in job:
            sys.argv.extend(["--"+k.replace("_","-"),str(job[k])])
    sys.argv.extend(["--memory","--no-compact-replies"])
    with ExitStack() as stack:
        class Finder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                if fullname != "scripts.main":
                    return None
                spec = importlib.machinery.PathFinder.find_spec(fullname,path)
                original_exec = spec.loader.exec_module
                def init(module):
                    original_exec(module)
                    install(module,arm,out,stack)
                spec.loader.exec_module = init
                return spec
        sys.meta_path.insert(0,Finder())
        if run_local.main():
            raise RuntimeError("Workday failed")
    fresh_path, = (out/"results").glob("*/run_manifest.json")
    m = read(fresh_path)
    ref_path = original(SEED,"sc_mnl")
    ref = read(ref_path)
    for k in ("inputs","source_sha256","scientific_settings","decision_population"):
        if m[k] != ref[k]:
            raise ValueError(f"The matched setting changed: {k}")
    if (m["status"]!="completed" or m["completed_steps"]!=1440 or m["runtime"]["seed"] != SEED or
            m["distribution_network"]["days"][0]["solver_steps"] != {"optimal":1440}):
        raise ValueError("Incomplete traffic and power workday")
    verified = {}
    if arm == "native":
        for f in ("agent_trajectories.csv","grid_stats.csv","activity_outcomes.csv","charging_events.csv"):
            verified[f] = sha(fresh_path.parent/f) == sha(ref_path.parent/f)
        if not all(verified.values()):
            raise ValueError("Instrumented SC-MNL did not reproduce the published controller")
    with (out/"choices.jsonl").open(encoding="utf-8") as stream:
        choices = list(map(json.loads,stream))
    scored = [r for r in choices if len(r["options"]) > 1]
    calls = sum(r["tokens"]>0 for r in scored)
    timed=[r for r in scored if any(o["station"] is None for o in r["options"])]
    expected_calls={"qwen":len(scored),"qwen_timing":len(timed)}.get(arm,0)
    if not scored or calls != expected_calls:
        raise ValueError("Incomplete choice census")
    put(out/"verified.json",dict(manifest=str(fresh_path),manifest_sha256=sha(fresh_path),reference=str(ref_path),
        matched_native_output=verified,steps=1440,seed=SEED,eligible_choices=len(scored),model_calls=calls,
        unique_drivers=len({r["agent"] for r in scored}),tokens=sum(r["tokens"] for r in scored),
        reused_identical_qwen_outputs=sum(r.get("exact_reply_reused",False) for r in scored),
        fitted_preferences=str(HERE/"qwen_timing_42/choices.jsonl") if arm=="permuted_timing" else None,
        ledger_sha256=sha(out/"choices.jsonl"),protocol_sha256=sha(out/"protocol.json")))


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("arm",choices=("native","qwen","mode","qwen_timing","permuted_timing"))
    cli.add_argument("output",type=Path)
    opt=cli.parse_args()
    opt.output.mkdir(parents=True,exist_ok=True)
    run(opt.arm,opt.output.resolve())
