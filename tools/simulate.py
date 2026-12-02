"""Launch an archived 24-hour simulation from a clean working directory."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys

from evidence import CASE, PROJECT, ROOT, SEEDS, Evidence, digest, read, require, save_json
from offline_assets import unpack
from model_weights import ALTERNATIVES, INFERENCE_WORK, MAIN, model_file, prepare_models

ADDITIONAL_RUNS = ("figure04-full","figure04-event-followup","figure04-rule","figure04-mnl",
                   "figure07-n0000","figure07-n0064","figure07-n0160","figure07-n0640","figure07-n1024")

def prepare_source(work):
    src=ROOT/"study"/CASE/"source"
    run=work/"simulator"
    shutil.copytree(src,run,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
    for n in ("prepare_models.py","prepare_local_qwen.py"):
        shutil.copyfile(ROOT/"study"/PROJECT/"scripts"/n,run/"scripts"/n)
    # The recorded launcher routes Python through a private Windows virtualenv.
    # Only the launcher copy changes. src/, config.py and the simulation entry retain their hashes.
    script=(run/"scripts/run_local.py").read_text(encoding="utf-8")
    old="executable = ROOT / '.venv/Scripts/python.exe'"
    require(script.count(old)==1,"Unexpected archived Python launcher")
    (run/"scripts/run_here.py").write_text(script.replace(old,"executable = Path(sys.executable)"),encoding="utf-8")
    return run

def setup_embeddings(runtime):
    expected=read(ROOT/"metadata/models/embedding-revisions.json")
    cache=unpack("retrieval",runtime/".cache/huggingface")
    installed={}
    for name,record in expected.items():
        revision=record["revision"]
        base=cache/"hub"/("models--"+name.replace("/","--"))
        (base/"refs").mkdir(parents=True,exist_ok=True)
        (base/"refs/main").write_text(revision,encoding="utf-8")
        installed[name]={"path":str(base/"snapshots"/revision),"revision":revision}
    save_json(runtime/".cache/model_manifest.json",installed)

def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("embeddings","setup","plan","replay","live","models"))
    cli.add_argument("--seed",type=int,choices=SEEDS,default=42)
    cli.add_argument("--strategy",choices=("dual","event"),default="dual")
    cli.add_argument("--work",type=Path,help="Working directory. Model preparation and live runs default to a sibling of the checkout.")
    cli.add_argument("--all-models",action="store_true",help="Also prepare the two Appendix D GGUFs.")
    cli.add_argument("--offline",action="store_true",help="Verify previously acquired GGUFs without network access.")
    cli.add_argument("--archive",choices=ADDITIONAL_RUNS,help="A Figure 4 or scaling workday (all use seed 42).")
    args=cli.parse_args(argv)
    default_work=INFERENCE_WORK if args.action in ("models","setup","live") else ROOT/"work"
    work=(args.work or default_work).resolve()
    models=[MAIN,*ALTERNATIVES] if args.all_models else [MAIN]
    if args.action=="models":
        prepare_models(work/"simulator",models,offline=args.offline)
        return
    runtime=prepare_source(work)
    if args.action=="embeddings":
        setup_embeddings(runtime)
        return
    if args.action=="setup":
        setup_embeddings(runtime)
        prepare_models(runtime,models,offline=args.offline,install_engine=True)
        print("Local inference runtime ready at",runtime)
        return
    if args.action in ("replay","live"):
        setup_embeddings(runtime)
    require(not(args.strategy=="event" and args.seed==1024),"There is no completed event seed 1024 in the paper.")
    with Evidence(work) as e:
        arch=f"main-seed{args.seed}" if args.strategy=="dual" else ("event-42" if args.seed==42 else f"event-event-table-seed{args.seed}")
        if args.archive:
            require(args.seed==42 and args.strategy=="dual","The selected archive defines its own seed and strategy.")
            arch=args.archive
        recorded=e.manifest(arch);m=read(e.path(recorded));r=m["runtime"]
        sim=m["scientific_settings"]["simulation"]
        for key,sha in m["source_sha256"].items():
            require(digest(runtime/key.replace("\\","/"))==sha,"Source differs from the run: "+key)
        label=args.archive or f"{args.strategy}-{args.seed}"
        output=work/"runs"/f"{args.action}-{label}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        output.mkdir(parents=True)
        script=runtime/"scripts/run_here.py"
        command=[sys.executable,str(script),"--case","nanjing","--input-set","foundation","--days",str(sim["days"]),
                 "--day-boundary",r["day_boundary"],"--start-hour",str(sim["start_hour"]),"--end-hour",str(sim["end_hour"]),"--traffic-engine","sumo",
                 "--backend","libsumo","--sumo-background-routing","adaptive","--scs-power-kw","7",
                 "--policy-cohort-seed",str(sim["policy_cohort_seed"]),"--policy-vehicles",str(sim["policy_vehicles"]),"--seed",str(args.seed),
                 "--concurrency","4","--server-slots","4","--context-per-slot","8192","--precision","Q4_K_M",
                 "--torch-threads","4","--no-compact-replies","--memory","--output",str(output),
                 "--baseline-mode",m["scientific_settings"]["ablation"]["baseline_mode"]]
        sys.path.insert(0,str(runtime))
        from runtime_support import ABLATION_OVERRIDES
        env={k:v for k,v in os.environ.items() if not k.startswith("DUALSYS_")}
        env.update({"PYTHONHASHSEED":str(args.seed),"PYTHONIOENCODING":"utf-8","DUALSYS_BATCH_API_BUDGET":"4",
                    "HF_HOME":str(runtime/".cache/huggingface"),"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
                    "DUALSYS_QWEN_GGUF":str(model_file(runtime)),"DUALSYS_BATCH_SLOT_DIR":str(output/".slots")})
        for field,var in ABLATION_OVERRIDES.items():
            if field in m["scientific_settings"]["ablation"]:
                env[var]=str(int(m["scientific_settings"]["ablation"][field]))
        for field,item in m["inputs"].items():
            command+=["--"+field.replace("_","-"),str(e.input(item))]
        if args.action=="plan":
            command.append("--plan")
        elif args.action=="live":
            if (m.get("local_model_provenance") or {}).get("gguf_sha256") and m.get("recorded_replies",0):
                require(model_file(runtime).is_file() and digest(model_file(runtime))==m["local_model_provenance"]["gguf_sha256"],
                        "Run setup for the pinned local GGUF.")
        else:
            trace=output/"source_trace"
            trace.mkdir()
            # In this working copy only, relocate the machine-specific GGUF path.
            # The archived manifest remains byte-identical in its ZIP.
            copy=read(e.path(recorded))
            copy["scientific_settings"]["local_llm"]["gguf_file"]=str(model_file(runtime))
            for field,v in copy["inputs"].items(): v["path"]=str(e.input(v))
            save_json(trace/"run_manifest.json",copy)
            for name in ("api_replies.jsonl","memory_identities.jsonl"):
                shutil.copyfile(e.run_file(recorded,name),trace/name)
            env.update(DUALSYS_REPLAY_FROM=str(trace),DUALSYS_REPLAY_DELAY_SCALE="0")
        save_json(output/"invocation.json",dict(source_manifest=recorded,source_sha256=digest(e.path(recorded)),
                                               command=command,mode=args.action,seed=args.seed))
        print("Run directory:",output,flush=True)
        subprocess.run(command,env=env,cwd=runtime,check=True)
        deterministic_run=args.action=="live" and m["kind"] in ("pure_rule","mnl")
        if args.action=="replay" or deterministic_run:
            final,=(output/"results").glob("*/run_manifest.json")
            new=read(final)
            require(new["status"]=="completed" and new["completed_steps"]==m["completed_steps"] and
                    new["new_local_calls"]==new["new_remote_calls"]==0 and new["reused_replies"]==m["recorded_replies"],
                    "Run length or reply accounting differs.")
            comparisons={}
            for name in ("grid_intervals.csv","activity_outcomes.csv","charging_events.csv","agent_loads.csv"):
                comparisons[name]=digest(final.parent/name)==digest(e.run_file(recorded,name))
            filename="fresh_rule_check.json" if deterministic_run else "replay_check.json"
            save_json(output/filename,dict(steps=new["completed_steps"],replies=new["reused_replies"],byte_identical=comparisons))
            require(all(comparisons.values()),f"Physical trajectory differs; see {filename}")
            print("Matched all four physical ledgers.")

if __name__=="__main__":
    main()
