"""Run a reproduction command with isolated paths and Python-level filesystem/network checks."""
import argparse
from datetime import datetime
import json
import os
import socket
from pathlib import Path
import subprocess
import sys

from evidence import ROOT, require, save_json
from model_weights import INFERENCE_WORK

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("all","records","check","traffic","replay","rule","setup","probe"))
    cli.add_argument("--work",type=Path)
    cli.add_argument("--seed",type=int,default=42)
    args=cli.parse_args()
    default_work=INFERENCE_WORK if args.action in ("setup","probe") else ROOT/"work"
    work=(args.work or default_work).resolve()
    test=work/"isolation"/f"{args.action}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    profile=test/"profile"
    folders={"TEMP":"temp","TMP":"temp","USERPROFILE":"user","HOME":"user","APPDATA":"user/Roaming","LOCALAPPDATA":"user/Local",
             "MPLCONFIGDIR":"matplotlib","XDG_CACHE_HOME":"cache","TORCH_HOME":"torch","HF_HOME":"huggingface"}
    env={k:v for k,v in os.environ.items() if not k.startswith(("PYTHON","DUALSYS_","HF_"))}
    for var,name in folders.items():
        folder=profile/name
        folder.mkdir(parents=True,exist_ok=True)
        env[var]=str(folder)
    root_dirs=[str(ROOT),str(work),sys.prefix,sys.base_prefix]
    if os.name=="nt":
        windows=Path(os.environ["SystemRoot"])
        root_dirs.append(str(windows))
        env["PATH"]=os.pathsep.join(map(str,(Path(sys.executable).parent,Path(sys.base_prefix),windows/"System32",windows,windows/"System32/WindowsPowerShell/v1.0")))
    else:
        raise RuntimeError("The bundled isolated runner targets Windows x64.")
    env.update(PYTHONPATH=str(ROOT/"tools/isolation"),PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",ANONYMIZED_TELEMETRY="False",
               SUMO_HOME=str(Path(sys.prefix)/"Lib/site-packages/sumo"),
               DUAL_VERIFY_PATHS=json.dumps({"allow":root_dirs,"log":str(test/"access.jsonl")}))
    # Abort if sitecustomize failed to load before launching the experiment.
    subprocess.run([sys.executable,"-c","import sys; assert getattr(sys, '_dual_verify_active', False)"],env=env,cwd=ROOT,check=True)
    if args.action=="probe":
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            port=s.getsockname()[1]
        guard=json.loads(env["DUAL_VERIFY_PATHS"])
        guard["probe_port"]=port
        env.update(DUAL_PROBE_PORT=str(port),DUAL_VERIFY_PATHS=json.dumps(guard),PYTHONHASHSEED="42")
        jobs=[["tools/probe_live.py","--work",str(work)]]
    elif args.action=="replay":
        jobs=[["tools/simulate.py","replay","--seed",str(args.seed),"--work",str(work)]]
    elif args.action=="setup":
        jobs=[["tools/simulate.py","setup","--all-models","--offline","--work",str(work)]]
    elif args.action=="rule":
        jobs=[["tools/simulate.py","live","--archive","figure04-rule","--work",str(work)]]
    elif args.action=="traffic":
        jobs=[["tools/fetch_taxi.py","--out",str(work/"observations")],
              ["tools/traffic.py","--data",str(work/"observations"),"--out",str(work/"results")]]
    elif args.action=="check":jobs=[["reproduce.py","check","--deep"]]
    else:jobs=[["reproduce.py",args.action,"--work",str(work)]]
    for job in jobs:
        subprocess.run([sys.executable,"-u",*job],env=env,cwd=ROOT,check=True)
    logs=[json.loads(s) for s in (test/"access.jsonl").read_text(encoding="utf-8").splitlines()]
    require(len(logs)>=len(jobs)+1,"Missing access receipts")
    denied=sum(len(r["denied_files"]) for r in logs)
    receipt=dict(action=args.action,guard="CPython audit hook (file open/enumeration/chdir, socket and process events); native DLL reads are outside its scope",
                 processes=len(logs),python_file_events=sum(r["events"].get("file_events",0) for r in logs),
                 blocked_network_events=sum(r["events"].get("denied_network_events",0) for r in logs),
                 blocked_font_probes=sum(r["events"].get("outside_fonts_blocked",0) for r in logs),
                 denied_files=denied,commands=jobs)
    save_json(test/"receipt.json",receipt)
    require(not denied,"The process attempted file access outside the isolation directories; inspect access.jsonl.")
    print("Offline verification receipt:",test/"receipt.json")

if __name__=="__main__":
    main()
