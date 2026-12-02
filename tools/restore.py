"""Restore the historical directory layout into a fresh working copy."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from evidence import CASE, PROJECT, ROOT, Evidence, digest, long_path, relative, require

def copy_original(src, dst):
    src, dst = long_path(src), long_path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        require(dst.is_file() and digest(dst)==digest(src), f"Working copy differs: {dst}")
    else:
        shutil.copyfile(src, dst)

def link_dir(target, link):
    require(target.is_dir(), f"Directory is missing: {target}")
    if link.exists():
        require(link.resolve()==target.resolve(), f"Existing link differs: {link}")
    else:
        # A local directory junction on Windows works without symlink privilege.
        if os.name=="nt":
            subprocess.run(["powershell","-NoProfile","-NonInteractive","-Command",
                            "New-Item -ItemType Junction -Path $env:DUAL_RESTORE_LINK -Target $env:DUAL_RESTORE_TARGET | Out-Null"],
                           env=os.environ|{"DUAL_RESTORE_LINK":str(link),"DUAL_RESTORE_TARGET":str(target)},check=True)
        else:
            link.symlink_to(target, target_is_directory=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest",type=Path,required=True,help="An empty directory, or the working copy created by this command.")
    parser.add_argument("--archive",action="append",help="Restore only the named ZIP(s). Default: all.")
    parser.add_argument("--runtime",type=Path,help="Optional simulator directory populated by simulate.py setup. Link its cache and the active virtual environment.")
    args=parser.parse_args()
    dest=args.dest.resolve()
    require(not (dest==ROOT or ROOT.is_relative_to(dest) or dest.is_relative_to(ROOT/"study")), "Choose a fresh directory separate from the archive sources.")
    marker=dest/".dual-restoration"
    stamp="Nanjing TN-PDN replication working copy v1\n"
    if dest.exists() and any(dest.iterdir()):
        require(marker.is_file() and marker.read_text()==stamp, f"Destination is an existing workspace: {dest}")
    if args.runtime:
        require(sys.prefix!=sys.base_prefix, "Run this command from the prepared Python virtual environment.")
        require((args.runtime/".cache/local_models").is_dir(), "Run simulate.py setup first.")
    dest.mkdir(parents=True,exist_ok=True)
    marker.write_text(stamp)
    with Evidence(dest, extract_to=dest) as e:
        archives={row["archive"] for row in e.rows.values()}
        selected=set(args.archive or archives)
        require(selected<=archives, "Unknown archive: "+str(selected-archives))
        for src in sorted((ROOT/"study").rglob("*")):
            if src.is_file() and not ("__pycache__" in src.parts or src.suffix==".pyc"):
                copy_original(src,dest/src.relative_to(ROOT/"study"))
        for (_,sha),name in e.inputs.items():
            require(digest(ROOT/"study"/name)==sha, f"Input differs: {name}")
        for (old,_),name in e.inputs.items():
            copy_original(ROOT/"study"/name,dest/relative(old))
        for name,row in e.rows.items():
            if row["archive"] in selected:e.path(name)
    if args.runtime:
        for base in (dest/PROJECT,dest/CASE/"source",dest/CASE/"section54_adaptation/scheduled_source"):
            link_dir(Path(sys.prefix).resolve(),base/".venv")
            link_dir((args.runtime/".cache").resolve(),base/".cache")
    print(f"Restored {len(selected)} archive(s), frozen inputs and historical study scripts under {dest}.")

if __name__=="__main__":
    main()
