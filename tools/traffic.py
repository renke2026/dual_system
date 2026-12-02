"""Repeat the public GPS-to-hourly-profile extraction used in the case preparation."""
import argparse
from datetime import date
from pathlib import Path
import sys

from evidence import CASE, PROJECT, ROOT, read, require, save_json

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=ROOT/"work/observations")
    cli.add_argument("--out",type=Path,default=ROOT/"work/results")
    args=cli.parse_args()
    project=ROOT/"study"/PROJECT
    sys.path.insert(0,str(project/"scripts"))
    from nanjing_taxi_activity import observation
    refs=project/"diagnostics/nanjing_experiments_20261122/37nodes/foundation_validation"
    net=ROOT/"study"/CASE/"inputs/net_file/37nodes.net.xml"
    for day,kind in (("2019-10-17","reference"),("2019-10-18","holdout")):
        actual=observation(args.data/f"nanjing_taxis_{day}.csv",net,date.fromisoformat(day))
        saved=read(refs/f"traffic_{kind}_{day}.json")["reference"]
        require(actual==saved,f"Traffic benchmark differs for {day}")
        save_json(args.out/f"traffic_{day}.json",actual)
        print(f"{day}: {actual['unique_local_moving_taxis']:,} vehicles; all 24 bins and raw file hash match.",flush=True)

if __name__=="__main__":
    main()
