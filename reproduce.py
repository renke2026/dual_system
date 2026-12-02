"""Offline replication of the archived Nanjing TN–PDN experiments."""
import argparse
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"tools"))
from evidence import Evidence, verify

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","records","scenario","tables","figures","pressure","all","extract"])
    p.add_argument("--deep",action="store_true",help="Stream every ZIP member and verify its original SHA-256.")
    p.add_argument("--work",type=Path,default=ROOT/"work",help="Extraction and results directory.")
    p.add_argument("--figure",type=int,choices=range(4,10),help="One empirical figure.")
    p.add_argument("--archive",help="For extract, select a single archive by filename, e.g. main-seed42.zip.")
    args=p.parse_args()
    if args.action=="check":
        verify(args.deep)
        return
    with Evidence(args.work) as evidence:
        if args.action=="extract":
            names=[k for k,v in evidence.rows.items() if not args.archive or v["archive"]==args.archive]
            if not names:
                p.error("No matching archive")
            for name in names:evidence.path(name)
            print("Original files verified and extracted under",evidence.work/"extracted")
            return
        if args.action in ("records","all"):
            from records import run
            run(evidence)
        if args.action in ("scenario","all"):
            from scenario import run
            run(evidence)
        if args.action in ("tables","all"):
            from tables import run
            run(evidence)
        if args.action in ("figures","all"):
            from figures import run
            run(evidence,[args.figure] if args.figure else range(4,10))
        if args.action in ("pressure","all"):
            from pressure import run
            run(evidence)

if __name__=="__main__":
    main()
