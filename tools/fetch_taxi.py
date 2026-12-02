"""Retrieve the two published Nanjing weekday GPS files and verify the original hashes."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from evidence import PROJECT, ROOT, digest, read, require
from offline_assets import unpack

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--day",action="append",choices=["2019-10-17","2019-10-18"])
    cli.add_argument("--out",type=Path,default=ROOT/"work/observations")
    cli.add_argument("--upstream",action="store_true",help="Retrieve missing files directly from Mendeley instead of the bundled originals.")
    args=cli.parse_args()
    source=ROOT/"study"/PROJECT/"diagnostics/nanjing_experiments_20261122/37nodes/foundation_validation/observations/download_taxi_day.py"
    spec=spec_from_file_location("published_taxi_download",source)
    download=module_from_spec(spec)
    spec.loader.exec_module(download)
    download.HERE=args.out.resolve()
    download.HERE.mkdir(parents=True,exist_ok=True)
    hashes=read(ROOT/"metadata/taxi_sources.json")
    if not args.upstream:
        unpack("taxi",download.HERE,[f"nanjing_taxis_{day}.csv" for day in args.day or ("2019-10-17","2019-10-18")])
    for day in args.day or ("2019-10-17","2019-10-18"):
        name=f"nanjing_taxis_{day}.csv"
        path=download.HERE/name
        if not path.exists():
            download.download(day)
        entry=hashes[name]
        require(path.stat().st_size==entry["bytes"] and digest(path)==entry["sha256"],f"Original source checksum differs: {path}")
        print(f"Verified {name} ({entry['bytes']:,} bytes)")

if __name__=="__main__":
    main()
