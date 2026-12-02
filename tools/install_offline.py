"""Create the original Windows x64 Python 3.11 environment using only bundled wheels."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import sys
import venv

from evidence import ROOT, require
from offline_assets import unpack

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--venv",type=Path,default=ROOT/".venv")
    parser.add_argument("--work",type=Path,default=ROOT/"work")
    args=parser.parse_args()
    require(os.name=="nt" and sys.version_info[:2]==(3,11) and struct.calcsize("P")==8,
            "The bundled wheels target CPython 3.11 on Windows x64.")
    envdir=args.venv.resolve()
    python=envdir/"Scripts/python.exe"
    if not (envdir/"pyvenv.cfg").is_file():
        require(not envdir.exists() or not any(envdir.iterdir()),"Choose an empty directory or an existing virtual environment.")
        venv.EnvBuilder(with_pip=True).create(envdir)
    wheels=unpack("wheels",args.work/"wheelhouse")
    env=os.environ.copy()
    env["PYTHONNOUSERSITE"]="1"
    env.pop("PYTHONPATH",None)
    subprocess.run([str(python),"-I","-m","pip","--isolated","--disable-pip-version-check","install",
                    "--no-index","--no-cache-dir","--find-links",str(wheels),"--require-hashes","-r",
                    str(ROOT/"environment/requirements-win311-hashes.txt")],check=True,env=env)
    subprocess.run([str(python),"-I","-m","pip","--isolated","--disable-pip-version-check","check"],check=True,env=env)
    print(f"Offline environment ready: {python}")

if __name__=="__main__":
    main()
