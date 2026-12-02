"""Install the checked-in, fingerprinted input archives in a working directory."""
import os
from pathlib import Path
import tempfile
import zipfile
import shutil

from evidence import ROOT, digest, long_path, read, relative, require

def unpack(group, destination, names=None):
    record=read(ROOT/"metadata/offline-assets.json")[group]
    archive=ROOT/relative(record["path"])
    require(archive.is_file() and archive.stat().st_size==record["bytes"] and digest(archive)==record["sha256"],
            f"Missing or damaged {record['path']}. Run git lfs pull.")
    destination=Path(destination).resolve()
    with zipfile.ZipFile(archive) as z:
        entries=record["files"]
        require(len(z.infolist())==len(entries) and set(z.namelist())==set(entries),f"Unexpected archive inventory: {archive.name}")
        selected=set(entries) if names is None else set(names)
        require(selected<=set(entries),"Unknown bundled file")
        for name in sorted(selected):
            entry=entries[name]
            target=long_path(destination/relative(name))
            if target.exists():
                require(target.is_file() and target.stat().st_size==entry["bytes"] and digest(target)==entry["sha256"],
                        f"Existing file has a different fingerprint: {target}")
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=None
            try:
                with z.open(name) as source, tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as out:
                    tmp=Path(out.name)
                    shutil.copyfileobj(source,out,2**20)
                require(tmp.stat().st_size==entry["bytes"] and digest(tmp)==entry["sha256"],"Bundled file differs: "+name)
                os.replace(tmp,target)
            finally:
                if tmp is not None:tmp.unlink(missing_ok=True)
    return destination
