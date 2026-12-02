"""Locate archived inputs by logical path. Every extracted member is checked before use."""
import contextlib
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CASE = "table5_320_candidate01/"
PROJECT = "dualfuxian/dualsystem-实验/"
OLD_ROOT = "D:/dual-system1120/"
SEEDS = (42, 123, 456, 789, 1024)

def long_path(path):
    """Allow long local paths on Windows hosts with the legacy path limit."""
    value = str(path)
    if os.name == "nt" and len(value) >= 230 and not value.startswith("\\\\?\\"):
        if value.startswith("\\\\"):
            return Path("\\\\?\\UNC\\" + value[2:])
        return Path("\\\\?\\" + str(path.absolute()))
    return path

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def relative(value):
    name = str(value).replace("\\", "/")
    if name.lower().startswith(OLD_ROOT.lower()):
        name = name[len(OLD_ROOT):]
    path = PurePosixPath(name)
    require(bool(name) and not path.is_absolute() and ":" not in name and ".." not in path.parts,
            f"Unrecognized study path: {value}")
    return path.as_posix()

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

class Evidence:
    def __init__(self, work, extract_to=None):
        self.work = Path(work).resolve()
        self.extraction = Path(extract_to).resolve() if extract_to is not None else self.work/"extracted"
        self.rows = {r["study_path"]: r for r in csv_rows(ROOT/"metadata/raw_files.csv")}
        self.inputs = {(r["recorded_path"], r["sha256"]):r["study_path"]
                       for r in csv_rows(ROOT/"metadata/input_origins.csv")}
        self._verified = set()
        self._zips = contextlib.ExitStack()
        self._opened = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._zips.close()

    def path(self, value):
        name = relative(value)
        entry = self.rows.get(name)
        if entry is None:
            path = ROOT/"study"/name
            if not path.is_file():
                raise FileNotFoundError(f"No archived source at {name}")
            return path
        target = long_path(self.extraction/name)
        if name in self._verified:
            return target
        if target.exists():
            require(digest(target) == entry["sha256"], f"Modified extracted file: {target}")
        else:
            archive = entry["archive"]
            if archive not in self._opened:
                try:
                    self._opened[archive] = self._zips.enter_context(zipfile.ZipFile(ROOT/"raw"/archive))
                except (FileNotFoundError, zipfile.BadZipFile) as exc:
                    raise ValueError(f"Missing or incomplete raw/{archive}. Run git lfs pull.") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = None
            try:
                with self._opened[archive].open(name) as src, tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                    tmp = Path(out.name)
                    h = hashlib.sha256()
                    while chunk := src.read(2**20):
                        h.update(chunk)
                        out.write(chunk)
                require(tmp.stat().st_size == int(entry["bytes"]) and h.hexdigest() == entry["sha256"],
                        f"Damaged archive member: {name}")
                os.replace(tmp, target)
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)
        self._verified.add(name)
        return target

    def input(self, item):
        name = self.inputs[item["path"],item["sha256"]]
        path = self.path(name)
        require(digest(path) == item["sha256"], f"Simulation input changed: {name}")
        return path

    def manifest(self, archive, contains=""):
        names = [k for k,v in self.rows.items() if v["archive"] == archive+".zip"
                 and k.endswith("/run_manifest.json") and contains in k]
        complete = [k for k in names if read(self.path(k))["status"] == "completed"]
        require(len(complete) == 1, f"Expected one completed run in {archive}/{contains}, found {len(complete)}")
        return complete[0]

    def run_file(self, manifest, filename):
        return self.path(relative(manifest).rsplit("/",1)[0]+"/"+filename)

def verify(deep=False):
    manifest = ROOT/"metadata/SHA256SUMS"
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ",1)
        path = ROOT/relative(name)
        require(path.is_file() and digest(path)==expected, f"Missing or changed {name}. For raw/ or models/ run git lfs pull.")
        checked += 1
    print(f"Verified {checked} release files.")
    if deep:
        members = csv_rows(ROOT/"metadata/raw_files.csv")
        groups = {}
        for row in members:
            groups.setdefault(row["archive"],{})[row["study_path"]] = row
        for name, entries in groups.items():
            with zipfile.ZipFile(ROOT/"raw"/name) as z:
                require(len(z.infolist())==len(entries) and set(z.namelist())==set(entries), "ZIP inventory differs: "+name)
                for info in z.infolist():
                    entry = entries[info.filename]
                    with z.open(info) as stream:
                        require(info.file_size==int(entry["bytes"]) and hashlib.file_digest(stream,"sha256").hexdigest()==entry["sha256"],
                                "ZIP member changed: "+info.filename)
        print(f"Verified {len(members)} original archive members.")
