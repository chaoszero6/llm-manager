"""Model library: built only from the files present under the library roots (one folder per model)."""
import os
import re
import time
from pathlib import Path

from .config import SETTINGS

SPLIT = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.(?P<ext>gguf|safetensors)$", re.I)
_cache = {"at": 0.0, "models": []}


def _root_dev() -> int:
    return os.stat("/").st_dev


def _kind(name: str) -> str | None:
    low = name.lower()
    if low.endswith(".basalt"):
        return "weights"
    if low.endswith(".safetensors"):
        return "weights"
    if not low.endswith(".gguf"):
        return None
    if low.startswith("mmproj"):
        return "mmproj"
    if low.startswith("mtp-") or low.startswith("mtp_"):
        return "mtp"
    if low.startswith("imatrix"):
        return None
    return "weights"


def _entry(path: Path, folder_files: set[str]) -> dict | None:
    name = path.name
    m = SPLIT.match(name)
    parts = 1
    size = 0
    downloading = (name + ".aria2") in folder_files
    if m:
        if int(m.group("part")) != 1:
            return None                       # only the first part stands for a split file
        parts = int(m.group("total"))
        for i in range(1, parts + 1):
            pn = f"{m.group('stem')}-{i:05d}-of-{m.group('total')}.{m.group('ext')}"
            p = path.with_name(pn)
            if pn + ".aria2" in folder_files:
                downloading = True
            try:
                size += p.stat().st_size
            except OSError:
                downloading = True            # a part is missing
    else:
        try:
            size = path.stat().st_size
        except OSError:
            return None
    return {"name": name, "path": str(path), "size": size, "parts": parts, "downloading": downloading,
            "format": ("basalt" if name.lower().endswith(".basalt")
                       else "safetensors" if name.lower().endswith(".safetensors") else "gguf")}


def _scan_folder(folder: Path, model_id: str, dev: int) -> dict | None:
    try:
        names = set(os.listdir(folder))
    except OSError:
        return None
    files = {"weights": [], "mmproj": [], "mtp": []}
    for n in sorted(names):
        k = _kind(n)
        if not k:
            continue
        e = _entry(folder / n, names)
        if e:
            files[k].append(e)
    if not any(files.values()):
        return None
    real = os.path.realpath(folder)
    # the tier is where the weights really are (a folder of symlinks to HDD files is an HDD model)
    probe = files["weights"][0]["path"] if files["weights"] else real
    try:
        tier = "SSD" if os.stat(os.path.realpath(probe)).st_dev == dev else "HDD"
    except OSError:
        tier = "?"
    linked = folder.is_symlink() or any(os.path.islink(f["path"]) for k in files for f in files[k])
    return {"id": model_id, "folder": str(folder), "realpath": real, "tier": tier,
            "symlink": linked, **files}


def scan(force: bool = False) -> list[dict]:
    if not force and time.time() - _cache["at"] < SETTINGS["scan_interval_s"]:
        return _cache["models"]
    dev = _root_dev()
    models = []
    for root in SETTINGS["library_roots"]:
        rp = Path(root)
        if not rp.is_dir():
            continue
        for child in sorted(rp.iterdir(), key=lambda p: p.name.lower()):
            if child.is_dir():
                m = _scan_folder(child, child.name, dev)
                if m:
                    models.append(m)
    _cache.update(at=time.time(), models=models)
    return models


def all_files(kind: str) -> list[dict]:
    """Every file of a kind across the library, with the model it belongs to (for the mmproj / MTP pickers)."""
    out = []
    for m in scan():
        for f in m[kind]:
            out.append({**f, "model": m["id"]})
    return out


def find_file(path: str) -> dict | None:
    for m in scan():
        for kind in ("weights", "mmproj", "mtp"):
            for f in m[kind]:
                if f["path"] == path:
                    return {**f, "model": m["id"], "kind": kind}
    return None


def allowed_path(path: str) -> bool:
    """Profiles may only point at files inside a library root."""
    rp = os.path.realpath(path)
    ap = os.path.normpath(os.path.abspath(path))
    if ".." in path.split("/"):
        return False
    for root in SETTINGS["library_roots"]:
        for base in {os.path.realpath(root), root}:
            if rp.startswith(base.rstrip("/") + "/") or ap.startswith(base.rstrip("/") + "/"):
                return True
    for m in scan():
        if rp.startswith(m["realpath"].rstrip("/") + "/"):
            return True
    return False
