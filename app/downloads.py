"""Download queue for Hugging Face files: one file at a time, resumable (.part + HTTP Range), SHA-256 checked while
it downloads, survives a manager restart. A finished file appears in its ComfyUI folder only once it is complete and
checked (on HDD storage a link is placed there then), so neither ComfyUI nor the library ever sees half a file."""
import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path

import httpx

from . import hub, library
from .config import SETTINGS, VAR, write_json

log = logging.getLogger("downloads")
STATE = VAR / "downloads.json"
ACTIVE = ("queued", "downloading", "verifying")
CHUNK = 4 * 2**20
SAFE_NAME = re.compile(r"^[\w][\w.+-]{0,120}$")


def storage_roots() -> dict[str, str]:
    return {"hdd": SETTINGS["download_store_hdd"], "ssd": SETTINGS["comfy_models_root"]}


def _free(path: str) -> int:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


class Downloads:
    def __init__(self):
        self.items: list[dict] = []
        self.wake = asyncio.Event()
        self.cancel: set[str] = set()
        self._n = 0
        self._saved = 0.0
        try:
            self.items = json.loads(STATE.read_text())
        except (OSError, ValueError):
            self.items = []
        for it in self.items:                        # a restart resumes what was running
            if it["status"] in ("downloading", "verifying"):
                it["status"], it["speed"] = "queued", 0
        self._n = max([int(it["id"][1:]) for it in self.items] or [0])

    def save(self, force: bool = True) -> None:
        if force or time.time() - self._saved > 5:
            write_json(STATE, self.items)
            self._saved = time.time()

    def get(self, did: str) -> dict | None:
        return next((i for i in self.items if i["id"] == did), None)

    def view(self) -> dict:
        roots = storage_roots()
        return {"items": self.items,
                "storage": [{"key": k, "path": v, "free_gb": round(_free(v) / 1e9)} for k, v in roots.items()],
                "folders": hub.comfy_folders(), "has_token": bool(hub.token())}

    # ---------- queueing ----------
    async def add(self, repo_id: str, files: list[dict], storage: str) -> list[dict]:
        """files: [{path, folder}]. Sizes and checksums are taken from Hugging Face, not from the caller."""
        if not hub.REPO.match(repo_id or ""):
            raise ValueError("repo must look like owner/name")
        if storage not in storage_roots():
            raise ValueError("storage must be hdd or ssd")
        if not files:
            raise ValueError("choose at least one file")
        meta = await hub.file_meta(repo_id)
        comfy = Path(SETTINGS["comfy_models_root"])
        top = set(hub.comfy_folders())
        new, need = [], 0
        for f in files:
            path, folder = f.get("path") or "", (f.get("folder") or "").strip("/")
            if path not in meta:
                raise ValueError(f"{path} is not in {repo_id}")
            parts = folder.split("/")
            if not (len(parts) == 1 and parts[0] in top) and not (len(parts) == 2 and parts[0] == "llm"
                                                                 and SAFE_NAME.match(parts[1])):
                raise ValueError(f"folder {folder!r}: choose a ComfyUI models folder, or llm/<name>")
            name = os.path.basename(path)
            link = comfy / folder / name
            store = Path(storage_roots()[storage]) / folder / name
            if os.path.lexists(link) or store.exists():
                raise ValueError(f"{folder}/{name} already exists")
            if any(i["link"] == str(link) and i["status"] in ACTIVE for i in self.items):
                raise ValueError(f"{folder}/{name} is already in the queue")
            self._n += 1
            new.append({"id": f"d{self._n}", "repo": repo_id, "path": path, "name": name, "folder": folder,
                        "storage": storage, "store": str(store), "link": str(link),
                        "size": meta[path]["size"], "sha256": meta[path]["sha256"], "done": 0, "speed": 0,
                        "status": "queued", "error": "", "added_at": time.time(), "finished_at": None})
            need += meta[path]["size"]
        # room for these plus what is still to come on the same disk, plus a margin
        root = storage_roots()[storage]
        pending = sum(i["size"] - i["done"] for i in self.items if i["status"] in ACTIVE and i["storage"] == storage)
        margin = SETTINGS["download_min_free_gb"] * 1e9
        free = _free(root)
        if free - pending - need < margin:
            raise ValueError(f"not enough room on {storage.upper()} ({root}): {free / 1e9:.0f} GB free, "
                             f"{(pending + need) / 1e9:.0f} GB to download, {margin / 1e9:.0f} GB kept free")
        self.items += new
        self.save()
        self.wake.set()
        return new

    def action(self, did: str, verb: str) -> dict:
        it = self.get(did)
        if not it:
            raise KeyError(did)
        if verb == "cancel" and it["status"] in ACTIVE:
            if it["status"] == "queued":
                it["status"] = "cancelled"
            else:
                self.cancel.add(did)                 # the running download stops at its next chunk
        elif verb == "resume" and it["status"] in ("cancelled", "failed"):
            it.update(status="queued", error="")
            self.wake.set()
        elif verb == "remove" and it["status"] not in ACTIVE:
            if it["status"] != "done":               # the partial bytes go; a finished file is never deleted here
                try:
                    os.unlink(it["store"] + ".part")
                except OSError:
                    pass
            self.items.remove(it)
        else:
            raise ValueError(f"cannot {verb} a {it['status']} download")
        self.save()
        return it

    # ---------- the worker ----------
    async def loop(self) -> None:
        while True:
            it = next((i for i in self.items if i["status"] == "queued"), None)
            if not it:
                self.wake.clear()
                await self.wake.wait()
                continue
            try:
                await self._run(it)
            except Exception as e:                   # noqa: BLE001 - shown in the page, the queue goes on
                log.exception("download %s failed", it["id"])
                it.update(status="failed", error=str(e)[:300], speed=0)
            self.cancel.discard(it["id"])
            self.save()

    async def _run(self, it: dict) -> None:
        store, part = Path(it["store"]), Path(it["store"] + ".part")
        store.parent.mkdir(parents=True, exist_ok=True)
        it.update(status="downloading", error="", speed=0)
        st = {"h": hashlib.sha256()}                 # replaced if the download has to start over
        have = part.stat().st_size if part.exists() else 0
        if have > it["size"]:
            part.unlink()
            have = 0
        if have:                                     # resuming: the hash must cover the bytes already there
            it["status"] = "verifying"
            await asyncio.to_thread(_hash_into, st["h"], part)
            it["status"] = "downloading"
        it["done"] = have
        if have < it["size"]:
            await self._fetch(it, part, st, have)
            if it["status"] == "cancelled":
                return
        it["status"] = "verifying"
        size = part.stat().st_size
        if size != it["size"]:
            raise RuntimeError(f"size {size} differs from Hugging Face's {it['size']}")
        if it["sha256"] and st["h"].hexdigest() != it["sha256"]:
            os.replace(part, str(part) + ".bad")
            raise RuntimeError("SHA-256 does not match Hugging Face's; the file was kept as .part.bad")
        os.replace(part, store)
        link = Path(it["link"])
        if os.path.realpath(link.parent) != os.path.realpath(store.parent):
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(store, link)
        it.update(status="done", done=it["size"], speed=0, finished_at=time.time())
        library.scan(force=True)
        log.info("downloaded %s/%s -> %s", it["repo"], it["path"], it["link"])

    async def _fetch(self, it: dict, part: Path, st: dict, have: int) -> None:
        hdrs = hub.headers()
        if have:
            hdrs["Range"] = f"bytes={have}-"
        timeout = httpx.Timeout(60, connect=30)
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as c:
            async with c.stream("GET", hub.resolve_url(it["repo"], it["path"]), headers=hdrs) as r:
                if r.status_code in (401, 403):
                    raise PermissionError("gated or private: accept the repo's terms on huggingface.co"
                                          + ("" if hub.token() else " and set a token (/etc/llm-manager/hf-token)"))
                if r.status_code == 416:             # nothing left to fetch
                    return
                r.raise_for_status()
                if have and r.status_code == 200:    # the server ignored Range: start again
                    have, it["done"] = 0, 0
                    st["h"] = hashlib.sha256()
                mode = "ab" if have else "wb"
                t0, n0 = time.time(), it["done"]
                with open(part, mode) as f:
                    async for chunk in r.aiter_bytes(CHUNK):
                        if it["id"] in self.cancel:
                            it.update(status="cancelled", speed=0)
                            return
                        await asyncio.to_thread(_write, f, st["h"], chunk)
                        it["done"] += len(chunk)
                        now = time.time()
                        if now - t0 >= 1:
                            it["speed"] = round((it["done"] - n0) / (now - t0))
                            t0, n0 = now, it["done"]
                            self.save(force=False)


def _write(f, h, chunk: bytes) -> None:
    f.write(chunk)
    h.update(chunk)


def _hash_into(h, path: Path) -> None:
    with open(path, "rb") as f:
        while b := f.read(16 * 2**20):
            h.update(b)


DL = Downloads()
