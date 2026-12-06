"""Download queue for Hugging Face files, one file at a time, each fetched by aria2c over several connections.
Pause keeps what was fetched (aria2c's .aria2 control file), resume carries on from there, and so does a manager
restart. A file is SHA-256 checked once complete, and appears in its ComfyUI folder only then (on HDD storage a link
is placed there), so neither ComfyUI nor the library ever sees half a file."""
import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import time
from pathlib import Path

import httpx

from . import hub, library
from .config import LOG_DIR, SETTINGS, VAR, write_json

log = logging.getLogger("downloads")
STATE = VAR / "downloads.json"
ACTIVE = ("queued", "downloading", "verifying")
SAFE_NAME = re.compile(r"^[\w][\w.+-]{0,120}$")
ARIA_CONF, ARIA_PID = VAR / "aria2.conf", VAR / "aria2.pid"


class Aria2:
    """One aria2c, started on first use and controlled over JSON-RPC on localhost. Its secret lives in a root-only
    config file, not on the command line, and it exits with the manager (--stop-with-process)."""

    def __init__(self):
        self.popen: subprocess.Popen | None = None
        self.secret = ""
        self.url = ""

    async def call(self, method: str, *params):
        async with httpx.AsyncClient(timeout=15) as c:
            r = await c.post(self.url, json={"jsonrpc": "2.0", "id": "m", "method": method,
                                             "params": [f"token:{self.secret}", *params]})
        d = r.json()
        if "error" in d:
            raise RuntimeError(f"aria2c {method}: {d['error'].get('message')}")
        return d["result"]

    def _kill_leftover(self) -> None:
        try:
            pid = int(ARIA_PID.read_text())
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                if b"aria2c" in f.read():
                    os.kill(pid, signal.SIGTERM)
        except (OSError, ValueError):
            pass

    async def ensure(self) -> None:
        if self.popen and self.popen.poll() is None:
            return
        self._kill_leftover()
        n = str(int(SETTINGS.get("download_connections", 16)))
        port = int(SETTINGS.get("aria2_rpc_port", 6880))
        self.secret, self.url = secrets.token_urlsafe(24), f"http://127.0.0.1:{port}/jsonrpc"
        conf = {
            "enable-rpc": "true", "rpc-listen-all": "false", "rpc-listen-port": port, "rpc-secret": self.secret,
            "max-concurrent-downloads": 1, "continue": "true", "auto-file-renaming": "false",
            "allow-overwrite": "false", "file-allocation": "none",          # the HDD is NTFS (fuse): no fallocate
            "split": n, "max-connection-per-server": n, "min-split-size": "20M",
            "max-tries": 5, "retry-wait": 10, "timeout": 60, "connect-timeout": 30, "auto-save-interval": 10,
            "stop-with-process": os.getpid(), "user-agent": "llm-manager",
            "console-log-level": "warn", "summary-interval": 0, "show-console-readout": "false",
        }
        ARIA_CONF.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(ARIA_CONF, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write("".join(f"{k}={v}\n" for k, v in conf.items()))
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "aria2.log", "ab", buffering=0) as fh:
            self.popen = subprocess.Popen(["aria2c", f"--conf-path={ARIA_CONF}"], stdout=fh, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, start_new_session=True)
        ARIA_PID.write_text(str(self.popen.pid))
        for _ in range(40):
            await asyncio.sleep(0.25)
            if self.popen.poll() is not None:
                raise RuntimeError(f"aria2c exited at start (code {self.popen.returncode}); see {LOG_DIR / 'aria2.log'}")
            try:
                await self.call("aria2.getVersion")
                return
            except (httpx.HTTPError, RuntimeError, ValueError):
                continue
        raise RuntimeError(f"aria2c does not answer on port {port}")

    async def shutdown(self) -> None:
        """Stop it so it writes its control files: what was fetched is kept for the next start."""
        if not self.popen or self.popen.poll() is not None:
            return
        try:
            await self.call("aria2.shutdown")
        except (httpx.HTTPError, RuntimeError, ValueError):
            self.popen.terminate()
        for _ in range(40):
            if self.popen.poll() is not None:
                return
            await asyncio.sleep(0.25)
        self.popen.kill()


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
        self.stop_req: dict[str, str] = {}           # id -> "paused": the running download stops and keeps its bytes
        self.aria = Aria2()
        self._n = 0
        self._saved = 0.0
        try:
            self.items = json.loads(STATE.read_text())
        except (OSError, ValueError):
            self.items = []
        for it in self.items:                        # a restart resumes what was running
            if it["status"] in ("downloading", "verifying"):
                it["status"], it["speed"] = "queued", 0
            elif it["status"] == "cancelled":        # the old name for paused
                it["status"] = "paused"
            it.pop("gid", None)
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
        """pause (cancel is the old name for it): stop and keep what was fetched. resume: queue it again; it carries
        on from where it stopped. remove: take it off the list; the partial bytes are deleted, a finished file never."""
        it = self.get(did)
        if not it:
            raise KeyError(did)
        verb = "pause" if verb == "cancel" else verb
        if verb == "pause" and it["status"] in ("queued", "downloading"):
            if it["status"] == "queued":
                it.update(status="paused", speed=0)
            else:
                self.stop_req[did] = "paused"        # the worker stops aria2c's download within a second
        elif verb == "resume" and it["status"] in ("paused", "failed"):
            it.update(status="queued", error="")
            self.wake.set()
        elif verb == "remove" and it["status"] not in ACTIVE:
            if it["status"] != "done":
                for suffix in (".part", ".part.aria2", ".part.bad"):
                    try:
                        os.unlink(it["store"] + suffix)
                    except OSError:
                        pass
            self.items.remove(it)
        else:
            raise ValueError(f"cannot {verb} a {it['status']} download")
        self.save()
        return it

    async def shutdown(self) -> None:
        self.save()
        await self.aria.shutdown()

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
            it.pop("gid", None)
            self.stop_req.pop(it["id"], None)
            self.save()

    async def _run(self, it: dict) -> None:
        store, part = Path(it["store"]), Path(it["store"] + ".part")
        ctl = Path(str(part) + ".aria2")
        store.parent.mkdir(parents=True, exist_ok=True)
        it.update(status="downloading", error="", speed=0)
        if part.exists() and part.stat().st_size > it["size"] and not ctl.exists():
            part.unlink()                            # longer than the file: not ours to continue
        if not (part.exists() and not ctl.exists() and part.stat().st_size == it["size"]):
            if not await self._fetch(it, part):
                return                               # paused
        it.update(status="verifying", speed=0)
        size = part.stat().st_size
        if size != it["size"]:
            raise RuntimeError(f"size {size} differs from Hugging Face's {it['size']}")
        if it["sha256"]:
            got = await asyncio.to_thread(_sha256, part)
            if got != it["sha256"]:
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

    async def _fetch(self, it: dict, part: Path) -> bool:
        """Have aria2c fetch the file into .part (carrying on from its control file). True once complete, False if
        paused. A failure that made progress, or a signed link that expired, is retried with a fresh link."""
        tries, best = 0, it.get("done", 0)
        while True:
            await self.aria.ensure()
            url, hdrs = await hub.direct_url(it["repo"], it["path"])
            opts = {"dir": str(part.parent), "out": part.name,
                    "header": [f"{k}: {v}" for k, v in hdrs.items() if k.lower() == "authorization"]}
            gid = await self.aria.call("aria2.addUri", [url], opts)
            it["gid"] = gid
            st = await self._watch(it, gid)
            try:
                await self.aria.call("aria2.removeDownloadResult", gid)
            except (httpx.HTTPError, RuntimeError, ValueError):
                pass
            if st["status"] == "complete":
                return True
            if st["status"] == "removed":
                it.update(status=self.stop_req.pop(it["id"], "paused"), speed=0)
                return False
            msg = st.get("errorMessage") or f"aria2c error {st.get('errorCode')}"
            tries = 0 if it["done"] > best else tries + 1
            best = max(best, it["done"])
            if tries >= 3:
                raise RuntimeError(f"aria2c: {msg}")
            log.info("download %s: %s; retrying with a fresh link", it["id"], msg)
            await asyncio.sleep(5)

    async def _watch(self, it: dict, gid: str) -> dict:
        keys = ["status", "totalLength", "completedLength", "downloadSpeed", "errorCode", "errorMessage"]
        while True:
            await asyncio.sleep(1)
            if it["id"] in self.stop_req:
                try:
                    await self.aria.call("aria2.remove", gid)     # stops it; aria2c writes its control file
                except (httpx.HTTPError, RuntimeError, ValueError):
                    pass
            try:
                st = await self.aria.call("aria2.tellStatus", gid, keys)
            except (httpx.HTTPError, ValueError, RuntimeError) as e:
                if self.aria.popen and self.aria.popen.poll() is not None:
                    return {"status": "error", "errorMessage": "aria2c exited"}
                if "not found" in str(e).lower():
                    return {"status": "error", "errorMessage": str(e)}
                continue
            it["done"] = int(st.get("completedLength") or 0)
            it["speed"] = int(st.get("downloadSpeed") or 0)
            if st["status"] in ("complete", "error", "removed"):
                it["speed"] = 0
                return st
            self.save(force=False)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    _hash_into(h, path)
    return h.hexdigest()


def _hash_into(h, path: Path) -> None:
    with open(path, "rb") as f:
        while b := f.read(16 * 2**20):
            h.update(b)


DL = Downloads()
