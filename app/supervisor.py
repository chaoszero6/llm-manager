"""Runs engine processes directly (no systemd unit per model): spawn in their own process group, log to a file,
health-check, restart on crash, stop the whole group. One GPU model at a time; CPU models can run alongside."""
import asyncio
import json
import logging
import os
import signal
import subprocess
import time

import httpx

from . import engines, profiles, system
from .config import LOG_DIR, RUNNING_FILE, SETTINGS, write_json

log = logging.getLogger("supervisor")
ROTATE_BYTES = 20 * 2**20


class Busy(Exception):
    """The GPU is in use by a render; try later."""


class Proc:
    def __init__(self, p: dict, argv: list[str]):
        self.slug, self.port, self.gpu = p["slug"], p["port"], p["gpu"]
        self.engine = p["engine"]
        self.argv = argv
        self.popen: subprocess.Popen | None = None
        self.status = "starting"
        self.error = ""
        self.started_at = time.time()
        self.ready_at: float | None = None
        self.restarts = 0
        self.last_used = time.time()
        self.active = 0                      # requests in flight through the proxy
        self.ready = asyncio.Event()
        self.stopping = False

    def info(self) -> dict:
        return {"slug": self.slug, "status": self.status, "error": self.error, "pid": self.popen.pid if self.popen else None,
                "port": self.port, "gpu": self.gpu, "started_at": self.started_at, "ready_at": self.ready_at,
                "restarts": self.restarts, "last_used": self.last_used, "active_requests": self.active,
                "argv": self.argv}


class Supervisor:
    def __init__(self):
        self.procs: dict[str, Proc] = {}
        self.gpu_lock = asyncio.Lock()
        self.events: list[dict] = []          # recent actions, shown in the page

    # ---------- bookkeeping ----------
    def note(self, msg: str) -> None:
        log.info(msg)
        self.events.append({"t": time.time(), "msg": msg})
        del self.events[:-100]

    def _save_running(self) -> None:
        data = {s: {"pid": p.popen.pid, "argv": p.argv, "started": p.started_at}
                for s, p in self.procs.items() if p.popen and p.popen.poll() is None}
        write_json(RUNNING_FILE, data)

    def cleanup_leftovers(self) -> None:
        """Engines from a previous manager run are stopped: nothing survives a manager restart or a reboot."""
        if not RUNNING_FILE.exists():
            return
        try:
            data = json.loads(RUNNING_FILE.read_text())
        except (OSError, json.JSONDecodeError):
            data = {}
        for slug, d in data.items():
            pid = d.get("pid")
            try:
                with open(f"/proc/{pid}/cmdline", "rb") as f:
                    cmd = f.read().split(b"\0")
                if cmd and os.path.basename(cmd[0].decode()) == os.path.basename(d["argv"][0]):
                    os.killpg(pid, signal.SIGTERM)
                    self.note(f"stopped leftover {slug} (pid {pid}) from a previous run")
            except (OSError, KeyError, IndexError):
                continue
        write_json(RUNNING_FILE, {})

    def status(self, slug: str) -> str:
        p = self.procs.get(slug)
        return p.status if p else "stopped"

    def running_gpu(self) -> list[Proc]:
        return [p for p in self.procs.values() if p.gpu and p.status in ("starting", "running")]

    # ---------- GPU ----------
    async def _wait_vram(self, timeout: float = 90) -> None:
        deadline, last = time.monotonic() + timeout, None
        while time.monotonic() < deadline:
            g = await system.gpu()
            if not g:
                return
            used = g["used_mib"]
            if used < SETTINGS["vram_free_mib"] or (last is not None and abs(used - last) < 50 and used < 4000):
                return
            last = used
            await asyncio.sleep(1.5)

    async def claim_gpu(self, slug: str) -> None:
        busy = system.render_busy()
        if busy:
            raise Busy(busy)
        freed = False
        for other in self.running_gpu():
            if other.slug != slug:
                await self.stop(other.slug, reason=f"GPU needed by {slug}")
                freed = True
        for unit in SETTINGS["comfyui_units"] + SETTINGS["gpu_conflict_units"]:
            if await system.unit_state(unit) in ("active", "activating", "reloading"):
                rc, out = await system.systemctl("stop", unit)
                self.note(f"systemctl stop {unit} for {slug}" + ("" if rc == 0 else f" failed: {out}"))
                freed = True
        if freed:
            await self._wait_vram()

    async def yield_gpu(self, reason: str = "GPU yield requested") -> list[str]:
        stopped = []
        for p in self.running_gpu():
            await self.stop(p.slug, reason=reason)
            stopped.append(p.slug)
        return stopped

    # ---------- start / stop ----------
    def _spawn(self, p: dict, proc: Proc) -> None:
        argv, cwd, env_extra = engines.build(p)
        proc.argv = argv
        logf = LOG_DIR / f"{p['slug']}.log"
        if logf.exists() and logf.stat().st_size > ROTATE_BYTES:
            os.replace(logf, logf.with_suffix(".log.1"))
        fh = open(logf, "ab", buffering=0)
        fh.write(f"\n===== {time.strftime('%F %T')} start {p['slug']}\n$ {' '.join(argv)}\n".encode())
        env = {**os.environ, **env_extra}
        proc.popen = subprocess.Popen(argv, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True)
        fh.close()
        proc.status, proc.error, proc.started_at, proc.ready_at = "starting", "", time.time(), None
        proc.ready.clear()
        proc.stopping = False
        self._save_running()
        asyncio.create_task(self._watch_health(proc, engines.load()[p["engine"]].get("health", "/health")))

    async def start(self, slug: str) -> Proc:
        p = profiles.get(slug)
        if not p:
            raise ValueError(f"no profile {slug}")
        missing = profiles.missing_files(p)
        if missing:
            raise ValueError("file missing: " + ", ".join(missing))
        cur = self.procs.get(slug)
        if cur and cur.status in ("starting", "running"):
            return cur
        argv, _, _ = engines.build(p)
        if p["gpu"]:
            async with self.gpu_lock:
                await self.claim_gpu(slug)
                proc = Proc(p, argv)
                self.procs[slug] = proc
                self._spawn(p, proc)
        else:
            proc = Proc(p, argv)
            self.procs[slug] = proc
            self._spawn(p, proc)
        self.note(f"started {slug} on port {p['port']}")
        return proc

    async def _watch_health(self, proc: Proc, path: str) -> None:
        deadline = time.time() + SETTINGS["health_timeout_s"]
        async with httpx.AsyncClient(timeout=5) as c:
            while time.time() < deadline and proc.popen and proc.popen.poll() is None and not proc.stopping:
                try:
                    r = await c.get(f"http://127.0.0.1:{proc.port}{path}")
                    if r.status_code == 200:
                        proc.status, proc.ready_at = "running", time.time()
                        proc.last_used = proc.ready_at      # idle time counts from when it is ready
                        proc.ready.set()
                        self.note(f"{proc.slug} is ready ({proc.ready_at - proc.started_at:.0f} s)")
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(2)
        if proc.popen and proc.popen.poll() is None and not proc.stopping:
            proc.status, proc.error = "failed", "did not become ready in time"
            proc.ready.set()

    async def stop(self, slug: str, reason: str = "stop requested") -> None:
        proc = self.procs.get(slug)
        if not proc or not proc.popen:
            return
        proc.stopping = True
        proc.status = "stopping"
        if proc.popen.poll() is None:
            try:
                os.killpg(proc.popen.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(60):
                if proc.popen.poll() is not None:
                    break
                await asyncio.sleep(0.5)
            if proc.popen.poll() is None:
                try:
                    os.killpg(proc.popen.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await asyncio.sleep(1)
        proc.status = "stopped"
        proc.ready.set()
        self._save_running()
        self.note(f"stopped {slug} ({reason})")

    async def ensure(self, slug: str) -> Proc:
        """For the API: start the model if needed (waiting out a render) and wait until it answers."""
        deadline = time.time() + SETTINGS["render_wait_s"]
        while True:
            cur = self.procs.get(slug)
            if cur and cur.status == "running":
                return cur
            if cur and cur.status == "starting":
                break
            try:
                await self.start(slug)
                break
            except Busy:
                if time.time() > deadline:
                    raise
                await asyncio.sleep(10)
        proc = self.procs[slug]
        await asyncio.wait_for(proc.ready.wait(), timeout=SETTINGS["health_timeout_s"])
        if proc.status != "running":
            raise RuntimeError(f"{slug} failed to start: {proc.error or proc.status}")
        return proc

    # ---------- background ----------
    async def loop(self) -> None:
        tick = 0
        while True:
            await asyncio.sleep(2)
            tick += 1
            for proc in list(self.procs.values()):
                if proc.popen and proc.popen.poll() is not None and proc.status in ("starting", "running") and not proc.stopping:
                    code = proc.popen.returncode
                    self._save_running()
                    if proc.restarts < SETTINGS["max_restarts"]:
                        proc.restarts += 1
                        self.note(f"{proc.slug} exited (code {code}); restart {proc.restarts}/{SETTINGS['max_restarts']}")
                        p = profiles.get(proc.slug)
                        try:
                            if p and p["gpu"]:
                                async with self.gpu_lock:
                                    await self.claim_gpu(proc.slug)
                                    self._spawn(p, proc)
                            elif p:
                                self._spawn(p, proc)
                        except Exception as e:      # noqa: BLE001 - shown in the page
                            proc.status, proc.error = "failed", str(e)
                    else:
                        proc.status, proc.error = "failed", f"exited with code {code} after {proc.restarts} restarts"
                        proc.ready.set()
                        self.note(f"{proc.slug} failed: {proc.error}")
            if tick % 15 == 0:                      # idle auto-stop, every 30 s
                for proc in list(self.procs.values()):
                    p = profiles.get(proc.slug) or {}
                    idle = int(p.get("idle_minutes") or 0)
                    if (idle > 0 and proc.status == "running" and proc.active == 0
                            and time.time() - proc.last_used > idle * 60):
                        await self.stop(proc.slug, reason=f"idle for {idle} min")


SUP = Supervisor()
