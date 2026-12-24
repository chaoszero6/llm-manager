"""Runs engine processes directly (no systemd unit per model): spawn in their own process group, log to a file,
health-check, restart on crash, stop the whole group. One GPU model at a time; CPU models can run alongside."""
import asyncio
import json
import logging
import os
import signal
import subprocess
import time
from pathlib import Path

import httpx

from . import engines, profiles, ready, system
from .config import LOG_DIR, RUNNING_FILE, SETTINGS, write_json

log = logging.getLogger("supervisor")
ROTATE_BYTES = 20 * 2**20
ACTIVE = ("active", "activating", "reloading")
LAST_FILE = RUNNING_FILE.parent / "last.json"   # the profile started last, for the model name "current"


COMFY_TICKET_GRACE_S = 60     # a ComfyUI start that gave up waiting keeps its place this long, for the caller's retry


def _environ(pid: int) -> list[bytes]:
    try:
        return Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return []


class Busy(Exception):
    """The GPU is in use by a render; try later."""


class ComfyBusy(Busy):
    """ComfyUI has the card, or is next in line for it: an LLM request waits longer for this (comfyui_wait_s)."""


class Gone(Exception):
    """Whoever asked has hung up (or was aborted): stop waiting for them."""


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
        self.waiters = 0                     # requests waiting for it to finish loading
        self.stop_reason = ""
        self.ready = asyncio.Event()
        self.stopping = False
        self.phase = ""                      # what a start or stop is doing now, shown in the page
        self.done = asyncio.Event()          # set once a stop has finished and been checked

    def info(self) -> dict:
        return {"slug": self.slug, "status": self.status, "error": self.error, "pid": self.popen.pid if self.popen else None,
                "port": self.port, "gpu": self.gpu, "started_at": self.started_at, "ready_at": self.ready_at,
                "restarts": self.restarts, "last_used": self.last_used, "active_requests": self.active, "phase": self.phase,
                "argv": self.argv}


class Supervisor:
    def __init__(self):
        self.procs: dict[str, Proc] = {}
        self.gpu_lock = asyncio.Lock()
        self.events: list[dict] = []          # recent actions, shown in the page
        self.units: dict[str, dict] = {}      # systemd units started/stopped here: action, detail, error
        self.comfy: dict = {}                 # running ComfyUI: vram_mib, busy, last_active, freed_at (see comfy_poll)
        self.comfy_started: float | None = None   # when ComfyUI was last started here, for whoever asked (see comfy_busy)
        self.comfy_job_seen = 0.0             # ... and when its queue last had a job in it (see _comfy_queue)
        self.comfy_tickets = 0                # ComfyUI starts waiting for LLM answers to end: ComfyUI is next in line
        self.comfy_grace = 0.0                # ... and until when a start that gave up keeps its place
        self.requester: int | None = None     # pid of the local process whose request is loading a model right now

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

    def current_slug(self) -> str | None:
        """The model name "current": the loaded model (the most recently used if several), else the one started
        last, else settings' default_profile."""
        live = [p for p in self.procs.values() if p.status in ("starting", "running") and profiles.get(p.slug)]
        if live:
            return max(live, key=lambda p: p.last_used).slug
        try:
            slug = json.loads(LAST_FILE.read_text()).get("slug")
        except (OSError, ValueError, AttributeError):
            slug = None
        for s in (slug, SETTINGS.get("default_profile")):
            if s and profiles.get(s):
                return s
        return None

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

    def comfy_next(self) -> str | None:
        """A reason if ComfyUI is next in line for the card: GPU LLM requests then queue behind it."""
        if self.comfy_tickets or time.time() < self.comfy_grace:
            return "ComfyUI is next in line for the GPU"
        return None

    async def gpu_wait(self, p: dict) -> Busy | None:
        """Why a request for this profile can't be answered now, or None. ComfyUI comes first: its jobs, a media
        job's lock, and a start that is waiting for the card all go before a GPU LLM, a loaded one included."""
        if not p.get("gpu"):
            return None
        shared = profiles.shares_card(p)
        if not shared and (why := self.comfy_next()):
            return ComfyBusy(why)
        if self.status(p["slug"]) == "running":
            return None
        return await self._card_busy(shared, own=profiles.own_budget(p))

    async def _card_busy(self, shared: bool, caller: int | None = None, own: bool = False) -> Busy | None:
        if why := system.render_busy(caller):
            return ComfyBusy(why) if system.media_hold() and not system.film_render() else Busy(why)
        # a coexist model without a VRAM limit still waits for a ComfyUI job to finish (it would fight the job for
        # VRAM); it does not wait for ComfyUI to go next in line, since ComfyUI does not wait for it either.
        # One with a limit (`own`) has its part of the card to itself and waits for neither.
        if not shared and (why := self.comfy_next()):
            return ComfyBusy(why)
        if not own and (why := await self.comfy_busy()):
            return ComfyBusy(why)
        return None

    async def claim_gpu(self, slug: str) -> None:
        prof = profiles.get(slug)
        coexist, own = profiles.shares_card(prof), profiles.own_budget(prof)
        # self.requester is the render that asked, when the request came from one: its own
        # process must not count as the GPU being taken by someone else.
        if busy := await self._card_busy(coexist, self.requester, own):
            raise busy
        freed = False
        others = [o for o in self.running_gpu() if o.slug != slug]
        # a model that is loading for someone, or answering someone, is not taken from them: this request waits
        # (two agents on two GPU models otherwise stop each other's model over and over, and both get errors)
        for other in others:
            if other.active or other.waiters:
                what = (f"answering {other.active} request(s)" if other.active
                        else f"loading for {other.waiters} request(s)")
                raise Busy(f"{other.slug} is {what}")
        for other in others:
            await self.stop(other.slug, reason=f"GPU needed by {slug}")
            freed = True
        # ComfyUI stays on the card but idle models in it (cached VRAM) make room: unload them first
        # (a model with a VRAM limit does not need that room)
        if coexist and not own and await self._comfy_units():
            try:
                await self.comfy_free(f"GPU needed by {slug}")
            except Busy:
                raise
            except (ValueError, httpx.HTTPError):
                pass                                  # not answering: the foreign-VRAM check below decides
        # a coexist profile keeps ComfyUI on the card (it holds a VRAM reserve for it); every other model takes
        # the whole card and clears ComfyUI too
        units = SETTINGS["gpu_conflict_units"] if coexist else SETTINGS["comfyui_units"] + SETTINGS["gpu_conflict_units"]
        for unit in units:
            if await system.unit_state(unit) in ACTIVE:
                await self.unit_stop(unit, reason=f"GPU needed by {slug}")
                freed = True
        if freed and not coexist:
            await self._wait_vram()
        # a GPU job started outside the manager (a benchmark, an eval, a hand-run server) is not stopped: wait it out.
        # A coexist profile shares the card: ComfyUI's own processes are expected beside it.
        g = await system.gpu()
        beside = set()
        if coexist:
            for unit in SETTINGS["comfyui_units"]:
                beside |= set(await system.unit_pids(unit))
        foreign = [p for p in (g or {}).get("procs", [])
                   if p["mib"] >= SETTINGS.get("foreign_gpu_mib", 2048) and p["pid"] not in beside]
        if foreign:
            top = max(foreign, key=lambda p: p["mib"])
            raise Busy(f"GPU memory held outside the manager: {top['mib']} MiB by pid {top['pid']} ({top['cmd'][:80]})")
        if coexist:
            await self.comfy_share(True, restart=True)

    async def comfy_busy(self) -> str | None:
        """A reason if ComfyUI has a job running or queued: an LLM request then waits instead of killing it.
        A ComfyUI just started here is held for whoever asked for it until its first job (at most
        comfyui_start_hold_s): it has no job yet, and its API may not even answer, but someone is about to queue one.
        Otherwise a ComfyUI that is not running, or does not answer, has nothing to lose."""
        if not await self._comfy_units():
            self.comfy_started = None
            return None
        q, last_job = await self._comfy_queue()
        busy = _queue_text(q)
        if busy:
            return busy
        if self._comfy_held() and not (last_job and last_job >= self.comfy_started):
            return f"ComfyUI was started {time.time() - self.comfy_started:.0f} s ago for a job that has not run yet"
        return None

    async def _comfy_queue(self) -> tuple[dict | None, float | None]:
        """_comfy_api(), noting when the queue had a job. The history alone does not tell that a job has run: a client
        may delete its entry as soon as the job ends."""
        t = time.time()                     # before asking: a job seen now must not count for a start made meanwhile
        q, last_job = await _comfy_api()
        if _queue_text(q):
            self.comfy_job_seen = t
        return q, last_job

    def _comfy_held(self) -> bool:
        """ComfyUI was started here a moment ago, and no job has been seen in its queue since."""
        t0 = self.comfy_started
        return bool(t0 and time.time() - t0 < SETTINGS.get("comfyui_start_hold_s", 120) and self.comfy_job_seen < t0)

    def _leaving(self) -> list[Proc]:
        """The GPU models that make room for ComfyUI: all but those that share the card with it."""
        return [p for p in self.running_gpu() if not profiles.shares_card(profiles.get(p.slug))]

    async def comfy_share(self, shared: bool, restart: bool = False) -> None:
        """Set ComfyUI's VRAM limit for what is on the card: comfyui_share_limit_mib beside a model that shares it,
        none otherwise. ComfyUI reads it when it starts, so one that runs with the other setting is stopped (and,
        with restart, started again). Never one with a job: it gets the setting at its next start."""
        limit = int(SETTINGS.get("comfyui_share_limit_mib") or 0)
        if not limit:
            return
        unit = SETTINGS["comfyui_units"][0]
        dropin = Path(SETTINGS["comfyui_share_dropin"])
        want = f"[Service]\nEnvironment=COMFYUI_VRAM_LIMIT_MIB={limit}\n" if shared else ""
        if (dropin.read_text() if dropin.exists() else "") != want:
            if want:
                dropin.parent.mkdir(parents=True, exist_ok=True)
                dropin.write_text(want)
            else:
                dropin.unlink()
            rc, out = await system.run("systemctl", "daemon-reload", timeout=60)
            if rc != 0:
                self.note(f"ComfyUI's VRAM limit is not set: daemon-reload failed: {out}")
                return
        if await system.unit_state(unit) not in ACTIVE:
            return
        capped = f"COMFYUI_VRAM_LIMIT_MIB={limit}".encode()
        if any(capped in _environ(pid) for pid in await system.unit_pids(unit)) == shared:
            return
        if await self.comfy_busy():
            self.note("ComfyUI has a job: its VRAM limit changes at its next start")
            return
        why = f"to limit it to {limit} MiB" if shared else "to give it the whole card"
        if await self.unit_stop(unit, reason=f"restart {why}") and restart:
            await self.unit_start(unit, "comfyui", wait=False)

    async def comfy_start(self, unit: str, force: bool, wait: bool, caller: int | None = None, gone=None) -> bool:
        """Hand the GPU to ComfyUI. It takes a ticket first: LLM answers that are running end in peace, new LLM
        requests queue behind ComfyUI. If the answers take longer than comfyui_llm_wait_s the caller gets Busy and
        keeps its place for a minute, for its retry. `gone` (async, optional) says the caller has hung up.
        The handover itself is under the GPU lock, so a model load cannot slip in between the check and the start
        (both would then be on the card); a start in progress then holds the card for its first job."""
        async def check():
            if busy := await asyncio.to_thread(system.comfy_block, caller):
                raise Busy(busy)
            leaving = self._leaving()
            if leaving and not force:
                raise ValueError(f"GPU model running: {', '.join(p.slug for p in leaving)}. Starting ComfyUI stops it.")
            return leaving

        await check()
        self.comfy_tickets += 1
        try:
            deadline = time.time() + float(SETTINGS.get("comfyui_llm_wait_s", 300))
            told = False
            while True:
                # quiet twice in a row: a request between "model ready" and "request sent" is counted by neither
                for _ in range(2):
                    while users := [p for p in self._leaving() if p.active or p.waiters]:
                        what = ", ".join(f"{p.slug} ({p.active} answering, {p.waiters} waiting for it to load)" for p in users)
                        if not told:
                            told = True
                            self.note(f"ComfyUI waits for the LLM to finish: {what}")
                        if gone and await gone():
                            raise Gone("the caller hung up")
                        if time.time() > deadline:
                            self.comfy_grace = time.time() + COMFY_TICKET_GRACE_S
                            raise Busy(f"the LLM is still answering: {what}; ComfyUI is next in line, ask again")
                        await asyncio.sleep(1)
                    await asyncio.sleep(0.2)
                async with self.gpu_lock:
                    leaving = await check()
                    if any(p.active or p.waiters for p in leaving):
                        continue                     # one slipped in while we waited for the lock
                    for p in leaving:
                        await self.stop(p.slug, reason="GPU handed to ComfyUI")
                    await self.comfy_share(any(profiles.shares_card(profiles.get(p.slug)) for p in self.running_gpu()
                                               if p not in leaving))
                    self.comfy_started = time.time()
                    self.comfy_grace = 0.0
                    ok = await self.unit_start(unit, "comfyui", wait=False)
                break
        finally:
            self.comfy_tickets -= 1
        if ok and wait and self.units.get(unit, {}).get("task"):
            ok = await asyncio.shield(self.units[unit]["task"])
        return ok

    async def _comfy_units(self) -> list[str]:
        return [u for u in SETTINGS["comfyui_units"] if await system.unit_state(u) in ACTIVE]

    async def _comfy_vram(self, units: list[str], g: dict | None = None) -> int:
        pids = set()
        for u in units:
            pids |= set(await system.unit_pids(u))
        g = g if g is not None else await system.gpu()
        return sum(p["mib"] for p in (g or {}).get("procs", []) if p["pid"] in pids)

    async def comfy_poll(self) -> dict:
        """Refresh self.comfy: VRAM held by ComfyUI's processes, whether it has a job, and when it last had one
        (seen busy here, or the end of the newest job in its history, so short jobs between polls count too)."""
        units = await self._comfy_units()
        if not units:
            self.comfy = {}
            return self.comfy
        now, c = time.time(), self.comfy
        c.setdefault("since", now)
        q, last_job = await self._comfy_queue()
        c.update(unit=units[0], answers=q is not None, busy=_queue_text(q), vram_mib=await self._comfy_vram(units))
        last = max(c.get("last_active") or 0, last_job or 0, now if c["busy"] else 0)
        c["last_active"] = last or None
        # ComfyUI's history lives in its own memory, so a job in it belongs to the ComfyUI running now
        c["idle_s"] = None if c["busy"] or not c["answers"] else round(now - (last or c["since"]))
        return c

    async def comfy_free(self, reason: str) -> dict:
        """Unload ComfyUI's models and free its cached VRAM (ComfyUI's own POST /free), refused while it has a job.
        Returns once the memory is seen to go, or after 30 s with what was freed by then."""
        c = await self.comfy_poll()
        if not c:
            raise ValueError("ComfyUI is not running")
        if not c["answers"]:
            raise ValueError("ComfyUI's API does not answer")
        if c["busy"]:
            raise Busy(c["busy"])
        before = c["vram_mib"]
        async with httpx.AsyncClient(timeout=10) as cl:
            r = await cl.post(SETTINGS["comfyui_url"].rstrip("/") + "/free",
                              json={"unload_models": True, "free_memory": True})
            r.raise_for_status()
        after, deadline = before, time.time() + 30
        while time.time() < deadline:            # ComfyUI applies it in its worker, between jobs: watch it happen
            await asyncio.sleep(1)
            after = await self._comfy_vram([c["unit"]])
            if after <= COMFY_BASE_MIB or after < before - 1024:
                await asyncio.sleep(2)           # let the rest of the cache go before reading the final figure
                after = await self._comfy_vram([c["unit"]])
                break
        c.update(freed_at=time.time(), vram_mib=after)
        ok = after <= COMFY_BASE_MIB or after < before - 1024
        self.note(f"ComfyUI VRAM {'freed' if ok else 'not freed'} ({reason}): "
                  f"{before / 1024:.1f} → {after / 1024:.1f} GiB")
        return {"before_mib": before, "after_mib": after, "freed": ok}

    async def _comfy_auto_free(self) -> None:
        c = await self.comfy_poll()
        # a model that shares the card without a VRAM limit needs ComfyUI's cached VRAM back, or its KV pool runs out:
        # free it after 1 idle min
        running = [profiles.get(p.slug) for p in self.running_gpu()]
        shared = any(profiles.shares_card(p) and not profiles.own_budget(p) for p in running)
        mins = 1 if shared else int(SETTINGS.get("comfyui_idle_free_min") or 0)
        if (not c or c["idle_s"] is None
                or (c.get("freed_at") and (c.get("last_active") or 0) <= c["freed_at"])):   # no job since the last free
            return
        if mins > 0 and c["idle_s"] >= mins * 60 and c["vram_mib"] > COMFY_BASE_MIB:
            why = f"idle for {mins} min"
        elif not (why := self._low_ram(c)):
            return
        try:
            await self.comfy_free(why)
        except (Busy, ValueError, httpx.HTTPError) as e:
            log.info("ComfyUI auto-free skipped: %s", e)

    def _low_ram(self, c: dict) -> str | None:
        """A reason to unload an idle ComfyUI early: the machine is short of RAM, and its cached models hold a lot of it.
        Whoever waits for that RAM (a video job that needs 20 GiB) may not have asked the manager for anything. Not
        for a ComfyUI that was just started for a job, nor one that has run none (it holds nothing)."""
        low = int(SETTINGS.get("comfyui_low_ram_mib") or 0)
        if not low or not c.get("last_active") or c["idle_s"] < SETTINGS["comfyui_low_ram_idle_s"] or self._comfy_held():
            return None
        free = system.memory()["available_mib"]
        return f"idle for {c['idle_s']} s and only {free / 1024:.1f} GiB of RAM available" if free < low else None

    async def _drain(self, proc, timeout: float = 120.0) -> None:
        """Let in-flight requests finish before the GPU leaves: a client mid-stream (an agent turn
        through the :8600 proxy) otherwise loses its engine under it and the turn fails."""
        deadline = time.time() + timeout
        while proc.active > 0 and time.time() < deadline:
            await asyncio.sleep(1)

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
        proc.phase = "process started"
        proc.ready.clear()
        proc.done.clear()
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
        if cur and cur.status == "stopping":
            await cur.done.wait()              # a stop in progress finishes first, else two engines share the port
        if cur and cur.status in ("starting", "running"):
            return cur
        argv, _, _ = engines.build(p)
        if p["gpu"]:
            async with self.gpu_lock:
                # several requests for a stopped model all reach here; the first one in starts it, the rest
                # must find that start (else each spawns its own engine on the same port and the last overwrites it)
                cur = self.procs.get(slug)
                if cur and cur.status == "stopping":
                    await cur.done.wait()
                if cur and cur.status in ("starting", "running"):
                    return cur
                await self.claim_gpu(slug)
                self.requester = None          # the request that needed the card has it; later restarts must not inherit it
                proc = Proc(p, argv)
                self.procs[slug] = proc
                self._spawn(p, proc)
        else:
            proc = Proc(p, argv)
            self.procs[slug] = proc
            self._spawn(p, proc)
        self.note(f"started {slug} on port {p['port']}")
        write_json(LAST_FILE, {"slug": slug, "t": time.time()})
        return proc

    async def _watch_health(self, proc: Proc, path: str) -> None:
        """Ready means checked, not just "the port answers": the health reply must not say it is still loading,
        then a one-token request must come back. Same for every engine."""
        popen = proc.popen                     # a crash restart spawns a new process with its own watcher
        alive = lambda: proc.popen is popen and popen.poll() is None and not proc.stopping
        deadline = time.time() + SETTINGS["health_timeout_s"]
        base = f"http://127.0.0.1:{proc.port}"
        last = "health"
        async with httpx.AsyncClient() as c:
            while time.time() < deadline and alive():
                st, detail = await ready.health(c, base, path)
                if st == ready.OK:
                    proc.phase = "checking: test request"
                    st, detail = await ready.probe(c, base, proc.slug, deadline - time.time())
                if not alive():
                    return
                if st == ready.FAILED:
                    proc.status, proc.error, proc.phase = "failed", detail, ""
                    proc.ready.set()
                    self.note(f"{proc.slug} failed to start: {detail}")
                    return
                if st == ready.OK:
                    proc.status, proc.ready_at, proc.phase = "running", time.time(), ""
                    proc.last_used = proc.ready_at      # idle time counts from when it is ready
                    proc.ready.set()
                    self.note(f"{proc.slug} is ready ({proc.ready_at - proc.started_at:.0f} s; checked: {detail})")
                    return
                proc.phase = last = detail
                await asyncio.sleep(2)
        if alive():
            proc.status, proc.error, proc.phase = "failed", f"not ready after {SETTINGS['health_timeout_s']} s (last: {last})", ""
            proc.ready.set()
            self.note(f"{proc.slug} failed: {proc.error}")

    async def stop(self, slug: str, reason: str = "stop requested") -> None:
        """Stopped means checked: every process of the engine is gone and its port is closed."""
        proc = self.procs.get(slug)
        if not proc or not proc.popen:
            return
        if proc.status == "stopping":
            await proc.done.wait()
            return
        if proc.status == "stopped" and proc.popen.poll() is not None:
            return
        proc.status = "stopping"
        proc.stop_reason = reason
        proc.done.clear()
        try:
            if proc.active:
                proc.phase = f"waiting for {proc.active} request(s) to finish"
            await self._drain(proc)
            proc.stopping = True
            proc.phase = "stopping the process"
            pgid = proc.popen.pid
            if proc.popen.poll() is None:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                for _ in range(60):
                    if proc.popen.poll() is not None:
                        break
                    await asyncio.sleep(0.5)
            proc.phase = "checking: processes gone, port closed"
            left, port_open = [], False
            for i in range(40):
                left = ready.group_pids(pgid)
                port_open = await ready.port_open(proc.port)
                if not left and not port_open and proc.popen.poll() is not None:
                    break
                if i in (0, 20):               # SIGTERM was not enough (or a child outlived the leader)
                    try:
                        os.killpg(pgid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                await asyncio.sleep(0.5)
            self._save_running()
            if left or port_open:
                proc.status = "failed"
                proc.error = "stop not confirmed: " + (f"pids {left} still running" if left else f"port {proc.port} still open")
                self.note(f"{slug}: {proc.error}")
            else:
                proc.status = "stopped"
                self.note(f"stopped {slug} ({reason}; checked: processes gone, port closed)")
        finally:
            proc.phase = ""
            proc.ready.set()
            proc.done.set()

    # ---------- systemd units: ComfyUI and the older LLM services ----------
    async def _unit_check(self, unit: str, kind: str, full: bool, timeout: float = 30) -> tuple[str, str]:
        """ComfyUI: its API answers. An LLM unit: the port it listens on answers health without "loading", and on a
        start (full) a one-token request comes back."""
        async with httpx.AsyncClient() as c:
            if kind == "comfyui":
                try:
                    r = await c.get(SETTINGS["comfyui_url"] + "/system_stats", timeout=3)
                    if r.status_code == 200:
                        return ready.OK, "ComfyUI API answers"
                except httpx.HTTPError:
                    pass
                return ready.WAIT, "waiting for ComfyUI to answer"
            svc = next((s for s in SETTINGS["system_services"] if s["unit"] == unit), {})
            ports = [svc["port"]] if svc.get("port") else ready.listening_ports(await system.unit_pids(unit))
            if not ports:
                return ready.WAIT, "waiting for the server to listen"
            st, detail = ready.WAIT, "waiting for the port to answer"
            for port in ports:                 # a server may open more than one port; the API one answers /v1/models
                base = f"http://127.0.0.1:{port}"
                st, detail = await ready.health(c, base, "/v1/models")
                if st != ready.OK:
                    continue
                if not full:
                    return st, detail
                return await ready.probe(c, base, await ready.first_model(c, base), timeout)
            return st, detail

    async def unit_status(self, unit: str, kind: str) -> dict:
        us = await system.unit_state(unit)
        u = self.units.get(unit, {})
        action, err, detail = u.get("action"), u.get("error", ""), u.get("detail", "")
        if action in ("starting", "stopping"):
            st = action
        elif us in ACTIVE:
            res, detail = await self._unit_check(unit, kind, full=False)
            st = "running" if res == ready.OK else "failed" if res == ready.FAILED or err else "starting"
        elif us == "failed":
            st, detail = "failed", "the service failed; see its logs"
        else:
            st, detail = "stopped", ""
        return {"unit": unit, "status": st, "unit_state": us, "detail": detail, "error": err}

    async def unit_start(self, unit: str, kind: str, wait: bool = False) -> bool:
        """systemctl start, then a background check marks it running once it really serves.
        With wait, returns only then (False if it failed or timed out)."""
        u = self.units.setdefault(unit, {})
        if u.get("action") == "starting":
            return await asyncio.shield(u["task"]) if wait else True
        u.update(action="starting", error="", detail="systemctl start")
        rc, out = await system.systemctl("start", unit)
        self.note(f"systemctl start {unit}" + ("" if rc == 0 else f" failed: {out}"))
        if rc != 0:
            u.update(action=None, error=out)
            return False
        u["task"] = asyncio.create_task(self._unit_wait_ready(unit, kind))
        return await asyncio.shield(u["task"]) if wait else True

    async def _unit_wait_ready(self, unit: str, kind: str) -> bool:
        u = self.units[unit]
        t0 = time.time()
        timeout = SETTINGS["comfyui_start_timeout_s"] if kind == "comfyui" else SETTINGS["health_timeout_s"]
        while time.time() - t0 < timeout:
            if u.get("action") != "starting":      # stopped meanwhile
                return False
            us = await system.unit_state(unit)
            if us in ("failed", "inactive"):
                u.update(action=None, error=f"the service is {us} after start; see its logs")
                self.note(f"{unit} did not start: {u['error']}")
                return False
            if us == "active":
                res, detail = await self._unit_check(unit, kind, full=True, timeout=timeout - (time.time() - t0))
                if u.get("action") != "starting":
                    return False
                if res == ready.OK:
                    u.update(action=None, detail="")
                    self.note(f"{unit} is running ({time.time() - t0:.0f} s; checked: {detail})")
                    return True
                if res == ready.FAILED:
                    u.update(action=None, error=detail)
                    self.note(f"{unit} failed: {detail}")
                    return False
                u["detail"] = detail
            else:
                u["detail"] = f"systemd: {us}"
            await asyncio.sleep(2)
        u.update(action=None, error=f"not ready after {timeout} s (last: {u.get('detail', '')})")
        self.note(f"{unit} failed: {u['error']}")
        return False

    async def unit_stop(self, unit: str, reason: str) -> bool:
        """systemctl stop, then check: unit inactive, its processes gone, the ports they listened on closed."""
        u = self.units.setdefault(unit, {})
        if u.get("action") == "stopping":
            while u.get("action") == "stopping":
                await asyncio.sleep(1)
            return not u.get("error")
        pids = await system.unit_pids(unit)
        ports = ready.listening_ports(pids)
        u.update(action="stopping", error="", detail="systemctl stop")
        try:
            rc, out = await system.systemctl("stop", unit)
            self.note(f"systemctl stop {unit} ({reason})" + ("" if rc == 0 else f" failed: {out}"))
            if rc != 0:
                u["error"] = out
                return False
            u["detail"] = "checking: service inactive, processes gone, port closed"
            deadline = time.monotonic() + 60
            while True:
                us = await system.unit_state(unit)
                left = [p for p in pids if ready.pid_alive(p)]
                still = [p for p in ports if await ready.port_open(p)]
                if us not in ACTIVE and not left and not still:
                    break
                if time.monotonic() > deadline:
                    u["error"] = f"stop not confirmed: unit {us}, pids {left}, open ports {still}"
                    self.note(f"{unit}: {u['error']}")
                    return False
                await asyncio.sleep(1)
            self.note(f"{unit} stopped (checked: service inactive, processes gone, port closed)")
            return True
        finally:
            u.update(action=None, detail="")

    async def ensure(self, slug: str, gone=None) -> Proc:
        """For the API: start the model if needed and wait until it answers. ComfyUI's jobs and a ComfyUI that is
        next in line are waited out (comfyui_wait_s), also when the model is loaded; a render for render_wait_s.
        `gone()` (optional) says nobody wants the answer any more: then nothing is loaded."""
        t0 = time.time()
        while True:
            if gone and gone():
                raise Gone(f"nobody is waiting for {slug} any more")
            cur = self.procs.get(slug)
            try:
                p = profiles.get(slug)
                if p and p["gpu"] and not profiles.shares_card(p) and (why := self.comfy_next()):
                    raise ComfyBusy(why)
                if cur and cur.status == "running":
                    return cur
                if cur and cur.status == "starting":
                    break
                await self.start(slug)
                break
            except Busy as e:
                limit = SETTINGS.get("comfyui_wait_s", 3600) if isinstance(e, ComfyBusy) else SETTINGS["render_wait_s"]
                if time.time() - t0 > limit:
                    raise
                await asyncio.sleep(WAIT_POLL_S)
        proc = self.procs[slug]
        proc.waiters += 1
        try:
            await asyncio.wait_for(proc.ready.wait(), timeout=SETTINGS["health_timeout_s"])
        finally:
            proc.waiters -= 1
        if proc.status in ("stopping", "stopped") and proc.stop_reason:
            # stopped while loading, by someone with the right to the card (ComfyUI, a yield, the page): not a fault
            raise Busy(f"{slug} was stopped while loading ({proc.stop_reason})")
        if proc.status != "running":
            raise RuntimeError(f"{slug} failed to start: {proc.error or proc.status}")
        return proc

    # ---------- background ----------
    async def loop(self) -> None:
        tick = 0
        while True:
            await asyncio.sleep(2)
            tick += 1
            if self._comfy_held():                  # watch for its first job, which may be short and leave no history
                try:
                    await self.comfy_busy()
                except Exception:                   # noqa: BLE001 - never stop the supervisor loop
                    log.exception("ComfyUI queue check failed")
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
                            proc.ready.set()        # requests waiting for it to load hear of it now
                    else:
                        proc.status, proc.error = "failed", f"exited with code {code} after {proc.restarts} restarts"
                        proc.ready.set()
                        self.note(f"{proc.slug} failed: {proc.error}")
            if tick % 5 == 0:                       # ComfyUI idle VRAM, every 10 s
                try:
                    await self._comfy_auto_free()
                except Exception:                   # noqa: BLE001 - never stop the supervisor loop
                    log.exception("ComfyUI idle check failed")
            if tick % 15 == 0:                      # idle auto-stop, every 30 s
                for proc in list(self.procs.values()):
                    p = profiles.get(proc.slug) or {}
                    idle = int(p.get("idle_minutes") or 0)
                    if (idle > 0 and proc.status == "running" and proc.active == 0
                            and time.time() - proc.last_used > idle * 60):
                        await self.stop(proc.slug, reason=f"idle for {idle} min")


WAIT_POLL_S = 2.0          # how often a request waiting for the card looks again
COMFY_BASE_MIB = 1024      # VRAM a ComfyUI with nothing loaded still holds (CUDA context); below this there is nothing to free


async def _comfy_api() -> tuple[dict | None, float | None]:
    """ComfyUI's queue and the end time of its newest job (epoch s), or (None, None) if its API does not answer."""
    base = SETTINGS["comfyui_url"].rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            q = (await c.get(base + "/queue")).json()
            try:
                h = (await c.get(base + "/history", params={"max_items": 1})).json()
            except (httpx.HTTPError, ValueError):
                h = {}
    except (httpx.HTTPError, ValueError):
        return None, None
    stamps = [m[1].get("timestamp") for v in h.values() for m in (v.get("status") or {}).get("messages") or []
              if isinstance(m, list) and len(m) > 1 and isinstance(m[1], dict) and m[1].get("timestamp")]
    return q, (max(stamps) / 1000 if stamps else None)


def _queue_text(q: dict | None) -> str | None:
    if not q:
        return None
    running, pending = len(q.get("queue_running") or []), len(q.get("queue_pending") or [])
    return f"ComfyUI is generating ({running} running, {pending} queued)" if running or pending else None


SUP = Supervisor()
