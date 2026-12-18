"""Host helpers: GPU readings, render checks, systemctl (ComfyUI and the older LLM units), RAM and disks."""
import asyncio
import os
import re
import shutil

from .config import SETTINGS


async def run(*args: str, timeout: float = 60) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        return 124, f"{' '.join(args)} timed out"
    return proc.returncode, out.decode(errors="replace").strip()


UNIT = re.compile(r"^[A-Za-z0-9@_.:\-]+\.service$")


async def unit_state(unit: str) -> str:
    if not UNIT.match(unit):
        return "invalid"
    _, out = await run("systemctl", "is-active", unit, timeout=15)
    return (out.splitlines() or ["unknown"])[-1].strip()


async def unit_exists(unit: str) -> bool:
    _, out = await run("systemctl", "list-unit-files", "--no-legend", unit, timeout=15)
    return bool(out.strip())


async def unit_pids(unit: str) -> list[int]:
    """Every process in the unit's cgroup (cgroup v2)."""
    if not UNIT.match(unit):
        return []
    _, cg = await run("systemctl", "show", "-p", "ControlGroup", "--value", unit, timeout=15)
    cg = cg.strip()
    if not cg:
        return []
    pids = []
    for root, _, files in os.walk("/sys/fs/cgroup" + cg):
        if "cgroup.procs" in files:
            try:
                with open(os.path.join(root, "cgroup.procs")) as f:
                    pids += [int(x) for x in f.read().split()]
            except (OSError, ValueError):
                continue
    return pids


async def systemctl(verb: str, unit: str) -> tuple[int, str]:
    if verb not in ("start", "stop", "restart") or not UNIT.match(unit):
        return 2, "refused"
    return await run("systemctl", verb, unit, timeout=180)


async def journal(unit: str, lines: int = 200) -> str:
    if not UNIT.match(unit):
        return ""
    _, out = await run("journalctl", "-u", unit, "-n", str(int(lines)), "--no-pager", "-o", "short-iso", timeout=30)
    return out


async def gpu() -> dict | None:
    rc, out = await run("nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                        "--format=csv,noheader,nounits", timeout=15)
    if rc != 0 or not out:
        return None
    f = [x.strip() for x in out.splitlines()[0].split(",")]
    info = {"name": f[0], "used_mib": int(float(f[1])), "total_mib": int(float(f[2])), "util": int(float(f[3])),
            "temp_c": int(float(f[4])), "power_w": float(f[5]) if f[5] not in ("[N/A]", "") else None, "procs": []}
    rc, out = await run("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", timeout=15)
    if rc == 0:
        for line in out.splitlines():
            try:
                pid, mem = [x.strip() for x in line.split(",")]
                info["procs"].append({"pid": int(pid), "mib": int(float(mem)), "cmd": _cmd(int(pid))})
            except ValueError:
                continue
    return info


async def gpu_sample() -> dict | None:
    """One cheap nvidia-smi call for the monitor's history (no per-process listing)."""
    rc, out = await run("nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                        "--format=csv,noheader,nounits", timeout=10)
    if rc != 0 or not out:
        return None
    f = [x.strip() for x in out.splitlines()[0].split(",")]

    def num(v: str) -> float | None:
        try:
            return float(v)
        except ValueError:
            return None
    return {"util": num(f[0]), "vram_gib": round(num(f[1]) / 1024, 2) if num(f[1]) is not None else None,
            "vram_total_gib": round(num(f[2]) / 1024, 1) if num(f[2]) is not None else None,
            "power_w": num(f[3]), "temp_c": num(f[4])}


def _cmd(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")[:200]
    except OSError:
        return ""


def _key(st: os.stat_result) -> str:
    """A file as /proc/locks names it: major:minor:inode."""
    return f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"


def _held(paths: list[str]) -> dict[str, str]:
    """The files among these that are held by an flock right now, as {lock key: path}. Read from /proc/locks
    without taking the lock. (The pid there is whoever called flock, often an flock(1) that has exited, so it
    does not say who holds it; see _opened_by for that.)"""
    wanted = {}
    for path in paths:
        try:
            wanted[_key(os.stat(path))] = path
        except OSError:
            continue
    if not wanted:
        return {}
    held = {}
    try:
        with open("/proc/locks") as f:
            for line in f:
                p = line.split()
                if len(p) >= 6 and p[1] == "FLOCK" and p[5] in wanted:
                    held[p[5]] = wanted[p[5]]
    except OSError:
        pass
    return held


def _locked(paths: list[str]) -> bool:
    return bool(_held(paths))


def film_render() -> bool:
    """A film render holds an flock on its script; look it up in /proc/locks without taking it."""
    return _locked(SETTINGS["render_lock_files"])


def media_hold() -> bool:
    """A media pipeline (Kin's photo/video jobs) holds an flock while it owns the GPU. The card is
    reserved — LLM loads wait — but ComfyUI may still start: starting it is the media itself."""
    return _locked(SETTINGS.get("media_hold_files") or [])


def _affiliate_pids() -> list[int]:
    rx = re.compile(SETTINGS["render_process_regex"])
    return [int(pid) for pid in os.listdir("/proc") if pid.isdigit() and rx.search(_cmd(int(pid)))]


def affiliate_render() -> bool:
    return bool(_affiliate_pids())


def render_busy(caller: int | None = None) -> str | None:
    """What keeps a GPU model from loading. A render asking for the model itself is not one of them: the
    affiliate render calls the model between its own ComfyUI stages, and refusing it because of its own
    process makes that hand-over wait until render_wait_s runs out."""
    if film_render():
        return "a film render is using the GPU"
    if media_hold():
        return "a media job is using the GPU"
    aff = _affiliate_pids()
    if aff and not set(aff) & set(ancestry(caller)):
        return "an affiliate video render is using the GPU"
    return None


# ---------- who is asking: a render may start ComfyUI for itself ----------
def peer_pid(host: str | None, port: int | None) -> int | None:
    """The local process at the other end of a TCP connection to this server (found through its socket's inode);
    None for a remote client or when it cannot be found."""
    if not host or not port or host not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
        return None
    me = SETTINGS["port"]
    inode = None
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                next(f)
                for line in f:
                    p = line.split()
                    if int(p[1].rsplit(":", 1)[1], 16) == port and int(p[2].rsplit(":", 1)[1], 16) == me:
                        inode = p[9]
                        break
        except (OSError, ValueError, IndexError, StopIteration):
            continue
        if inode:
            break
    if not inode or inode == "0":
        return None
    target = f"socket:[{inode}]"
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    return int(pid)
        except OSError:
            continue
    return None


def ancestry(pid: int | None) -> list[int]:
    """pid and its parents, up to (not including) init."""
    out = []
    while pid and pid > 1 and pid not in out:
        out.append(pid)
        try:
            with open(f"/proc/{pid}/stat") as f:
                pid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def _opened_by(pids: list[int], keys: set[str]) -> set[str]:
    """Which of these lock keys one of the processes has open. The shell that took an flock keeps the file
    open on a descriptor (and its children inherit it), so the holder of a lock is among those that have it open."""
    found = set()
    for pid in pids:
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                k = _key(os.stat(f"/proc/{pid}/fd/{fd}"))
            except OSError:
                continue
            if k in keys:
                found.add(k)
    return found


def comfy_block(caller: int | None = None) -> str | None:
    """What stops ComfyUI from starting: a render that is not the caller. Never Kin's media hold, which is what
    makes room for ComfyUI in the first place, and never the caller's own render lock: a film or affiliate render
    asking for ComfyUI is starting it for itself (caller is the pid at the other end of the request)."""
    film = _held(SETTINGS["render_lock_files"])
    aff = _affiliate_pids()
    if not film and not aff:
        return None
    mine = ancestry(caller)
    if set(film) - _opened_by(mine, set(film)):
        return "a film render is using the GPU"
    if aff and not set(aff) & set(mine):     # its subshells match too: one of them being ours is enough
        return "an affiliate video render is using the GPU"
    return None


def memory() -> dict:
    m = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0]) // 1024
    return {"total_mib": m.get("MemTotal", 0), "available_mib": m.get("MemAvailable", 0)}


def disks() -> list[dict]:
    out = []
    for path in ("/", "/mnt/ChaosWares1"):
        try:
            u = shutil.disk_usage(path)
            out.append({"path": path, "total_gb": round(u.total / 1e9), "free_gb": round(u.free / 1e9)})
        except OSError:
            continue
    return out
