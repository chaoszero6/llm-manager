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


def _cmd(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace")[:200]
    except OSError:
        return ""


def film_render() -> bool:
    """A film render holds an flock on its script; look it up in /proc/locks without taking it."""
    wanted = set()
    for path in SETTINGS["render_lock_files"]:
        try:
            st = os.stat(path)
            wanted.add(f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}")
        except OSError:
            continue
    if not wanted:
        return False
    try:
        with open("/proc/locks") as f:
            for line in f:
                p = line.split()
                if len(p) >= 6 and p[1] == "FLOCK" and p[5] in wanted:
                    return True
    except OSError:
        pass
    return False


def affiliate_render() -> bool:
    rx = re.compile(SETTINGS["render_process_regex"])
    for pid in os.listdir("/proc"):
        if pid.isdigit() and rx.search(_cmd(int(pid))):
            return True
    return False


def render_busy() -> str | None:
    if film_render():
        return "a film render is using the GPU"
    if affiliate_render():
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
