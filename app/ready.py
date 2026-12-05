"""Readiness checks, the same for every engine and service: a server counts as started only once it really serves,
not when its process runs or its port opens. Engines differ: llama.cpp answers /health with 503 while it loads;
basalt answers /health and /v1/models with 200 while it loads and says so in the body."""
import asyncio
import os

import httpx

PROBE = {"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1, "stream": False}
WAIT, OK, FAILED = "wait", "ok", "failed"


def health_state(r: httpx.Response) -> tuple[str, str]:
    """(ok | wait | failed, short detail) from a health reply."""
    if r.status_code != 200:
        return WAIT, f"loading (health answered HTTP {r.status_code})"
    try:
        j = r.json()
    except ValueError:
        return OK, "health ok"
    if not isinstance(j, dict):
        return OK, "health ok"
    if (j.get("loading") is True or j.get("loaded") is False
            or str(j.get("status", "")).lower() in ("loading", "starting")):
        return WAIT, "loading weights" + percent(j)
    for m in j.get("data") or []:
        st = m.get("status") if isinstance(m, dict) else None
        v = st.get("value") if isinstance(st, dict) else None
        if v in ("loading", "starting"):
            return WAIT, f"model {v}"
        if v == "failed":
            return FAILED, "model failed to load: " + str(st.get("error") or "no reason given")
    return OK, "health ok"


def percent(j: dict) -> str:
    p = j.get("percent")
    return f" {p:.0f}%" if isinstance(p, (int, float)) else ""


async def health(c: httpx.AsyncClient, base: str, path: str) -> tuple[str, str]:
    try:
        st, detail = health_state(await c.get(base + path, timeout=5))
    except httpx.HTTPError:
        return WAIT, "waiting for the port to answer"
    if st == WAIT and path != "/health" and "%" not in detail:
        try:                                    # basalt reports its load percent on /health only
            r = await c.get(base + "/health", timeout=3)
            detail += percent(r.json()) if r.status_code == 200 else ""
        except (httpx.HTTPError, ValueError, AttributeError):
            pass
    return st, detail


async def probe(c: httpx.AsyncClient, base: str, model: str | None, timeout: float) -> tuple[str, str]:
    """A one-token request: the final check that the model answers. Servers that hold requests while they load
    (basalt) simply answer once loaded."""
    body = {**PROBE, **({"model": model} if model else {})}
    try:
        r = await c.post(base + "/v1/chat/completions", json=body, timeout=max(5.0, timeout))
    except httpx.HTTPError as e:
        return WAIT, f"test request failed ({type(e).__name__}), retrying"
    if r.status_code == 200:
        return OK, "test request answered"
    if 400 <= r.status_code < 500 and r.status_code not in (408, 409, 425, 429):
        # it is up and answering, it just refuses this body (another API key or request rule)
        return OK, f"answers requests (test request refused with HTTP {r.status_code})"
    return WAIT, f"test request answered HTTP {r.status_code}, retrying"


async def first_model(c: httpx.AsyncClient, base: str) -> str | None:
    try:
        data = (await c.get(base + "/v1/models", timeout=5)).json().get("data") or []
        return data[0].get("id") if data else None
    except (httpx.HTTPError, ValueError, AttributeError, IndexError):
        return None


# ---------- processes and ports ----------
def pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def group_pids(pgid: int) -> list[int]:
    """Live processes in a process group (an engine and everything it spawned)."""
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                rest = f.read().rsplit(")", 1)[1].split()
            if rest[0] != "Z" and int(rest[2]) == pgid:
                out.append(int(d))
        except (OSError, IndexError, ValueError):
            continue
    return out


def listening_ports(pids: list[int]) -> list[int]:
    """TCP ports these processes listen on (from /proc, no external tools)."""
    inodes = set()
    for pid in pids:
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                link = os.readlink(f"/proc/{pid}/fd/{fd}")
                if link.startswith("socket:["):
                    inodes.add(link[8:-1])
        except OSError:
            continue
    ports = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(table) as f:
                next(f)
                for line in f:
                    p = line.split()
                    if p[3] == "0A" and p[9] in inodes:          # 0A = LISTEN
                        ports.add(int(p[1].rsplit(":", 1)[1], 16))
        except (OSError, IndexError, ValueError):
            continue
    return sorted(ports)


async def port_open(port: int) -> bool:
    try:
        _, w = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=1)
        w.close()
        return True
    except (OSError, asyncio.TimeoutError):
        return False
