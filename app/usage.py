"""Counts of cloud requests (time, tier, provider, model; never any text) and what Claude last said about the plan's
limits. Kept in /var/lib/llm-manager/router_usage.json, so a restart doesn't reset a cap."""
import json
import time

from .config import VAR, write_json

FILE = VAR / "router_usage.json"
WINDOW_S = 5 * 3600
_d: dict | None = None


def _load() -> dict:
    global _d
    if _d is None:
        try:
            _d = json.loads(FILE.read_text())
        except (OSError, ValueError):
            _d = {}
        if not isinstance(_d, dict):
            _d = {}
        _d.setdefault("calls", [])
        _d.setdefault("limits", {})
        _d.setdefault("rest_until", 0)
    return _d


def _save() -> None:
    d = _load()
    d["calls"] = [c for c in d["calls"] if c["t"] > time.time() - WINDOW_S]
    write_json(FILE, d)


def record(provider: str, kind: str, model: str, tier: str = "") -> None:
    _load()["calls"].append({"t": time.time(), "provider": provider, "kind": kind, "model": model, "tier": tier})
    _save()


def count(**match) -> int:
    """Requests in the last 5 hours whose fields match, e.g. count(kind="claude-code") or count(tier="creative")."""
    since = time.time() - WINDOW_S
    return sum(c["t"] > since and all(c.get(k) == v for k, v in match.items()) for c in _load()["calls"])


def by_model() -> dict[str, int]:
    out: dict[str, int] = {}
    since = time.time() - WINDOW_S
    for c in _load()["calls"]:
        if c["t"] > since:
            out[c["model"]] = out.get(c["model"], 0) + 1
    return out


# ---------- the Claude plan ----------
def set_limits(info: dict) -> None:
    """From Claude Code's rate_limit_event: how full the 5-hour and weekly windows are, and when they reset."""
    d, now = _load(), time.time()
    for name, w in (info.get("unifiedWindows") or {}).items():
        if isinstance(w, dict) and isinstance(w.get("utilization"), (int, float)):
            d["limits"][name] = {"used": float(w["utilization"]), "resets_at": w.get("resetsAt") or 0, "t": now}
    if info.get("status") == "rejected":
        rest(info.get("resetsAt"))
    else:
        _save()


def rest(until: float | None = None) -> None:
    """The plan's limit is reached: leave Claude alone until it resets (30 minutes if it did not say when)."""
    now = time.time()
    _load()["rest_until"] = float(until) if until and until > now else now + 1800
    _save()


def resting() -> float:
    """The time Claude can be asked again, or 0 when it can be asked now."""
    t = _load()["rest_until"]
    return t if t > time.time() else 0


def used(window: str) -> float | None:
    """How full a plan window was when Claude last answered (0..1); 0 once it has reset, None if never heard."""
    w = _load()["limits"].get(window)
    if not w:
        return None
    return 0.0 if w["resets_at"] and w["resets_at"] < time.time() else w["used"]


def view() -> dict:
    return {"by_model": by_model(), "claude_5h": count(kind="claude-code"), "resting_until": resting() or None,
            "limits": {k: {**v, "used": used(k)} for k, v in _load()["limits"].items()}}
