"""Profiles: /etc/llm-manager/profiles/<slug>.json. A profile = model files + engine + options + port + names."""
import json
import os
import re

from . import engines, library
from .config import PROFILES_DIR, SETTINGS, write_json

SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")


def _path(slug: str):
    return PROFILES_DIR / f"{slug}.json"


def all() -> list[dict]:
    out = []
    for f in sorted(PROFILES_DIR.glob("*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except (OSError, json.JSONDecodeError):
            continue
    return out


CURRENT = "current"   # model name meaning "whichever model is loaded"
SMART = "smart-llm"   # model name meaning "let the router pick the model" (app/router.py)


def is_smart(name: str) -> bool:
    """"smart-llm", also written "smart llm", "Smart LLM" or "smart_llm"."""
    return re.sub(r"[\s_-]+", "-", (name or "").strip().lower()) == SMART


def shares_card(p: dict | None) -> bool:
    """Runs beside ComfyUI instead of taking turns with it: a coexist profile, unless strict turns are on."""
    return bool((p or {}).get("coexist")) and not SETTINGS.get("gpu_strict_turns", True)


def own_budget(p: dict | None) -> bool:
    """Shares the card and keeps to a VRAM limit of its own: what ComfyUI holds or does makes no difference to it."""
    return shares_card(p) and engines.vram_limit_mib(p) > 0


def get(slug: str) -> dict | None:
    f = _path(slug)
    return json.loads(f.read_text()) if f.exists() else None


def by_model_name(name: str) -> dict | None:
    """Agents name a model by slug or by one of the profile's aliases."""
    name = (name or "").strip()
    for p in all():
        if name == p["slug"] or name in p.get("aliases", []):
            return p
    return None


def _free_port(exclude: str | None = None) -> int:
    used = {p["port"] for p in all() if p["slug"] != exclude}
    port = SETTINGS["first_engine_port"]
    while port in used:
        port += 1
    return port


def missing_files(p: dict) -> list[str]:
    out = []
    for k in ("weights", "mmproj", "draft"):
        v = p.get(k)
        if v and not os.path.exists(v):
            out.append(v)
    return out


def validate(p: dict, existing_slug: str | None = None) -> dict:
    slug = (p.get("slug") or "").strip().lower()
    if not SLUG.match(slug):
        raise ValueError("name must be lower-case letters, digits, '.', '_' or '-'")
    if existing_slug is None and _path(slug).exists():
        raise ValueError(f"a profile called {slug} already exists")
    eng = engines.load()
    if p.get("engine") not in eng:
        raise ValueError("choose an engine")
    for k in ("weights", "mmproj", "draft"):
        v = p.get(k) or None
        p[k] = v
        if v and not library.allowed_path(v):
            raise ValueError(f"{k}: {v} is not inside the model library")
    if not p["weights"]:
        raise ValueError("choose a weights file")
    wl = p["weights"].lower()
    fmt = "basalt" if wl.endswith(".basalt") else "safetensors" if wl.endswith(".safetensors") else "gguf"
    if fmt not in eng[p["engine"]]["formats"]:
        raise ValueError(f"{eng[p['engine']]['label']} cannot run a .{fmt} file")
    aliases = [a.strip() for a in (p.get("aliases") or []) if a.strip()]
    if CURRENT in ({slug} | set(aliases)):
        raise ValueError(f'"{CURRENT}" is reserved: agents use it for whichever model is loaded')
    if any(is_smart(n) for n in {slug} | set(aliases)):
        raise ValueError(f'"{SMART}" is reserved: it lets the router pick the model')
    for other in all():
        if other["slug"] == (existing_slug or slug):
            continue
        clash = ({slug} | set(aliases)) & ({other["slug"]} | set(other.get("aliases", [])))
        if clash:
            raise ValueError(f"name {', '.join(clash)} is already used by {other['slug']}")
    env = p.get("env") or {}
    if isinstance(env, str):
        env = dict(line.split("=", 1) for line in env.splitlines() if "=" in line)
    port = p.get("port")
    if not port:
        port = (get(existing_slug) or {}).get("port") if existing_slug else None
    clean = {
        "slug": slug,
        "name": (p.get("name") or slug).strip(),
        "engine": p["engine"],
        "model": p.get("model") or "",
        "weights": p["weights"], "mmproj": p["mmproj"], "draft": p["draft"],
        "gpu": bool(p.get("gpu", True)),
        "coexist": bool(p.get("coexist", False)),
        "port": int(port or _free_port(existing_slug)),
        "aliases": aliases,
        "idle_minutes": int(p.get("idle_minutes") if p.get("idle_minutes") not in (None, "") else (30 if p.get("gpu", True) else 0)),
        "options": p.get("options") or {},
        "extra_args": p.get("extra_args") or "",
        "env": {k.strip(): v.strip() for k, v in env.items() if k.strip()},
    }
    engines.build(clean)          # raises ValueError if it cannot form a command line
    return clean


def save(p: dict) -> None:
    write_json(_path(p["slug"]), p)


def delete(slug: str) -> None:
    f = _path(slug)
    if f.exists():
        f.unlink()
