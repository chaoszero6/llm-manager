"""The router behind the model name "smart-llm": it picks the model for a request by what is asked, so the Claude plan
goes to the work that needs it. A request that names any other model never comes here.

Stored in /etc/llm-manager/router.json and edited on the page. Each request gets a tier (TIERS); the tier's route names
a provider and model: "local" and a profile, or a cloud provider and one of its models. How the tier is found:
1. the caller says so: header `x-llm-route: <tier>`;
2. the loaded local model sorts it, if it is idle (classifier "local"). Nothing is loaded for this and no cloud is asked;
3. else the keyword, length and tools rules.
Within an hour a conversation moves up to a higher tier when it needs one, but not back down: the answers keep one voice.

A route that can't serve (off, over its cap, Claude resting, or a request with tools) passes the request down:
Opus -> Sonnet -> Haiku -> the route's local backup, which waits for its turn on the GPU like any other request. When the
Claude plan's limit is reached, the backup answers at once, without asking the lower Claude models."""
import hashlib
import json
import logging
import re
import time

import httpx

from . import claude_cli, cloud, profiles, usage
from .config import ETC, write_json

log = logging.getLogger("router")
FILE = ETC / "router.json"
LOCAL = "local"
BACKUP = "qwen4-ou-basalt-1m"         # the local profile every route starts out with
HEADER = "x-llm-route"
KEEP_S = 3600
CLASSIFY_S = 8
CLASSIFIERS = ("local", "rules")

# in rising order: a conversation only moves to the right. "what" is shown on the page and to the classifier
TIERS = {
    "basic": "short answers, small talk, extraction, formatting, translation, simple rewriting or summaries",
    "creative-light": "short creative copy: captions, titles, slogans, post texts, a short image prompt",
    "medium": "multi-step work of moderate size: ordinary code, analysis, comparison, structured long text",
    "hard": "long or careful reasoning: hard maths, software design, difficult debugging, large code tasks",
    "creative": "creative writing of some length: a scene, dialogue, lyrics, a rewrite in a particular style",
    "creative-major": "major creative work: a story, a screenplay, film direction, plot, characters, a shot list",
}
OPUS, SONNET, HAIKU = claude_cli.MODELS
LADDER = (OPUS, SONNET, HAIKU)


def defaults() -> dict:
    def route(provider, model, effort="", cap=0, keywords=()):
        return {"enabled": True, "provider": provider, "model": model, "effort": effort, "cap_5h": cap, "backup": BACKUP,
                "keywords": list(keywords)}
    return {
        "enabled": False, "allow_claude": True, "classifier": "local",
        "claude_cap_5h": 30, "claude_max_5h_pct": 80, "claude_max_week_pct": 90,
        "tiers": {
            "basic": route(LOCAL, BACKUP),
            "creative-light": route("claude", HAIKU, "low", 0, ["caption", "tagline", "slogan", "hashtag", "catchy title",
                                                                 "ad copy", "image prompt", "blurb"]),
            "medium": route("claude", HAIKU, "medium", 0, ["analyse", "analyze", "compare", "write a script", "write code",
                                                           "implement", "write a function", "explain in detail", "plan for"]),
            "hard": route("claude", SONNET, "medium", 0, ["prove", "architecture", "refactor", "race condition", "root cause",
                                                          "optimise the algorithm", "optimize the algorithm", "step by step proof"]),
            "creative": route("claude", SONNET, "medium", 0, ["dialogue", "write a scene", "lyrics", "poem", "monologue",
                                                              "voiceover", "voice-over", "narration", "in the style of"]),
            "creative-major": route("claude", OPUS, "high", 10, ["screenplay", "short story", "write a story", "storyline",
                                                                 "storyboard", "shot list", "film direction", "director's",
                                                                 "plot twist", "plot outline", "character arc", "film treatment"]),
        },
    }


def load() -> dict:
    d = defaults()
    try:
        saved = json.loads(FILE.read_text())
    except (OSError, ValueError):
        return d
    for k, v in saved.items():
        if k in d and k != "tiers":
            d[k] = v
    for t, r in (saved.get("tiers") or {}).items():
        if t in d["tiers"] and isinstance(r, dict):
            d["tiers"][t].update({k: v for k, v in r.items() if k in d["tiers"][t]})
    return d


def _int(v, name: str, lo: int, hi: int) -> int:
    try:
        n = int(v or 0)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number")
    if not lo <= n <= hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return n


def update(new: dict) -> dict:
    """Validate and store settings from the page; what is left out stays as it is."""
    d = load()
    for k in ("enabled", "allow_claude"):
        if k in new:
            d[k] = bool(new[k])
    if new.get("classifier", d["classifier"]) not in CLASSIFIERS:
        raise ValueError(f"classifier must be one of {', '.join(CLASSIFIERS)}")
    d["classifier"] = new.get("classifier", d["classifier"])
    for k, label, hi in (("claude_cap_5h", "Claude requests per 5 hours", 100000), ("claude_max_5h_pct", "5-hour limit", 100),
                         ("claude_max_week_pct", "weekly limit", 100)):
        if k in new:
            d[k] = _int(new[k], label, 0, hi)
    known = {p["slug"] for p in cloud.load()["providers"]}
    for t, raw in (new.get("tiers") or {}).items():
        if t not in TIERS:
            raise ValueError(f"no tier called {t}")
        if not isinstance(raw, dict):
            raise ValueError(f"{t}: the route must be an object")
        r = d["tiers"][t]
        old, old_backup = (r["provider"], r["model"]), r["backup"]
        if "enabled" in raw:
            r["enabled"] = bool(raw["enabled"])
        r["provider"] = str(raw.get("provider", r["provider"])).strip()
        r["model"] = str(raw.get("model", r["model"])).strip()
        if not r["model"]:
            raise ValueError(f"{t}: choose a model")
        # checked only when it changes: a provider or profile removed later must not block saving the rest
        if (r["provider"], r["model"]) != old:
            if r["provider"] == LOCAL and not profiles.get(r["model"]):
                raise ValueError(f"{t}: there is no local profile called {r['model']}")
            if r["provider"] != LOCAL and r["provider"] not in known:
                raise ValueError(f"{t}: there is no provider called {r['provider']}")
        r["backup"] = str(raw.get("backup", old_backup) or "").strip()
        if r["backup"] != old_backup and not profiles.get(r["backup"]):
            raise ValueError(f"{t}: the local backup must be a local profile")
        r["effort"] = str(raw.get("effort", r["effort"]) or "")
        if r["effort"] and r["effort"] not in claude_cli.EFFORTS:
            raise ValueError(f"{t}: effort must be one of {', '.join(claude_cli.EFFORTS)}")
        if "cap_5h" in raw:
            r["cap_5h"] = _int(raw["cap_5h"], f"{t}: the cap", 0, 100000)
        if "keywords" in raw:
            kw = raw["keywords"]
            kw = kw.split(",") if isinstance(kw, str) else kw or []
            r["keywords"] = list(dict.fromkeys(str(k).strip().lower()[:60] for k in kw if str(k).strip()))[:100]
    write_json(FILE, d)
    return d


def reset() -> dict:
    d = {**defaults(), "enabled": load()["enabled"]}
    write_json(FILE, d)
    return d


def view() -> dict:
    d = load()
    return {**d, "what": TIERS, "efforts": claude_cli.EFFORTS, "claude_models": claude_cli.MODELS,
            "local_models": [p["slug"] for p in profiles.all()],
            "providers": [{"slug": p["slug"], "name": p["name"], "kind": p["kind"], "model": p["model"],
                           "ready": cloud.ready(p)} for p in cloud.load()["providers"]],
            "used": {t: usage.count(tier=t) for t in TIERS}, "claude": usage.view(),
            "claude_closed": claude_closed(d) or None}


# ---------- reading the request ----------
def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c if isinstance(c, str) else str(c.get("text") or "") for c in content if isinstance(c, (str, dict)))
    return ""


def digest(body: dict) -> dict:
    """What the router looks at: the system prompt, the first and the last user message, and the total size."""
    system, users, size = [_text(body.get("system"))], [], 0
    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        t = _text(m.get("content"))
        size += len(t)
        if m.get("role") in ("system", "developer"):
            system.append(t)
        elif m.get("role") == "user" and t.strip():
            users.append(t)
    if not users and isinstance(body.get("prompt"), str):
        users, size = [body["prompt"]], len(body["prompt"])
    return {"system": "\n".join(s for s in system if s), "first": users[0] if users else "",
            "last": users[-1] if users else "", "size": size, "tools": bool(body.get("tools") or body.get("functions"))}


def _has(text: str, words: list[str]) -> str | None:
    return next((w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I)), None)


def by_rules(q: dict, cfg: dict) -> tuple[str, str]:
    """(tier, why). The highest tier with a keyword in the last message wins; then length."""
    for t in reversed(TIERS):
        if w := _has(q["last"], cfg["tiers"][t]["keywords"]):
            return t, f'the word "{w}"'
    if len(q["last"]) > 6000:
        return "medium", "a long message"
    return "basic", "no rule matched"


def _short(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n * 2 // 3] + "\n[...]\n" + s[-n // 3:]


async def by_model(q: dict, sup, client: httpx.AsyncClient) -> str | None:
    """Ask the loaded local model for the tier, if it has nothing else to do. None when there is none, or no answer."""
    if sup.comfy_next():
        return None
    proc = next((p for p in sup.running_gpu() if p.status == "running" and not p.active), None)
    if not proc:
        return None
    lines = "\n".join(f"- {t}: {d}" for t, d in TIERS.items())
    body = {"model": proc.slug, "temperature": 0, "max_tokens": 24, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {"role": "system", "content": "You sort requests by the kind of work they need. Answer with one category name "
                 f"and nothing else. Do not carry out the request.\nCategories:\n{lines}\nIf unsure, take the simpler one."},
                {"role": "user", "content": f"<instructions_of_the_app>\n{_short(q['system'], 1200)}\n</instructions_of_the_app>\n"
                 f"<request>\n{_short(q['last'], 4000)}\n</request>\nCategory:"}]}
    proc.active += 1
    try:
        r = await client.post(f"http://127.0.0.1:{proc.port}/v1/chat/completions", json=body,
                              timeout=httpx.Timeout(CLASSIFY_S, connect=2))
        r.raise_for_status()
        text = ((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    except (httpx.HTTPError, ValueError, AttributeError, IndexError) as e:
        log.info("classifier %s gave no answer: %s", proc.slug, type(e).__name__)
        return None
    finally:
        proc.active -= 1
        proc.last_used = time.time()
    found = re.findall("|".join(sorted(TIERS, key=len, reverse=True)), text.lower().replace("_", "-"))
    return found[-1] if found else None


_kept: dict[str, tuple[str, float]] = {}


def _keep(q: dict, tier: str, why: str) -> tuple[str, str]:
    """A conversation (same system prompt and first message) doesn't move down within an hour."""
    now = time.time()
    for k in [k for k, (_, t) in _kept.items() if now - t > KEEP_S]:
        del _kept[k]
    key = hashlib.sha256((q["system"] + "\0" + q["first"]).encode(errors="replace")).hexdigest()
    old = _kept.get(key, (None, 0))[0]
    order = list(TIERS)
    if old and order.index(old) > order.index(tier):
        tier, why = old, "the conversation's tier so far"
    _kept[key] = (tier, now)
    return tier, why


async def pick(body: dict, hint: str, cfg: dict, sup, client, remember: bool = True) -> tuple[str, str]:
    """(tier, why) for a request."""
    hint = (hint or "").strip().lower()
    if hint in TIERS:
        return hint, "asked for by the caller"
    q = digest(body)
    tier, why = None, ""
    if cfg["classifier"] == "local" and not q["tools"]:
        if tier := await by_model(q, sup, client):
            why = "sorted by the local model"
    if not tier:
        tier, why = by_rules(q, cfg)
    return _keep(q, tier, why) if remember else (tier, why)


# ---------- from tier to model ----------
def claude_closed(cfg: dict) -> str:
    """Why the router may not use the Claude plan now, or ""."""
    if not cfg["allow_claude"]:
        return "Claude is not allowed"
    if until := usage.resting():
        return f"the Claude plan's limit is reached until {time.strftime('%H:%M', time.localtime(until))}"
    if cfg["claude_cap_5h"] and usage.count(kind=claude_cli.KIND) >= cfg["claude_cap_5h"]:
        return f"{cfg['claude_cap_5h']} Claude requests in 5 hours"
    for window, key, label in (("five_hour", "claude_max_5h_pct", "5-hour"), ("seven_day", "claude_max_week_pct", "weekly")):
        u = usage.used(window)
        if cfg[key] and u is not None and u * 100 >= cfg[key]:
            return f"{u:.0%} of the {label} Claude limit is used"
    return ""


def _local(cfg: dict, tier: str = "basic") -> str:
    """The local profile that ends a tier's chain: its own model if it is a local route, else its backup. One that was
    deleted is passed over for the basic tier's, then the default. "" if none exists."""
    r, basic = cfg["tiers"][tier], cfg["tiers"]["basic"]
    names = [x["model"] for x in (r,) if x["provider"] == LOCAL] + [r["backup"]]
    names += [basic["model"] if basic["provider"] == LOCAL else basic["backup"], BACKUP]
    return next((n for n in names if profiles.get(n)), "")


def steps(tier: str, path: str, body: dict, cfg: dict) -> tuple[list[dict], str, list[str]]:
    """What to try for a tier: (cloud providers in order, the local profile to end with, what was skipped and why)."""
    r, local = cfg["tiers"][tier], _local(cfg, tier)
    skipped: list[str] = []
    if r["provider"] == LOCAL:
        if r["enabled"]:
            return [], local, skipped
        return [], local, [f"{tier} is off"]
    p = cloud.get(r["provider"])
    if not p:
        return [], local, [f"there is no provider {r['provider']}"]
    models = [r["model"]]
    if r["model"] in LADDER:
        models += LADDER[LADDER.index(r["model"]) + 1:]
    own = "this route is off" if not r["enabled"] else ""
    if not own and r["cap_5h"] and usage.count(tier=tier, model=r["model"]) >= r["cap_5h"]:
        own = f"its cap of {r['cap_5h']} in 5 hours is reached"
    is_claude = p["kind"] in (claude_cli.KIND, "anthropic")
    if not cloud.ready(p):
        why = f"{p['name']} is off or has no key"
    elif not cloud.serves(p, path, body):
        why = f"{p['name']} can't take this request (tools, response format or endpoint)"
    elif p["kind"] == claude_cli.KIND:
        why = claude_closed(cfg)
    else:
        why = "Claude is not allowed" if is_claude and not cfg["allow_claude"] else ""
    if why:
        return [], local, [why]
    if own:
        skipped.append(f"{models.pop(0)}: {own}")
    return [{**p, "model": m, "effort": r["effort"], "tier": tier} for m in models], local, skipped


async def decide(path: str, body: dict, hint: str, sup, client, remember: bool = True) -> dict:
    """{tier, why, cloud: [providers], local: profile, skipped: [...]} for a smart-llm request."""
    cfg = load()
    if not cfg["enabled"] and remember:
        return {"tier": "", "why": "routing is off", "cloud": [], "local": _local(cfg), "skipped": []}
    tier, why = await pick(body, hint, cfg, sup, client, remember)
    clouds, local, skipped = steps(tier, path, body, cfg)
    return {"tier": tier, "why": why, "cloud": clouds, "local": local, "skipped": skipped}
