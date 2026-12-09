"""Cloud fallback: serve /v1 requests from a cloud LLM when the local model can't.

Stored in /etc/llm-manager/cloud.json (mode 0600, it holds API keys). The page and /api/cloud never return a key.

A provider is either
- kind "openai": any OpenAI-compatible API (OpenAI, OpenRouter, DeepSeek, opencode zen, ...). base_url is the part
  before /chat/completions, e.g. https://api.openai.com/v1. Serves /v1/chat/completions only.
- kind "anthropic": the Claude API (base_url https://api.anthropic.com). Serves /v1/messages natively and
  /v1/chat/completions through Anthropic's OpenAI-compatibility endpoint.

When it is used (policy):
- on_gpu_busy: "off" | "first" | "local" | "last". The GPU is taken (a render, ComfyUI, a media job) and the model
  is not loaded. "first": go to the cloud at once, before the CPU fallback in model_fallbacks. "local": the local
  GPU model keeps its turn: stay on the GPU (wait it out, load it) while the local model can have it; go to the cloud
  only when it can't (the wait ran out, GPU memory held outside the manager, another GPU model is busy), and never to
  a CPU fallback. "last": the CPU fallback first; the cloud only when there is none (instead of waiting up to
  render_wait_s).
- on_error: the local model could not start, the wait for the GPU ran out (the 503), or its engine failed before
  answering (no connection, or a 5xx).
- A request can also name the cloud itself: model "cloud" (the first usable provider) or "cloud:<slug>".
Providers are tried in their order; one that fails before answering (no connection, 429 or 5xx) passes the request
on to the next.
"""
import json
import os
import re

from .config import ETC

CLOUD_FILE = ETC / "cloud.json"
KINDS = ("openai", "anthropic")
BUSY_MODES = ("off", "first", "local", "last")
DEFAULT_BASE = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com/v1"}
DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "openai": ""}
PREFIX = "cloud:"
SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,40}$")
HEADER = re.compile(r"^[A-Za-z0-9-]{1,64}$")
OWN_HEADERS = {"authorization", "x-api-key", "content-type", "content-length", "host"}


def parse_headers(text) -> dict:
    """Extra headers some providers want (opencode go: `x-opencode-session: <name>`). One `Name: value` a line,
    or a dict. The key and content headers are set by the manager and can't be given here."""
    if isinstance(text, dict):
        items = list(text.items())
    else:
        items = [ln.split(":", 1) for ln in str(text or "").splitlines() if ln.strip()]
    out = {}
    for it in items:
        if len(it) != 2:
            raise ValueError(f"extra header '{':'.join(it)}' needs the form Name: value")
        k, v = str(it[0]).strip(), str(it[1]).strip()
        if not HEADER.match(k):
            raise ValueError(f"'{k}' is not a header name")
        if k.lower() in OWN_HEADERS:
            raise ValueError(f"{k} is set by the manager (the API key goes in the key field)")
        out[k] = v
    return out

# llama.cpp sampling and server fields: a cloud API rejects or ignores them
LLAMA_ONLY = {
    "cache_prompt", "top_k", "min_p", "typical_p", "repeat_penalty", "repeat_last_n", "penalize_nl", "mirostat",
    "mirostat_tau", "mirostat_eta", "grammar", "json_schema", "n_probs", "id_slot", "slot_id", "samplers",
    "chat_template_kwargs", "reasoning_format", "t_max_predict_ms", "dry_multiplier", "dry_base",
    "dry_allowed_length", "dry_penalty_last_n", "dry_sequence_breakers", "xtc_probability", "xtc_threshold",
    "n_predict", "ignore_eos", "return_tokens", "timings_per_token", "post_sampling_probs", "response_fields",
    "lora", "n_keep", "n_indent", "n_discard", "cache_reuse", "top_n_sigma", "dynatemp_range",
    "dynatemp_exponent", "n_cmpl", "add_generation_prompt", "continue_final_message", "enable_thinking",
}
# current Claude models (4.7 and later) answer 400 to any non-default sampling value: leave them out
CLAUDE_DROP = {"temperature", "top_p", "top_k"}


def load() -> dict:
    try:
        d = json.loads(CLOUD_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        d = {}
    d.setdefault("providers", [])
    d.setdefault("on_gpu_busy", "off")
    d.setdefault("on_error", False)
    return d


def save(d: dict) -> None:
    CLOUD_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CLOUD_FILE.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(d, indent=2) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, CLOUD_FILE)


def public(d: dict | None = None) -> dict:
    """The config without keys, for the page."""
    d = d or load()
    return {"on_gpu_busy": d["on_gpu_busy"], "on_error": bool(d["on_error"]),
            "providers": [{k: v for k, v in p.items() if k != "api_key"} | {"has_key": bool(p.get("api_key"))}
                          for p in d["providers"]],
            "defaults": {"base_url": DEFAULT_BASE, "model": DEFAULT_MODEL}}


def update(new: dict) -> dict:
    """Validate and store a config from the page. A provider sent without api_key keeps its stored key."""
    old = load()
    keys = {p["slug"]: p.get("api_key", "") for p in old["providers"]}
    busy = new.get("on_gpu_busy", old["on_gpu_busy"])
    if busy not in BUSY_MODES:
        raise ValueError(f"on_gpu_busy must be one of {', '.join(BUSY_MODES)}")
    out, seen = [], set()
    for raw in new.get("providers", old["providers"]):
        slug = str(raw.get("slug") or "").strip().lower()
        if not SLUG.match(slug):
            raise ValueError(f"provider name '{slug}': use lower-case letters, digits, '.', '_' or '-'")
        if slug in seen:
            raise ValueError(f"two providers are called {slug}")
        seen.add(slug)
        kind = raw.get("kind")
        if kind not in KINDS:
            raise ValueError(f"{slug}: kind must be openai or anthropic")
        base = str(raw.get("base_url") or DEFAULT_BASE[kind]).strip().rstrip("/")
        if not re.match(r"^https?://", base):
            raise ValueError(f"{slug}: base URL must start with https://")
        model = str(raw.get("model") or "").strip()
        if not model:
            raise ValueError(f"{slug}: give the model name the provider uses")
        key = raw.get("api_key")
        key = str(key).strip() if key else keys.get(slug, "")
        if raw.get("clear_key"):
            key = ""
        out.append({"slug": slug, "name": str(raw.get("name") or slug).strip(), "kind": kind, "base_url": base,
                    "model": model, "headers": parse_headers(raw.get("headers")),
                    "enabled": bool(raw.get("enabled", True)), "api_key": key})
    d = {"providers": out, "on_gpu_busy": busy, "on_error": bool(new.get("on_error", old["on_error"]))}
    save(d)
    return d


def endpoint(path: str) -> str:
    return path.strip("/")


def serves(p: dict, path: str) -> bool:
    ep = endpoint(path)
    return ep == "chat/completions" or (ep == "messages" and p["kind"] == "anthropic")


def usable(path: str, name: str = "") -> list[dict]:
    """Enabled providers with a key that can serve this endpoint, in order. `name` ("cloud" or "cloud:<slug>")
    picks one by hand."""
    ps = [p for p in load()["providers"] if p.get("enabled") and p.get("api_key") and serves(p, path)]
    if name.startswith(PREFIX):
        ps = [p for p in ps if p["slug"] == name[len(PREFIX):]]
    return ps


def policy() -> dict:
    d = load()
    return {"on_gpu_busy": d["on_gpu_busy"], "on_error": bool(d["on_error"])}


def is_cloud_name(name: str) -> bool:
    return name == "cloud" or name.startswith(PREFIX)


def _anthropic_root(base: str) -> str:
    return re.sub(r"/v1$", "", base.rstrip("/"))


def prepare(p: dict, path: str, body: dict, in_headers) -> tuple[str, dict, dict]:
    """The URL, headers and body for this provider. The caller's own key for llm-manager is never sent on: the
    headers are built fresh."""
    ep = endpoint(path)
    b = {k: v for k, v in body.items() if k not in LLAMA_ONLY}
    b["model"] = p["model"]
    h = {**{k.lower(): v for k, v in (p.get("headers") or {}).items()},
         "content-type": "application/json", "accept": in_headers.get("accept", "application/json"),
         "accept-encoding": "identity"}       # relayed as raw bytes and read by the monitor: no gzip
    if p["kind"] == "openai":
        h["authorization"] = f"Bearer {p['api_key']}"
        return f"{p['base_url'].rstrip('/')}/{ep}", h, b
    root = _anthropic_root(p["base_url"])
    for k in CLAUDE_DROP:
        b.pop(k, None)
    if ep == "messages":
        th = b.get("thinking")
        if isinstance(th, dict) and th.get("type") != "adaptive":
            b.pop("thinking")                  # enabled/budget_tokens and disabled are refused by current models
        h["x-api-key"] = p["api_key"]
        h["anthropic-version"] = in_headers.get("anthropic-version") or "2023-06-01"
        return f"{root}/v1/messages", h, b
    # OpenAI format to Claude through the compatibility endpoint: it refuses n != 1, response_format other than a
    # strict json_schema, and thinking {"type": "adaptive"}
    b.pop("thinking", None)
    if b.get("n") not in (None, 1):
        b.pop("n")
    rf = b.get("response_format")
    if isinstance(rf, dict) and not (rf.get("type") == "json_schema" and (rf.get("json_schema") or {}).get("strict")):
        b.pop("response_format")
    h["authorization"] = f"Bearer {p['api_key']}"
    return f"{root}/v1/chat/completions", h, b


def test_body(p: dict) -> tuple[str, dict]:
    """A tiny request for the Test button: (path, body)."""
    msgs = [{"role": "user", "content": "Reply with the single word OK."}]
    if p["kind"] == "anthropic":
        return "messages", {"model": p["model"], "max_tokens": 64, "messages": msgs}
    return "chat/completions", {"model": p["model"], "max_tokens": 64, "messages": msgs}
