"""Engines: fixed binaries (from /etc/llm-manager/engines.json) plus the form each one shows and how a profile
becomes its command line. Arguments are always an argv list, never a shell string."""
import glob
import json
import os
import shlex
from pathlib import Path

from .config import ENGINES_FILE, VAR, write_json

DEFAULT_ENGINES = {
    "llamacpp": {
        "label": "llama.cpp v1.1.1",
        "bin": "/opt/llama.cpp-v1.1.1/bin/llama-server",
        "formats": ["gguf"],
        "health": "/health",
    },
    "basalt": {
        "label": "Basalt (Qwen4 branch)",
        "bin": "/opt/basalt-qwen4/bin/basalt",
        "python": "/opt/basalt/.venv/bin/python",
        "cwd": "/opt/basalt-qwen4",
        "formats": ["basalt"],
        "health": "/v1/models",
    },
    "basalt-old": {
        "label": "Basalt (28 Nov build)",
        "bin": "/opt/basalt/bin/basalt",
        "python": "/opt/basalt/.venv/bin/python",
        "cwd": "/opt/basalt",
        "formats": ["basalt"],
        "health": "/v1/models",
    },
    "strata": {
        "label": "Strata",
        "python": "/root/desktop/Strata/.venv/bin/python",
        "cwd": "/root/desktop/Strata",
        "templates": "/root/desktop/Strata/strata-*.json",
        "formats": ["gguf"],
        "health": "/v1/models",
    },
}

# form fields per engine: key, label, type (int|text|select|bool), default, choices
COMMON = [
    {"key": "ctx", "label": "Context (tokens)", "type": "int", "default": 32768},
]
FIELDS = {
    "llamacpp": COMMON + [
        {"key": "kv", "label": "KV cache type", "type": "select", "default": "f16",
         "choices": ["f16", "bf16", "q8_0", "f8_e4m3", "q4_0", "q4_1", "iq4_nl"]},
        {"key": "parallel", "label": "Parallel slots", "type": "int", "default": 1},
        {"key": "flash_attn", "label": "Flash attention", "type": "select", "default": "on", "choices": ["on", "off", "auto"]},
        {"key": "fit", "label": "Auto-fit to VRAM (--fit)", "type": "select", "default": "on", "choices": ["on", "off"]},
        {"key": "ngl", "label": "GPU layers (-ngl, blank = auto)", "type": "text", "default": ""},
        {"key": "n_cpu_moe", "label": "MoE layers on CPU (--n-cpu-moe, blank = auto)", "type": "text", "default": ""},
        {"key": "moe_cache_mib", "label": "GPU MoE cache MiB (--moe-cache-mib, 0 = off)", "type": "int", "default": 0},
        {"key": "draft_n", "label": "Draft tokens (MTP depth)", "type": "int", "default": 2},
        {"key": "threads", "label": "CPU threads (blank = auto)", "type": "text", "default": ""},
        {"key": "reasoning", "label": "Reasoning", "type": "select", "default": "auto", "choices": ["auto", "on", "off"]},
        {"key": "reasoning_effort", "label": "Reasoning effort", "type": "select", "default": "default",
         "choices": ["default", "minimal", "low", "medium", "high", "xhigh", "max"]},
        {"key": "jinja", "label": "Use the model's chat template (--jinja)", "type": "bool", "default": True},
    ],
    "basalt": COMMON + [
        {"key": "kv", "label": "KV cache (--kv)", "type": "select", "default": "int8",
         "choices": ["int8", "fp16", "fp8", "k8v4", "q4_0", "nvfp4"]},
        {"key": "spec", "label": "MTP drafter (built into the file)", "type": "bool", "default": True},
        {"key": "vision", "label": "Vision (built into the file)", "type": "bool", "default": True},
        {"key": "parallel", "label": "Parallel requests (--parallel, blank = default)", "type": "text", "default": ""},
        {"key": "vram_limit_mib", "label": "VRAM limit in MiB (the most this model may use, whatever else is on the card; blank = no limit)",
         "type": "text", "default": ""},
        {"key": "vram_reserve_mib", "label": "VRAM reserve in MiB (kept free on the card, or inside the limit if one is set; blank = 700)",
         "type": "text", "default": ""},
        {"key": "reasoning_effort", "label": "Reasoning effort", "type": "select", "default": "default",
         "choices": ["default", "none", "low", "medium", "high", "xhigh", "max"]},
    ],
    "strata": COMMON + [
        {"key": "template", "label": "Strata config template", "type": "select", "default": "", "choices": []},
    ],
    # the mkyt engine (qwen3-27b-5090): frontend/server.py reads its start settings from the environment,
    # exactly as the fast27 systemd units do (see ENV_NAMES in its launch.py)
    "mkyt": [
        {"key": "max_tokens", "label": "Context limit (tokens)", "type": "int", "default": 262144},
        {"key": "kv_dtype", "label": "KV cache type", "type": "select", "default": "nvfp4",
         "choices": ["nvfp4", "fp8", "bf16"]},
        {"key": "spec", "label": "Speculative decoding (DFlash2)", "type": "select", "default": "dflash2",
         "choices": ["dflash2", "none"]},
        {"key": "vision", "label": "Vision tower", "type": "select", "default": "host",
         "choices": ["host", "fp8", "bf16", "off"]},
        {"key": "max_seqs", "label": "Concurrent requests (1-8)", "type": "int", "default": 8},
        {"key": "vram_budget_gib", "label": "VRAM budget in GiB (blank = the whole card)", "type": "text",
         "default": ""},
    ],
}
FIELDS["basalt-old"] = [f for f in FIELDS["basalt"] if f["key"] != "vram_limit_mib"]   # that build has no limit


def load() -> dict:
    if not ENGINES_FILE.exists():
        write_json(ENGINES_FILE, DEFAULT_ENGINES)
    data = json.loads(ENGINES_FILE.read_text())
    for k, v in DEFAULT_ENGINES.items():
        data.setdefault(k, v)
    return data


def describe() -> list[dict]:
    """What the page needs: engines that are installed, with their form fields."""
    out = []
    for key, e in load().items():
        exe = e.get("bin") or e.get("python")
        fields = json.loads(json.dumps(FIELDS.get(key, COMMON)))
        if key == "strata":
            for f in fields:
                if f["key"] == "template":
                    f["choices"] = sorted(glob.glob(e.get("templates", "")))
        out.append({"key": key, "label": e["label"], "formats": e["formats"],
                    "installed": bool(exe and os.path.exists(exe)), "fields": fields})
    return out


def _opt(p: dict, key: str, field_default=None):
    v = p.get("options", {}).get(key)
    return field_default if v is None or v == "" else v


def _defaults(engine: str) -> dict:
    return {f["key"]: f.get("default") for f in FIELDS.get(engine, COMMON)}


def vram_limit_mib(p: dict) -> int:
    """The most VRAM the profile's engine may use, in MiB; 0 = no limit. The engine counts its own use against it
    (our patch in basalt's gpu_mem_info.hpp), so what else is on the card makes no difference to it."""
    if p.get("engine") != "basalt":
        return 0
    v = str(_opt(p, "vram_limit_mib", "")).strip()
    if v and not v.isdigit():
        raise ValueError("VRAM limit must be a whole number of MiB")
    return int(v or 0)


def build(p: dict) -> tuple[list[str], str | None, dict]:
    """Profile -> (argv, cwd, extra env). Raises ValueError on a profile that cannot run."""
    engines = load()
    eng = engines.get(p["engine"])
    if not eng:
        raise ValueError(f"unknown engine {p['engine']}")
    d = _defaults(p["engine"])
    o = lambda k: _opt(p, k, d.get(k))
    host, port, slug = "127.0.0.1", str(p["port"]), p["slug"]
    w = p.get("weights")
    if not w:
        raise ValueError("no weights file chosen")
    env = {str(k): str(v) for k, v in (eng.get("env") or {}).items()}   # the engine's own settings first
    env.update({str(k): str(v) for k, v in (p.get("env") or {}).items()})
    extra = shlex.split(p.get("extra_args") or "")

    if p["engine"] == "llamacpp":
        a = [eng["bin"], "-m", w, "--host", host, "--port", port, "--alias", slug,
             "-c", str(o("ctx")), "-np", str(o("parallel")), "-fa", o("flash_attn"),
             "-ctk", o("kv"), "-ctv", o("kv"), "--fit", o("fit"), "--no-webui", "--metrics"]
        if o("jinja"):
            a.append("--jinja")
        if not p.get("gpu", True):
            a += ["-ngl", "0", "--device", "none"]
            env.setdefault("CUDA_VISIBLE_DEVICES", "")
        elif str(o("ngl")).strip():
            a += ["-ngl", str(o("ngl")).strip()]
        if str(o("n_cpu_moe")).strip():
            a += ["--n-cpu-moe", str(o("n_cpu_moe")).strip()]
        if int(o("moe_cache_mib") or 0) > 0:
            a += ["--moe-cache-mib", str(int(o("moe_cache_mib")))]
        if str(o("threads")).strip():
            a += ["-t", str(o("threads")).strip()]
        if p.get("mmproj"):
            a += ["--mmproj", p["mmproj"]]
        if p.get("draft"):
            kind = "draft-mtp" if os.path.basename(p["draft"]).lower().startswith("mtp") else "draft-simple"
            a += ["-md", p["draft"], "--spec-type", kind, "--spec-draft-n-max", str(o("draft_n"))]
        if o("reasoning") != "auto":
            a += ["--reasoning", o("reasoning")]
        if o("reasoning_effort") != "default":
            a += ["--reasoning-effort", o("reasoning_effort")]
        return a + extra, None, env

    if p["engine"] in ("basalt", "basalt-old"):
        a = [eng["bin"], "serve", w, "--python", eng["python"], "--host", host, "--port", port, "--alias", slug,
             "--max-context", str(o("ctx")), "--kv", o("kv"),
             # a client that sends no max_tokens gets the whole context as its output cap; without this the
             # engine refuses any prompt (400) and the manager hands it to the cloud as "does not fit"
             "--fit-max-tokens"]
        if not o("spec"):
            a += ["--spec", "0"]
        if o("vision"):
            a += ["--vision", "dynamic"]   # a bare --vision is refused: the flag needs a mode
        if str(o("parallel")).strip():
            a += ["--parallel", str(o("parallel")).strip()]
        if str(o("vram_reserve_mib")).strip():
            a += ["--vram-reserve-mib", str(o("vram_reserve_mib")).strip()]
        if limit := vram_limit_mib(p):
            env["BASALT_VRAM_LIMIT_MIB"] = str(limit)
        if o("reasoning_effort") != "default":
            a += ["--reasoning-effort", o("reasoning_effort")]
        return a + extra, eng.get("cwd"), env

    if p["engine"] == "strata":
        tpl = o("template")
        if not tpl or not os.path.exists(tpl):
            raise ValueError("choose a Strata config template")
        cfg = json.loads(Path(tpl).read_text())
        # point the template's weights at the chosen files
        old_model = cfg.get("model")
        if old_model:
            cfg["args"] = [w if x == old_model else x for x in cfg.get("args", [])]
            cfg["model"] = w
        if p.get("mmproj"):
            cfg["mmproj"] = p["mmproj"]
        cfg["port"], cfg["host"] = int(port), host
        gen = VAR / "strata" / f"{slug}.json"
        gen.parent.mkdir(parents=True, exist_ok=True)
        gen.write_text(json.dumps(cfg, indent=1))
        a = [eng["python"], "serve/server.py", "--engine", "strata", "--config", str(gen),
             "--host", host, "--port", port]
        return a + extra, eng.get("cwd"), env

    if p["engine"] == "mkyt":
        # frontend/server.py takes everything from the environment (HOST, PORT, WEIGHTS, KV_DTYPE, ...),
        # the same way the fast27 systemd units start it. WEIGHTS names the model *directory*: the weights
        # file chosen in the profile stands for its folder.
        a = [eng["python"], "frontend/server.py"]
        wdir = w if os.path.isdir(w) else os.path.dirname(w)
        env.update({"HOST": host, "PORT": port, "SERVED_MODEL_NAME": slug, "WEIGHTS": wdir,
                    "MAX_TOKENS": str(o("max_tokens")), "KV_DTYPE": str(o("kv_dtype")),
                    "SPEC": str(o("spec")), "VISION": str(o("vision")), "MAX_SEQS": str(o("max_seqs"))})
        if str(o("vram_budget_gib")).strip():
            env["VRAM_BUDGET_GIB"] = str(o("vram_budget_gib")).strip()
        return a + extra, eng.get("cwd"), env

    raise ValueError(f"no command builder for {p['engine']}")
