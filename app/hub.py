"""Hugging Face: search models, list a repo's files grouped (split GGUF parts together) with a guessed ComfyUI folder.
Only public API calls; the token (for gated repos) is sent to huggingface.co only."""
import os
import re
from pathlib import Path

import httpx

from .config import SETTINGS

HF = "https://huggingface.co"
REPO = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
SPLIT = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.(?P<ext>gguf|safetensors)$", re.I)
MODEL_EXT = (".gguf", ".basalt", ".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin", ".onnx")
SEARCH_KINDS = {
    "gguf": {"filter": "gguf"},
    "llm": {"pipeline_tag": "text-generation"},
    "vision-llm": {"pipeline_tag": "image-text-to-text"},
    "image": {"pipeline_tag": "text-to-image"},
    "image-edit": {"pipeline_tag": "image-to-image"},
    "video": {"pipeline_tag": "text-to-video"},
    "image-to-video": {"pipeline_tag": "image-to-video"},
    "lora": {"filter": "lora"},
    "any": {},
}
GEN_PIPELINES = ("text-to-image", "image-to-image", "text-to-video", "image-to-video")
# ComfyUI's own model folder names: repos packaged for ComfyUI keep files under them (split_files/vae/...)
KNOWN_FOLDERS = {"audio_encoders", "checkpoints", "clip", "clip_vision", "controlnet", "diffusers", "diffusion_models",
                 "embeddings", "gligen", "hypernetworks", "latent_upscale_models", "loras", "model_patches", "photomaker",
                 "style_models", "text_encoders", "unet", "upscale_models", "vae", "vae_approx"}


def token() -> str | None:
    """HF_TOKEN from the environment, /etc/llm-manager/hf-token, or /etc/environment (where this machine keeps it)."""
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if t:
        return t.strip()
    for f in (Path("/etc/llm-manager/hf-token"),):
        try:
            return f.read_text().strip() or None
        except OSError:
            pass
    try:
        for line in Path("/etc/environment").read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") and v.strip():
                return v.strip().strip('"').strip("'")
    except OSError:
        pass
    return None


def headers() -> dict:
    t = token()
    return {"User-Agent": "llm-manager", **({"Authorization": f"Bearer {t}"} if t else {})}


async def search(q: str, kind: str = "any", sort: str = "downloads", limit: int = 30) -> list[dict]:
    params = [("search", q), ("sort", sort if sort in ("downloads", "likes", "lastModified", "trendingScore") else "downloads"),
              ("direction", "-1"), ("limit", str(max(1, min(int(limit), 100))))]
    params += list(SEARCH_KINDS.get(kind, {}).items())
    params += [("expand[]", f) for f in ("downloads", "likes", "lastModified", "gated", "pipeline_tag", "tags")]
    async with httpx.AsyncClient(timeout=20, headers=headers()) as c:
        r = await c.get(f"{HF}/api/models", params=params)
        r.raise_for_status()
    out = []
    for m in r.json():
        tags = m.get("tags") or []
        out.append({"id": m["id"], "downloads": m.get("downloads"), "likes": m.get("likes"),
                    "updated": m.get("lastModified"), "gated": m.get("gated") or False,
                    "pipeline": m.get("pipeline_tag"),
                    "tags": [t for t in tags if ":" not in t and t not in ("region", "endpoints_compatible")][:8]})
    return out


async def _tree(c: httpx.AsyncClient, repo: str) -> list[dict]:
    url, files = f"{HF}/api/models/{repo}/tree/main?recursive=true", []
    while url:
        r = await c.get(url)
        if r.status_code in (401, 403):
            raise PermissionError("this repo is gated or private: accept its terms on huggingface.co and set a token")
        r.raise_for_status()
        files += [f for f in r.json() if f.get("type") == "file"]
        url = r.links.get("next", {}).get("url")
    return files


def guess_folder(path: str, repo_name: str, pipeline: str | None, tags: list[str]) -> str | None:
    """Which ComfyUI models folder a file belongs in; None for files that are not weights (configs, readmes)."""
    full, low = path.lower(), os.path.basename(path).lower()
    if not low.endswith(MODEL_EXT):
        return None
    if low.startswith("imatrix"):
        return None
    for part in reversed(path.split("/")[:-1]):    # the repo already says where it goes
        if part in KNOWN_FOLDERS:
            return part
    gen = pipeline in GEN_PIPELINES or any(t in tags for t in ("diffusers", "comfyui", "lora"))
    if low.endswith((".gguf", ".basalt")) and not gen:
        return f"llm/{repo_name}"
    if "lora" in full or "lora" in tags:
        return "loras"
    if "vae" in low or "/vae/" in full:
        return "vae"
    if "clip_vision" in full or "image_encoder" in full:
        return "clip_vision"
    if any(k in full for k in ("text_encoder", "umt5", "t5xxl", "clip_l", "clip_g", "qwen_2.5_vl", "qwen2.5_vl",
                               "qwen_3", "gemma", "llava", "byt5")):
        return "text_encoders"
    if any(k in full for k in ("upscale", "esrgan", "swinir")) or re.search(r"(^|[_-])x[248]([_.-]|$)", low):
        return "upscale_models"
    if "controlnet" in full:
        return "controlnet"
    if low.endswith((".gguf", ".basalt")):
        return "unet" if gen else f"llm/{repo_name}"           # ComfyUI-GGUF loads diffusion GGUFs from unet
    if pipeline in ("text-generation", "image-text-to-text"):
        return f"llm/{repo_name}"
    return "diffusion_models"


async def repo(repo_id: str) -> dict:
    if not REPO.match(repo_id):
        raise ValueError("repo must look like owner/name")
    async with httpx.AsyncClient(timeout=30, headers=headers(), follow_redirects=True) as c:
        r = await c.get(f"{HF}/api/models/{repo_id}")
        if r.status_code == 404:
            raise ValueError("no such repo")
        r.raise_for_status()
        info = r.json()
        try:
            files = await _tree(c, repo_id)
            denied = ""
        except PermissionError as e:
            files, denied = [], str(e)
    name = repo_id.split("/", 1)[1]
    pipeline, tags = info.get("pipeline_tag"), info.get("tags") or []
    groups: dict[str, dict] = {}
    for f in files:
        path = f["path"]
        m = SPLIT.match(os.path.basename(path))
        key = (os.path.dirname(path) + "/" + m.group("stem") + "." + m.group("ext")) if m else path
        g = groups.setdefault(key, {"key": key, "label": key.lstrip("/"), "paths": [], "size": 0,
                                    "folder": guess_folder(path, name, pipeline, tags)})
        g["paths"].append(path)
        g["size"] += f.get("size") or 0
    items = sorted(groups.values(), key=lambda g: (g["folder"] is None, g["label"].lower()))
    for g in items:
        g["paths"].sort()
        g["parts"] = len(g["paths"])
        low = os.path.basename(g["label"]).lower()
        g["role"] = "mmproj" if "mmproj" in low else "mtp" if low.startswith(("mtp-", "mtp_")) else ""
    return {"id": repo_id, "name": name, "gated": info.get("gated") or False, "pipeline": pipeline,
            "tags": [t for t in tags if ":" not in t][:12], "sha": info.get("sha"), "denied": denied,
            "has_token": bool(token()), "items": items}


async def file_meta(repo_id: str) -> dict[str, dict]:
    """path -> {size, sha256} straight from Hugging Face, so a download never trusts sizes sent by the page."""
    async with httpx.AsyncClient(timeout=30, headers=headers(), follow_redirects=True) as c:
        files = await _tree(c, repo_id)
    return {f["path"]: {"size": f.get("size") or 0, "sha256": (f.get("lfs") or {}).get("oid")} for f in files}


def resolve_url(repo_id: str, path: str) -> str:
    from urllib.parse import quote
    return f"{HF}/{repo_id}/resolve/main/{quote(path)}"


async def direct_url(repo_id: str, path: str) -> tuple[str, dict]:
    """Where the file's bytes really are, and the headers to send there. Hugging Face redirects weights to a signed
    CDN link: that link is fetched without the token (the CDN rejects a second credential, and the token must not
    leave huggingface.co). Signed links expire, so ask again for every (re)start of a download."""
    from urllib.parse import urljoin, urlparse
    url, hdrs = resolve_url(repo_id, path), headers()
    home = urlparse(HF).hostname
    async with httpx.AsyncClient(timeout=30, follow_redirects=False) as c:
        for _ in range(8):
            r = await c.head(url, headers=hdrs)
            if r.status_code in (401, 403):
                raise PermissionError("gated or private: accept the repo's terms on huggingface.co"
                                      + ("" if token() else " and set a token (/etc/llm-manager/hf-token)"))
            if r.is_redirect and r.headers.get("location"):
                url = urljoin(url, r.headers["location"])
                if urlparse(url).hostname != home:
                    return url, {"User-Agent": "llm-manager"}
                continue
            r.raise_for_status()
            return url, hdrs
    raise RuntimeError(f"too many redirects for {repo_id}/{path}")


def comfy_folders() -> list[str]:
    """The folders a download may go to: those ComfyUI already has, plus its standard ones (created when used)."""
    root = Path(SETTINGS["comfy_models_root"])
    try:
        have = {p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")}
    except OSError:
        have = set()
    return sorted(have | KNOWN_FOLDERS)
