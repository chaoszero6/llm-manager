"""Paths and settings. Settings live in /etc/llm-manager/settings.json and are created with defaults on first start."""
import json
import os
import secrets
from pathlib import Path

ETC = Path(os.environ.get("LLM_MANAGER_ETC", "/etc/llm-manager"))
VAR = Path(os.environ.get("LLM_MANAGER_VAR", "/var/lib/llm-manager"))
PROFILES_DIR = ETC / "profiles"
LOG_DIR = VAR / "logs"
RUNNING_FILE = VAR / "running.json"
SETTINGS_FILE = ETC / "settings.json"
ENGINES_FILE = ETC / "engines.json"
API_KEY_FILE = ETC / "api-key"
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

DEFAULT_SETTINGS = {
    "host": "0.0.0.0",
    "port": 8600,
    # folders scanned for models: one sub-folder per model
    "library_roots": ["/opt/comfyui/models/llm"],
    "scan_interval_s": 30,
    "first_engine_port": 8601,
    # film renders hold a flock on these files (read-only check via /proc/locks)
    "render_lock_files": [
        "/root/temp/movie-maker-job/render_batch.sh",
        "/home/director/temp/movie-maker/render_batch.sh",
    ],
    # media pipelines (Kin's photo/video jobs) hold a flock on these while they own the GPU:
    # LLM loads wait, but ComfyUI may still start — starting it is the media itself
    "media_hold_files": [
        "/home/director/temp/chat-app/server/data/gpu-hold.lock",
    ],
    # affiliate renders: a process whose command line matches this regex
    "render_process_regex": r"render[^ ]*\.sh --env",
    "render_wait_s": 600,
    # ---- turns on the card (the page's "GPU turns") ----
    # an LLM and ComfyUI are never on the card together, whatever a profile's "coexist" says
    "gpu_strict_turns": True,
    # while a model that shares the card is loaded, ComfyUI keeps to this much VRAM (custom_nodes/vram_limit);
    # otherwise it has the whole card. 0 = never touch ComfyUI. Set through a runtime drop-in in /run.
    "comfyui_share_limit_mib": 0,
    "comfyui_share_dropin": "/run/systemd/system/comfyui.service.d/50-llm-manager-share.conf",
    # an LLM request waits this long for ComfyUI's jobs (or a media job holding its lock) to end, then gets a 503
    "comfyui_wait_s": 3600,
    # ComfyUI waits this long for running LLM answers to end, then its caller gets a 409 (it keeps its place in
    # line for COMFY_TICKET_GRACE_S after that). Below the timeouts of the callers (400 s, 900 s)
    "comfyui_llm_wait_s": 300,
    # when a GPU model cannot take the card (a media job or render holds it), serve these profiles
    # instead: {gpu profile: CPU profile}. A CPU profile needs no GPU claim, so agents keep answering
    "model_fallbacks": {},
    # an engine whose KV pool is full answers "the KV pool had no room ... asking again continues it":
    # the conversation is kept, so re-ask the same engine after this long (the running requests end and
    # the pool gets room); only fall back (CPU profile, then cloud) after this many seconds of re-asking
    "kv_room_wait_s": 3.0,
    "kv_room_max_wait_s": 90.0,
    # speech to text on the CPU, for /v1/audio/transcriptions and for audio in a chat request to a model that
    # cannot hear: "whisper" (below), the slug of a CPU profile that takes audio, or "" (off). Profiles listed in
    # audio_native_profiles get the audio as it is
    "audio_transcriber": "lfm3-audio-q8_0-cpu",
    "audio_native_profiles": [],
    "whisper": {
        "bin": "/opt/whisper.cpp-v1.9.6/build/bin/whisper-cli",
        "model": "/opt/comfyui/models/llm/whisper-large-v3-turbo/ggml-large-v3-turbo-q8_0.bin",
        "vad_model": "/opt/comfyui/models/llm/whisper-large-v3-turbo/ggml-silero-v6.2.0.bin",
        "threads": 8,
    },
    # ComfyUI is only ever controlled with systemctl
    "comfyui_units": ["comfyui.service", "comfyui-shared.service"],
    "comfyui_url": "http://127.0.0.1:8188",
    # ComfyUI counts as running once its API answers; it is marked failed if that takes longer than this
    "comfyui_start_timeout_s": 300,
    # a running ComfyUI with no job for this many minutes has its models unloaded to free VRAM (0 = never)
    "comfyui_idle_free_min": 10,
    # ...and after only comfyui_low_ram_idle_s seconds while the machine has less than this much RAM available (0 = off).
    # Its cached models hold up to about 30 GB of host RAM too, and a job may wait for RAM without asking the manager
    # (chat-app's videos wait for 20 GiB)
    "comfyui_low_ram_mib": 24576,
    "comfyui_low_ram_idle_s": 20,
    # a ComfyUI started through the manager is held for whoever asked until its first job, for at most this long:
    # an LLM load in that gap would otherwise stop it before the job is queued
    "comfyui_start_hold_s": 120,
    # LLM systemd units to show in the page (start/stop/logs only), as {"unit": "x.service", "gpu": true}; gpu=true ones
    # are stopped before a GPU model starts. None today: every LLM is a profile.
    "system_services": [],
    # other GPU LLM units that must not hold the card while a manager model runs
    "gpu_conflict_units": [],
    # Hugging Face downloads: files go into ComfyUI's model folders. On "hdd" the bytes are stored under
    # download_store_hdd/<folder>/ and a link is put in the ComfyUI folder; on "ssd" they go there directly.
    "comfy_models_root": "/opt/comfyui/models",
    "download_store_hdd": "/mnt/ChaosWares1/models",
    "download_min_free_gb": 10,
    # downloads run in aria2c (several connections per file, pause/resume); its RPC listens on localhost only
    "download_connections": 16,
    "aria2_rpc_port": 6880,
    "vram_free_mib": 1500,
    "health_timeout_s": 900,
    "max_restarts": 3,
}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def load_settings() -> dict:
    if not SETTINGS_FILE.exists():
        _write_json(SETTINGS_FILE, DEFAULT_SETTINGS)
    data = json.loads(SETTINGS_FILE.read_text())
    merged = {**DEFAULT_SETTINGS, **data}
    if merged != data:
        _write_json(SETTINGS_FILE, merged)
    return merged


def api_key() -> str:
    if not API_KEY_FILE.exists():
        API_KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
        API_KEY_FILE.write_text("llm-" + secrets.token_urlsafe(32) + "\n")
        os.chmod(API_KEY_FILE, 0o600)
    return API_KEY_FILE.read_text().strip()


SETTINGS = load_settings()
for d in (PROFILES_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)
write_json = _write_json
