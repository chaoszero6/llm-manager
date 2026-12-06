# llm-manager: notes for agents

llm-manager (`llm-manager.service`, `http://127.0.0.1:8600`, LAN `http://192.168.0.207:8600`) owns the GPU on this
machine. It runs local LLMs on demand and is the only thing that should start or stop ComfyUI
(`comfyui.service`, `http://127.0.0.1:8188`) or the GPU LLM services. **An LLM and ComfyUI do not fit on the card
together.** They take turns, and the manager decides whose turn it is.

If you use a local LLM, ComfyUI, or both, read "Handing the GPU over" below before writing any code that touches
either.

## Rules

- **Go through the manager. Never use `systemctl` on an LLM unit or on ComfyUI, and never kill an engine process.**
  Manager models are its own child processes, not systemd units, so `systemctl stop` does not stop them, and the
  manager does not know about anything you start behind its back.
- **Never load an LLM next to ComfyUI** by hand (llama.cpp, vLLM, a Python script). Ask the manager for it.
- **Never stop ComfyUI while it has a job.** The manager already refuses to. Other projects share it.
- A GPU process the manager did not start that holds 2 GiB or more blocks every LLM load until it exits. That
  includes ComfyUI imported as a Python library, a benchmark, or a hand-run server.

## The two APIs

| | Path | Auth |
|---|---|---|
| Agent API (OpenAI and Anthropic compatible) | `/v1/models`, `POST /v1/chat/completions`, `POST /v1/messages`, … | `Authorization: Bearer <key>` or `x-api-key: <key>`; the key is in `/etc/llm-manager/api-key` (root only) |
| Management API | `/api/...` | none |

`model` in a `/v1` request is a profile slug, an alias, or `current` (the loaded model, else the last one used).
`GET /v1/models` lists them with their status. Profiles are in `/etc/llm-manager/profiles/`.

### Audio input

Send audio to any model as an OpenAI `input_audio` part in `POST /v1/chat/completions`
(`{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`). If the model cannot hear (Qwen 4
cannot), the manager first has `audio_transcriber` (Whisper large-v3-turbo through whisper.cpp, on the CPU, so it works
during a render) write down what is said, and replaces the clip with `[Audio transcript]` and the text. The model then answers from the
words only: tone, music and other sounds reach it only as far as the transcript describes them. Transcripts are
cached, so a chat that sends earlier clips again does not pay twice. `audio_native_profiles` in settings lists
profiles that get the audio as it is. `/v1/messages` (Anthropic format) does not carry audio.

To turn a file into text (a voice note, a recording, the sound of a video), use OpenAI's speech-to-text API:

```bash
curl -s http://127.0.0.1:8600/v1/audio/transcriptions -H "Authorization: Bearer $(cat /etc/llm-manager/api-key)" \
  -F file=@/path/to/recording.ogg            # optional: -F response_format=text  -F language=Spanish
```

- Any format ffmpeg reads: wav, mp3, flac, ogg/opus, m4a, webm, and videos (mp4, mkv, …), whose sound track is used.
  `{"text": ..., "language": "es", "duration": s, "seconds": s, "model": ...}`; 400 for a file with no audio track;
  `[no speech]` for silence.
- Many languages; the language is detected. If it guesses wrong (it can take an unclear voice for English), pass
  `-F language=hi` (a code or a name). A short clip takes about 7 s, six minutes about a minute: set a long timeout.
- One file at a time, 8 CPU threads (`whisper.threads` in settings). Long recordings can still lose a sentence where
  speech runs on with no pause.
- `audio_transcriber` may instead name a CPU profile that takes audio (`lfm3-audio-q8_0-cpu`), but LFM3-Audio is
  English only in practice and summarises if given more than about a minute, so it gets 60 s chunks.

## Handing the GPU over

### To an LLM (automatic)

Send the `/v1` request. If the model is not loaded, the manager loads it first:

1. **If the GPU is busy, the request waits.** Busy means ComfyUI has a job running or queued (or was started
   through the manager less than 2 minutes ago and has not run its first job yet), a film or affiliate render is
   running, a media job holds its lock (see "Lock files" below), or another GPU model is loading for, or answering,
   another request. A model is never taken from a request that is using it. The manager checks again every 10 s
   for up to 600 s (`render_wait_s`), then answers **503 with `Retry-After: 60`**.
   - **Fallback:** if the model has an entry in `model_fallbacks` (in `/etc/llm-manager/settings.json`), the
     request goes straight to that CPU model instead of waiting. Today `qwen4-ou-basalt-1m` falls back to
     `lfm3-vl-q8_0-cpu`. The reply then comes from the smaller model.
2. **If the GPU is free, it is cleared.** An idle ComfyUI (`comfyui.service`, `comfyui-shared.service`), any other
   GPU model and the old GPU LLM services are stopped. The manager waits for VRAM to drop, then loads the model.
   A load can take minutes.

**So:** set long client timeouts (15 min or more), and treat 503 as "try again later", not as an error. A 503 also
comes back if the model was stopped while loading because the card was handed to ComfyUI.
A model that is already loaded answers at once, even during a render.

### To ComfyUI (you must ask)

Nothing makes the LLM give way if you post a prompt straight to :8188: your job then competes for VRAM with the LLM
and fails or crawls. Before using ComfyUI:

```bash
curl -s -X POST 'http://127.0.0.1:8600/api/comfyui/start?force=true&wait=true'
```

- This drains in-flight LLM requests (up to 120 s), stops the GPU model, starts `comfyui.service` if it is down, and
  returns once ComfyUI's API answers. It works the same when ComfyUI is already running.
- **200:** go ahead. **409:** another film or affiliate render holds the GPU; try later. A render that holds its
  own lock may call this for itself: the manager sees that the caller (or a parent process) has the locked file
  open, and lets it through. **504:** ComfyUI did not come up
  in time (`comfyui_start_timeout_s`); see `journalctl -u comfyui`.
- Without `force=true` it returns 409 if an LLM is loaded, instead of stopping it.
- To free the card without starting ComfyUI, use `POST /api/gpu/yield` (returns `{"stopped": [...]}`).

**Keep the GPU between jobs.** After a start through the manager, ComfyUI is held until its first job (at most
`comfyui_start_hold_s`, 120 s). After that, an LLM request waits only while ComfyUI *has a job*: in the gap between
two jobs of a multi-step pipeline, an LLM request can stop ComfyUI and take the card. A pipeline that runs several jobs in a row must hold a lock file for its whole run (see below).

### Back to the LLM afterwards

Do nothing. The LLM is not reloaded when ComfyUI finishes. The next `/v1` request loads it, stopping the idle
ComfyUI. ComfyUI unloads its own models after `comfyui_idle_free_min` idle minutes (5 today) without stopping. To
do that now: `POST /api/comfyui/free` (409 while it has a job).

## Lock files

A pipeline that owns the GPU for longer than one ComfyUI job holds an `flock` on a file for its whole run. The
manager reads `/proc/locks` and never takes the lock itself.

| Setting | Files | While it is held |
|---|---|---|
| `render_lock_files` | `/root/temp/movie-maker-job/render_batch.sh`, `/home/director/temp/movie-maker/render_batch.sh` | LLM loads wait, **and** ComfyUI start is refused to anyone but the render itself |
| `media_hold_files` | `/home/director/temp/chat-app/server/data/gpu-hold.lock` (Kin's own; do not take it from another project) | LLM loads wait; ComfyUI may still start (the holder uses it) |
| `render_process_regex` | any process whose command line matches `render[^ ]*\.sh --env` (affiliate renders) | same as `render_lock_files` |

A new pipeline that uses ComfyUI itself should get its own file added to `media_hold_files`. Then:

```bash
exec 9>/path/to/my-gpu.lock && flock 9                    # hold for the whole run
curl -s -X POST 'http://127.0.0.1:8600/api/comfyui/start?force=true&wait=true'
# ... queue jobs on :8188 ...
# the lock is released when the process exits (or: flock -u 9)
```

Ask the owner before adding a file to these settings. They are read when the manager starts.

## Checking state

`GET /api/status` gives:

- `render`: why the GPU is busy, or `null`.
- `comfyui_status`: per unit, with `status` = `running` (its API answers), `starting`, `failed` or `stopped`.
- `comfyui_vram`: VRAM in use, `busy`, and `idle_s`.
- `running`: loaded models, with `active_requests`.
- `events`: the last 30 actions, such as "GPU needed by …", "served by fallback …" or "ComfyUI VRAM freed".

`GET /api/comfyui/status` gives the ComfyUI part only. The page on :8600 shows the same, and `/monitor` shows
requests live.

## Known limits

- `/api/comfyui/start` starts `comfyui.service` only. `comfyui-shared.service` is stopped by LLM loads but never
  started by the manager.
- `/api/comfyui/start` stops only manager-run models, not the old GPU LLM services in `gpu_conflict_units` (such
  as `fast27.service`). An LLM load does stop those.
- An LLM load stops ComfyUI rather than unloading it, so the next image job pays ComfyUI's cold start.
