# llm-manager: notes for agents

llm-manager (`llm-manager.service`, `http://127.0.0.1:8600`, LAN `http://192.168.0.207:8600`) owns the GPU on this
machine. It runs local LLMs on demand and is the only thing that should start or stop ComfyUI
(`comfyui.service`, `http://127.0.0.1:8188`) or the GPU LLM services. **An LLM and ComfyUI do not fit on the card
together.** They take turns, and the manager decides whose turn it is.
**ComfyUI goes first when both want the card** (see "Turns" below).
The exception is a profile with `"coexist": true` (`qwen4-ou-basalt-500k`), which runs beside ComfyUI, each within a VRAM
limit of its own. It needs **strict turns** (`gpu_strict_turns`) off, as it is today (see "Coexist profiles" below).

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

`model` in a `/v1` request is a profile slug, an alias, `current` (the loaded model, else the last one used),
`cloud:<name>` (a cloud provider), or `smart-llm` (the router picks the model, see "Smart LLM" below).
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

### Turns

| Situation | What happens |
|---|---|
| ComfyUI has a job, an LLM request arrives | the request waits for the queue to empty, stops ComfyUI, loads the model, answers |
| ComfyUI is idle, an LLM request arrives | ComfyUI is stopped at once, the model loads and answers |
| The LLM is answering, ComfyUI is asked for | ComfyUI waits for the running answers; new GPU LLM requests queue behind it |
| Both are waiting | ComfyUI goes first |
| Both are idle | nothing changes: whatever is loaded stays loaded |

Settings, on the page under **GPU turns** (`GET`/`PUT /api/gpu-turns`): `gpu_strict_turns`; `comfyui_wait_s` (3600, how
long an LLM request waits for ComfyUI or a media job); `comfyui_llm_wait_s` (300, how long ComfyUI waits for LLM
answers). A caller that hangs up while it waits ends its request: nothing is loaded for it.

### To an LLM (automatic)

Send the `/v1` request. If the model is not loaded, the manager loads it first:

1. **If the GPU is busy, the request waits.** Busy means ComfyUI has a job running or queued (or was started
   through the manager less than 2 minutes ago and has not run its first job yet), a film or affiliate render is
   running, a media job holds its lock (see "Lock files" below), or another GPU model is loading for, or answering,
   another request. A model is never taken from a request that is using it. A ComfyUI start that is waiting for its
   turn also counts, even when the model is loaded. The manager checks again every 2 s, for up to an hour for
   ComfyUI and media jobs (`comfyui_wait_s`) and 600 s for the rest (`render_wait_s`), then answers **503 with
   `Retry-After: 60`**.
   - **Fallback:** if the model has an entry in `model_fallbacks` (in `/etc/llm-manager/settings.json`), the
     request goes straight to that CPU model instead of waiting. The reply then comes from the smaller model. Today
     there are no entries: requests wait.
   - **Cloud fallback:** if one is set up (see "Cloud fallback" below), the request may go to a cloud LLM
     instead, before or after the CPU fallback.
2. **If the GPU is free, it is cleared.** An idle ComfyUI (`comfyui.service`, `comfyui-shared.service`), any other
   GPU model and any unit in `gpu_conflict_units` are stopped. The manager waits for VRAM to drop, then loads the model.
   A load can take minutes.

**So:** set long client timeouts (an hour if you want to wait out a long ComfyUI job), and treat 503 as "try again later", not as an error. A 503 also
comes back if the model was stopped while loading because the card was handed to ComfyUI.
A model that is already loaded answers at once, even during a render, unless ComfyUI is next in line.

## Cloud fallback

A cloud LLM can answer when the local model can't. Set it up on the :8600 page, in **Cloud fallback**
(`GET`/`PUT /api/cloud`). It is stored in `/etc/llm-manager/cloud.json` (root only, mode 0600, it holds the API
keys). The page and the API never return a key.

- **Providers** are tried in the order on the page (while the GPU is busy, `busy_provider` first if it is set):
  - **Claude subscription** (`kind: claude-code`, no key): runs `claude -p` with this machine's own Claude Code
    sign-in (`app/claude_cli.py`). It serves both endpoints, streamed or whole, with text and images. It **can't take
    `tools` or a `response_format`**, and ignores sampling settings and `stop`. It counts towards the same plan limits
    as the owner's own Claude Code sessions. Anthropic allows it for the owner's own use, **not for answering other
    people's requests**: don't point an app with other users at it.
  - **Claude API** (`kind: anthropic`, an Anthropic key). It serves `/v1/messages` as it is, and
    `/v1/chat/completions` through Anthropic's OpenAI-compatibility endpoint.
  - **OpenAI-compatible** (`kind: openai`: OpenAI, OpenRouter, DeepSeek, opencode, …). It serves
    `/v1/chat/completions` only. Its base URL is the part before `/chat/completions`.
  - **Extra headers** go to the provider with every request. opencode go refuses requests that lack
    `x-opencode-session: <name>`.
  - **Minimum output tokens** (`min_tokens`, 0 = off): a smaller `max_tokens` / `max_completion_tokens` is raised
    to it. A reasoning model (opencode go's `subq-savant-1.4-free`) thinks before it answers, so a budget sized for
    a local model (64 for the Test button) would come back empty. opencode is set to 4096.

  A provider that fails before it answers (no connection, 401-404, 429 or 5xx) passes the request to the next one.
- **`fallback`** per provider ("May stand in for local models"): only such a provider gets a request that named a local
  model, or plain `"cloud"`. It is **off for Claude**: Claude answers only `cloud:claude` and what `smart-llm` sends it.
- **When it is used:**
  - *GPU taken and the model not loaded* (`on_gpu_busy`):
    - `off` (today): never; the CPU fallback is used, or the request waits;
    - `first`: the cloud at once, before the CPU fallback;
    - `local`: the local GPU model keeps its turn — the request waits a render or ComfyUI job out and loads the
      local model as usual. The cloud answers only when the local model cannot have the card at all: GPU memory
      held outside the manager, another GPU model busy for someone else, or the `render_wait_s` wait runs out.
      **No CPU fallback is used in this mode**, whatever `model_fallbacks` says;
    - `last`: the CPU fallback first; the cloud only when there is none, instead of waiting.
  - *Local failure* (`on_error`): the model can't start, the wait for the GPU runs out (instead of the 503), or
    the engine fails before answering (no connection or a 5xx), or it answers 400 because the request does not fit
    its context (a small-context model hands a long request on).
  - *By name*: `model: "cloud"` (the first usable provider) or `"cloud:<name>"`. `GET /v1/models` lists them
    with `status: "cloud"`.
- **What changes in the request:**
  - `model` becomes the provider's model;
  - llama.cpp-only fields (`cache_prompt`, `top_k`, `min_p`, `chat_template_kwargs`, …) are dropped;
  - your manager key is never sent on, and the provider's own key is used;
  - audio is transcribed first, as for a model that can't hear.
  - **For Claude**, also:
    - `temperature`, `top_p` and `top_k` are dropped (current Claude models refuse them);
    - `thinking` is dropped unless it is `{"type": "adaptive"}`;
    - on the OpenAI-format path, `n` other than 1 and any `response_format` other than a strict `json_schema` are
      dropped.
- **Watch for it:** the cloud's answer may differ in style and cost money, and the prompt leaves this machine.
  `/monitor` shows the request with profile `cloud:<name>` and a route line ("cloud (model): why"). The
  activity log on the page says "asking cloud …".
- **Errors:** a cloud error (bad key, no credit, 400) reaches the caller with the provider's status and body.
  The page's **Test** button sends a tiny real request ("Reply with OK") to check the URL, key and model.

## Smart LLM (the router)

Ask for the model **`smart-llm`** and the manager picks the model by what is asked (`app/router.py`). It is the only way
in: **a request that names any other model is never routed.** Everything is set on the page under **Smart LLM**
(`GET`/`PUT /api/router`, stored in `/etc/llm-manager/router.json`) and applies to the next request. While smart routing
is off, `smart-llm` is the local model.

| Tier | For | Default |
|---|---|---|
| `basic` | short answers, extraction, simple rewriting | local `qwen4-ou-basalt-500k` |
| `creative-light` | captions, titles, short copy | Claude Haiku |
| `medium` | ordinary code, analysis, comparison | Claude Haiku |
| `hard` | hard reasoning, design, large code tasks | Claude Sonnet |
| `creative` | scenes, dialogue, a style | Claude Sonnet |
| `creative-major` | story, screenplay, direction, shot lists | Claude Opus, 10 per 5 hours |

- **The tier** comes from the header `x-llm-route: <tier>` if the caller sends it; else the loaded local model sorts the
  request if it is idle (0.1 s; nothing is loaded for this); else keywords and length decide. Within an hour a
  conversation (same system prompt and first message) moves up to a higher tier, but not back down.
- **When the model can't be used**, the next one down answers: Opus, Sonnet, Haiku, then the route's **local backup**
  (`backup`, a local profile; `qwen4-ou-basalt-500k` by default), which waits its turn for the GPU. When the plan's limit
  is reached, the backup answers at once, until the limit resets. Reasons: the route is off or over its cap, the Claude plan's limit (or the share of it set on the
  page) is reached, or the request has `tools` or a `response_format`. So **an agent with tools always gets the local
  model**, unless a route goes to a provider that takes tools.
- `POST /api/router/test {"text": ...}` says where a prompt would go without sending it. `/monitor` shows the decision in
  the request's route line. `/var/lib/llm-manager/router_usage.json` holds the counts (no text).

## Aborting a request

`/monitor` (the request's **Abort request…** button) and the page's Live window (✕) stop a request that is still
waiting, loading or generating: `POST /api/monitor/requests/<id>/abort {"reason": "..."}` (404 when unknown, 409
when it has already ended).
- The wait or the engine's generation stops at once. The connection to the engine or the cloud is closed. A model
  load or a transcription that has begun runs on, because stopping it halfway helps nobody.
- What the caller gets:
  - **before any answer**: HTTP **499** with `x-should-retry: false` (the OpenAI and Anthropic SDKs then don't
    retry), `x-llm-manager-aborted: 1`, and `{"type": "error", "error": {"type": "request_aborted", "code":
    "request_aborted", "message": "request aborted on the llm-manager page: <reason>"}}`;
  - **mid-stream**: a final SSE error event with that same body. Anthropic streams get `event: error`.
- **If you write a client:** treat `request_aborted` as final. Don't retry it on your own; a person stopped it on
  purpose. Report the reason. movie-maker raises `LLMAborted` and stops the project as `cancelled`.
- The request shows as `aborted` in `/monitor`.

### To ComfyUI (you must ask)

Nothing makes the LLM give way if you post a prompt straight to :8188: your job then competes for VRAM with the LLM
and fails or crawls. Before using ComfyUI:

```bash
curl -s -X POST 'http://127.0.0.1:8600/api/comfyui/start?force=true&wait=true'
```

- This waits for running LLM answers to end (up to `comfyui_llm_wait_s`, 300 s), stops the GPU model, starts
  `comfyui.service` if it is down, and returns once ComfyUI's API answers. It works the same when ComfyUI is already
  running. Set a client timeout above 300 s plus ComfyUI's start.
- **200:** go ahead. **409:** another film or affiliate render holds the GPU, or the LLM is still answering; try again
  (after the second you keep your place ahead of new LLM requests for 60 s). A render that holds its
  own lock may call this for itself: the manager sees that the caller (or a parent process) has the locked file
  open, and lets it through. **504:** ComfyUI did not come up
  in time (`comfyui_start_timeout_s`); see `journalctl -u comfyui`.
- Without `force=true` it returns 409 if an LLM is loaded, instead of stopping it.
- **A coexist model stays** (only with strict turns off): if the loaded model has `"coexist": true`, the start leaves it on
  the card and answers 200: both stay online. Only the other models are stopped.
- To free the card without starting ComfyUI, use `POST /api/gpu/yield` (returns `{"stopped": [...]}`). It gives running
  answers 120 s to end.

**Keep the GPU between jobs.** After a start through the manager, ComfyUI is held until its first job (at most
`comfyui_start_hold_s`, 120 s). After that, an LLM request waits only while ComfyUI *has a job*: in the gap between
two jobs of a multi-step pipeline, an LLM request can stop ComfyUI and take the card. A pipeline that runs several jobs in a row must hold a lock file for its whole run (see below).

### Back to the LLM afterwards

Do nothing. The LLM is not reloaded when ComfyUI finishes. The next `/v1` request loads it, stopping the idle
ComfyUI. The manager unloads ComfyUI's models after `comfyui_idle_free_min` idle minutes (5 today) without stopping it,
and after `comfyui_low_ram_idle_s` (20) idle seconds while less than `comfyui_low_ram_mib` (24576; 0 = off) of host RAM
is available: its cached models hold about 30 GB of RAM after a video job, and Kin's videos wait for 20 GiB without
telling the manager (2026-12-24: 4 minutes, until someone pressed Free VRAM). To unload them now:
`POST /api/comfyui/free` (409 while it has a job).

### Coexist profiles (`"coexist": true`)

**ComfyUI's limit follows the loaded model** (`comfyui_share_limit_mib` in settings, 15872 here; 0 = off): while a
coexist model is loaded the manager writes `COMFYUI_VRAM_LIMIT_MIB` to a drop-in in `/run` and restarts an idle
ComfyUI that lacks it; the next ComfyUI start without such a model removes it. A ComfyUI with a job is never restarted.
This replaces the fixed setting in the table below.

Works only with strict turns off (page, **GPU turns**; off today). With them on, these profiles take turns like the rest.

A coexist profile shares the card with ComfyUI instead of taking turns with it. `qwen4-ou-basalt-500k` is the one in use:
Qwen4-35B-A3B OpenUncensored (Basalt NVFP4), 512000-token context, `"idle_minutes": 0`, so it never idle-stops. The page's
profile editor has the checkbox (**Share the card with ComfyUI**), and a loaded one shows a "shares card" badge.

**Each side has a hard VRAM limit of 15872 MiB (15.5 GiB)** and does not depend on what the other holds. Two full 16 GiB
halves do not fit: about 32200 MiB of the card is usable.

| | Set in | Enforced by |
|---|---|---|
| LLM | the profile's **VRAM limit** (`vram_limit_mib`, sent as `BASALT_VRAM_LIMIT_MIB`) | our patch in `/opt/basalt-qwen4/include/basalt/core/gpu_mem_info.hpp`: the engine counts its own use against it. A rebuild or update of basalt must keep it |
| ComfyUI | `COMFYUI_VRAM_LIMIT_MIB` in `comfyui.service.d/20-full-gpu.conf`, with `--reserve-vram 17` for the weights | `ComfyUI/custom_nodes/vram_limit`: PyTorch gets no more. A job that needs more gets an out-of-memory error instead of the LLM's memory |

Measured on 2026-12-17, a MiniMax H3 video job beside ~90k-token prompts: LLM 15226 MiB at most, ComfyUI 15908, over 1 GiB
of the card free throughout.

Don't use `vram_reserve_mib` for this: it means "keep this much of the **card** free", so the model refuses requests ("KV pool
has no room") as soon as ComfyUI fills its half.

- With a limit: a `/v1` request loads the model at once, also during a ComfyUI job, and leaves ComfyUI's models alone.
- Without a limit, a coexist profile waits for a running ComfyUI job before it loads, has ComfyUI's idle models unloaded first
  (and after 1 idle minute while it runs), and a full KV pool waits for ComfyUI.
- **Out of VRAM** (any GPU model: "KV pool has no room", "out of memory"): the manager unloads ComfyUI's idle models and asks
  the engine again before the caller gets an error, at least once. This covers streams too: the start of a stream is held back
  (8 s at most) until the first words or an error. A coexist model that cannot start gets one more try the same way. ComfyUI
  with a job is never unloaded.
- `/api/comfyui/start` leaves it running: the handoff answers 200 and both stay online.
- A full-card model still takes the card over: a request for another GPU model stops it (after its in-flight
  requests; `Busy` while it answers) and stops ComfyUI too. It comes back on its next request; ComfyUI then waits
  for the next start, as always. An idle full-card model auto-stops after its `idle_minutes` (30).
- `/api/gpu/yield` and film renders still take the whole card.
- One LLM at a time: a second GPU model (coexist or not) evicts the first.

## The mkyt engine (fast27)

The mkyt engine (`/root/research/tools/qwen3-27b-5090`: C++/CUDA kernels with a Python server in front, OpenAI- and
Anthropic-compatible) runs the Qwen3.8-27B NVFP4 checkpoints. Both are **profiles**: `fast27-uncensored` (port 8602,
the `preetpatel/Qwen3.8-27B-Uncensored-NVFP4` checkpoint) and `fast27` (port 8603, the `gdnfp4` weights). The manager
runs the server as its own child process, so each gets everything a profile gets — `/v1` on demand, GPU handover, idle
auto-stop, crash restarts, abort. To set one up again, pick its weights in the page's **Library**.

There are **no LLM systemd units** any more (removed on 2026-12-13, with the old ninfer, llama.cpp and LFM3 ones; the
files are in `/etc/llm-manager/backup-20261213-services/units`). Don't add new ones: make a profile. If one is ever
needed, `system_services` and `gpu_conflict_units` in settings make the manager show it and clear it off the card.

The profiles' weights are links in the model library
(`Qwen3.8-27B-Uncensored-NVFP4/model.safetensors` and `Qwen3.8-27B-NVFP4-GDN/model-00001-of-00005.safetensors` →
the HF cache snapshots); the engine reads its settings (context limit, KV type, DFlash2, vision,
concurrent requests, VRAM budget) from the profile's options as environment variables
(`engines.json` holds the engine's own static env: `Q27_LIB`, `LD_LIBRARY_PATH`, `HF_HOME`, `HF_HUB_OFFLINE`).

Both are **vision models**: the engine's built-in vision tower is on in both profiles (`vision: "host"`), so `image_url` parts (data URLs or http(s) URLs, any format PIL reads) in a
`/v1` request reach the model as-is. The manager's `mmproj` (llama.cpp projector) is not involved.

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
- `comfyui_next`: ComfyUI is waiting for LLM answers to end and goes next, or `null`.
- `comfyui_vram`: VRAM in use, `busy`, and `idle_s`.
- `running`: loaded models, with `active_requests`.
- `events`: the last 30 actions, such as "GPU needed by …", "served by fallback …", "asking cloud …", "aborted
  from the page" or "ComfyUI VRAM freed".

`GET /api/comfyui/status` gives the ComfyUI part only. The page on :8600 shows the same, and `/monitor` shows
requests live.

## Tests

`.venv/bin/python -m unittest tests.test_manager` (2 minutes) runs a throwaway manager with fake engine, ComfyUI, cloud,
`claude` and `systemctl`. It touches nothing real.

## Known limits

- A prompt posted straight to :8188 takes no place in line; it counts once it is in ComfyUI's queue.
- `/api/comfyui/start` starts `comfyui.service` only. `comfyui-shared.service` is stopped by LLM loads but never
  started by the manager.
- `/api/comfyui/start` stops only manager-run models, not units in `gpu_conflict_units` (none today). An LLM load does
  stop those.
- An LLM load stops ComfyUI rather than unloading it, so the next image job pays ComfyUI's cold start.
