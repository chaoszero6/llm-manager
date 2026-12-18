"""LLM manager: web page + management API (/api, LAN) + OpenAI/Anthropic-compatible agent API (/v1, API key)."""
import asyncio
import json
import logging
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
import re

from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import audio, claude_cli, cloud, engines, hub, library, profiles, router, system, usage
from .downloads import DL
from .monitor import DONE, MON
from .config import LOG_DIR, SETTINGS, SETTINGS_FILE, STATIC_DIR, api_key, write_json
from .supervisor import COMFY_BASE_MIB, SUP, Busy, Gone

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")
CLIENT: httpx.AsyncClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global CLIENT
    CLIENT = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))
    SUP.cleanup_leftovers()
    library.scan(force=True)
    api_key()
    task = asyncio.create_task(SUP.loop())
    sampler = asyncio.create_task(MON.sampler())
    downloader = asyncio.create_task(DL.loop())
    log.info("LLM manager on %s:%s", SETTINGS["host"], SETTINGS["port"])
    yield
    task.cancel()
    sampler.cancel()
    downloader.cancel()
    await DL.shutdown()              # aria2c writes its control files: paused and running downloads resume later
    for slug in list(SUP.procs):
        await SUP.stop(slug, reason="manager shutting down")
    await CLIENT.aclose()


class Static(StaticFiles):
    """Not an http middleware: that would hide a caller's hang-up from the handlers (request.is_disconnected)."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"     # always ask; unchanged files answer 304
        return resp


app = FastAPI(title="LLM manager", lifespan=lifespan)
app.mount("/static", Static(directory=STATIC_DIR), name="static")


def err(status: int, msg: str) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=status)


ASSET = re.compile(r'(src|href)="/static/([\w.-]+)"')


def _page(name: str) -> HTMLResponse:
    """A page whose script and style links carry the file's modification time (?v=...): a browser that cached an
    older app.js or style.css fetches the new one the moment the file changes, without a hard reload."""
    def versioned(m):
        try:
            v = int((STATIC_DIR / m.group(2)).stat().st_mtime)
        except OSError:
            return m.group(0)
        return f'{m.group(1)}="/static/{m.group(2)}?v={v}"'
    html = ASSET.sub(versioned, (STATIC_DIR / name).read_text())
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})


@app.get("/")
async def page():
    return _page("index.html")


@app.get("/monitor")
async def monitor_page():
    return _page("monitor.html")


# ---------------- status / library ----------------
@app.get("/api/status")
async def status():
    g = await system.gpu()
    comfy = {u: await SUP.unit_status(u, "comfyui") for u in SETTINGS["comfyui_units"]}
    # "comfyui" keeps the raw systemd state for older callers; "comfyui_status" is checked (running = API answers)
    return {"time": time.time(), "gpu": g, "memory": system.memory(), "disks": system.disks(),
            "render": system.render_busy(), "comfyui": {u: c["unit_state"] for u, c in comfy.items()},
            "comfyui_status": comfy,
            "comfyui_vram": {**SUP.comfy, "auto_free_min": SETTINGS.get("comfyui_idle_free_min", 0)} if SUP.comfy else None,
            "comfyui_next": SUP.comfy_next(),      # ComfyUI waits for LLM answers to end (text), or null
            "running": [p.info() for p in SUP.procs.values() if p.status != "stopped"],
            "events": SUP.events[-30:]}


@app.get("/api/models")
async def models(rescan: bool = False):
    return library.scan(force=rescan)


@app.get("/api/engines")
async def engine_list():
    return engines.describe()


@app.get("/api/key")
async def key():
    return {"api_key": api_key(), "base_url": f"http://192.168.0.207:{SETTINGS['port']}/v1"}


# ---------------- profiles ----------------
def _profile_view(p: dict) -> dict:
    proc = SUP.procs.get(p["slug"])
    try:
        argv = engines.build(p)[0]
        cmd_error = ""
    except ValueError as e:
        argv, cmd_error = [], str(e)
    return {**p, "shares_card": profiles.shares_card(p), "status": proc.status if proc else "stopped", "error": (proc.error if proc else "") or cmd_error,
            "runtime": proc.info() if proc else None, "missing": profiles.missing_files(p), "argv": argv}


@app.get("/api/profiles")
async def profile_list():
    return [_profile_view(p) for p in profiles.all()]


@app.post("/api/profiles/preview")
async def preview(request: Request):
    body = await request.json()
    try:
        p = profiles.validate({**body, "slug": body.get("slug") or "preview"}, existing_slug=body.get("slug") or "preview")
        return {"argv": engines.build(p)[0]}
    except ValueError as e:
        return err(400, str(e))


@app.post("/api/profiles")
async def profile_create(request: Request):
    try:
        p = profiles.validate(await request.json())
    except ValueError as e:
        return err(400, str(e))
    profiles.save(p)
    SUP.note(f"profile {p['slug']} created")
    return _profile_view(p)


@app.put("/api/profiles/{slug}")
async def profile_update(slug: str, request: Request):
    if not profiles.get(slug):
        return err(404, "no such profile")
    body = await request.json()
    body["slug"] = slug
    try:
        p = profiles.validate(body, existing_slug=slug)
    except ValueError as e:
        return err(400, str(e))
    profiles.save(p)
    SUP.note(f"profile {slug} saved" + (" (restart it to apply)" if SUP.status(slug) == "running" else ""))
    return _profile_view(p)


@app.delete("/api/profiles/{slug}")
async def profile_delete(slug: str):
    await SUP.stop(slug, reason="profile deleted")
    SUP.procs.pop(slug, None)
    profiles.delete(slug)
    SUP.note(f"profile {slug} deleted")
    return {"ok": True}


@app.post("/api/profiles/{slug}/{action}")
async def profile_action(slug: str, action: str):
    if not profiles.get(slug):
        return err(404, "no such profile")
    try:
        if action == "stop":
            await SUP.stop(slug)
        elif action == "start":
            await SUP.start(slug)
        elif action == "restart":
            await SUP.stop(slug, reason="restart")
            await SUP.start(slug)
        else:
            return err(400, "action must be start, stop or restart")
    except Busy as e:
        return err(409, f"GPU busy: {e}")
    except ValueError as e:
        return err(400, str(e))
    return _profile_view(profiles.get(slug))


@app.get("/api/profiles/{slug}/logs")
async def profile_logs(slug: str, lines: int = 300):
    f = LOG_DIR / f"{slug}.log"
    if not f.exists():
        return Response("(no log yet)", media_type="text/plain")
    with open(f, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 512 * 1024))
        data = fh.read().decode(errors="replace").replace("\r", "\n")
    return Response("\n".join(data.splitlines()[-lines:]), media_type="text/plain")


# ---------------- monitor ----------------
@app.get("/api/monitor")
async def monitor_state(since: float = 0):
    return {"time": time.time(), "served": MON.served, "requests": [r.summary() for r in MON.records],
            "stats": MON.stats(), "samples": [s for s in MON.samples if s["t"] > since],
            "running": [p.info() | {"argv": None} for p in SUP.procs.values() if p.status != "stopped"]}


@app.get("/api/monitor/mini")
async def monitor_mini():
    """The small live panel on the main page: the last 3 minutes of samples and the last few requests."""
    recs = list(MON.records)
    return {"time": time.time(), "served": MON.served, "samples": list(MON.samples)[-90:],
            "active": sum(r.state not in DONE for r in recs), "recent": [r.summary() for r in recs[:6]]}


@app.get("/api/monitor/requests/{rid}")
async def monitor_request(rid: str):
    r = MON.get(rid)
    return r.detail() if r else err(404, "request no longer retained")


# ---------------- cloud fallback ----------------
@app.get("/api/cloud")
async def cloud_get():
    return cloud.public()


@app.put("/api/cloud")
async def cloud_put(request: Request):
    """{on_gpu_busy, on_error, providers: [{slug, name, kind, base_url, model, enabled, api_key?, clear_key?}]}.
    A provider sent without api_key keeps the stored one. Keys are never sent back."""
    try:
        d = cloud.update(await request.json())
    except (ValueError, TypeError, AttributeError) as e:
        return err(400, str(e))
    SUP.note("cloud fallback settings changed")
    return cloud.public(d)


@app.post("/api/cloud/test")
async def cloud_test(request: Request):
    """{"slug": provider}: a tiny real request ("Reply with OK") to check the URL, key and model."""
    slug = str((await request.json()).get("slug") or "")
    p = cloud.get(slug)
    if not p:
        return err(404, f"no provider {slug}")
    if p["kind"] == claude_cli.KIND:
        t0, (path, body) = time.time(), cloud.test_body(p)
        try:
            a = await claude_cli.ask({**p, "effort": "low"}, path, body)
        except claude_cli.CliError as e:
            return {"ok": False, "error": str(e)}
        try:
            data = json.loads(b"".join([c async for c in a.aiter_raw()]))
        finally:
            await a.aclose()
        usage.record(p["slug"], p["kind"], p["model"])
        return {"ok": True, "status": 200, "ms": round((time.time() - t0) * 1000), "model": p["model"],
                "text": "".join(b.get("text", "") for b in data["content"])[:200]}
    if not p.get("api_key"):
        return err(400, f"{slug} has no API key")
    path, body = cloud.test_body(p)
    url, headers, body = cloud.prepare(p, path, body, {})
    t0 = time.time()
    try:
        r = await CLIENT.post(url, json=body, headers=headers, timeout=httpx.Timeout(120, connect=10))
    except httpx.HTTPError as e:
        return {"ok": False, "error": f"no answer: {type(e).__name__} {e}"[:400]}
    ms = round((time.time() - t0) * 1000)
    try:
        data = r.json()
    except ValueError:
        data = {}
    if r.status_code >= 400:
        return {"ok": False, "status": r.status_code, "ms": ms, "error": r.text[:400]}
    if p["kind"] == "anthropic":
        text = "".join(b.get("text", "") for b in data.get("content", []) if isinstance(b, dict))
    else:
        text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {"ok": True, "status": r.status_code, "ms": ms, "text": str(text)[:200], "model": data.get("model")}


# ---------------- smart-llm: the router ----------------
@app.get("/api/router")
async def router_get():
    return router.view()


@app.put("/api/router")
async def router_put(request: Request):
    """{enabled, allow_claude, classifier, claude_cap_5h, claude_max_5h_pct, claude_max_week_pct, tiers: {<tier>:
    {enabled, provider, model, effort, cap_5h, keywords}}}; what is left out stays as it is."""
    try:
        router.update(await request.json())
    except (ValueError, TypeError, AttributeError) as e:
        return err(400, str(e))
    SUP.note("smart-llm settings changed")
    return router.view()


@app.post("/api/router/reset")
async def router_reset():
    router.reset()
    SUP.note("smart-llm settings reset to the defaults")
    return router.view()


@app.post("/api/router/test")
async def router_test(request: Request):
    """{"text": ..., "system"?: ..., "tools"?: true}: where such a request would go. It is not sent anywhere."""
    d = await request.json()
    if not isinstance(d, dict) or not str(d.get("text") or "").strip():
        return err(400, "text is empty")
    body = {"messages": [{"role": "system", "content": str(d.get("system") or "")},
                         {"role": "user", "content": str(d["text"])}]}
    if d.get("tools"):
        body["tools"] = [{}]
    r = await router.decide("chat/completions", body, "", SUP, CLIENT, remember=False)
    return {"tier": r["tier"], "why": r["why"], "skipped": r["skipped"],
            "order": [f"{p['name']}: {p['model']}" for p in r["cloud"]] + [f"local: {r['local'] or 'the current model'}"]}


@app.post("/api/monitor/requests/{rid}/abort")
async def monitor_abort(rid: str, request: Request):
    """Reject a request that is still in flight: it stops waiting (for the GPU, a model load or a transcription)
    or generating, and its caller gets ABORT_STATUS with a request_aborted error that the SDKs don't retry."""
    try:
        body = await request.json()
    except ValueError:
        body = {}
    reason = str((body or {}).get("reason") or "") if isinstance(body, dict) else ""
    r = MON.get(rid)
    if r is None:
        return err(404, "request no longer retained")
    if r.state in DONE:
        return err(409, f"request {rid} already ended ({r.state})")
    MON.abort(rid, reason)
    SUP.note(f"request {rid} ({r.profile or r.model_name}) aborted from the page" + (f": {reason}" if reason else ""))
    return {"ok": True, "id": rid}


@app.post("/api/monitor/clear")
async def monitor_clear():
    MON.clear()
    return {"ok": True}


# ---------------- GPU / ComfyUI / system services ----------------
GPU_TURNS = {"comfyui_wait_s": 86400, "comfyui_llm_wait_s": 3600}      # seconds, and the most each may be


@app.get("/api/gpu-turns")
async def gpu_turns():
    return {"gpu_strict_turns": bool(SETTINGS["gpu_strict_turns"]), **{k: SETTINGS[k] for k in GPU_TURNS}}


@app.put("/api/gpu-turns")
async def gpu_turns_put(request: Request):
    """{gpu_strict_turns, comfyui_wait_s, comfyui_llm_wait_s}, saved in settings.json and used at once."""
    d = await request.json()
    if not isinstance(d, dict):
        return err(400, "expected an object")
    new = {}
    for k, most in GPU_TURNS.items():
        if k in d:
            try:
                new[k] = int(d[k])
            except (TypeError, ValueError):
                return err(400, f"{k} must be a whole number of seconds")
            if not 0 <= new[k] <= most:
                return err(400, f"{k} must be 0..{most}")
    if "gpu_strict_turns" in d:
        new["gpu_strict_turns"] = bool(d["gpu_strict_turns"])
    SETTINGS.update(new)
    write_json(SETTINGS_FILE, SETTINGS)
    SUP.note("GPU turn settings changed")
    return await gpu_turns()


@app.post("/api/gpu/yield")
async def gpu_yield():
    return {"stopped": await SUP.yield_gpu(reason="GPU yield requested by another pipeline")}


@app.get("/api/comfyui")
async def comfyui_state():
    return {u: await system.unit_state(u) for u in SETTINGS["comfyui_units"]}


@app.get("/api/comfyui/status")
async def comfyui_status():
    """Checked state per unit: status is starting | running | stopping | stopped | failed; running only once
    ComfyUI's API answers."""
    return {u: await SUP.unit_status(u, "comfyui") for u in SETTINGS["comfyui_units"]}


@app.post("/api/comfyui/free")
async def comfyui_free():
    """Unload ComfyUI's models now (refused with 409 while it has a job). Returns VRAM before/after."""
    try:
        res = await SUP.comfy_free("requested from the page")
    except Busy as e:
        return err(409, str(e))
    except ValueError as e:
        return err(400, str(e))
    except httpx.HTTPError as e:
        return err(502, f"ComfyUI did not take /free: {e}")
    return res if res["freed"] else err(500, f"VRAM did not drop: {res['before_mib']} → {res['after_mib']} MiB")


@app.post("/api/comfyui/auto-free")
async def comfyui_auto_free(body: dict):
    """{"minutes": n}: unload ComfyUI's models after n idle minutes; 0 turns it off. Saved in settings.json."""
    try:
        n = int(body.get("minutes"))
    except (TypeError, ValueError):
        return err(400, "minutes must be a whole number")
    if not 0 <= n <= 1440:
        return err(400, "minutes must be 0..1440")
    SETTINGS["comfyui_idle_free_min"] = n
    write_json(SETTINGS_FILE, SETTINGS)
    return {"minutes": n}


@app.post("/api/comfyui/{verb}")
async def comfyui(verb: str, request: Request, force: bool = False, wait: bool = False):
    """start returns at once (status "starting" until the API answers); with wait=true it returns once ComfyUI
    answers, or 504 if it did not. stop returns once the service is checked to be gone.
    With force=true a start first waits for running LLM answers to end (comfyui_llm_wait_s, then 409).
    A render that holds its lock may start ComfyUI for itself: the caller is looked up from the connection."""
    unit = SETTINGS["comfyui_units"][0]
    if verb not in ("start", "stop"):
        return err(400, "start or stop")
    if verb == "start":
        c = request.client
        caller = await asyncio.to_thread(system.peer_pid, c.host if c else None, c.port if c else None)
        try:
            ok = await SUP.comfy_start(unit, force=force, wait=wait, caller=caller, gone=request.is_disconnected)
        except Gone:
            return err(ABORT_STATUS, "the caller hung up")
        except Busy as e:
            return err(409, f"GPU busy: {e}")
        except ValueError as e:
            return err(409, str(e))
    else:
        ok = await SUP.unit_stop(unit, reason="stop requested")
    st = await SUP.unit_status(unit, "comfyui")
    if not ok:
        return err(504 if verb == "start" and wait else 500, st["error"] or f"{verb} failed")
    return {unit: st["unit_state"], "status": st}


@app.get("/api/system-services")
async def services():
    out = []
    for s in SETTINGS["system_services"]:
        if await system.unit_exists(s["unit"]):
            st = await SUP.unit_status(s["unit"], "llm")
            out.append({**s, **st, "state": st["unit_state"]})
    return out


def _known_unit(unit: str) -> bool:
    return unit in {s["unit"] for s in SETTINGS["system_services"]}


@app.post("/api/system-services/{unit}/{verb}")
async def service_action(unit: str, verb: str):
    if not _known_unit(unit):
        return err(404, "not a managed service")
    gpu = next(s["gpu"] for s in SETTINGS["system_services"] if s["unit"] == unit)
    if verb in ("start", "restart") and gpu:
        busy = system.render_busy()
        if busy:
            return err(409, f"GPU busy: {busy}")
        await SUP.yield_gpu(reason=f"{unit} started from the page")
    if verb not in ("start", "stop", "restart"):
        return err(400, "start, stop or restart")
    ok = True
    if verb in ("stop", "restart"):
        ok = await SUP.unit_stop(unit, reason=f"{verb} requested")
    if ok and verb in ("start", "restart"):
        ok = await SUP.unit_start(unit, "llm")
    st = await SUP.unit_status(unit, "llm")
    return {"unit": unit, "state": st["unit_state"], "status": st, "rc": 0 if ok else 1,
            "output": "" if ok else st["error"] or f"{verb} failed"}


@app.get("/api/system-services/{unit}/logs")
async def service_logs(unit: str, lines: int = 300):
    if not _known_unit(unit) and unit not in SETTINGS["comfyui_units"]:
        return err(404, "not a managed service")
    return Response(await system.journal(unit, lines), media_type="text/plain")


# ---------------- Hugging Face: search, browse, download ----------------
@app.get("/api/hub/search")
async def hub_search(q: str = "", kind: str = "any", sort: str = "downloads", limit: int = 30):
    try:
        return await hub.search(q, kind, sort, limit)
    except httpx.HTTPError as e:
        return err(502, f"Hugging Face did not answer: {e}")


@app.get("/api/hub/repo")
async def hub_repo(id: str):
    try:
        return await hub.repo(id)
    except ValueError as e:
        return err(400, str(e))
    except httpx.HTTPError as e:
        return err(502, f"Hugging Face did not answer: {e}")


@app.get("/api/downloads")
async def downloads():
    return DL.view()


@app.post("/api/downloads")
async def downloads_add(request: Request):
    """{repo, storage: hdd|ssd, files: [{path, folder}]}; folder is a ComfyUI models folder or llm/<name>."""
    body = await request.json()
    try:
        added = await DL.add(body.get("repo", ""), body.get("files") or [], body.get("storage", "hdd"))
    except (ValueError, PermissionError) as e:
        return err(400, str(e))
    except httpx.HTTPError as e:
        return err(502, f"Hugging Face did not answer: {e}")
    SUP.note(f"queued {len(added)} download(s) from {body.get('repo')}")
    return {"added": added}


@app.post("/api/downloads/{did}/{verb}")
async def downloads_action(did: str, verb: str):
    if verb not in ("pause", "cancel", "resume", "remove"):
        return err(400, "pause, resume or remove")
    try:
        return DL.action(did, verb)
    except KeyError:
        return err(404, "no such download")
    except ValueError as e:
        return err(409, str(e))


# ---------------- agent API ----------------
def _authorized(request: Request) -> bool:
    k = api_key()
    auth = request.headers.get("authorization", "")
    return auth == f"Bearer {k}" or request.headers.get("x-api-key") == k


@app.get("/v1/models")
async def v1_models(request: Request):
    if not _authorized(request):
        return err(401, "invalid API key")
    data = []
    cur = SUP.current_slug()
    if cur:
        data.append({"id": profiles.CURRENT, "object": "model", "owned_by": "llm-manager", "profile": cur,
                     "status": SUP.status(cur)})
    for p in profiles.all():
        for name in [p["slug"]] + p.get("aliases", []):
            data.append({"id": name, "object": "model", "owned_by": "llm-manager", "profile": p["slug"],
                         "status": SUP.status(p["slug"])})
    data.append({"id": profiles.SMART, "object": "model", "owned_by": "llm-manager", "profile": "",
                 "status": "router" if router.load()["enabled"] else "router off: local model"})
    cps = [p for p in cloud.load()["providers"] if cloud.ready(p)]
    if auto := [p for p in cps if cloud.may_fall_back(p)]:
        data.append({"id": "cloud", "object": "model", "owned_by": "llm-manager",
                     "profile": cloud.PREFIX + auto[0]["slug"], "status": "cloud"})
    for p in cps:
        data.append({"id": cloud.PREFIX + p["slug"], "object": "model", "owned_by": "llm-manager",
                     "profile": cloud.PREFIX + p["slug"], "status": "cloud", "upstream_model": p["model"]})
    return {"object": "list", "data": data}


MAX_UPLOAD = 2 * 2**30


@app.post("/v1/audio/transcriptions")
async def v1_transcriptions(request: Request):
    """OpenAI's speech-to-text API: multipart with `file` (any audio or video ffmpeg reads), and optionally
    `language` and `response_format` (json, the default, or text). `model` is accepted and ignored: the
    audio_transcriber profile answers. Long files are transcribed in chunks; this can take a while."""
    if not _authorized(request):
        return err(401, "invalid API key")
    t = audio.transcriber()
    if not t:
        return err(503, "no audio_transcriber is set in settings")
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
        return err(413, f"file larger than {MAX_UPLOAD // 2**30} GiB")
    try:
        form = await request.form(max_files=1, max_fields=20)
    except Exception as e:                           # noqa: BLE001 - starlette raises several kinds here
        return err(400, f"expected multipart/form-data with a file field: {e}")
    up = form.get("file")
    if not hasattr(up, "read"):
        return err(400, "the form needs a file field")
    lang = str(form.get("language") or "").strip()[:40]
    fmt = str(form.get("response_format") or "json")
    name = re.sub(r"[^\w.+-]", "_", os.path.basename(up.filename or "upload"))[-80:] or "upload"
    audio.TMP.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=audio.TMP) as d:
            src = Path(d) / name
            with open(src, "wb") as f:
                await asyncio.to_thread(shutil.copyfileobj, up.file, f, 16 * 2**20)
            size = src.stat().st_size
            res = await audio.transcribe_file(src, t, SUP, CLIENT, language=lang)
    except audio.AudioError as e:
        return err(400, str(e))
    except Busy as e:
        return err(503, f"audio transcriber busy: {e}; try again later")
    except (ValueError, RuntimeError, asyncio.TimeoutError) as e:
        return err(502, f"transcription by {t['slug']} failed: {e}")
    finally:
        await form.close()
    SUP.note(f"transcribed {name} ({size / 2**20:.1f} MiB, {res['duration']:.0f} s of audio, {res['chunks']} "
             f"chunk(s)) with {t['slug']} in {res['seconds']:.0f} s")
    if fmt == "text":
        return PlainTextResponse(res["text"] + "\n")
    return res


PASS_HEADERS = ("content-type", "accept", "anthropic-version", "anthropic-beta")


# ---------------- aborting a request from the page ----------------
# The caller gets HTTP 499 with `x-should-retry: false` (the OpenAI and Anthropic SDKs then don't retry) and
# `x-llm-manager-aborted: 1`, and an error of type `request_aborted` in both the OpenAI and the Anthropic shape.
# A stream that has already started ends with an error event instead.
ABORT_STATUS = 499
ABORT_HEADERS = {"x-should-retry": "false", "x-llm-manager-aborted": "1"}


class Aborted(Exception):
    pass


def _abort_message(rec) -> str:
    return "request aborted on the llm-manager page" + (f": {rec.abort_reason}" if rec.abort_reason else "")


def _abort_error(rec) -> dict:
    return {"type": "error", "error": {"type": "request_aborted", "code": "request_aborted",
                                       "message": _abort_message(rec)}}


def _abort_event(rec, path: str) -> bytes:
    data = json.dumps(_abort_error(rec), ensure_ascii=False)
    if path.rstrip("/").endswith("messages"):          # Anthropic streams name their events
        return f"event: error\ndata: {data}\n\n".encode()
    return f"data: {data}\n\n".encode()


async def _or_abort(rec, aw, cancel: bool = True):
    """Await `aw` unless the request is aborted first; then raise Aborted. With cancel=False the work (a model
    load, a transcription) carries on in the background, since stopping it halfway helps nobody."""
    task = asyncio.ensure_future(aw)
    stop = asyncio.ensure_future(rec.abort_event.wait())
    try:
        done, _ = await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        task.cancel()
        raise
    finally:
        stop.cancel()
    if task in done:
        try:
            return task.result()
        except Gone:
            raise Aborted from None
    if cancel:
        task.cancel()
    else:
        task.add_done_callback(lambda t: t.cancelled() or t.exception())   # collect it quietly
    raise Aborted


class _Head:
    """The start of a streamed answer, held back until it says something: the engine sends "no room" inside a stream
    it already answered 200 to, and that can only be tried again while the caller has not been sent anything."""

    HOLD_S = 8.0          # then the stream goes on as it is: a long prompt must not look dead to the caller

    def __init__(self, upstream):
        self.upstream, self.chunks, self.error = upstream, [], ""
        self.it, self.next = upstream.aiter_raw().__aiter__(), None

    async def read(self) -> "_Head":
        buf, deadline = b"", time.time() + self.HOLD_S
        while (left := deadline - time.time()) > 0:
            self.next = self.next or asyncio.ensure_future(self.it.__anext__())
            done, _ = await asyncio.wait({self.next}, timeout=left)
            if not done or self.next.exception():        # time is up, or the end or a break: rest() tells the caller
                break
            self.chunks.append(self.next.result())
            self.next = None
            *lines, buf = (buf + self.chunks[-1]).split(b"\n")
            if any(self._tells(x.strip()) for x in lines):
                break
        return self

    def _tells(self, line: bytes) -> bool:
        """True for an error (kept in self.error) or the first piece of the answer, not for what comes before them."""
        if not line.startswith(b"data:"):
            return False                                 # a keep-alive, an event name, a blank line
        try:
            ev = json.loads(line[5:])
        except ValueError:
            return True
        if not isinstance(ev, dict):
            return True
        self.error = _error_text(line[5:]) or (str(ev.get("message") or "") if ev.get("type") == "error" else "")
        if self.error:
            return True
        if "choices" in ev:
            return any(c.get("text") or c.get("finish_reason") or any(v for k, v in (c.get("delta") or {}).items() if k != "role")
                       for c in ev["choices"] or [])
        return ev.get("type") not in ("message_start", "ping", "response.created", "response.in_progress", "response.queued")

    async def rest(self):
        for c in self.chunks:
            yield c
        try:
            if self.next:
                yield await self.next
            while True:
                yield await self.it.__anext__()
        except StopAsyncIteration:
            return

    async def close(self) -> None:
        if self.next and not self.next.done():
            self.next.cancel()
            await asyncio.wait({self.next})
        await self.upstream.aclose()


def _relay(rec, upstream, path: str, label: str, on_chunk=None, on_end=None, head: _Head | None = None) -> StreamingResponse:
    """Stream the upstream answer to the caller, feeding the monitor; an abort from the page ends it."""
    is_sse = rec.stream or "text/event-stream" in upstream.headers.get("content-type", "")

    async def relay():
        outcome = "disconnected"
        chunks = head.rest() if head else upstream.aiter_raw().__aiter__()
        stop = asyncio.ensure_future(rec.abort_event.wait())
        nxt = None
        try:
            while True:
                nxt = asyncio.ensure_future(chunks.__anext__())
                done, _ = await asyncio.wait({nxt, stop}, return_when=asyncio.FIRST_COMPLETED)
                if nxt not in done:              # aborted mid-answer: end the stream with an error event
                    nxt.cancel()
                    outcome = "aborted"
                    if is_sse:
                        yield _abort_event(rec, path)
                    break
                try:
                    chunk = nxt.result()
                except StopAsyncIteration:
                    outcome = "completed"
                    break
                if on_chunk:
                    on_chunk()
                MON.feed(rec, chunk)
                yield chunk
        except httpx.HTTPError as e:
            outcome = "error"
            rec.error = f"{label} stream broke: {e}"
            raise
        finally:
            stop.cancel()
            if nxt is not None and not nxt.done():
                nxt.cancel()
            await upstream.aclose()
            if on_end:
                on_end()
            rec.finish(outcome, _abort_message(rec) if outcome == "aborted" else "")

    return StreamingResponse(relay(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type", "application/json"))


# answers that say "this provider won't serve you" (no plan, bad key, unknown model, rate limit): the next one is asked
PASS_ON = {401, 402, 403, 404, 408, 429}


async def _try_cloud(request: Request, path: str, body: dict, rec, cands: list[dict], why: str, fail, aborted,
                     errors: list[str], more: bool = False):
    """Send the request to the cloud providers in order; the first that answers is relayed. Returns None when none
    did. With `more` (something else can still serve the request) the last provider's refusal is not passed on."""
    if rec.audio is None:                      # a cloud API takes no input_audio: transcribe it first
        t = audio.transcriber_for(path, body, cloud.PREFIX + cands[0]["slug"])
        if t:
            rec.state = "transcribing"
            try:
                rec.audio = await _or_abort(rec, audio.transcribe(body, t, SUP, CLIENT), cancel=False)
            except Aborted:
                return aborted()
            except Busy as e:
                return fail(503, f"audio transcriber busy: {e}; try again later", {"Retry-After": "60"})
            except (audio.AudioError, ValueError, RuntimeError, asyncio.TimeoutError) as e:
                return fail(502, f"audio transcription by {t['slug']} failed: {e}")
    for i, p in enumerate(cands):
        last = not more and i == len(cands) - 1
        rec.profile, rec.state = cloud.PREFIX + p["slug"], "generating"
        rec.route = f"cloud ({p['model']}): {why}"
        SUP.note(f"request {rec.id}: {why}; asking cloud {p['name']} ({p['model']})")
        try:
            if p["kind"] == claude_cli.KIND:
                upstream = await _or_abort(rec, claude_cli.ask(p, path, body))
            else:
                url, headers, b = cloud.prepare(p, path, body, request.headers)
                req = CLIENT.build_request("POST", url, json=b, headers=headers)
                upstream = await _or_abort(rec, CLIENT.send(req, stream=True))
        except Aborted:
            return aborted()
        except claude_cli.CliError as e:
            errors.append(f"{p['slug']} ({p['model']}): {e}")
            continue
        except httpx.HTTPError as e:
            errors.append(f"{p['slug']}: no answer ({type(e).__name__})")
            continue
        if (upstream.status_code in PASS_ON or upstream.status_code >= 500) and not last:
            errors.append(f"{p['slug']}: HTTP {upstream.status_code}")
            await upstream.aclose()
            continue
        usage.record(p["slug"], p["kind"], p["model"], p.get("tier", ""))
        rec.http_status = upstream.status_code
        rec.upstream_at = time.time()
        if upstream.status_code >= 400:
            log.info("cloud %s answered %s for %s", p["slug"], upstream.status_code, rec.id)
        return _relay(rec, upstream, path, f"cloud {p['slug']}")
    return None


async def _serve_cloud(request: Request, path: str, body: dict, rec, cands: list[dict], why: str, fail, aborted):
    """The cloud is the last thing to try: answer from it, or fail."""
    errors: list[str] = []
    r = await _try_cloud(request, path, body, rec, cands, why, fail, aborted, errors)
    return r if r is not None else fail(502, "the cloud failed: " + "; ".join(errors))


_CONTEXT_FULL = re.compile(r"context (size|length|window)|exceeds? the (available )?context|too many tokens|"
                           r"maximum context|prompt is too long|n_ctx", re.I)
_KV_ROOM = "asking again continues it"     # the engine's promise: a full KV pool keeps the conversation, a re-ask continues it
# any engine error that says the VRAM ran out, a full KV pool with no running request to wait for included
_NO_VRAM = re.compile(r"KV pool ha[sd] no room|out of (device |GPU |CUDA )?memory|\bno VRAM\b", re.I)


def _error_text(raw: bytes) -> str:
    """The engine's error message in an answer body ({"error": ...}), "" when the body carries none."""
    try:
        body = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    e = body.get("error")
    if isinstance(e, dict):
        e = e.get("message") or ""
    return str(e or "")


@app.post("/v1/{path:path}")
async def v1_proxy(path: str, request: Request):
    if not _authorized(request):
        return err(401, "invalid API key")
    try:
        body = await request.json()
    except ValueError:
        return err(400, "body must be JSON")
    if not isinstance(body, dict):
        return err(400, "body must be a JSON object")
    name = str(body.get("model") or "").strip()
    rec = MON.begin(path, body, name or profiles.CURRENT)
    watch = asyncio.create_task(_watch_gone(request, rec))
    try:
        return await _answer(path, request, body, name, rec)
    finally:
        watch.cancel()                         # the response listens for the hang-up itself from here on
        await asyncio.gather(watch, return_exceptions=True)


async def _watch_gone(request: Request, rec) -> None:
    """A caller that hangs up while its request waits (for the GPU, a load, a whole answer) ends the request: no model
    is loaded and nothing is generated for nobody."""
    while not await request.is_disconnected():
        await asyncio.sleep(1)
    rec.gone = True
    rec.abort_event.set()


async def _answer(path: str, request: Request, body: dict, name: str, rec):
    def fail(status: int, msg: str, headers: dict | None = None) -> JSONResponse:
        rec.http_status = status
        rec.finish("error", msg)
        return JSONResponse({"error": msg}, status_code=status, headers=headers)

    def aborted() -> JSONResponse:
        rec.http_status = ABORT_STATUS
        if rec.gone:
            rec.finish("disconnected")
            return JSONResponse({"error": "the caller hung up"}, status_code=ABORT_STATUS)
        rec.finish("aborted", _abort_message(rec))
        log.info("request %s aborted from the page", rec.id)
        return JSONResponse(_abort_error(rec), status_code=ABORT_STATUS, headers=ABORT_HEADERS)

    async def to_cloud(why: str, cands: list[dict]):
        return await _serve_cloud(request, path, body, rec, cands, why, fail, aborted)

    if cloud.is_cloud_name(name):              # the caller asked for the cloud itself
        cands = cloud.usable(path, name, body)
        if not cands:
            return fail(404, f"no usable cloud provider for '{name}' on /v1/{path}: set one up on the :8600 page. "
                             f"(Claude through the subscription can't take tools or a response_format, and answers "
                             f"plain \"cloud\" only if it may stand in for local models.)")
        return await to_cloud("asked for by name", cands)
    pol = cloud.policy()

    def cloud_on_error() -> list[dict]:
        return cloud.usable(path, body=body) if pol["on_error"] else []

    def local_cloud() -> list[dict]:
        """on_gpu_busy "local": the cloud stands in when the local GPU model can't have the GPU at all (no CPU
        fallback), whether that shows before the load (GPU held elsewhere) or as Busy/timeout during it."""
        return cloud.usable(path, body=body, busy=True) if pol["on_gpu_busy"] == "local" else []

    async def hear(slug: str):
        """Audio for a model that cannot hear: transcribe it on the CPU. Returns a response if that ended the request."""
        t = audio.transcriber_for(path, body, slug)
        if not t:
            return None
        state, rec.state = rec.state, "transcribing"
        try:
            rec.audio = await _or_abort(rec, audio.transcribe(body, t, SUP, CLIENT), cancel=False)
        except Aborted:
            return aborted()
        except Busy as e:
            return fail(503, f"audio transcriber busy: {e}; try again later", {"Retry-After": "60"})
        except (audio.AudioError, ValueError, RuntimeError, asyncio.TimeoutError) as e:
            return fail(502, f"audio transcription by {t['slug']} failed: {e}")
        rec.state = state
        a = rec.audio
        SUP.note(f"{a['clips']} audio clip(s) for {slug} transcribed by {t['slug']} ({a['cached']} cached, {a['seconds']} s)")
        return None

    if profiles.is_smart(name):                # the only way into the router: a model named directly is used as named
        if (r := await hear(profiles.SMART)) is not None:
            return r
        try:
            d = await _or_abort(rec, router.decide(path, body, request.headers.get(router.HEADER, ""), SUP, CLIENT))
        except Aborted:
            return aborted()
        label = f"{profiles.SMART}: {d['tier'] + ', ' if d['tier'] else ''}{d['why']}"
        errors = list(d["skipped"])
        local = d["local"] or SUP.current_slug()
        p = profiles.get(local) if local else None
        if d["cloud"]:
            r = await _try_cloud(request, path, body, rec, d["cloud"], label, fail, aborted, errors, more=bool(p))
            if r is not None:
                return r
        if not p:
            return fail(503, f"{label}; no local model to use" + (f" ({'; '.join(errors)})" if errors else ""))
        rec.route = f"{label} → {p['slug']}" + (f" ({'; '.join(errors)})" if errors else "")
        rec.state = "queued"
        SUP.note(f"request {rec.id}: {rec.route}")
    elif name in ("", profiles.CURRENT):
        slug = SUP.current_slug()
        p = profiles.get(slug) if slug else None
        if not p:
            return fail(503, "no model is loaded and none was used before: start one on the :8600 page")
    else:
        p = profiles.by_model_name(name)
        if not p:
            return fail(404, f"unknown model '{name}'; GET /v1/models lists them")
    rec.profile = p["slug"]
    if SUP.status(p["slug"]) != "running":
        rec.state = "loading"
    t0 = time.time()
    gone = rec.abort_event.is_set
    # ComfyUI comes first: the GPU LLM yields to media and renders, and to a ComfyUI that is next in line. The request
    # then waits its turn, unless the settings send it to the cloud or a CPU fallback profile instead.
    proc = None
    route = rec.route
    local_gpu = pol["on_gpu_busy"] == "local"       # stay on the GPU; the cloud only when it can't have it
    busy_now = await SUP.gpu_wait(p)
    if busy_now:
        rec.state = "loading"
        rec.route = "; ".join(x for x in (route, f"waiting: {busy_now}") if x)
    if pol["on_gpu_busy"] == "first" and busy_now:
        if busy_cands := cloud.usable(path, body=body, busy=True):
            return await to_cloud(f"{p['slug']} could not take the GPU", busy_cands)
    if busy_now and not local_gpu:                 # "off" and "last": a CPU fallback first, not a cloud
        fb = SETTINGS.get("model_fallbacks", {}).get(p["slug"])
        fp = profiles.get(fb) if fb else None
        if fp:
            try:
                proc = await _or_abort(rec, SUP.ensure(fp["slug"], gone), cancel=False)
                SUP.note(f"{p['slug']} could not take the GPU; served by fallback {fp['slug']}")
                p, rec.profile = fp, fp["slug"]
            except Aborted:
                return aborted()
            except (Busy, ValueError, RuntimeError, asyncio.TimeoutError) as e:
                log.info("fallback %s failed: %s", fp["slug"], e)
                proc = None
        if proc is None and pol["on_gpu_busy"] == "last":
            if busy_cands := cloud.usable(path, body=body, busy=True):     # no CPU fallback could serve it
                return await to_cloud(f"{p['slug']} could not take the GPU", busy_cands)
    # audio for a model that cannot hear: transcribe it on the CPU first, before the model is loaded or used
    if (r := await hear(p["slug"])) is not None:
        return r
    async def free_comfy() -> str | None:
        """The engine ran out of VRAM: unload ComfyUI's idle models before the request is tried again. "freed" when
        they gave memory back. "busy" while ComfyUI has a job, which is waited out (up to comfyui_wait_s); a model with
        a VRAM limit of its own does not need that. None when ComfyUI is not running or holds nothing to give."""
        c = await SUP.comfy_poll()
        if c and not c["busy"] and c["vram_mib"] <= COMFY_BASE_MIB:
            return None
        try:
            return "freed" if c and (await SUP.comfy_free(f"{p['slug']} ran out of VRAM"))["freed"] else None
        except Busy:
            return None if profiles.own_budget(p) else "busy"
        except (ValueError, httpx.HTTPError):
            return None

    async def load():
        try:
            return await SUP.ensure(p["slug"], gone)
        except RuntimeError as e:                      # it did not start: once more if ComfyUI beside it can make room
            if not profiles.shares_card(p) or await free_comfy() != "freed":
                raise
            SUP.note(f"{p['slug']} could not start ({e}); ComfyUI's VRAM freed, trying again")
            return await SUP.ensure(p["slug"], gone)

    if proc is None:
        try:
            # who is asking, so a render loading the model between its own stages is not told the GPU
            # is taken by itself (system.render_busy skips the caller's own render)
            c = request.client
            SUP.requester = await asyncio.to_thread(system.peer_pid, c.host if c else None, c.port if c else None)
            proc = await _or_abort(rec, load(), cancel=False)
        except Aborted:
            return aborted()
        except Busy as e:
            if c := (local_cloud() or cloud_on_error()):
                return await to_cloud(f"{p['slug']}: GPU busy ({e})", c)
            return fail(503, f"GPU busy: {e}; try again later", {"Retry-After": "60"})
        except (ValueError, RuntimeError, asyncio.TimeoutError) as e:
            if c := (local_cloud() or cloud_on_error()):
                return await to_cloud(f"{p['slug']} could not start ({e})", c)
            return fail(500, f"could not start {p['slug']}: {e}")
    rec.route = route
    rec.load_s = round(time.time() - t0, 2) if rec.state == "loading" else None
    rec.state = "generating"
    body["model"] = p["slug"]
    headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
    url = f"http://127.0.0.1:{proc.port}/v1/{path}"
    proc.active += 1
    proc.last_used = time.time()
    room_wait = float(SETTINGS.get("kv_room_wait_s", 3.0))
    room_tries = int(SETTINGS.get("kv_room_max_wait_s", 90.0) // room_wait) if room_wait > 0 else 0
    room_i = 0
    kv_t0 = time.time()

    while True:
        try:
            req = CLIENT.build_request("POST", url, json=body, headers=headers)
            # a JSON (non-streamed) answer arrives whole at the end: until then, an abort closes the connection,
            # which makes the engine stop generating
            upstream = await _or_abort(rec, CLIENT.send(req, stream=True))
        except Aborted:
            proc.active -= 1
            return aborted()
        except httpx.HTTPError as e:
            proc.active -= 1
            if c := cloud_on_error():
                return await to_cloud(f"{p['slug']} did not answer ({type(e).__name__})", c)
            return fail(502, f"{p['slug']} did not answer: {e}")
        # Running out of VRAM is not yet a failed request: ComfyUI's idle models are unloaded and it is asked again
        # before the caller hears of it. Read what tells that from a real answer: an error or a whole JSON reply, or
        # the start of a stream (an error that comes after the first words cannot be taken back).
        head = None
        try:
            if upstream.status_code >= 400 or not rec.stream:
                raw = await _or_abort(rec, upstream.aread(), cancel=False)
                await upstream.aclose()
                msg = _error_text(raw)
            else:
                head = _Head(upstream)
                msg = (await _or_abort(rec, head.read())).error
        except Aborted:
            proc.active -= 1
            await (head.close() if head else upstream.aclose())
            return aborted()
        except httpx.HTTPError as e:
            proc.active -= 1
            await upstream.aclose()
            if c := cloud_on_error():
                return await to_cloud(f"{p['slug']} did not answer ({type(e).__name__})", c)
            return fail(502, f"{p['slug']} did not answer: {e}")
        if p.get("gpu") and _NO_VRAM.search(msg):
            comfy = await free_comfy()
            # tried again: while ComfyUI's job runs (no VRAM limit of its own), as long as other requests hold the pool
            # (asking again continues the conversation) or ComfyUI keeps giving memory back, and once in any case
            wait_job = comfy == "busy" and time.time() - kv_t0 < SETTINGS.get("comfyui_wait_s", 3600)
            if comfy != "busy":
                room_i += 1
            if wait_job or room_i <= (room_tries if comfy == "freed" or _KV_ROOM in msg else 0) or (room_i == 1 and comfy != "busy"):
                did = {"freed": "ComfyUI's VRAM freed, ", "busy": "waiting for ComfyUI's job, "}.get(comfy, "")
                rec.route = f"{p['slug']}: out of VRAM; {did}asking again"
                SUP.note(f"request {rec.id}: {p['slug']} ran out of VRAM ({msg[:80]}); {did}asking again")
                if head:
                    await head.close()
                try:
                    if comfy != "freed":
                        await _or_abort(rec, asyncio.sleep(room_wait), cancel=False)
                except Aborted:
                    proc.active -= 1
                    return aborted()
                continue
        if head is None:
            proc.active -= 1
            rec.http_status = upstream.status_code
            rec.upstream_at = time.time()
            if upstream.status_code >= 500 and (c := cloud_on_error()):
                return await to_cloud(f"{p['slug']} answered HTTP {upstream.status_code}", c)
            if (upstream.status_code == 400 and _CONTEXT_FULL.search(msg or raw.decode("utf-8", "replace")[:2000])
                    and (c := cloud_on_error())):
                return await to_cloud(f"{p['slug']}: the request does not fit its context", c)
            MON.feed(rec, raw)
            rec.finish("completed")
            return Response(content=raw, status_code=upstream.status_code,
                            media_type=upstream.headers.get("content-type"))
        rec.http_status = upstream.status_code
        rec.upstream_at = time.time()

        def chunk():
            proc.last_used = time.time()

        def end():
            proc.active -= 1
            proc.last_used = time.time()

        return _relay(rec, upstream, path, p["slug"], chunk, end, head)


def run() -> None:
    uvicorn.run(app, host=SETTINGS["host"], port=SETTINGS["port"], log_level="info")


if __name__ == "__main__":
    run()
