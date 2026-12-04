"""LLM manager: web page + management API (/api, LAN) + OpenAI/Anthropic-compatible agent API (/v1, API key)."""
import asyncio
import logging
import time
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import engines, library, profiles, system
from .config import LOG_DIR, SETTINGS, STATIC_DIR, api_key
from .supervisor import SUP, Busy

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
    log.info("LLM manager on %s:%s", SETTINGS["host"], SETTINGS["port"])
    yield
    task.cancel()
    for slug in list(SUP.procs):
        await SUP.stop(slug, reason="manager shutting down")
    await CLIENT.aclose()


app = FastAPI(title="LLM manager", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def err(status: int, msg: str) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=status)


@app.get("/")
async def page():
    return FileResponse(STATIC_DIR / "index.html")


# ---------------- status / library ----------------
@app.get("/api/status")
async def status():
    g = await system.gpu()
    comfy = {u: await system.unit_state(u) for u in SETTINGS["comfyui_units"]}
    return {"time": time.time(), "gpu": g, "memory": system.memory(), "disks": system.disks(),
            "render": system.render_busy(), "comfyui": comfy,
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
    return {**p, "status": proc.status if proc else "stopped", "error": (proc.error if proc else "") or cmd_error,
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


# ---------------- GPU / ComfyUI / system services ----------------
@app.post("/api/gpu/yield")
async def gpu_yield():
    return {"stopped": await SUP.yield_gpu(reason="GPU yield requested by another pipeline")}


@app.get("/api/comfyui")
async def comfyui_state():
    return {u: await system.unit_state(u) for u in SETTINGS["comfyui_units"]}


@app.post("/api/comfyui/{verb}")
async def comfyui(verb: str, force: bool = False):
    unit = SETTINGS["comfyui_units"][0]
    if verb not in ("start", "stop"):
        return err(400, "start or stop")
    if verb == "start":
        running = [p.slug for p in SUP.running_gpu()]
        if running and not force:
            return err(409, f"GPU model running: {', '.join(running)}. Starting ComfyUI stops it.")
        if running:
            await SUP.yield_gpu(reason="ComfyUI started from the page")
    rc, out = await system.systemctl(verb, unit)
    SUP.note(f"systemctl {verb} {unit}" + ("" if rc == 0 else f" failed: {out}"))
    if rc != 0:
        return err(500, out)
    return {unit: await system.unit_state(unit)}


@app.get("/api/system-services")
async def services():
    out = []
    for s in SETTINGS["system_services"]:
        if await system.unit_exists(s["unit"]):
            out.append({**s, "state": await system.unit_state(s["unit"])})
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
    rc, out = await system.systemctl(verb, unit)
    SUP.note(f"systemctl {verb} {unit}" + ("" if rc == 0 else f" failed: {out}"))
    return {"unit": unit, "state": await system.unit_state(unit), "rc": rc, "output": out}


@app.get("/api/system-services/{unit}/logs")
async def service_logs(unit: str, lines: int = 300):
    if not _known_unit(unit) and unit not in SETTINGS["comfyui_units"]:
        return err(404, "not a managed service")
    return Response(await system.journal(unit, lines), media_type="text/plain")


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
    for p in profiles.all():
        for name in [p["slug"]] + p.get("aliases", []):
            data.append({"id": name, "object": "model", "owned_by": "llm-manager", "profile": p["slug"],
                         "status": SUP.status(p["slug"])})
    return {"object": "list", "data": data}


PASS_HEADERS = ("content-type", "accept", "anthropic-version", "anthropic-beta")


@app.post("/v1/{path:path}")
async def v1_proxy(path: str, request: Request):
    if not _authorized(request):
        return err(401, "invalid API key")
    try:
        body = await request.json()
    except ValueError:
        return err(400, "body must be JSON")
    name = body.get("model", "")
    p = profiles.by_model_name(name)
    if not p:
        running = [x for x in SUP.procs.values() if x.status == "running"]
        if not name and len(running) == 1:
            p = profiles.get(running[0].slug)
        else:
            return err(404, f"unknown model '{name}'; GET /v1/models lists them")
    try:
        proc = await SUP.ensure(p["slug"])
    except Busy as e:
        return JSONResponse({"error": f"GPU busy: {e}; try again later"}, status_code=503, headers={"Retry-After": "60"})
    except (ValueError, RuntimeError, asyncio.TimeoutError) as e:
        return err(500, f"could not start {p['slug']}: {e}")
    body["model"] = p["slug"]
    headers = {k: v for k, v in request.headers.items() if k.lower() in PASS_HEADERS}
    url = f"http://127.0.0.1:{proc.port}/v1/{path}"
    proc.active += 1
    proc.last_used = time.time()
    try:
        req = CLIENT.build_request("POST", url, json=body, headers=headers)
        upstream = await CLIENT.send(req, stream=True)
    except httpx.HTTPError as e:
        proc.active -= 1
        return err(502, f"{p['slug']} did not answer: {e}")

    async def relay():
        try:
            async for chunk in upstream.aiter_raw():
                proc.last_used = time.time()
                yield chunk
        finally:
            await upstream.aclose()
            proc.active -= 1
            proc.last_used = time.time()

    return StreamingResponse(relay(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type", "application/json"))


def run() -> None:
    uvicorn.run(app, host=SETTINGS["host"], port=SETTINGS["port"], log_level="info")


if __name__ == "__main__":
    run()
