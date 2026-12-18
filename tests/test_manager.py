"""End-to-end tests of GPU turns, the cloud and smart-llm against a throwaway manager.

    .venv/bin/python -m unittest -v tests.test_manager

The manager under test runs on a free port with its own config and state folders; the engine, ComfyUI, the cloud,
claude, systemctl and nvidia-smi are fakes (tests/fakes.py), first in its PATH. Nothing real is started or stopped."""
import concurrent.futures as cf
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
FAKES = ROOT / "tests" / "fakes.py"
BIG, SHARED, CAPPED = "big", "shared", "capped"     # capped: shares the card within a VRAM limit


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def until(fn, timeout=20, what="condition"):
    end = time.time() + timeout
    while time.time() < end:
        if v := fn():
            return v
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


class Manager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="llm-manager-test-"))
        etc, var, bin_, cls.d = (cls.tmp / n for n in ("etc", "var", "bin", "fake"))
        for p in (etc / "profiles", var, bin_, cls.d, cls.tmp / "lib/m"):
            p.mkdir(parents=True)
        for n in ("systemctl", "nvidia-smi", "claude", "engine", "aria2c"):
            f = bin_ / n
            f.write_text(FAKES.read_text().replace("#!/usr/bin/env python3", f"#!{sys.executable}", 1))
            f.chmod(0o755)
        w = cls.tmp / "lib/m/m.basalt"
        w.write_bytes(b"x")
        cls.port, cls.comfy, cloud = free_port(), free_port(), free_port()
        (etc / "settings.json").write_text(json.dumps({
            "host": "127.0.0.1", "port": cls.port, "library_roots": [str(cls.tmp / "lib")], "render_lock_files": [],
            "media_hold_files": [], "render_process_regex": "no-such-process-[0-9]{40}", "comfyui_url": f"http://127.0.0.1:{cls.comfy}",
            "comfyui_units": ["comfyui.service"], "gpu_conflict_units": [], "system_services": [], "audio_transcriber": "",
            "claude_bin": str(bin_ / "claude"), "aria2_rpc_port": free_port(), "comfyui_idle_free_min": 0,
            "download_store_hdd": str(cls.tmp / "dl"), "comfy_models_root": str(cls.tmp / "models")}))
        (etc / "engines.json").write_text(json.dumps({"basalt": {"label": "fake", "bin": str(bin_ / "engine"), "python": sys.executable,
                                                                 "formats": ["basalt"], "health": "/v1/models"}}))
        for slug, coexist in ((BIG, False), (SHARED, True), ("qwen4-ou-basalt-500k", True), (CAPPED, True)):
            (etc / "profiles" / f"{slug}.json").write_text(json.dumps({
                "slug": slug, "name": slug, "engine": "basalt", "model": "", "weights": str(w), "mmproj": None, "draft": None, "gpu": True,
                "coexist": coexist, "port": free_port(), "aliases": [], "idle_minutes": 0,
                "options": {"vram_limit_mib": "15872"} if slug == CAPPED else {}, "extra_args": "", "env": {}}))
        env = {k: v for k, v in os.environ.items() if k != "RTK"} | {
            "PATH": f"{bin_}:{os.environ['PATH']}", "LLM_MANAGER_ETC": str(etc), "LLM_MANAGER_VAR": str(var), "FAKE_DIR": str(cls.d),
            "FAKE_COMFY_PORT": str(cls.comfy), "ANTHROPIC_API_KEY": "must-not-leak"}
        cls.etc, cls.cloud_port = etc, cloud
        cls.out = open(cls.tmp / "manager.log", "wb")
        cls.cloud = subprocess.Popen([sys.executable, str(FAKES), "cloud", str(cloud)], env=env)
        cls.proc = subprocess.Popen([sys.executable, "-m", "app.main"], cwd=ROOT, env=env, stdout=cls.out, stderr=cls.out)
        cls.c = httpx.Client(base_url=f"http://127.0.0.1:{cls.port}", timeout=60)

        def up():
            try:
                return cls.c.get("/api/status").status_code == 200
            except httpx.HTTPError:
                return False
        until(up, what="the manager")
        cls.key = (etc / "api-key").read_text().strip()

    @classmethod
    def tearDownClass(cls):
        cls.proc.send_signal(signal.SIGTERM)
        cls.proc.wait(30)
        cls.cloud.kill()
        cls.cloud.wait()
        pid = cls.d / "comfy.pid"
        if pid.exists():
            try:
                os.kill(int(pid.read_text()), signal.SIGTERM)
            except ProcessLookupError:
                pass
        cls.out.close()
        shutil.rmtree(cls.tmp)

    def setUp(self):
        for p in self.status()["running"]:
            self.c.post(f"/api/profiles/{p['slug']}/stop")
        self.c.post("/api/comfyui/stop")
        for f in ("log", "comfy_job", "comfy_ran", "comfy_vram", "classify", "claude_mode", "claude_used", "cloud_status", "claude_last.json"):
            (self.d / f).unlink(missing_ok=True)
        self.turns(gpu_strict_turns=True, comfyui_wait_s=60, comfyui_llm_wait_s=30)
        self.providers()
        self.c.post("/api/router/reset")
        self.router(enabled=True, claude_cap_5h=0, classifier="rules")

    # ---------- helpers ----------
    def status(self):
        return self.c.get("/api/status").json()

    def turns(self, **k):
        r = self.c.put("/api/gpu-turns", json=k)
        self.assertEqual(r.status_code, 200, r.text)

    def router(self, **k):
        r = self.c.put("/api/router", json=k)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def providers(self, busy="off", on_error=False, fallback=False, cloud=False, busy_provider=""):
        r = self.c.put("/api/cloud", json={"on_gpu_busy": busy, "on_error": on_error, "busy_provider": busy_provider, "providers": [
            {"slug": "oc", "kind": "openai", "model": "oc-model", "base_url": f"http://127.0.0.1:{self.cloud_port}/v1", "api_key": "k-secret",
             "enabled": cloud},
            {"slug": "claude", "kind": "claude-code", "model": "claude-sonnet-5-5", "fallback": fallback}]})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def ask(self, model, text="hello", path="chat/completions", headers=None, timeout=60, **body):
        return httpx.post(f"http://127.0.0.1:{self.port}/v1/{path}", timeout=timeout, headers={"x-api-key": self.key, **(headers or {})},
                          json={"model": model, "messages": [{"role": "user", "content": text}], **body})

    def text(self, r):
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["choices"][0]["message"]["content"]

    def log(self):
        f = self.d / "log"
        return f.read_text().splitlines() if f.exists() else []

    def comfy_start(self, timeout=60):
        r = httpx.post(f"http://127.0.0.1:{self.port}/api/comfyui/start?force=true&wait=true", timeout=timeout)
        (self.d / "comfy_ran").touch()
        return r

    def last(self):
        return self.c.get("/api/monitor").json()["requests"][0]

    # ---------- turns ----------
    def test_llm_waits_for_comfy_job_then_stops_it(self):
        self.assertEqual(self.comfy_start().status_code, 200)
        (self.d / "comfy_job").touch()
        with cf.ThreadPoolExecutor() as ex:
            f = ex.submit(self.ask, BIG)
            until(lambda: "waiting" in self.last()["route"], what="the request to wait")
            time.sleep(3)
            self.assertFalse(f.done())
            self.assertNotIn("comfyui stop", self.log())
            (self.d / "comfy_job").unlink()
            self.assertEqual(self.text(f.result()), "from the local model")
        self.assertEqual(self.log(), ["comfyui start", "comfyui stop", "engine answers"])

    def test_idle_comfy_is_stopped_at_once(self):
        self.comfy_start()
        self.assertEqual(self.text(self.ask(BIG)), "from the local model")
        self.assertEqual(self.status()["comfyui"]["comfyui.service"], "inactive")

    def test_comfy_waits_for_the_answer_and_goes_before_new_requests(self):
        self.ask(BIG)
        (self.d / "log").unlink()
        with cf.ThreadPoolExecutor() as ex:
            slow = ex.submit(self.ask, BIG, "SLOW4 ")
            until(lambda: "engine answers" in self.log())
            comfy = ex.submit(self.comfy_start)
            until(lambda: self.status()["comfyui_next"], what="ComfyUI's ticket")
            (self.d / "comfy_ran").touch()
            late = ex.submit(self.ask, BIG, "late")
            self.assertEqual(self.text(slow.result()), "from the local model")
            self.assertEqual(comfy.result().status_code, 200)
            self.assertEqual(self.text(late.result()), "from the local model")
        self.assertEqual(self.log(), ["engine answers", "engine done", "comfyui start", "comfyui stop", "engine answers"])

    def test_comfy_gives_up_with_409_and_keeps_its_place(self):
        self.ask(BIG)
        self.turns(comfyui_llm_wait_s=1)
        with cf.ThreadPoolExecutor() as ex:
            slow = ex.submit(self.ask, BIG, "SLOW6 ")
            until(lambda: self.log().count("engine answers") == 2)
            r = self.comfy_start()
            self.assertEqual(r.status_code, 409, r.text)
            self.assertTrue(self.status()["comfyui_next"])
            self.assertEqual(self.text(slow.result()), "from the local model")
        self.assertEqual(self.comfy_start().status_code, 200)
        self.assertIsNone(self.status()["comfyui_next"])

    def test_a_comfy_caller_that_hangs_up_loses_its_place(self):
        self.ask(BIG)
        with cf.ThreadPoolExecutor() as ex:
            slow = ex.submit(self.ask, BIG, "SLOW6 ")
            until(lambda: self.log().count("engine answers") == 2)
            with self.assertRaises(httpx.ReadTimeout):
                self.comfy_start(timeout=1)
            until(lambda: not self.status()["comfyui_next"], 5, "the ticket to go")
            slow.result()
        self.assertNotIn("comfyui start", self.log())

    def test_nothing_is_loaded_for_a_caller_that_hung_up(self):
        self.comfy_start()
        (self.d / "comfy_job").touch()
        with self.assertRaises(httpx.ReadTimeout):
            self.ask(BIG, timeout=2)
        until(lambda: self.last()["state"] == "disconnected", 5, "the request to end")
        (self.d / "comfy_job").unlink()
        time.sleep(5)
        self.assertEqual(self.status()["running"], [])

    def test_the_wait_for_comfy_has_a_limit(self):
        self.turns(comfyui_wait_s=2)
        self.comfy_start()
        (self.d / "comfy_job").touch()
        r = self.ask(BIG)
        self.assertEqual((r.status_code, r.headers.get("retry-after")), (503, "60"))

    def test_strict_turns_override_coexist(self):
        self.ask(SHARED)
        self.comfy_start()
        self.assertEqual(self.status()["running"], [])

    def test_coexist_still_works_with_strict_turns_off(self):
        self.turns(gpu_strict_turns=False)
        self.ask(SHARED)
        self.comfy_start()
        (self.d / "comfy_job").touch()
        self.assertEqual([p["slug"] for p in self.status()["running"]], [SHARED])
        self.assertEqual(self.text(self.ask(SHARED)), "from the local model")

    def test_coexist_without_a_limit_waits_for_the_comfyui_job(self):
        self.turns(gpu_strict_turns=False, comfyui_wait_s=3)
        self.busy()
        self.assertEqual(self.ask(SHARED).status_code, 503)

    def test_capped_model_is_independent_of_comfyui(self):
        self.turns(gpu_strict_turns=False, comfyui_wait_s=3)
        self.busy()
        self.assertEqual(self.text(self.ask(CAPPED)), "from the local model")      # loads during the job
        self.assertEqual((self.d / "engine_limit").read_text(), "15872")
        t0 = time.time()
        self.assertEqual(self.ask(CAPPED, "KVFULL").status_code, 503)               # its own pool: no wait for ComfyUI's job
        self.assertLess(time.time() - t0, 10)
        self.assertEqual(self.log().count("engine answers"), 3)                     # asked once more all the same
        self.assertNotIn("comfyui free", self.log())
        self.assertNotIn("comfyui stop", self.log())

    def test_capped_model_leaves_idle_comfyui_models_alone(self):
        self.turns(gpu_strict_turns=False)
        self.comfy_start()
        (self.d / "comfy_ran").touch()
        self.ask(CAPPED)
        self.assertNotIn("comfyui free", self.log())

    def test_out_of_vram_frees_comfyui_and_asks_again(self):
        self.turns(gpu_strict_turns=False)
        for model in (CAPPED, SHARED):
            for stream in (False, True):
                with self.subTest(model=model, stream=stream):
                    self.ask(model)
                    self.comfy_start()
                    (self.d / "comfy_vram").touch()
                    (self.d / "log").unlink(missing_ok=True)
                    r = self.ask(model, "KVCOMFY", stream=stream)
                    self.assertEqual(r.status_code, 200, r.text)
                    self.assertIn("streamed" if stream else "from the local model", r.text)
                    self.assertNotIn("no room", r.text)
                    self.assertEqual(r.text.count('"role"'), 1)
                    self.assertEqual(self.log(), ["engine answers", "comfyui free", "engine answers"])

    def test_a_stream_without_room_fails_after_one_more_try(self):
        self.turns(gpu_strict_turns=False)
        r = self.ask(CAPPED, "KVFULL", stream=True)
        self.assertIn("no room", r.text)
        self.assertEqual(self.log(), ["engine answers"] * 2)
        self.assertEqual(self.last()["state"], "error")

    def test_strict_turns_override_a_limit(self):
        self.ask(CAPPED)
        self.comfy_start()
        self.assertEqual(self.status()["running"], [])

    def test_bad_vram_limit_is_refused(self):
        p = json.loads((self.etc / "profiles" / f"{CAPPED}.json").read_text())
        p["options"] = {"vram_limit_mib": "16 GiB"}
        self.assertEqual(self.c.put(f"/api/profiles/{CAPPED}", json=p).status_code, 400)

    def test_page_start_without_force_asks_first(self):
        self.ask(BIG)
        r = self.c.post("/api/comfyui/start")
        self.assertEqual(r.status_code, 409)
        self.assertIn("GPU model running", r.text)

    def test_bad_turn_settings_are_refused(self):
        self.assertEqual(self.c.put("/api/gpu-turns", json={"comfyui_wait_s": -1}).status_code, 400)
        self.assertEqual(self.c.put("/api/gpu-turns", json={"comfyui_wait_s": "x"}).status_code, 400)

    # ---------- the cloud while the GPU is busy ----------
    def busy(self):
        self.comfy_start()
        (self.d / "comfy_job").touch()

    def test_busy_provider_is_asked_first(self):
        self.providers(busy="first", fallback=True, cloud=True, busy_provider="claude")
        self.busy()
        self.assertEqual(self.text(self.ask(BIG)), "Claude says hi")
        self.providers(busy="first", fallback=True, cloud=True, busy_provider="oc")
        self.assertEqual(self.text(self.ask(BIG)), "from the cloud")

    def test_named_model_never_reaches_claude_without_fallback(self):
        self.providers(busy="first", on_error=True, fallback=False)
        self.turns(comfyui_wait_s=1)
        self.busy()
        self.assertEqual(self.ask(BIG).status_code, 503)
        self.assertNotIn("claude_last.json", os.listdir(self.d))

    def test_a_dead_subscription_passes_on(self):
        self.providers(busy="first", fallback=True, cloud=True, busy_provider="oc")
        (self.d / "cloud_status").write_text("402")
        self.busy()
        self.assertEqual(self.text(self.ask(BIG)), "Claude says hi")

    def test_keys_stay_hidden_and_are_kept(self):
        self.assertNotIn("k-secret", json.dumps(self.providers()))
        self.assertNotIn("k-secret", self.c.get("/api/router").text)
        self.assertIn("k-secret", (self.etc / "cloud.json").read_text())

    # ---------- Claude through claude -p ----------
    def test_claude_formats(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "one"}, {"role": "assistant", "content": "two"},
                {"role": "user", "content": "three"}]
        r = self.ask("cloud:claude", messages=msgs, max_tokens=64)
        self.assertEqual(self.text(r), "Claude says hi")
        self.assertEqual(r.json()["usage"]["prompt_tokens"], 7)
        seen = json.loads((self.d / "claude_last.json").read_text())
        self.assertEqual(seen["system"], "Be brief.")
        self.assertIn("<assistant>\ntwo\n</assistant>", seen["prompt"])
        self.assertTrue(seen["prompt"].endswith("three"))
        self.assertEqual(seen["env"], ["CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_MAX_RETRIES"])
        self.assertNotIn("three", " ".join(seen["argv"]))
        self.assertTrue(seen["cwd"].endswith("claude-cli/empty"))
        r = self.ask("cloud:claude", stream=True, stream_options={"include_usage": True})
        chunks = [json.loads(x[6:]) for x in r.text.split("\n\n") if x.startswith("data: {")]
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]), "Claude says hi")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 4)
        self.assertTrue(r.text.endswith("data: [DONE]\n\n"))
        r = self.ask("cloud:claude", path="messages", max_tokens=100)
        self.assertEqual(r.json()["content"], [{"type": "text", "text": "Claude says hi"}])
        r = self.ask("cloud:claude", path="messages", max_tokens=100, stream=True)
        self.assertEqual([x.split("\n")[0][7:] for x in r.text.strip().split("\n\n")],
                         ["message_start", "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
                          "message_delta", "message_stop"])
        self.assertEqual(os.listdir(self.tmp / "var/claude-cli"), ["empty"])

    def test_abort_ends_claude(self):
        (self.d / "claude_mode").write_text("hang")
        with cf.ThreadPoolExecutor() as ex:
            f = ex.submit(self.ask, "cloud:claude")
            pid = int(until(lambda: (self.d / "claude_pid").exists() and (self.d / "claude_pid").read_text(), what="claude"))
            self.c.post(f"/api/monitor/requests/{self.last()['id']}/abort", json={})
            self.assertEqual(f.result().status_code, 499)
        until(lambda: not os.path.exists(f"/proc/{pid}"), 10, "claude to end")
        (self.d / "claude_pid").unlink()

    def test_a_broken_stream_says_so(self):
        (self.d / "claude_mode").write_text("break")
        r = self.ask("cloud:claude", stream=True)
        self.assertIn('"error"', r.text)
        self.assertNotIn("[DONE]", r.text)

    # ---------- smart-llm ----------
    def test_tiers_go_to_their_models(self):
        for text, want in (("Write a screenplay about rain", "claude-opus-5-5"), ("Write a poem", "claude-sonnet-5-5"),
                           ("Give me a caption", "claude-haiku-5-5"), ("Please refactor this module", "claude-sonnet-5-5"),
                           ("Compare these two phones", "claude-haiku-5-5")):
            self.assertEqual(self.text(self.ask("smart-llm", text)), "Claude says hi")
            self.assertEqual(self.log()[-1], f"claude {want}", text)
        self.assertEqual(self.text(self.ask("Smart LLM", "what is 2+2")), "from the local model")
        self.assertIn("smart-llm: basic", self.last()["route"])

    def test_a_named_model_is_never_routed(self):
        self.assertEqual(self.text(self.ask(BIG, "Write a screenplay")), "from the local model")
        self.assertEqual(self.text(self.ask("current", "Write a screenplay", headers={"x-llm-route": "creative"})), "from the local model")
        self.assertEqual([x for x in self.log() if x.startswith("claude")], [])

    def test_router_off_uses_the_local_model(self):
        self.router(enabled=False)
        self.assertEqual(self.text(self.ask("smart-llm", "Write a screenplay")), "from the local model")

    def test_tools_go_to_the_local_model(self):
        r = self.ask("smart-llm", "Write a screenplay", tools=[{"type": "function", "function": {"name": "f"}}])
        self.assertEqual(self.text(r), "from the local model")

    def test_caller_hint_and_bad_hint(self):
        self.ask("smart-llm", "hi", headers={"x-llm-route": "creative"})
        self.assertEqual(self.log()[-1], "claude claude-sonnet-5-5")
        self.assertEqual(self.text(self.ask("smart-llm", "hi there", headers={"x-llm-route": "nonsense"})), "from the local model")

    def test_cap_steps_down(self):
        used = self.c.get("/api/router").json()["used"]["creative-major"]
        self.router(tiers={"creative-major": {"cap_5h": used + 1}})
        self.ask("smart-llm", "a screenplay, first")
        self.ask("smart-llm", "a screenplay, second")
        self.assertEqual(self.log()[-2:], ["claude claude-opus-5-5", "claude claude-sonnet-5-5"])

    def test_plan_use_over_the_limit_goes_local(self):
        (self.d / "claude_used").write_text("0.85")
        self.ask("smart-llm", "Write a poem about one")
        self.assertEqual(self.text(self.ask("smart-llm", "Write a poem about two")), "from the local model")
        self.assertIn("85%", self.c.get("/api/router").json()["claude_closed"])
        (self.d / "claude_used").unlink()
        self.assertEqual(self.text(self.ask("cloud:claude")), "Claude says hi")       # by name still works
        self.assertIsNone(self.c.get("/api/router").json()["claude_closed"])          # and it reports the plan anew

    def test_z_plan_limit_reached_rests_claude(self):
        (self.d / "claude_mode").write_text("limit")
        self.assertEqual(self.text(self.ask("smart-llm", "Write a poem about rest")), "from the local model")
        self.assertEqual(len([x for x in self.log() if x.startswith("claude")]), 1)   # not asked again for the lower models
        self.assertIn("limit is reached until", self.c.get("/api/router").json()["claude_closed"])
        self.assertEqual(self.ask("cloud:claude").status_code, 502)

    def test_every_cloud_route_has_its_own_local_backup(self):
        tiers = self.c.get("/api/router").json()["tiers"]
        self.assertEqual({r["backup"] for r in tiers.values()}, {"qwen4-ou-basalt-500k"})
        cloud = [t for t, r in tiers.items() if r["provider"] != "local"]
        self.router(tiers={t: {"backup": BIG} for t in cloud} | {"creative": {"backup": SHARED}}, allow_claude=False)
        for t in cloud:
            self.ask("smart-llm", f"backup for {t}", headers={"x-llm-route": t})
            self.assertEqual(self.last()["profile"], SHARED if t == "creative" else BIG, t)
        self.ask("smart-llm", "what is 5+5")
        self.assertEqual(self.last()["profile"], "qwen4-ou-basalt-500k")
        self.assertEqual([x for x in self.log() if x.startswith("claude")], [])

    def test_limit_reached_goes_to_the_routes_backup_until_it_resets(self):
        self.router(tiers={"creative-major": {"backup": BIG}})
        (self.d / "claude_mode").write_text("limit 8")
        for text in ("Write a screenplay about limits", "Write a screenplay about more limits"):
            self.assertEqual(self.text(self.ask("smart-llm", text)), "from the local model")
            self.assertEqual(self.last()["profile"], BIG)
        r = self.ask("smart-llm", "Write a screenplay about streams", stream=True)
        self.assertEqual((r.status_code, self.last()["profile"]), (200, BIG))
        (self.d / "claude_mode").unlink()
        until(lambda: not self.c.get("/api/router").json()["claude_closed"], 15, "the limit to reset")
        self.assertEqual(self.text(self.ask("smart-llm", "Write a screenplay about resets")), "Claude says hi")

    def test_routes_can_be_changed_and_used_at_once(self):
        self.providers(cloud=True)
        self.router(tiers={"basic": {"provider": "oc", "model": "other-model", "effort": "low"}, "creative": {"keywords": "haiku, ode"}})
        self.assertEqual(self.text(self.ask("smart-llm", "tell me the time")), "from the cloud")
        self.assertEqual(self.log()[-1], "cloud other-model effort=low")
        self.ask("smart-llm", "an ode to tea")
        self.assertEqual(self.log()[-1], "claude claude-sonnet-5-5")
        self.router(allow_claude=False)
        self.assertEqual(self.text(self.ask("smart-llm", "an ode to coffee")), "from the local model")

    def test_bad_routes_are_refused(self):
        for bad in ({"provider": "nobody"}, {"provider": "local", "model": "nope"}, {"effort": "huge"}, {"cap_5h": -1}, {"model": ""},
                    {"backup": "nope"}, {"backup": ""}):
            self.assertEqual(self.c.put("/api/router", json={"tiers": {"basic": bad}}).status_code, 400, bad)
        self.assertEqual(self.c.put("/api/router", json={"tiers": {"nope": {}}}).status_code, 400)

    def test_local_model_sorts_and_conversation_does_not_move_down(self):
        self.router(classifier="local")
        self.ask(BIG)                                                # something is loaded, and idle
        (self.d / "classify").write_text("creative-major")
        first = {"role": "user", "content": "let us begin"}
        self.ask("smart-llm", messages=[first])
        self.assertEqual(self.log()[-1], "claude claude-opus-5-5")
        (self.d / "classify").write_text("basic")
        self.ask("smart-llm", messages=[first, {"role": "assistant", "content": "x"}, {"role": "user", "content": "thanks"}])
        self.assertEqual(self.log()[-1], "claude claude-opus-5-5")
        self.ask("smart-llm", "another chat")
        self.assertEqual(self.log()[-1], "engine answers")

    def test_try_a_prompt_sends_nothing(self):
        r = self.c.post("/api/router/test", json={"text": "Write a screenplay"}).json()
        self.assertEqual((r["tier"], r["order"][0][-15:]), ("creative-major", "claude-opus-5-5"))
        self.assertEqual(len(r["order"]), 4)
        self.assertEqual(self.log(), [])

    def test_smart_waits_its_turn_for_the_gpu(self):
        self.busy()
        with cf.ThreadPoolExecutor() as ex:
            f = ex.submit(self.ask, "smart-llm", "what is 3+3")
            until(lambda: "waiting" in self.last()["route"], what="the wait")
            (self.d / "comfy_job").unlink()
            self.assertEqual(self.text(f.result()), "from the local model")

    def test_names(self):
        ids = [m["id"] for m in self.c.get("/v1/models", headers={"x-api-key": self.key}).json()["data"]]
        self.assertIn("smart-llm", ids)
        self.assertNotIn("cloud", ids)
        r = self.c.post("/api/profiles", json={"slug": "smart-llm", "engine": "basalt", "weights": str(self.tmp / "lib/m/m.basalt")})
        self.assertIn("reserved", r.text)


if __name__ == "__main__":
    unittest.main()
