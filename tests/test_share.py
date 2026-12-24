"""When ComfyUI's idle models are unloaded and how long a start is held, on a Supervisor with a fake system (nothing real
is touched).

    .venv/bin/python -m unittest tests.test_share"""
import os
import shutil
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="llm-manager-share-")
unittest.addModuleCleanup(shutil.rmtree, TMP, ignore_errors=True)
os.environ.update(LLM_MANAGER_ETC=TMP + "/etc", LLM_MANAGER_VAR=TMP + "/var")

from app import supervisor, system      # noqa: E402


class Share(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sup = supervisor.Supervisor()
        for p in (mock.patch.object(system, "unit_state", mock.AsyncMock(return_value="active")),
                  mock.patch.object(supervisor, "_comfy_api", mock.AsyncMock(return_value=({}, None)))):
            p.start()
            self.addCleanup(p.stop)

    async def test_low_ram_frees_an_idle_comfyui_early(self):
        async def free(ram, idle_s=30, **more):
            c = {"idle_s": idle_s, "vram_mib": 14000, "last_active": time.time() - 30, "answers": True, "busy": None, **more}
            self.sup.comfy_poll = mock.AsyncMock(return_value=c)
            self.sup.comfy_free = mock.AsyncMock()
            with mock.patch.object(system, "memory", lambda: {"available_mib": ram}), \
                    mock.patch.dict(supervisor.SETTINGS, comfyui_idle_free_min=5, comfyui_low_ram_mib=24576, comfyui_low_ram_idle_s=20):
                await self.sup._comfy_auto_free()
            return self.sup.comfy_free.await_count
        self.assertEqual(await free(14000), 1)
        self.assertEqual(await free(14000, vram_mib=900), 1)             # RAM is held without VRAM, too
        self.assertEqual(await free(40000), 0)                           # enough RAM: the 5 minutes count
        self.assertEqual(await free(40000, idle_s=301), 1)
        self.assertEqual(await free(14000, idle_s=5), 0)                 # between two jobs
        self.assertEqual(await free(14000, idle_s=None), 0)              # busy
        self.assertEqual(await free(14000, freed_at=time.time()), 0)     # no job since the last time
        self.assertEqual(await free(14000, last_active=None), 0)
        self.sup.comfy_started = time.time()                             # started for a job that has not come yet
        self.assertEqual(await free(14000), 0)

    async def test_a_job_that_leaves_no_history_ends_the_hold(self):
        api, job = supervisor._comfy_api, {"queue_running": [1], "queue_pending": []}
        self.sup.comfy_job_seen = time.time() - 5           # a job from before the start does not count
        self.sup.comfy_started = time.time() - 1
        self.assertIn("has not run yet", await self.sup.comfy_busy())
        api.return_value = (job, None)
        self.assertIn("generating", await self.sup.comfy_busy())
        api.return_value = ({}, None)                       # done, and its history entry deleted
        self.assertIsNone(await self.sup.comfy_busy())
        self.sup.comfy_started = time.time()                # the next start is held for its own job
        self.assertIn("has not run yet", await self.sup.comfy_busy())

        async def answer():                                 # asked before the start, answered after it
            self.sup.comfy_started = time.time()
            return job, None
        self.sup.comfy_started = None
        with mock.patch.object(supervisor, "_comfy_api", answer):
            await self.sup.comfy_busy()
        self.assertTrue(self.sup._comfy_held())


if __name__ == "__main__":
    unittest.main()
