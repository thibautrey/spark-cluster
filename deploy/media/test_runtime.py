"""Memory admission tests run in the media image; no checkpoint or GPU needed."""
import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web
import runtime
from workflows import FLUX, LTX, image_graph, video_graph


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state = patch.object(runtime, "STATE", Path(self.temp.name))
        self.state.start()
        self.output = patch.object(runtime, "OUTPUT", Path(self.temp.name) / "outputs")
        self.output.start()
        self.server = runtime.Runtime()
        self.memory = 100.0
        self.available = patch.object(runtime, "available_gib", lambda: self.memory)
        self.available.start()

    def tearDown(self):
        self.server.db.close()
        self.available.stop()
        self.output.stop()
        self.state.stop()
        self.temp.cleanup()

    def worker(self, name, released=0, last_used=1):
        w = SimpleNamespace(model=name, process=SimpleNamespace(returncode=None),
                            loaded=False, last_used=last_used, stopped=False)

        async def stop():
            w.stopped = True
            self.memory += released

        w.stop = stop
        return w

    async def test_retains_both_models_when_unified_memory_fits(self):
        selected = self.worker(FLUX)
        other = self.worker(LTX)
        self.server.workers = {FLUX: selected, LTX: other}
        result = await self.server.prepare_worker({"model": FLUX, "request": {}})
        self.assertIs(result, selected)
        self.assertFalse(other.stopped)
        self.assertEqual(len(self.server.workers), 2)

    async def test_evicts_idle_model_and_rechecks_available_physical_memory(self):
        self.memory = 20
        selected = self.worker(FLUX)
        other = self.worker(LTX, released=70)
        self.server.workers = {FLUX: selected, LTX: other}
        with patch.object(runtime.asyncio, "sleep", return_value=None):
            result = await self.server.prepare_worker({"model": FLUX, "request": {}})
        self.assertIs(result, selected)
        self.assertTrue(other.stopped)
        self.assertNotIn(LTX, self.server.workers)
        self.assertGreaterEqual(self.memory, runtime.SPECS[FLUX]["startup_gib"] + runtime.HEADROOM)

    async def test_does_not_kill_requested_model_when_no_other_model_can_free_ram(self):
        self.memory = 10
        selected = self.worker(FLUX)
        self.server.workers = {FLUX: selected}
        with self.assertRaisesRegex(RuntimeError, "Insufficient unified memory"):
            await self.server.prepare_worker({"model": FLUX, "request": {}})
        self.assertFalse(selected.stopped)

    async def test_runtime_queue_is_fifo_across_modalities(self):
        first = self.server.submit(FLUX, {"prompt": "image"})
        second = self.server.submit(LTX, {"prompt": "video"})
        self.assertEqual((await self.server.queue.get())["id"], first["id"])
        self.assertEqual((await self.server.queue.get())["id"], second["id"])

    async def test_pending_job_is_not_replayed_after_restart(self):
        job = self.server.submit(FLUX, {"prompt": "image"})
        self.server.db.close()
        self.server = runtime.Runtime()
        self.assertEqual(self.server.jobs[job["id"]]["status"], "failed")
        self.assertTrue(self.server.queue.empty())


class ValidationTests(unittest.TestCase):
    def test_lru_excludes_selected_model(self):
        workers = {"selected": SimpleNamespace(last_used=0),
                   "recent": SimpleNamespace(last_used=4), "old": SimpleNamespace(last_used=2)}
        self.assertIs(runtime.eviction_candidate(workers, "selected"), workers["old"])

    def test_rejects_video_size_that_cannot_fit_supported_workflow(self):
        for size in ("4096x4096", "768x513", "1280x1280", "../../etc/passwd"):
            with self.subTest(size=size), self.assertRaises(web.HTTPBadRequest):
                runtime.dimensions(size, "video")

    def test_native_workflows_pin_expected_checkpoints_and_formats(self):
        image = image_graph("hello", 512, 512, 42, "test")
        self.assertEqual(image["1"]["inputs"]["unet_name"], "flux-2-klein-4b.safetensors")
        video = video_graph("hello", 512, 320, 9, 24, 42, "test")
        self.assertEqual(video["18"]["inputs"]["format.codec"], "h264")


if __name__ == "__main__":
    unittest.main()
