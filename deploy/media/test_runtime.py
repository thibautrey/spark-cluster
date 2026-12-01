"""Memory admission and workflow tests; no GPU or checkpoints needed."""
import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web
import runtime
from workflows import H3_BASE, H3_FAST, h3_frames, h3_graph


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

    async def test_retains_both_h3_models_when_unified_memory_fits(self):
        selected = self.worker(H3_FAST)
        other = self.worker(H3_BASE)
        self.server.workers = {H3_FAST: selected, H3_BASE: other}
        result = await self.server.prepare_worker({"model": H3_FAST, "request": {}})
        self.assertIs(result, selected)
        self.assertFalse(other.stopped)
        self.assertEqual(len(self.server.workers), 2)

    async def test_evicts_idle_h3_model_and_rechecks_available_physical_memory(self):
        self.memory = 20
        selected = self.worker(H3_FAST)
        other = self.worker(H3_BASE, released=70)
        self.server.workers = {H3_FAST: selected, H3_BASE: other}
        with patch.object(runtime.asyncio, "sleep", return_value=None):
            result = await self.server.prepare_worker({"model": H3_FAST, "request": {}})
        self.assertIs(result, selected)
        self.assertTrue(other.stopped)
        self.assertNotIn(H3_BASE, self.server.workers)
        self.assertGreaterEqual(self.memory, runtime.SPECS[H3_FAST]["startup_gib"] + runtime.HEADROOM)

    async def test_does_not_kill_requested_model_when_no_other_model_can_free_ram(self):
        self.memory = 10
        selected = self.worker(H3_FAST)
        self.server.workers = {H3_FAST: selected}
        with self.assertRaisesRegex(RuntimeError, "Insufficient unified memory"):
            await self.server.prepare_worker({"model": H3_FAST, "request": {}})
        self.assertFalse(selected.stopped)

    async def test_runtime_queue_is_fifo(self):
        first = self.server.submit(H3_FAST, {"prompt": "image"})
        second = self.server.submit(H3_BASE, {"prompt": "video"})
        self.assertEqual((await self.server.queue.get())["id"], first["id"])
        self.assertEqual((await self.server.queue.get())["id"], second["id"])

    async def test_pending_job_is_not_replayed_after_restart(self):
        job = self.server.submit(H3_FAST, {"prompt": "image"})
        self.server.db.close()
        self.server = runtime.Runtime()
        self.assertEqual(self.server.jobs[job["id"]]["status"], "failed")
        self.assertTrue(self.server.queue.empty())


class ValidationTests(unittest.TestCase):
    def test_lru_excludes_selected_model(self):
        workers = {"selected": SimpleNamespace(last_used=0),
                   "recent": SimpleNamespace(last_used=4), "old": SimpleNamespace(last_used=2)}
        self.assertIs(runtime.eviction_candidate(workers, "selected"), workers["old"])

    def test_rejects_invalid_h3_dimensions(self):
        for size in ("4096x4096", "768x513", "1280x1280", "../../etc/passwd"):
            with self.subTest(size=size), self.assertRaises(web.HTTPBadRequest):
                runtime.h3_dimensions(size)

    def test_h3_frame_grid(self):
        self.assertEqual(h3_frames(1), 22)
        self.assertEqual(h3_frames(4), 107)
        self.assertEqual(h3_frames(5), 124)
        self.assertEqual(h3_frames(15), 362)

    def test_h3_workflows_pin_loader_and_formats(self):
        image = h3_graph("hello", 768, 768, 5, 42, model=H3_FAST, output_kind="image")
        self.assertEqual(image["dit"]["inputs"]["ckpt_name"], "h3_fasth3_T1.safetensors")
        self.assertEqual(image["save"]["class_type"], "SaveImage")
        video = h3_graph("hello", 768, 512, 107, 42, model=H3_BASE, output_kind="video")
        self.assertEqual(video["dit"]["inputs"]["ckpt_name"], "h3_base_T1.safetensors")
        self.assertEqual(video["save"]["inputs"]["format"], "mp4")
        self.assertEqual(video["save"]["inputs"]["codec"], "h264")
        self.assertIn("decode_audio", video)


if __name__ == "__main__":
    unittest.main()
