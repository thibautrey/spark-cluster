"""Authenticated MiniMax-H3 media API and memory-aware queue for a DGX Spark.

The runtime owns a persistent FIFO queue and one or two ComfyUI child workers.
Image requests use the H3 video model and return the first decoded frame; video
requests return MP4 with synchronized audio. MultiVibe remains the public
authenticated transport.
"""
import asyncio
import base64
import contextlib
import hmac
import io
import json
import logging
import math
import os
from pathlib import Path
import secrets
import signal
import sqlite3
import sys
import time
import uuid

from aiohttp import ClientSession, ClientTimeout, web
from PIL import Image
import psutil

from workflows import (H3_BASE, H3_FAST, H3_MODELS, h3_frames, h3_graph)

GIB = 1024 ** 3
STATE = Path(os.environ.get("STATE_ROOT", "/state"))
OUTPUT = Path(os.environ.get("OUTPUT_ROOT", "/outputs"))
COMFY = Path(os.environ.get("COMFY_ROOT", "/opt/ComfyUI"))
HEADROOM = float(os.environ.get("MEDIA_HEADROOM_GIB", "12"))
# Measured on GB10 (unified memory): a cold FastH3 load peaks at ~34 GiB and a
# resident worker holds ~25 GiB; generation itself only needs a few GiB of
# workspace. The 46+12 GiB budget used before the first successful run was a
# guess and blocked every load on a Spark that already served an LLM.
STARTUP_GIB = float(os.environ.get("MEDIA_STARTUP_GIB", "34"))
WORKSPACE_GIB = float(os.environ.get("MEDIA_WORKSPACE_GIB", "8"))
# Cold loads spike to ~34 GiB, so they must only start when a Spark has real
# room (an LLM resident on the same unified pool leaves ~42 GiB). Warm workers
# already own their weights and only need a small generation workspace.
COLD_HEADROOM = float(os.environ.get("MEDIA_COLD_HEADROOM_GIB", "14"))
WARM_HEADROOM = float(os.environ.get("MEDIA_WARM_HEADROOM_GIB", "4"))
TOKEN = os.environ.get("MEDIA_API_KEY", "")
SPECS = {
    H3_FAST: {"port": 8189, "startup_gib": STARTUP_GIB, "workspace_gib": WORKSPACE_GIB,
              "modality": "image/video"},
    H3_BASE: {"port": 8190, "startup_gib": STARTUP_GIB, "workspace_gib": WORKSPACE_GIB,
              "modality": "image/video"},
}
log = logging.getLogger("spark-media")


def available_gib():
    return psutil.virtual_memory().available / GIB


def eviction_candidate(workers, selected):
    """Never evict the requested model; jobs are serialized by the runtime."""
    candidates = [w for key, w in workers.items() if key != selected]
    return min(candidates, key=lambda w: w.last_used, default=None)


def h3_dimensions(value, default="768x768"):
    value = default if value in (None, "auto") else str(value)
    try:
        width, height = map(int, value.split("x"))
    except (ValueError, TypeError):
        raise web.HTTPBadRequest(text="size must be WIDTHxHEIGHT")
    if not all(256 <= x <= 1344 and x % 32 == 0 for x in (width, height)):
        raise web.HTTPBadRequest(
            text="H3 dimensions must be multiples of 32 between 256 and 1344")
    return width, height


class Worker:
    def __init__(self, model):
        self.model = model
        self.port = SPECS[model]["port"]
        self.process = None
        self.last_used = time.monotonic()
        self.loaded = False

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    async def start(self, session):
        directory = STATE / self.model
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("user", "temp", "input"):
            (directory / name).mkdir(exist_ok=True)
        (OUTPUT / self.model).mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(COMFY / "main.py"), "--listen", "0.0.0.0",
                   "--port", str(self.port), "--user-directory", str(directory / "user"),
                   "--input-directory", str(directory / "input"),
                   "--temp-directory", str(directory / "temp"),
                   "--output-directory", str(OUTPUT / self.model),
                   "--extra-model-paths-config", str(Path(__file__).with_name("models.yaml")),
                   "--reserve-vram", "0.15", "--disable-dynamic-vram",
                   "--disable-auto-launch"]
        with (directory / "worker.log").open("ab") as output:
            self.process = await asyncio.create_subprocess_exec(*command, cwd=COMFY,
                stdout=output, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        log.info("started worker model=%s pid=%s", self.model, self.process.pid)
        for _ in range(300):
            if self.process.returncode is not None:
                raise RuntimeError(f"Worker exited; see {directory / 'worker.log'}")
            try:
                async with session.get(self.url + "/system_stats", timeout=ClientTimeout(total=2)) as response:
                    if response.status == 200:
                        return
            except (OSError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(1)
        raise RuntimeError("Comfy worker startup timed out")

    async def stop(self):
        if self.process and self.process.returncode is None:
            log.info("unloading worker model=%s pid=%s", self.model, self.process.pid)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(self.process.wait(), 20)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                await self.process.wait()
        self.loaded = False


class Runtime:
    def __init__(self):
        STATE.mkdir(parents=True, exist_ok=True)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(STATE / "jobs.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self.jobs = {}
        for (raw,) in self.db.execute("SELECT data FROM jobs ORDER BY rowid DESC LIMIT 1000").fetchall():
            job = json.loads(raw)
            if job["status"] in ("queued", "processing"):
                job.update(status="failed", error="Runtime restarted; generation was not replayed")
            self.jobs[job["id"]] = job
            self.persist(job)
        self.queue = asyncio.Queue(maxsize=128)
        self.workers = {}
        self.futures = {}
        self.active = None
        self.session = None
        self.tasks = []
        self.memory_lock = asyncio.Lock()

    def persist(self, job):
        self.db.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?)", (job["id"], json.dumps(job)))
        self.db.commit()

    def submit(self, model, request):
        if self.queue.full():
            raise web.HTTPTooManyRequests(text="Media runtime queue is full")
        job = {"id": "media_" + uuid.uuid4().hex, "model": model, "status": "queued",
               "progress": 0, "created_at": int(time.time()), "request": request}
        self.jobs[job["id"]] = job
        self.persist(job)
        self.futures[job["id"]] = asyncio.get_running_loop().create_future()
        self.queue.put_nowait(job)
        return job

    def find(self, job_id):
        job = self.jobs.get(job_id)
        if job is None:
            row = self.db.execute("SELECT data FROM jobs WHERE id=?", (str(job_id),)).fetchone()
            if row:
                job = json.loads(row[0])
        if not job or job["model"] not in H3_MODELS:
            raise web.HTTPNotFound(text="Video job not found")
        return job

    async def prepare_worker(self, job):
        async with self.memory_lock:
            return await self._prepare_worker(job)

    async def _prepare_worker(self, job):
        model = job["model"]
        worker = self.workers.get(model)
        if worker and worker.process.returncode is not None:
            self.workers.pop(model)
            worker = None
        # A resident worker already owns its weights, so only the generation
        # workspace has to be free; a cold worker must fit the whole pipeline.
        loaded = bool(worker and worker.loaded)
        required = SPECS[model]["workspace_gib"] if loaded else SPECS[model]["startup_gib"]
        headroom = WARM_HEADROOM if loaded else COLD_HEADROOM
        while available_gib() < required + headroom:
            victim = eviction_candidate(self.workers, model)
            if victim is None:
                raise RuntimeError(
                    f"Insufficient unified memory: {available_gib():.1f} GiB available; "
                    f"{required + headroom:.1f} GiB required")
            await victim.stop()
            del self.workers[victim.model]
            await asyncio.sleep(2)
        if worker is None:
            worker = Worker(model)
            self.workers[model] = worker
            await worker.start(self.session)
        worker.last_used = time.monotonic()
        return worker

    async def execute_graph(self, worker, graph, job):
        client_id = uuid.uuid4().hex
        async with self.session.ws_connect(worker.url + "/ws?clientId=" + client_id) as socket:
            async with self.session.post(worker.url + "/prompt", json={"prompt": graph, "client_id": client_id}) as response:
                data = await response.json()
                if response.status != 200:
                    raise RuntimeError("Invalid Comfy workflow: " + json.dumps(data)[:2000])
            prompt_id = data["prompt_id"]

            async def progress():
                async for event in socket:
                    if event.type.name != "TEXT":
                        continue
                    message = json.loads(event.data)
                    if message.get("type") == "progress":
                        state = message.get("data", {})
                        job["progress"] = min(95, 10 + int(80 * state.get("value", 0) / max(1, state.get("max", 1))))

            watcher = asyncio.create_task(progress())
            try:
                for _ in range(3600):
                    if worker.process.returncode is not None:
                        raise RuntimeError("Comfy worker exited during generation")
                    async with self.session.get(worker.url + "/history/" + prompt_id) as response:
                        history = (await response.json()).get(prompt_id)
                    if history:
                        if history.get("status", {}).get("status_str") == "error":
                            raise RuntimeError("Comfy execution failed: " + json.dumps(history["status"].get("messages", []))[-2000:])
                        artifacts = []
                        for output in history.get("outputs", {}).values():
                            for field in ("images", "videos", "gifs"):
                                for item in output.get(field, []):
                                    if item.get("type", "output") != "output":
                                        continue
                                    path = (OUTPUT / worker.model / item.get("subfolder", "") / item["filename"]).resolve()
                                    if not path.is_relative_to((OUTPUT / worker.model).resolve()) or not path.is_file():
                                        raise RuntimeError("Invalid generated artifact path")
                                    artifacts.append(str(path))
                        if not artifacts:
                            raise RuntimeError("No generated artifacts in Comfy history")
                        return artifacts
                    await asyncio.sleep(1)
                raise RuntimeError("Generation exceeded one hour")
            finally:
                watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watcher

    async def consume(self):
        while True:
            job = await self.queue.get()
            self.active = job["model"]
            job.update(status="processing", progress=1)
            self.persist(job)
            try:
                worker = await self.prepare_worker(job)
                r = job["request"]
                graph = h3_graph(r["prompt"], r["width"], r["height"], r["frames"],
                                 (r["seed"] + r.get("index", 0)) % (2**63), model=job["model"],
                                 first_frame=r.get("first_frame"), last_frame=r.get("last_frame"),
                                 output_kind=r.get("output_kind", "video"),
                                 prefix=job["id"], steps=r.get("steps"))
                artifacts = await self.execute_graph(worker, graph, job)
                worker.loaded = True
                worker.last_used = time.monotonic()
                job.update(status="completed", progress=100, artifacts=artifacts,
                           completed_at=int(time.time()))
            except Exception as error:
                log.exception("generation failed id=%s model=%s", job["id"], job["model"])
                job.update(status="failed", error=str(error))
                worker = self.workers.pop(job["model"], None)
                if worker:
                    await worker.stop()
            finally:
                self.persist(job)
                future = self.futures.pop(job["id"], None)
                if future and not future.done():
                    future.set_result(job)
                self.active = None
                self.queue.task_done()

    async def memory_guard(self):
        while True:
            await asyncio.sleep(2)
            if available_gib() < HEADROOM:
                async with self.memory_lock:
                    victim = eviction_candidate(self.workers, self.active)
                    if victim and available_gib() < HEADROOM:
                        await victim.stop()
                        self.workers.pop(victim.model, None)

    async def lifecycle(self, app):
        self.session = ClientSession(timeout=ClientTimeout(total=120, connect=10))
        self.tasks = [asyncio.create_task(self.consume()), asyncio.create_task(self.memory_guard())]
        try:
            await self.prepare_worker({"model": H3_FAST, "request": {}})
        except Exception as error:
            log.warning("H3 warm worker unavailable: %s", error)
        yield
        for task in self.tasks:
            task.cancel()
        for task in self.tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for worker in self.workers.values():
            await worker.stop()
        await self.session.close()
        self.db.close()


def prompt_text(value):
    value = str(value or "").strip()
    if not value or len(value) > 20000:
        raise web.HTTPBadRequest(text="A prompt of 1–20000 characters is required")
    return value


def job_summary(job):
    return {key: job[key] for key in ("id", "model", "status", "progress",
            "created_at", "completed_at", "error") if key in job}


def chat_response(content, model=H3_FAST, **extra):
    return web.json_response({"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
        "created": int(time.time()), "model": model, "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": json.dumps(content)}}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, **extra})


@web.middleware
async def authentication(request, handler):
    if request.path != "/health":
        supplied = request.headers.get("Authorization", "").removeprefix("Bearer ")
        if not TOKEN or not hmac.compare_digest(supplied, TOKEN):
            return web.json_response({"error": {"message": "Unauthorized", "type": "authentication_error"}}, status=401)
    return await handler(request)


def create_app(runtime):
    app = web.Application(middlewares=[authentication], client_max_size=64 * 1024**2)
    app.cleanup_ctx.append(runtime.lifecycle)

    async def health(request):
        return web.json_response({"status": "ok"})

    async def models(request):
        data = []
        for model, spec in SPECS.items():
            data.append({"id": model, "object": "model", "created": 1793952000,
                "owned_by": "spark-media", "max_model_len": 32768,
                "input_modalities": ["text", "image"],
                "output_modalities": ["image", "video"],
                "label": H3_MODELS[model]["label"]})
        return web.json_response({"object": "list", "data": data})

    async def status(request):
        return web.json_response({"available_gib": available_gib(), "headroom_gib": HEADROOM,
            "active_model": runtime.active, "queued": runtime.queue.qsize(),
            "workers": {model: {"pid": worker.process.pid if worker.process else None,
                "loaded": worker.loaded, "port": worker.port}
                for model, worker in runtime.workers.items()},
            "comfy_version": "0.44.0"})

    async def images(request):
        body = await request.json()
        model = str(body.get("model", "")).strip()
        if model == "bigmama-image":
            model = H3_FAST
        if model not in H3_MODELS:
            raise web.HTTPBadRequest(text="This endpoint requires " + " or ".join(H3_MODELS))
        width, height = h3_dimensions(body.get("size"))
        output_format = str(body.get("output_format", "png")).lower()
        if output_format not in ("png", "jpeg", "webp"):
            raise web.HTTPBadRequest(text="Unsupported output_format")
        if body.get("response_format") not in (None, "b64_json"):
            raise web.HTTPBadRequest(text="This image backend supports response_format=b64_json")
        n = int(body.get("n", 1))
        if not 1 <= n <= 4:
            raise web.HTTPBadRequest(text="n must be between 1 and 4")
        seed = int(body.get("seed", secrets.randbits(63)))
        prompt = prompt_text(body.get("prompt"))
        jobs = [runtime.submit(model, {"prompt": prompt, "width": width, "height": height,
            "frames": 5, "seed": seed, "index": index, "output_kind": "image"})
            for index in range(n)]
        results = await asyncio.gather(*(asyncio.shield(runtime.futures[job["id"]]) for job in jobs))
        items = []
        for result in results:
            if result["status"] != "completed":
                return web.json_response({"error": {"message": result.get("error"),
                    "type": "generation_error"}}, status=500)
            with Image.open(result["artifacts"][0]) as image:
                buffer = io.BytesIO()
                image.convert("RGB").save(buffer, format=output_format.upper())
                items.append({"b64_json": base64.b64encode(buffer.getvalue()).decode()})
        return web.json_response({"created": int(time.time()), "data": items})

    async def chat(request):
        body = await request.json()
        model = str(body.get("model", "")).strip()
        if model == "bigmama-image":
            model = H3_FAST
        if model not in H3_MODELS or body.get("stream"):
            raise web.HTTPBadRequest(text="Video control requires an H3 model and stream=false")
        options = body.get("video") or {}
        operation = options.get("operation", "create")
        if operation in ("status", "content"):
            job = runtime.find(options.get("job_id"))
            if operation == "content":
                if job["status"] != "completed":
                    raise web.HTTPConflict(text="Video is not complete")
                path = Path(job["artifacts"][0])
                if path.stat().st_size > 40 * 1024**2:
                    raise web.HTTPRequestEntityTooLarge(max_size=40 * 1024**2, actual_size=path.stat().st_size)
                return chat_response(job_summary(job), model=job["model"],
                    video={"b64_json": base64.b64encode(path.read_bytes()).decode(),
                           "mime_type": "video/mp4"})
            return chat_response(job_summary(job), model=job["model"])
        if operation != "create":
            raise web.HTTPBadRequest(text="Unknown video operation")
        messages = [m for m in body.get("messages", []) if m.get("role") == "user"]
        prompt = messages[-1].get("content") if messages else body.get("prompt")
        width, height = h3_dimensions(options.get("size"), "768x512")
        fps = int(options.get("fps", 24))
        seconds = float(options.get("seconds", 4))
        if fps != 24 or not 0 < seconds <= 15:
            raise web.HTTPBadRequest(text="Supported: 24 fps, up to 15 seconds")
        frames = h3_frames(seconds)
        job = runtime.submit(model, {"prompt": prompt_text(prompt), "width": width,
            "height": height, "frames": frames, "seed": int(options.get("seed", secrets.randbits(63))),
            "output_kind": "video"})
        return chat_response(job_summary(job), model=model)

    app.add_routes([web.get("/health", health), web.get("/v1/models", models),
                    web.get("/admin/status", status), web.post("/v1/images/generations", images),
                    web.post("/v1/chat/completions", chat)])
    return app


if __name__ == "__main__":
    if len(TOKEN) < 24:
        raise SystemExit("MEDIA_API_KEY must contain at least 24 characters")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(create_app(Runtime()), host="0.0.0.0", port=int(os.environ.get("PORT", "18890")), access_log=None)
