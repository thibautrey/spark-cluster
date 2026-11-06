"""Authenticated media API and a memory-aware queue for a unified-memory Spark.

Image generation uses the OpenAI images API. Video creation/status/content use
the existing MultiVibe chat transport with an explicit `video.operation` field;
this keeps authentication and provider routing in MultiVibe without pretending
video jobs are text generation or requiring an additional public proxy.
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

from workflows import FLUX, LTX, image_graph, video_graph

GIB = 1024 ** 3
STATE = Path(os.environ.get("STATE_ROOT", "/state"))
OUTPUT = Path(os.environ.get("OUTPUT_ROOT", "/outputs"))
COMFY = Path(os.environ.get("COMFY_ROOT", "/opt/ComfyUI"))
HEADROOM = float(os.environ.get("MEDIA_HEADROOM_GIB", "12"))
TOKEN = os.environ.get("MEDIA_API_KEY", "")
SPECS = {
    FLUX: {"port": 8189, "startup_gib": 28, "workspace_gib": 5, "modality": "image"},
    LTX: {"port": 8190, "startup_gib": 72, "workspace_gib": 16, "modality": "video"},
}
log = logging.getLogger("spark-media")


def available_gib():
    return psutil.virtual_memory().available / GIB


def eviction_candidate(workers, selected):
    """Never evict the requested model; jobs are serialized by the runtime."""
    candidates = [w for key, w in workers.items() if key != selected]
    return min(candidates, key=lambda w: w.last_used, default=None)


def dimensions(value, modality):
    default = "1024x1024" if modality == "image" else "768x512"
    value = default if value in (None, "auto") else str(value)
    try:
        width, height = map(int, value.split("x"))
    except (ValueError, TypeError):
        raise web.HTTPBadRequest(text="size must be WIDTHxHEIGHT")
    multiple = 16 if modality == "image" else 32
    maximum = 2048 if modality == "image" else 1280
    if not all(256 <= x <= maximum and x % multiple == 0 for x in (width, height)):
        raise web.HTTPBadRequest(text=f"Dimensions must be multiples of {multiple}, between 256 and {maximum}")
    if modality == "video" and width * height > 1280 * 768:
        raise web.HTTPBadRequest(text="Video resolution exceeds the configured Spark budget")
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
        command = [sys.executable, str(COMFY / "main.py"), "--listen", "127.0.0.1",
                   "--port", str(self.port), "--user-directory", str(directory / "user"),
                   "--input-directory", str(directory / "input"),
                   "--temp-directory", str(directory / "temp"), "--output-directory", str(OUTPUT / self.model),
                   "--extra-model-paths-config", str(Path(__file__).with_name("models.yaml")),
                   "--reserve-vram", str(HEADROOM), "--cache-ram", str(HEADROOM), str(HEADROOM),
                   "--disable-all-custom-nodes", "--disable-auto-launch"]
        with (directory / "worker.log").open("ab") as output:
            self.process = await asyncio.create_subprocess_exec(*command, cwd=COMFY,
                stdout=output, stderr=asyncio.subprocess.STDOUT, start_new_session=True)
        log.info("started worker model=%s pid=%s", self.model, self.process.pid)
        for _ in range(180):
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
        if not job or job["model"] != LTX:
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
        required = SPECS[model]["workspace_gib"] if worker and worker.loaded else SPECS[model]["startup_gib"]
        if worker and worker.loaded:
            # Inspect current allocations rather than assuming the cache stayed
            # resident. CPU offload and CUDA allocations share physical RAM here.
            held = 0.0
            try:
                async with self.session.get(worker.url + "/system_stats") as response:
                    stats = await response.json()
                for device in stats.get("devices", []):
                    held += max(0, device.get("torch_vram_total", 0) - device.get("torch_vram_free", 0)) / GIB
            except (OSError, asyncio.TimeoutError):
                pass
            required = max(required, SPECS[model]["startup_gib"] - held)
        if model == LTX:
            r = job["request"]
            scale = r["width"] * r["height"] * r["frames"] / (768 * 512 * 97)
            required += max(0, scale - 1) * 16
        while available_gib() < required + HEADROOM:
            victim = eviction_candidate(self.workers, model)
            if victim is None:
                raise RuntimeError(f"Insufficient unified memory: {available_gib():.1f} GiB available; {required + HEADROOM:.1f} GiB required")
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
                if job["model"] == FLUX:
                    artifacts = []
                    for index in range(r["n"]):
                        graph = image_graph(r["prompt"], r["width"], r["height"], (r["seed"] + index) % (2**63), job["id"])
                        artifacts.extend(await self.execute_graph(worker, graph, job))
                else:
                    graph = video_graph(r["prompt"], r["width"], r["height"], r["frames"], r["fps"], r["seed"], job["id"])
                    artifacts = await self.execute_graph(worker, graph, job)
                worker.loaded = True
                worker.last_used = time.monotonic()
                job.update(status="completed", progress=100, artifacts=artifacts, completed_at=int(time.time()))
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
    return {key: job[key] for key in ("id", "model", "status", "progress", "created_at", "completed_at", "error") if key in job}


def chat_response(content, **extra):
    return web.json_response({"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion",
        "created": int(time.time()), "model": LTX, "choices": [{"index": 0, "finish_reason": "stop",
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
        return web.json_response({"object": "list", "data": [{"id": model, "object": "model",
            "created": 1793952000, "owned_by": "spark-media", "max_model_len": 32768,
            "input_modalities": ["text"], "output_modalities": [spec["modality"]]} for model, spec in SPECS.items()]})

    async def status(request):
        return web.json_response({"available_gib": available_gib(), "headroom_gib": HEADROOM,
            "active_model": runtime.active, "queued": runtime.queue.qsize(),
            "workers": {model: {"pid": worker.process.pid if worker.process else None,
                "loaded": worker.loaded, "port": worker.port} for model, worker in runtime.workers.items()},
            "comfy_version": "0.44.0"})

    async def images(request):
        body = await request.json()
        if body.get("model") != FLUX:
            raise web.HTTPBadRequest(text="This endpoint requires model " + FLUX)
        width, height = dimensions(body.get("size"), "image")
        output_format = str(body.get("output_format", "png")).lower()
        if output_format not in ("png", "jpeg", "webp"):
            raise web.HTTPBadRequest(text="Unsupported output_format")
        if body.get("response_format") not in (None, "b64_json"):
            raise web.HTTPBadRequest(text="This image backend supports response_format=b64_json")
        n = int(body.get("n", 1))
        if not 1 <= n <= 4:
            raise web.HTTPBadRequest(text="n must be between 1 and 4")
        job = runtime.submit(FLUX, {"prompt": prompt_text(body.get("prompt")), "width": width,
            "height": height, "n": n, "seed": int(body.get("seed", secrets.randbits(63)))})
        future = runtime.futures[job["id"]]
        result = await asyncio.shield(future)
        if result["status"] != "completed":
            return web.json_response({"error": {"message": result.get("error"), "type": "generation_error"}}, status=500)
        items = []
        for path in result["artifacts"]:
            with Image.open(path) as image:
                buffer = io.BytesIO()
                image.convert("RGB").save(buffer, format=output_format.upper())
                items.append({"b64_json": base64.b64encode(buffer.getvalue()).decode()})
        return web.json_response({"created": result["completed_at"], "data": items})

    async def chat(request):
        body = await request.json()
        if body.get("model") != LTX or body.get("stream"):
            raise web.HTTPBadRequest(text="Video control requires model " + LTX + " and stream=false")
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
                return chat_response(job_summary(job), video={"b64_json": base64.b64encode(path.read_bytes()).decode(), "mime_type": "video/mp4"})
            return chat_response(job_summary(job))
        if operation != "create":
            raise web.HTTPBadRequest(text="Unknown video operation")
        messages = [m for m in body.get("messages", []) if m.get("role") == "user"]
        prompt = messages[-1].get("content") if messages else body.get("prompt")
        width, height = dimensions(options.get("size"), "video")
        fps = int(options.get("fps", 24))
        seconds = float(options.get("seconds", 4))
        if fps != 24 or not 0 < seconds <= 8:
            raise web.HTTPBadRequest(text="Supported: 24 fps, up to 8 seconds")
        frames = int(options.get("frames", math.ceil(seconds * fps / 8) * 8 + 1))
        if not 9 <= frames <= 193 or frames % 8 != 1:
            raise web.HTTPBadRequest(text="frames must be 8n+1, between 9 and 193")
        job = runtime.submit(LTX, {"prompt": prompt_text(prompt), "width": width, "height": height,
            "frames": frames, "fps": fps, "seed": int(options.get("seed", secrets.randbits(63)))})
        return chat_response(job_summary(job))

    app.add_routes([web.get("/health", health), web.get("/v1/models", models),
                    web.get("/admin/status", status), web.post("/v1/images/generations", images),
                    web.post("/v1/chat/completions", chat)])
    return app


if __name__ == "__main__":
    if len(TOKEN) < 24:
        raise SystemExit("MEDIA_API_KEY must contain at least 24 characters")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(create_app(Runtime()), host="0.0.0.0", port=int(os.environ.get("PORT", "18890")), access_log=None)
