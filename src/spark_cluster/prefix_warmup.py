"""Bounded private app-prefix profiles, restored opportunistically after runtime restarts.

These are requests to the inference engine only: generated tool calls are never executed.
The runtime's durable KV store owns correctness and invalidation. Profiles only bring
frequently used prefixes and kernels back into the hot tier while the runtime is idle.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import httpx

from .external_runtime import health_document, health_state_ready

MAX_PROFILES = 12
MAX_TEXT = 32_768
MAX_BYTES = 2 * 1024 * 1024


def _health_ok(health: dict) -> bool:
    """Idle sampling needs no declared failure; an empty body is still live."""
    return health_state_ready(health)


def _uptime(health: dict) -> float | None:
    for key in ("uptime_s", "prompt_tokens_total"):
        value = health.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _metrics_facts(body: str) -> dict:
    """Restart marker and live request counts from a Prometheus text body.

    Engines that answer `/health` with an empty body (vLLM does) expose no
    uptime, inflight or queue there, but their metrics still carry the process
    start time and running/waiting request gauges.
    """
    facts: dict[str, float] = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name not in {
            "process_start_time_seconds",
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
        }:
            continue
        try:
            value = float(line.rsplit(" ", 1)[-1])
        except ValueError:
            continue
        if name == "process_start_time_seconds":
            facts["started_at"] = value
            continue
        key = "running" if name == "vllm:num_requests_running" else "waiting"
        facts[key] = facts.get(key, 0.0) + value  # Sum across engine series.
    return facts


def _idle(health: dict) -> bool:
    live = health.get("live")
    if not isinstance(live, dict):
        live = {}
    inflight = health.get("inflight")
    queued = health.get("queued")
    if inflight is None:
        inflight = live.get("connections", 0)
    if queued is None:
        queued = live.get("waiting", 0)
    if isinstance(queued, (int, float)) and queued > 0:
        return False
    max_batch = health.get("max_batch_size")
    if (
        isinstance(max_batch, (int, float))
        and isinstance(inflight, (int, float))
        and inflight >= max_batch
    ):
        return False
    # TensorFold exposes live batch capacity instead of explicit idle seconds.
    # A one-token warmup can use a free batch slot without waiting for total idleness.
    if "live" in health:
        return True
    # Legacy Strata health exposes explicit inflight/queued/idle_s.
    if isinstance(inflight, (int, float)) and inflight > 0:
        return False
    idle_s = health.get("idle_s")
    if isinstance(idle_s, (int, float)) and idle_s < 5:
        return False
    return True


def _model_matches(profile_model: str | None, models: set[str]) -> bool:
    if not profile_model:
        return False
    if profile_model in models:
        return True
    normalized = profile_model.lower().replace("_", "-")
    for model in models:
        candidate = model.lower().replace("_", "-")
        if normalized == candidate:
            return True
        if normalized.startswith(candidate + "-") or candidate.startswith(normalized + "-"):
            return True
    return False


class PrefixWarmup:
    def __init__(self, root: Path, external):
        self.root = root
        self.external = external
        self.lock = threading.RLock()
        self.task: asyncio.Task | None = None
        self.attempted: dict[str, float] = {}
        self.last_uptime: dict[str, float] = {}
        self.results: dict[str, dict] = {}
        self.pending: set[asyncio.Task] = set()
        self.transport = None
        self.ttl_seconds = max(0.0, float(os.getenv("SPARK_PREFIX_WARMUP_TTL_S", "2592000")))
        self.top_profiles = max(1, int(os.getenv("SPARK_PREFIX_WARMUP_TOP_N", "3")))
        self.enabled = os.getenv("SPARK_PREFIX_WARMUP_ENABLED", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }

    def observe(self, payload: dict) -> None:
        if len(self.pending) >= 8:
            return

        async def record():
            try:
                await asyncio.to_thread(self.remember, payload)
            except (OSError, ValueError, TypeError):
                logging.getLogger(__name__).warning("App prefix persistence failed")

        task = asyncio.create_task(record())
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)

    def _read(self) -> list[dict]:
        result = []
        if not self.root.exists():
            return result
        for path in self.root.glob("*.json"):
            try:
                if path.stat().st_size <= MAX_BYTES + 4096:
                    value = json.loads(path.read_text())
                    if (
                        isinstance(value, dict)
                        and value.get("id") == path.stem
                        and isinstance(value.get("body"), dict)
                        and isinstance(value.get("model"), str)
                    ):
                        result.append(value)
            except (OSError, ValueError):
                continue
        return result

    def remember(self, payload: dict) -> None:
        model, messages = payload.get("model"), payload.get("messages")
        if not isinstance(model, str) or not isinstance(messages, list):
            return
        prefix = []
        remaining = MAX_TEXT
        for message in messages:
            if not isinstance(message, dict) or not isinstance(message.get("content"), str):
                break  # No image URL refetches, tool results or replayed tool invocations.
            if message.get("role") not in {"system", "developer", "user"}:
                break
            text = message["content"][:remaining]
            if message["role"] == "user" and len(text) < 2048:
                break  # End the warm prompt at the reusable system/tool boundary.
            prefix.append({"role": message["role"], "content": text})
            remaining -= len(text)
            if remaining <= 0 or message["role"] == "user":
                break
        tool_size = len(json.dumps(payload.get("tools", payload.get("functions", []))))
        if not prefix or sum(len(m["content"]) for m in prefix) + tool_size < 1024:
            return
        body = {
            key: payload[key]
            for key in (
                "tools",
                "tool_choice",
                "parallel_tool_calls",
                "response_format",
                "functions",
                "function_call",
                "thinking",
                "reasoning",
                "reasoning_effort",
                "chat_template_kwargs",
            )
            if key in payload
        }
        body.update(
            model=model,
            messages=prefix,
            temperature=0,
            max_tokens=1,
            stream=False,
        )
        encoded = json.dumps(body, ensure_ascii=False).encode()
        if len(encoded) > MAX_BYTES:
            return
        identity = {
            "model": model,
            "tools": body.get("tools", body.get("functions")),
            "mode": {
                key: body[key]
                for key in (
                    "thinking",
                    "reasoning",
                    "reasoning_effort",
                    "chat_template_kwargs",
                )
                if key in body
            },
            "leading": [{"role": m["role"], "content": m["content"][:1024]} for m in prefix],
        }
        profile_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        with self.lock:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.root.chmod(0o700)
            profiles = self._read()
            prior = next((p for p in profiles if p["id"] == profile_id), {})
            value = dict(
                id=profile_id,
                model=model,
                body=body,
                bytes=len(encoded),
                seen=int(prior.get("seen", 0)) + 1,
                updated_at=time.time(),
            )
            fd, temp = tempfile.mkstemp(prefix=".prefix-", dir=self.root)
            try:
                with os.fdopen(fd, "w") as stream:
                    json.dump(value, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, self.root / f"{profile_id}.json")
            finally:
                if os.path.exists(temp):
                    os.unlink(temp)
            profiles = sorted(
                (p for p in profiles if p["id"] != profile_id),
                key=lambda p: p.get("updated_at", 0),
                reverse=True,
            )
            for old in profiles[MAX_PROFILES - 1 :]:
                (self.root / f"{old['id']}.json").unlink(missing_ok=True)

    def status(self) -> dict:
        with self.lock:
            profiles = self._read()
        return {
            "profiles": [
                {key: p.get(key) for key in ("id", "model", "bytes", "seen", "updated_at")}
                for p in profiles
            ],
            "last_results": list(self.results.values()),
            "max_profiles": MAX_PROFILES,
            "max_text_characters": MAX_TEXT,
            "ttl_seconds": self.ttl_seconds,
            "top_profiles": self.top_profiles,
            "enabled": self.enabled,
            "policy": (
                "Private text/tool prefixes only; one-token warmup while idle. No tools execute."
            ),
        }

    async def start(self) -> None:
        self.task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        if self.pending:
            await asyncio.gather(*self.pending, return_exceptions=True)

    async def sample(self) -> None:
        if not self.external or not self.enabled:
            return
        try:
            clusters = [
                cluster
                for cluster in self.external.registry.list()
                if self.external.configured(cluster)
            ]
        except AttributeError:
            return
        for cluster in clusters:
            await self._sample_cluster(cluster)

    async def _metrics(self, client, cluster, base: str) -> dict:
        try:
            response = await client.get(
                base + "/metrics", headers=self.external._headers(cluster), timeout=3
            )
            response.raise_for_status()
        except (httpx.HTTPError, ValueError):
            return {}
        return _metrics_facts(response.text)

    async def _sample_cluster(self, cluster) -> None:
        base = self.external.base_url(cluster).removesuffix("/v1")
        transport = self.transport or self.external.transport
        async with httpx.AsyncClient(timeout=3, transport=transport, trust_env=False) as client:
            try:
                response = await client.get(base + "/health")
                response.raise_for_status()
                health = health_document(response)
                if not _health_ok(health):
                    return
                uptime = _uptime(health)
                if uptime is None:
                    facts = await self._metrics(client, cluster, base)
                    started_at = facts.get("started_at")
                    if started_at:
                        uptime = time.time() - started_at
                    # An empty health body still has to prove the runtime is idle.
                    health = {
                        "inflight": facts.get("running", 0),
                        "queued": facts.get("waiting", 0),
                    }
                if uptime is None:
                    return
                previous = self.last_uptime.get(cluster.id)
                if previous is not None and uptime < previous - 1:
                    self.attempted.clear()
                self.last_uptime[cluster.id] = uptime
                if not _idle(health):
                    return
                probe = await self.external.probe(cluster)
                if probe.status != "ready":
                    return
                models = {str(m["id"]) for m in probe.models}
                with self.lock:
                    profiles = sorted(self._read(), key=lambda p: p.get("seen", 0), reverse=True)
                profiles = profiles[: self.top_profiles]
                now = time.monotonic()
                for profile in profiles:
                    key = cluster.id + ":" + profile["id"]
                    last = self.attempted.get(key)
                    if last is not None and now - last < self.ttl_seconds:
                        continue
                    if not _model_matches(profile.get("model"), models):
                        continue
                    # Mark before dispatch: a timeout is not a reason for an endless warmup loop.
                    self.attempted[key] = now
                    start = time.monotonic()
                    result = {"id": profile["id"], "model": profile["model"], "ok": False}
                    try:
                        reply = await client.post(
                            base + "/v1/chat/completions",
                            json=profile["body"],
                            headers=self.external._headers(cluster),
                            timeout=300,
                        )
                        reply.raise_for_status()
                        value = reply.json()
                        result["ok"] = bool(value.get("choices")) and not value.get("error")
                        result["usage"] = value.get("usage")
                    except (httpx.HTTPError, ValueError, TypeError) as error:
                        result["error"] = type(error).__name__
                    result["elapsed_ms"] = round((time.monotonic() - start) * 1000, 1)
                    result["at"] = time.time()
                    self.results[profile["id"]] = result
                    if len(self.results) > MAX_PROFILES:
                        self.results.pop(next(iter(self.results)))
                    break  # Recheck health/idle before warming the next app profile.
            except (httpx.HTTPError, ValueError, TypeError, AttributeError):
                return

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(15)
            await self.sample()
