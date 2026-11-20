#!/usr/bin/env python3
"""Sparkdash launcher delegating lifecycle to the authenticated model pool.

Runs INSIDE the spark-cluster-controller container (see start.sh/stop.sh), so the
admin token never leaves it and Tower needs no host-side Python. No Docker runtime
is launched independently of the pool, so its GPU reservations stay authoritative.

Settings come from SETTINGS_JSON when the callers pass it; otherwise the local
settings.json is used for a direct `python3 launcher.py start` on a Python host.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL = "groxaxo/qwen3-embed-8b-gptq"
CLUSTER = "local-28c96f94e56b"
API = os.environ.get("SPARK_CLUSTER_POOL_API", "http://192.168.1.149:18771")
PLAN_ATTEMPTS = int(os.environ.get("PLAN_ATTEMPTS", "30"))
PLAN_RETRY_SECONDS = int(os.environ.get("PLAN_RETRY_SECONDS", "10"))


def call(method, path, body=None):
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("SPARK_CLUSTER_MODEL_ADMIN_TOKEN")
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(
        API + path,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(error.read().decode() or f"HTTP {error.code}")


def settings():
    inline = os.environ.get("SETTINGS_JSON")
    if inline:
        return json.loads(inline)
    local = Path(__file__).with_name("settings.json")
    if not local.is_file():
        raise RuntimeError("No settings: pass SETTINGS_JSON or run from the launcher directory")
    return json.loads(local.read_text())


def main(action):
    if action == "stop":
        call("POST", "/api/v1/pool/unload", {"model_id": MODEL})
        print("Embedding runtime stopped through the model pool", flush=True)
        return
    if action != "start":
        raise ValueError("Expected start or stop")
    want = settings()
    inventory = call("GET", "/api/v1/pool")
    existing = next(
        (
            model
            for cluster in inventory["clusters"]
            for model in cluster["models"]
            if model["id"] == MODEL and model.get("loaded")
        ),
        None,
    )
    if existing and all(existing.get("last_settings", {}).get(k) == v for k, v in want.items()):
        if not existing.get("keep_loaded"):
            call("PATCH", f"/api/v1/pool/models/{MODEL}/retention", {"keep_loaded": True})
        print("Requested embedding configuration is already loaded", flush=True)
        return
    # A just-stopped runtime can still hold VRAM for a few seconds, so the plan
    # reports "waiting" during teardown. Retry briefly instead of failing a restart.
    plan = {}
    for _ in range(PLAN_ATTEMPTS):
        plan = call("POST", "/api/v1/pool/node/plan", {"model_id": MODEL, "settings": want})
        if not plan.get("compatible"):
            raise RuntimeError("Embedding placement rejected: " + str(plan.get("reason")))
        if not plan.get("waiting"):
            break
        time.sleep(PLAN_RETRY_SECONDS)
    if plan.get("waiting"):
        raise RuntimeError("Embedding placement is waiting: " + str(plan.get("reason")))
    # Persist first: every later auto-load must use the same GPU configuration.
    call(
        "PUT",
        f"/api/v1/pool/models/{MODEL}/settings",
        {"keep_loaded": False, "cluster_id": CLUSTER, "last_settings": want},
    )
    job = call(
        "POST", "/api/v1/pool/load", {"model_id": MODEL, "cluster_id": CLUSTER, "settings": want}
    )
    print("Pool load job: " + job["id"], flush=True)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        inventory = call("GET", "/api/v1/pool")
        current = next((j for j in inventory.get("jobs", []) if j["id"] == job["id"]), None)
        if current and current["status"] == "failed":
            raise RuntimeError(current.get("message", "Pool load failed"))
        if current and current["status"] == "ready":
            call("PATCH", f"/api/v1/pool/models/{MODEL}/retention", {"keep_loaded": True})
            print("Embedding ready and retained; public model qwen3-embedding-8b unchanged", flush=True)
            return
        time.sleep(10)
    raise TimeoutError("Embedding pool launch exceeded 30 minutes")


if __name__ == "__main__":
    try:
        main(os.environ.get("SPARK_LAUNCHER_ACTION") or sys.argv[1])
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
