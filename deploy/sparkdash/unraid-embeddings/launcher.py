#!/usr/bin/env python3
"""Sparkdash launcher delegating lifecycle to the existing authenticated model pool.

Run on Tower; credentials stay inside the controller container. No Docker runtime
is launched independently of the pool, so its GPU reservations remain authoritative.
"""
import json
from pathlib import Path
import subprocess
import sys
import time

MODEL = "groxaxo/qwen3-embed-8b-gptq"
CONTROLLER = "spark-cluster-controller"
CLIENT = '''
import json, os, sys, urllib.request, urllib.error
method, path, body = sys.argv[1:]
headers = {"Content-Type": "application/json"}
token = os.environ.get("SPARK_CLUSTER_MODEL_ADMIN_TOKEN")
if token:
    headers["Authorization"] = "Bearer " + token
request = urllib.request.Request("http://192.168.1.149:18771" + path,
    data=None if body == "null" else body.encode(), method=method, headers=headers)
try:
    with urllib.request.urlopen(request, timeout=1200) as response:
        print(response.read().decode())
except urllib.error.HTTPError as error:
    print(error.read().decode(), file=sys.stderr)
    sys.exit(1)
'''


def call(method, path, body=None):
    result = subprocess.run(
        ["docker", "exec", CONTROLLER, "python", "-c", CLIENT,
         method, path, json.dumps(body)],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Controller request failed")
    return json.loads(result.stdout)


def main(action):
    payload = {"model_id": MODEL}
    if action == "stop":
        call("POST", "/api/v1/pool/unload", payload)
        print("Embedding runtime stopped through the model pool", flush=True)
        return
    if action != "start":
        raise ValueError("Expected start or stop")
    settings = json.loads(Path(__file__).with_name("settings.json").read_text())
    inventory = call("GET", "/api/v1/pool")
    existing = next((model for node in inventory["clusters"] for model in node["models"]
                     if model["id"] == MODEL and model.get("loaded")), None)
    if existing and all(existing.get("last_settings", {}).get(k) == v
                        for k, v in settings.items()):
        if not existing.get("keep_loaded"):
            call("PATCH", "/api/v1/pool/models/" + MODEL + "/retention", {"keep_loaded": True})
        print("Requested embedding configuration is already loaded", flush=True)
        return
    plan = call("POST", "/api/v1/pool/node/plan", {**payload, "settings": settings})
    if not plan.get("compatible"):
        raise RuntimeError("Embedding placement rejected: " + str(plan.get("reason")))
    if plan.get("waiting"):
        raise RuntimeError("Embedding placement is waiting: " + str(plan.get("reason")))
    # Persist first: all subsequent auto-loads must use the same GPU configuration.
    call("PUT", "/api/v1/pool/models/" + MODEL + "/settings", {
        "keep_loaded": False, "cluster_id": "local-28c96f94e56b", "last_settings": settings,
    })
    job = call("POST", "/api/v1/pool/load", {
        **payload, "cluster_id": "local-28c96f94e56b", "settings": settings,
    })
    print("Pool load job: " + job["id"], flush=True)
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        inventory = call("GET", "/api/v1/pool")
        current = next((j for j in inventory["jobs"] if j["id"] == job["id"]), None)
        if current and current["status"] == "failed":
            raise RuntimeError(current.get("message", "Pool load failed"))
        if current and current["status"] == "ready":
            call("PATCH", "/api/v1/pool/models/" + MODEL + "/retention", {"keep_loaded": True})
            print("Embedding ready and retained; public model qwen3-embedding-8b unchanged", flush=True)
            return
        time.sleep(15)
    raise TimeoutError("Embedding pool launch exceeded 30 minutes")


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except Exception as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
