#!/usr/bin/env python3
"""Submit MiniMax-H3 work through MultiVibe (default) or a ComfyUI endpoint.

Examples:
  python h3_client.py image --prompt "A red poppy on cream paper" --size 768x768
  python h3_client.py video --prompt "A sailboat at golden hour" --seconds 4
  python h3_client.py video --prompt "A sailboat" --via comfyui --base-url http://192.168.1.59:8189
  python h3_client.py video --prompt "The flower sways" --image poppy.png --seconds 4
  python h3_client.py workflow --workflow h3_t2v_api.json --output out.mp4

ComfyUI has no authentication on the private LAN. MultiVibe requires a bearer
key in MULTIVIBE_API_KEY; never put that key in a workflow or prompt.
"""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
import time
import uuid

try:
    import requests
except ImportError as error:
    raise SystemExit("Install requests: python -m pip install requests") from error

from h3_workflows import H3_FAST, H3_BASE, h3_frames, h3_graph

COMFY_DEFAULT = "http://192.168.1.149:18188"
MULTIVIBE_DEFAULT = "http://192.168.1.149:1455/v1"


def post_json(url, body, timeout=120, headers=None):
    response = requests.post(url, json=body, timeout=timeout, headers=headers)
    response.raise_for_status()
    return response.json()


def upload_image(base_url, path):
    with open(path, "rb") as handle:
        response = requests.post(base_url.rstrip("/") + "/upload/image",
            files={"image": (Path(path).name, handle, "image/png")},
            data={"overwrite": "true"}, timeout=120)
    response.raise_for_status()
    result = response.json()
    return result.get("name") or Path(path).name


def wait_history(base_url, prompt_id, timeout=3600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = requests.get(base_url.rstrip("/") + "/history/" + prompt_id, timeout=30)
        response.raise_for_status()
        history = response.json().get(prompt_id)
        if history:
            status = history.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError("ComfyUI execution failed: " + json.dumps(status.get("messages", []))[-3000:])
            return history
        time.sleep(2)
    raise TimeoutError("ComfyUI job exceeded the timeout")


def download_outputs(base_url, history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for output in history.get("outputs", {}).values():
        for field in ("images", "videos", "gifs"):
            for item in output.get(field, []):
                if item.get("type", "output") != "output":
                    continue
                params = {"filename": item["filename"], "subfolder": item.get("subfolder", ""),
                          "type": "output"}
                response = requests.get(base_url.rstrip("/") + "/view", params=params, timeout=120)
                response.raise_for_status()
                suffix = Path(item["filename"]).suffix or ".bin"
                target = output_dir / ("h3_" + uuid.uuid4().hex + suffix)
                target.write_bytes(response.content)
                paths.append(target)
    if not paths:
        raise RuntimeError("No output artifacts found in ComfyUI history")
    return paths


def run_graph(base_url, graph, output_dir, timeout=3600):
    client_id = uuid.uuid4().hex
    response = requests.post(base_url.rstrip("/") + "/prompt",
        json={"prompt": graph, "client_id": client_id}, timeout=120)
    response.raise_for_status()
    prompt_id = response.json()["prompt_id"]
    history = wait_history(base_url, prompt_id, timeout)
    return download_outputs(base_url, history, output_dir)


def image(args):
    key = os.environ.get("MULTIVIBE_API_KEY", "")
    if not key:
        raise SystemExit("MULTIVIBE_API_KEY is required for the image alias")
    model = args.model or H3_FAST
    body = {"model": model, "prompt": args.prompt, "size": args.size,
            "seed": args.seed, "n": 1, "response_format": "b64_json"}
    response = requests.post(args.multivibe_url.rstrip("/") + "/images/generations",
        json=body, headers={"Authorization": "Bearer " + key}, timeout=1800)
    response.raise_for_status()
    data = response.json()["data"][0]["b64_json"]
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(base64.b64decode(data))
    print(target)


def video_multivibe(args):
    """Text-to-video through MultiVibe (the public authenticated transport)."""
    key = os.environ.get("MULTIVIBE_API_KEY", "")
    if not key:
        raise SystemExit("MULTIVIBE_API_KEY is required for MultiVibe video")
    if args.image or args.last_image:
        raise SystemExit("MultiVibe video is text-to-video only; use --via comfyui for image conditioning")
    headers = {"Authorization": "Bearer " + key}
    base = args.multivibe_url.rstrip("/")
    body = {"model": args.model, "stream": False,
            "video": {"operation": "create", "size": args.size, "seconds": args.seconds,
                      "fps": 24, "seed": args.seed},
            "messages": [{"role": "user", "content": args.prompt}]}
    created = post_json(base + "/chat/completions", body, timeout=120, headers=headers)
    summary = json.loads(created["choices"][0]["message"]["content"])
    job_id = summary["id"]
    deadline = time.monotonic() + 900
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError("H3 video job exceeded the timeout: " + job_id)
        status_body = {"model": args.model, "stream": False,
                       "video": {"operation": "status", "job_id": job_id}}
        status = post_json(base + "/chat/completions", status_body, timeout=60, headers=headers)
        summary = json.loads(status["choices"][0]["message"]["content"])
        print(f"{job_id} {summary.get('status')} {summary.get('progress')}%", file=sys.stderr)
        if summary.get("status") == "completed":
            break
        if summary.get("status") == "failed":
            raise RuntimeError("H3 video failed: " + str(summary.get("error")))
        time.sleep(5)
    content_body = {"model": args.model, "stream": False,
                    "video": {"operation": "content", "job_id": job_id}}
    content = post_json(base + "/chat/completions", content_body, timeout=300, headers=headers)
    video = content.get("video") or {}
    if not video.get("b64_json"):
        raise RuntimeError("MultiVibe returned no video payload: " + json.dumps(content)[:500])
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(base64.b64decode(video["b64_json"]))
    print(target)


def video(args):
    if args.via == "multivibe":
        return video_multivibe(args)
    base_url = args.base_url
    first = None
    last = None
    graph = h3_graph(args.prompt, *map(int, args.size.split("x")),
        h3_frames(args.seconds), args.seed, model=args.model,
        output_kind="video", prefix="h3_skill", steps=args.steps)
    if args.image:
        name = upload_image(base_url, args.image)
        graph["load_image"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph["cond"]["inputs"]["first_frame"] = ["load_image", 0]
    if args.last_image:
        name = upload_image(base_url, args.last_image)
        graph["load_image_last"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph["cond"]["inputs"]["last_frame"] = ["load_image_last", 0]
    for path in run_graph(base_url, graph, args.output_dir):
        print(path)


def workflow(args):
    graph = json.loads(Path(args.workflow).read_text())
    for path in run_graph(args.base_url, graph, args.output_dir):
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=COMFY_DEFAULT)
    parser.add_argument("--multivibe-url", default=MULTIVIBE_DEFAULT)
    parser.add_argument("--output-dir", default="output/h3")
    sub = parser.add_subparsers(dest="command", required=True)

    image_parser = sub.add_parser("image")
    image_parser.add_argument("--prompt", required=True)
    image_parser.add_argument("--size", default="768x768")
    image_parser.add_argument("--seed", type=int, default=42)
    image_parser.add_argument("--model", default=H3_FAST)
    image_parser.add_argument("--output", default="output/h3/h3-still.png")
    image_parser.set_defaults(func=image)

    video_parser = sub.add_parser("video")
    video_parser.add_argument("--prompt", required=True)
    video_parser.add_argument("--size", default="768x512")
    video_parser.add_argument("--seconds", type=float, default=4)
    video_parser.add_argument("--seed", type=int, default=42)
    video_parser.add_argument("--model", choices=[H3_FAST, H3_BASE], default=H3_FAST)
    video_parser.add_argument("--steps", type=int)
    video_parser.add_argument("--via", choices=["multivibe", "comfyui"], default="multivibe")
    video_parser.add_argument("--output", default="output/h3/h3-video.mp4")
    video_parser.add_argument("--image")
    video_parser.add_argument("--last-image")
    video_parser.set_defaults(func=video)

    workflow_parser = sub.add_parser("workflow")
    workflow_parser.add_argument("--workflow", required=True,
        help="API-format prompt JSON, not a UI workflow export")
    workflow_parser.set_defaults(func=workflow)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
