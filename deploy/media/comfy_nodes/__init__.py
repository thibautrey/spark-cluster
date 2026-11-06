"""ComfyUI nodes that send all generation and artifact requests through MultiVibe."""
import base64
import io
import json
import os
from pathlib import Path
import time
import uuid

import folder_paths
import numpy as np
from PIL import Image
import requests
import torch
import comfy.utils
import comfy.model_management
from comfy_api.input_impl import VideoFromFile


BASE = os.environ.get("MULTIVIBE_BASE_URL", "http://192.168.1.149:1455/v1").rstrip("/")


def api(path, body):
    key = os.environ.get("MULTIVIBE_API_KEY", "")
    if not key:
        raise RuntimeError("The ComfyUI server requires MULTIVIBE_API_KEY")
    response = requests.post(BASE + path, json=body,
        headers={"Authorization": "Bearer " + key}, timeout=(10, 1800))
    if not response.ok:
        raise RuntimeError(f"MultiVibe returned HTTP {response.status_code}: {response.text[:800]}")
    return response.json()


class MultiVibeImage:
    CATEGORY = "MultiVibe/Media"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "generate"
    DESCRIPTION = "Generate on the media Spark through MultiVibe. Models load on demand."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": (["flux-2-klein-4b"],),
            "prompt": ("STRING", {"multiline": True}),
            "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
            "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 16}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1}),
        }}

    def generate(self, model, prompt, width, height, seed):
        response = api("/images/generations", {"model": model, "prompt": prompt,
            "size": f"{width}x{height}", "seed": seed, "n": 1, "response_format": "b64_json"})
        images = []
        for item in response["data"]:
            with Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))) as image:
                images.append(torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255))
        return (torch.stack(images),)


class MultiVibeVideo:
    CATEGORY = "MultiVibe/Media"
    RETURN_TYPES = ("VIDEO",)
    FUNCTION = "generate"
    DESCRIPTION = "Queue video on the media Spark. Status and content also pass through MultiVibe."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": (["ltx-2.3-distilled-fp8"],),
            "prompt": ("STRING", {"multiline": True}),
            "width": ("INT", {"default": 768, "min": 256, "max": 1280, "step": 32}),
            "height": ("INT", {"default": 512, "min": 256, "max": 768, "step": 32}),
            "seconds": ("FLOAT", {"default": 4, "min": 0.3, "max": 8, "step": 0.1}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**63 - 1}),
        }}

    def generate(self, model, prompt, width, height, seconds, seed):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "video": {"operation": "create", "size": f"{width}x{height}", "seconds": seconds, "fps": 24, "seed": seed}}
        response = api("/chat/completions", body)
        job = json.loads(response["choices"][0]["message"]["content"])
        progress = comfy.utils.ProgressBar(100)
        deadline = time.monotonic() + 3700
        while job["status"] in ("queued", "processing"):
            if time.monotonic() >= deadline:
                raise RuntimeError("Video generation exceeded the waiting deadline")
            comfy.model_management.throw_exception_if_processing_interrupted()
            time.sleep(2)
            response = api("/chat/completions", {"model": model,
                "messages": [{"role": "user", "content": "Video job status"}],
                "video": {"operation": "status", "job_id": job["id"]}})
            job = json.loads(response["choices"][0]["message"]["content"])
            progress.update_absolute(job.get("progress", 0))
        if job["status"] != "completed":
            raise RuntimeError(job.get("error", "Video generation failed"))
        response = api("/chat/completions", {"model": model,
            "messages": [{"role": "user", "content": "Download video"}],
            "video": {"operation": "content", "job_id": job["id"]}})
        output = Path(folder_paths.get_output_directory()) / ("multivibe_" + uuid.uuid4().hex + ".mp4")
        output.write_bytes(base64.b64decode(response["video"]["b64_json"]))
        progress.update_absolute(100)
        return (VideoFromFile(str(output)),)


NODE_CLASS_MAPPINGS = {"MultiVibeImage": MultiVibeImage, "MultiVibeVideo": MultiVibeVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"MultiVibeImage": "MultiVibe · Image (Spark)", "MultiVibeVideo": "MultiVibe · Video (Spark)"}
