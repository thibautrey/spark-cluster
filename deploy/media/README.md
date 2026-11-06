# Spark media inference through MultiVibe

This deployment separates the ComfyUI interface on Unraid from GPU inference on
one DGX Spark. Image and video requests, including video artifact retrieval, go
through the authenticated MultiVibe endpoint. The two-Spark DeepSeek service is
independent.

## Versions and models

- [ComfyUI v0.44.0](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.44.0),
  commit `2c75dc1b379a59e0880619d029607af5169a62ef`, on both hosts.
- [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
  distilled image generation, BF16, four sampling steps.
- [LTX-2.3 distilled FP8](https://huggingface.co/Lightricks/LTX-2.3-fp8)
  video generation, eight sampling steps, with the Comfy-Org Gemma text encoder.
- `model-manifest.json` records the exact repository revisions, sizes and SHA-256
  checksums of the five required files (about 59 GB).
- The Spark uses the pinned ARM64 NVIDIA PyTorch 26.07 image. The interface uses
  CPU PyTorch; it does not mount a GPU or download inference checkpoints.

## Memory and request scheduling

The runtime owns a persistent FIFO queue and executes one GPU workflow at a time.
Each model uses a separate ComfyUI child process. The processes stay alive between
requests when there is enough memory. ComfyUI also manages its internal model
cache according to RAM pressure.

Before loading a model or running a larger workflow, the runtime checks the
host's actual `MemAvailable` and current CUDA allocations. It evicts idle model
processes in LRU order when necessary, keeping 12 GiB of host headroom by default.
Process termination releases both CUDA and CPU allocations: merely offloading a
model to CPU would not free physical memory on a unified-memory Spark. The active
model is never selected as an eviction victim. A background guard also unloads
idle workers if available host memory falls below the headroom.

The Docker memory limit is 112 GiB. The runtime rejects a workflow that cannot fit
even after idle models have been removed. Its queue holds up to 128 waiting jobs.
Queued or interrupted jobs are marked failed after a runtime restart rather than
silently replaying generations.

## Spark deployment

Create private `runtime.env` from `runtime.env.example`, with a random API key of
at least 24 characters, and permissions `0600`. Create the data directories:

```sh
mkdir -p /home/thibautrey/spark-media/{models,state,outputs}
docker compose -f spark.compose.yaml build
```

Download and verify the pinned models using the same image, without allocating a GPU:

```sh
docker run --rm --entrypoint python \
  -e HF_HOME=/models/hf-cache -e HF_XET_CACHE=/models/xet-cache \
  -v /home/thibautrey/spark-media/models:/models \
  -v "$PWD/model-manifest.json:/manifest.json:ro" \
  -v "$PWD/download_models.py:/download_models.py:ro" \
  spark-media:comfy-0.44.0 /download_models.py
docker compose -f spark.compose.yaml up -d
```

The API listens on port 18890; the individual workers listen on localhost only,
ports 8189 and 8190. `/health` is public and minimal. All other routes require the
runtime's bearer key. `GET /admin/status` reports model residency and available
memory. State and outputs persist across container replacement.

## MultiVibe configuration

Register an `openai-compatible` account pointing to the Spark's
`http://SPARK_ADDRESS:18890/v1`, using its private runtime key. Set location to
`personal-cluster`, upstream mode to `chat/completions`, and compatibility mode to
`chat-completions-bridge`. The models discovered from `/v1/models` are:

| Model ID | Interface |
| --- | --- |
| `flux-2-klein-4b` | `POST /v1/images/generations` |
| `ltx-2.3-distilled-fp8` | Chat media-job transport described below |

Delegate admission to the runtime rather than limiting this account to the GPU's
number of execution slots. Existing MultiVibe deployments use `maxConcurrent:
2147483647` for this convention. Use `/health` as the account's health URL.

Video uses an explicit extension to the existing chat transport, not a new
`/v1/videos` endpoint. Send the video model and a user prompt with
`video.operation: create`, then poll with `video.operation: status` and `job_id`.
Retrieve the result with `video.operation: content`. Creation and status return
the job record as JSON in the assistant's content. Completed content additionally
contains `video.b64_json` and `video.mime_type`. The ComfyUI node implements all
three calls, so neither the browser nor the workflow needs the Spark's key.

Defaults are 768×512, 24 fps, four seconds. Limits are eight seconds and supported
dimensions up to 1280×768, subject to the memory admission check. The native
workflow saves MP4/H.264 video without an audio track.

## Unraid interface

Create private `ui.env` from `ui.env.example`, with the existing MultiVibe base URL
and a dedicated proxy key for the `comfyui` application. Create `user`, `temp` and
`output` under `COMFY_DATA_ROOT`, then run:

```sh
docker compose -f unraid.compose.yaml up -d --build
```

Open port 18188. The `MultiVibe · Image (Spark)` and `MultiVibe · Video (Spark)`
nodes return ordinary ComfyUI IMAGE and VIDEO outputs. The two example workflows
can be copied to `user/default/workflows/`. Prompts, model choices and seeds are
stored in workflow JSON; API keys stay in the server environment.

## LibreChat

Its existing OpenAI image tool can use the image model directly. Set
`IMAGE_GEN_OAI_BASEURL` to MultiVibe's `/v1`, keep its existing application proxy
key, and set `IMAGE_GEN_OAI_MODEL=flux-2-klein-4b`. Enable `image_gen_oai` on the
intended agent. Image editing is not implemented by this adapter and should not
be enabled for it. An agent retiring Qwen needs a replacement conversation model;
image generation is a separate tool, not the conversation model.

## Validation

The memory policy and recovery tests do not require a GPU or checkpoints:

```sh
docker run --rm --entrypoint python \
  -v "$PWD/test_runtime.py:/opt/spark-media/test_runtime.py:ro" \
  spark-media:comfy-0.44.0 /opt/spark-media/test_runtime.py
```

Live validation should generate an image and video through MultiVibe, then run
both example graphs through the Unraid interface. Inspect the actual PNG/MP4
outputs and `/admin/status`; a successful health check alone does not prove
inference or model residency.
