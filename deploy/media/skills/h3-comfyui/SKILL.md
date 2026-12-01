---
name: "h3-comfyui"
description: "Generate MiniMax-H3 media through MultiVibe: images via /v1/images/generations (model h3-fasth3, first decoded frame) and videos via /v1/chat/completions video operations (MP4 + synchronized audio). Covers text-to-video, image-to-video, first/last-frame, reference-to-video, continuation, multiframe guidance, ControlNet, prompt writing, and artifact download on the DGX Spark."
---

# MiniMax-H3 media through MultiVibe

Use this skill when the user asks for H3 video/audio or an H3 still. MultiVibe
(`http://192.168.1.149:1455/v1`) is the authenticated transport; the GPU is the
DGX Spark master `192.168.1.59` (`h3-fasth3`, FastH3 4-step, and `h3-base`,
8-step). Do not run H3 on the Unraid RTX 3060 Ti cards: the rotated-NVFP4 path
needs the GB10 Blackwell / SM121 GPU.

Verified models on MultiVibe: **`h3-fasth3`** and **`h3-base`**. The
`bigmama-image` alias exists in MultiVibe but the image route does not resolve
aliases (`404 model_not_found`), so always send the real model id.

## Quick start

Set the skill path once:

```bash
export H3_SKILL="<directory containing this SKILL.md>"
export H3_CLI="$H3_SKILL/scripts/h3_client.py"
```

### Still image through MultiVibe

```bash
export MULTIVIBE_API_KEY="<application key>"
python "$H3_CLI" image --prompt "A red poppy on cream paper, soft daylight" --size 768x768
```

This calls `POST /v1/images/generations` with model `h3-fasth3` on
`http://192.168.1.149:1455/v1` and writes `output/h3/h3-still.png`. The runtime
runs H3 video generation and returns the first decoded frame as a PNG. H3 is a
video+audio model, so this is an explicit still-frame wrapper, not a native
text-to-image model. Sizes must be multiples of 32 between 256 and 1344;
`response_format=b64_json` is required. Measured: 7.3 s when the worker is warm.

### Text-to-video through MultiVibe (default)

```bash
python "$H3_CLI" video --prompt "A sailboat at golden hour, sun-glitter, rigging in the wind" \
  --size 768x512 --seconds 4 --model h3-fasth3
```

This posts `POST /v1/chat/completions` with
`video: {operation: create|status|content}`, polls the job, and decodes the
returned MP4 into `output/h3/h3-video.mp4`. Measured: 4 s clip = 107 frames,
~78 s generation when warm, MP4 H.264 768x512 with AAC audio.

### Image-to-video or first/last-frame (ComfyUI graph path)

```bash
python "$H3_CLI" video --via comfyui --base-url http://192.168.1.59:8189 \
  --prompt "The poppy sways gently; the camera slowly pushes in" \
  --image poppy.png --seconds 4
python "$H3_CLI" video --prompt "The character turns from the window to the camera" \
  --image first.png --last-image last.png --seconds 5
```

### Advanced template workflow

The UI templates are UI-format JSON; the API needs an API-format prompt graph.
Export the workflow as API format in ComfyUI, then submit it:

```bash
python "$H3_CLI" workflow --workflow h3_r2v_api.json --output-dir output/h3
```

## Operation map

| User intent | H3 path | Template / node |
| --- | --- | --- |
| Text to video + audio | `MiniMaxH3ImageToVideo` with no frame input | `video_minimax_h3_t2v.json` |
| Image to video | `MiniMaxH3ImageToVideo` + `first_frame` | `video_minimax_h3_i2v.json` |
| First and last frame | `MiniMaxH3ImageToVideo` + `first_frame`/`last_frame` | `video_minimax_h3_i2v.json` / API FLF2V |
| Reference images/videos/audio | `MiniMaxH3ReferenceToVideo` | `video_minimax_h3_r2v.json` |
| Continue an existing clip | `MiniMaxH3AddGuide` at the last frame | `video_minimax_h3_i2v_continuation.json` |
| Multiframe reference | chain `MiniMaxH3AddGuide` at frame indexes | `video_minimax_h3_multiframe_reference.json` |
| ControlNet / mask edit | `MiniMaxH3FunControlNetApply` + Fun ControlNet patch | `video_minimax_h3_fun_controlnet_union.json` |
| Still image | H3 first frame via MultiVibe `h3-fasth3` | `image_minimax_h3_t2i.json` is a cloud API template, not local |

## Model and loader facts

- `H3RotNVFP4Loader` is the custom node for the self-contained rotated-NVFP4
  files `h3_fasth3_T1.safetensors` (4-step) and `h3_base_T1.safetensors`
  (8-step). Success marker in the worker log: `[rot] single-file wrapped 200 linears`.
- Text encoder: `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` on CPU
  (`CLIPLoader type=minimax device=cpu`). VAEs:
  `minimax_h3_video_vae_fp16.safetensors` and
  `minimax_h3_audio_vae_fp32.safetensors`.
- Use `euler` + `simple` scheduler. FastH3 is distilled for 4 steps; base uses 8.
- H3 frame counts are `17k+5` (5, 22, 39, ..., 362). At 24 fps, 4 seconds snaps
  to 107 frames and 5 seconds to 124 frames.
- Dimensions must be multiples of 32, 256..1344. Native short edge is 768;
  16:9 is 1344x768.
- `MiniMax-H3-Image` (`MinimaxH3ImageNode`) is a Comfy Cloud API node and needs
  Comfy.org credentials. Do not present it as a local Spark model. If the user
  wants native H3 text-to-image/edit, verify Comfy Cloud auth first.

## Verified endpoints (2026-11-13)

- Image: `POST http://192.168.1.149:1455/v1/images/generations`,
  `{"model":"h3-fasth3","size":"768x768","response_format":"b64_json"}` →
  HTTP 200 in 7.3 s warm, 768x768 PNG.
- Video: `POST http://192.168.1.149:1455/v1/chat/completions` with
  `video.operation=create` → job id; `status` → `completed`; `content` →
  top-level `video.b64_json` (`video/mp4`). 4 s clip: 78 s generation.
- The runtime admits a cold worker only when ~48 GiB is free (peak ~34 GiB) and
  a warm worker when ~12 GiB is free (resident ~25 GiB). With Mistral Small 4
  resident, H3 can only stay warm; a cold load is refused by design.

## Guardrails

- Do not expose the MultiVibe application key or Comfy Cloud token in a workflow,
  prompt, log, or skill file.
- Do not stop the two-Spark DeepSeek service or unrelated Unraid containers.
- A health check is not inference proof. Require a real PNG/MP4 and inspect its
  dimensions, duration, audio stream, and first frame.
- If H3 is unavailable, report the actual worker error; do not silently fall
  back to FLUX/LTX.

## References

- `references/operations.md` — exact API graphs and template adaptation notes.
- `references/prompting.md` — H3 prompt structure, camera/audio/dialogue guidance.
- `workflows/` — official ComfyUI H3 templates copied for reference.
SKILL.md