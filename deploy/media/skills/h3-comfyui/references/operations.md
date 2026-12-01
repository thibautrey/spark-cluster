# H3 operations and API graphs

The local worker accepts ComfyUI's API prompt format (`POST /prompt`). UI
workflow exports must be converted with ComfyUI's "Export (API)" before using
`h3_client.py workflow`.

## Common local graph (text-to-video)

```json
{
  "te": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "type": "minimax", "device": "cpu"}},
  "vae_video": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
  "vae_audio": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
  "dit": {"class_type": "H3RotNVFP4Loader", "inputs": {"ckpt_name": "h3_fasth3_T1.safetensors"}},
  "shift": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["dit", 0], "shift_video": 12.0, "shift_audio": 3.0}},
  "cond": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["te", 0], "vae": ["vae_video", 0], "prompt": "A sailboat at golden hour", "width": 768, "height": 512, "length": 107}},
  "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": 42}},
  "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
  "sigmas": {"class_type": "BasicScheduler", "inputs": {"model": ["shift", 0], "steps": 4, "scheduler": "simple", "denoise": 1.0}},
  "guider": {"class_type": "BasicGuider", "inputs": {"model": ["shift", 0], "conditioning": ["cond", 0]}},
  "sample": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0], "sigmas": ["sigmas", 0], "latent_image": ["cond", 1]}},
  "decode_video": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae_video", 0]}},
  "decode_audio": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sample", 0], "vae": ["vae_audio", 0]}},
  "video": {"class_type": "CreateVideo", "inputs": {"images": ["decode_video", 0], "audio": ["decode_audio", 0], "fps": 24, "bit_depth": 8}},
  "save": {"class_type": "SaveVideo", "inputs": {"video": ["video", 0], "filename_prefix": "h3_t2v", "format": "mp4", "codec": "h264"}}
}
```

For a still, replace `vae_audio`, `decode_audio`, `video`, and `save` with:

```json
"first_frame": {"class_type": "ImageFromBatch", "inputs": {"image": ["decode_video", 0], "batch_index": 0, "length": 1}},
"save": {"class_type": "SaveImage", "inputs": {"images": ["first_frame", 0], "filename_prefix": "h3_still"}}
```

Use `h3-fasth3` / 4 steps for speed, `h3-base` / 8 steps for quality.

## Image-to-video

Upload an image to `POST /upload/image` (multipart field `image`), then add:

```json
"load_image": {"class_type": "LoadImage", "inputs": {"image": "uploaded-name.png"}},
"cond": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["te", 0], "vae": ["vae_video", 0], "prompt": "...", "width": 768, "height": 512, "length": 107, "first_frame": ["load_image", 0]}}
```

For first/last frame, add `"last_frame": ["load_image_last", 0]` with a second
uploaded image.

## Reference-to-video

Use `MiniMaxH3ReferenceToVideo` instead of `MiniMaxH3ImageToVideo`:

```json
"cond": {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": {"clip": ["te", 0], "vae": ["vae_video", 0], "audio_vae": ["vae_audio", 0], "prompt": "Use @Image1 as the character and @Image2 as the jacket", "width": 768, "height": 512, "length": 124, "ref_image_size": "match", "ref_images": {"ref_image_0": ["load_ref_1", 0], "ref_image_1": ["load_ref_2", 0]}}}
```

The exact autogrow key shape can change across ComfyUI versions. Prefer exporting
the `video_minimax_h3_r2v.json` template as API format, then edit its prompt and
image node names.

## Continuation and multiframe

`MiniMaxH3AddGuide` anchors an image, clip, audio, or clip+audio at a frame:

```json
"guide": {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": ["cond", 0], "latent": ["cond", 1], "vae": ["vae_video", 0], "audio_vae": ["vae_audio", 0], "frame_idx": -1, "image": ["load_last_frame", 0]}}
```

Use `frame_idx: -1` for the final frame, or 0..length-1 for a multiframe anchor.
Chain multiple `MiniMaxH3AddGuide` nodes for multiple anchors.

## ControlNet / mask edit

`MiniMaxH3FunControlNetApply` requires a `MODEL_PATCH` loaded from the Fun
ControlNet Union file. Download
`model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors`
from `Comfy-Org/MiniMax-H3` into `models/model_patches/`, load it with
`ModelPatchLoader`, then apply it to the H3 model. Use
`video_minimax_h3_fun_controlnet_union.json` as the reference.

## Output retrieval

`POST /prompt` returns `prompt_id`. Poll `GET /history/{prompt_id}` until it
contains `outputs`. Download each item with
`GET /view?filename=...&subfolder=...&type=output`. `h3_client.py` does this.
