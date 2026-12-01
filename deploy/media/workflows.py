"""Native ComfyUI workflows for the MiniMax-H3 family on a DGX Spark."""

H3_FAST = "h3-fasth3"
H3_BASE = "h3-base"
H3_MODELS = {
    H3_FAST: {
        "file": "h3_fasth3_T1.safetensors",
        "steps": 4,
        "label": "MiniMax-H3 FastH3 rotated NVFP4 (4-step)",
    },
    H3_BASE: {
        "file": "h3_base_T1.safetensors",
        "steps": 8,
        "label": "MiniMax-H3 base rotated NVFP4 (8-step)",
    },
}
H3_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
H3_VIDEO_VAE = "minimax_h3_video_vae_fp16.safetensors"
H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def h3_frames(seconds):
    """Snap a requested duration to H3's 17k+5 frame grid (5..362)."""
    target = max(5, min(362, int(round(float(seconds) * 24))))
    return 5 + 17 * max(0, (target - 5 + 16) // 17)


def h3_graph(prompt, width, height, frames, seed, model=H3_FAST,
             first_frame=None, last_frame=None, output_kind="video",
             prefix="h3", steps=None):
    """Build a local H3 graph using the rotated-NVFP4 single-file loader.

    ``first_frame``/``last_frame`` are ComfyUI image references (for example
    ``["load_image", 0]``). Reference-to-video and ControlNet are intentionally
    left to the workflow templates/skill because they require uploaded assets.
    """
    if model not in H3_MODELS:
        raise ValueError(f"Unsupported H3 model: {model}")
    if width % 32 or height % 32 or not (256 <= width <= 1344 and 256 <= height <= 1344):
        raise ValueError("H3 dimensions must be multiples of 32 between 256 and 1344")
    if frames < 5 or frames > 362 or (frames - 5) % 17:
        raise ValueError("H3 frames must be 17k+5 between 5 and 362")
    if output_kind not in ("image", "video"):
        raise ValueError("output_kind must be image or video")

    steps = int(steps or H3_MODELS[model]["steps"])
    graph = {
        "te": node("CLIPLoader", clip_name=H3_TEXT_ENCODER, type="minimax", device="cpu"),
        "vae_video": node("VAELoader", vae_name=H3_VIDEO_VAE),
        "dit": node("H3RotNVFP4Loader", ckpt_name=H3_MODELS[model]["file"]),
        "shift": node("MiniMaxH3SigmaShift", model=["dit", 0], shift_video=12.0, shift_audio=3.0),
        "cond": node("MiniMaxH3ImageToVideo", clip=["te", 0], vae=["vae_video", 0],
                     prompt=prompt, width=width, height=height, length=frames),
        "noise": node("RandomNoise", noise_seed=int(seed)),
        "sampler": node("KSamplerSelect", sampler_name="euler"),
        "sigmas": node("BasicScheduler", model=["shift", 0], steps=steps,
                       scheduler="simple", denoise=1.0),
        "guider": node("BasicGuider", model=["shift", 0], conditioning=["cond", 0]),
        "sample": node("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0],
                       sampler=["sampler", 0], sigmas=["sigmas", 0],
                       latent_image=["cond", 1]),
        "decode_video": node("VAEDecode", samples=["sample", 0], vae=["vae_video", 0]),
    }
    if first_frame is not None:
        graph["cond"]["inputs"]["first_frame"] = first_frame
    if last_frame is not None:
        graph["cond"]["inputs"]["last_frame"] = last_frame

    if output_kind == "image":
        graph["first_frame"] = node("ImageFromBatch", image=["decode_video", 0],
                                    batch_index=0, length=1)
        graph["save"] = node("SaveImage", images=["first_frame", 0], filename_prefix=prefix)
    else:
        graph["vae_audio"] = node("VAELoader", vae_name=H3_AUDIO_VAE)
        graph["decode_audio"] = node("VAEDecodeAudio", samples=["sample", 0], vae=["vae_audio", 0])
        graph["video"] = node("CreateVideo", images=["decode_video", 0],
                              audio=["decode_audio", 0], fps=24, bit_depth=8)
        graph["save"] = node("SaveVideo", video=["video", 0], filename_prefix=prefix,
                             format="mp4", codec="h264")
    return graph
