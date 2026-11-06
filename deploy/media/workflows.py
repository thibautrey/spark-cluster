"""Small native ComfyUI workflows, with no third-party node dependencies."""

FLUX = "flux-2-klein-4b"
LTX = "ltx-2.3-distilled-fp8"
VIDEO_CHECKPOINT = "ltx-2.3-22b-distilled-fp8.safetensors"


def node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


def image_graph(prompt, width, height, seed, prefix):
    return {
        "1": node("UNETLoader", unet_name="flux-2-klein-4b.safetensors", weight_dtype="default"),
        "2": node("CLIPLoader", clip_name="qwen_3_4b.safetensors", type="flux2", device="default"),
        "3": node("VAELoader", vae_name="flux2-vae.safetensors"),
        "4": node("CLIPTextEncode", clip=["2", 0], text=prompt),
        "5": node("ConditioningZeroOut", conditioning=["4", 0]),
        "6": node("CFGGuider", model=["1", 0], positive=["4", 0], negative=["5", 0], cfg=1.0),
        "7": node("RandomNoise", noise_seed=seed),
        "8": node("KSamplerSelect", sampler_name="euler"),
        "9": node("Flux2Scheduler", steps=4, width=width, height=height),
        "10": node("EmptyFlux2LatentImage", width=width, height=height, batch_size=1),
        "11": node("SamplerCustomAdvanced", noise=["7", 0], guider=["6", 0], sampler=["8", 0], sigmas=["9", 0], latent_image=["10", 0]),
        "12": node("VAEDecode", samples=["11", 0], vae=["3", 0]),
        "13": node("SaveImage", images=["12", 0], filename_prefix=prefix),
    }


def video_graph(prompt, width, height, frames, fps, seed, prefix):
    return {
        "1": node("CheckpointLoaderSimple", ckpt_name=VIDEO_CHECKPOINT),
        "2": node("LTXAVTextEncoderLoader", text_encoder="gemma_3_12B_it_fp8_scaled.safetensors", ckpt_name=VIDEO_CHECKPOINT, device="default"),
        "3": node("CLIPTextEncode", clip=["2", 0], text=prompt),
        "4": node("CLIPTextEncode", clip=["2", 0], text="blurry, low quality, distorted, flickering"),
        "5": node("LTXVConditioning", positive=["3", 0], negative=["4", 0], frame_rate=fps),
        "6": node("EmptyLTXVLatentVideo", width=width, height=height, length=frames, batch_size=1),
        "7": node("LTXVAudioVAELoader", ckpt_name=VIDEO_CHECKPOINT),
        "8": node("LTXVEmptyLatentAudio", audio_vae=["7", 0], frames_number=frames, frame_rate=fps, batch_size=1),
        "9": node("LTXVConcatAVLatent", video_latent=["6", 0], audio_latent=["8", 0]),
        "10": node("CFGGuider", model=["1", 0], positive=["5", 0], negative=["5", 1], cfg=1.0),
        "11": node("RandomNoise", noise_seed=seed),
        "12": node("KSamplerSelect", sampler_name="euler"),
        "13": node("ManualSigmas", sigmas="1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"),
        "14": node("SamplerCustomAdvanced", noise=["11", 0], guider=["10", 0], sampler=["12", 0], sigmas=["13", 0], latent_image=["9", 0]),
        "15": node("LTXVSeparateAVLatent", av_latent=["14", 0]),
        "16": node("VAEDecodeTiled", samples=["15", 0], vae=["1", 2], tile_size=512, overlap=64, temporal_size=32, temporal_overlap=4),
        "17": node("CreateVideo", images=["16", 0], fps=fps),
        "18": node("SaveVideo", video=["17", 0], filename_prefix=prefix, format="mp4", **{"format.codec": "h264"}),
    }
