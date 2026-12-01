ARG BASE_IMAGE=nvcr.io/nvidia/pytorch@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3
FROM ${BASE_IMAGE}
ARG COMFY_REF=2c75dc1b379a59e0880619d029607af5169a62ef
ARG H3_LOADER_REV=8140ab91a582d74dabe88132ff0dcf4780b70fc4
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/ComfyUI
RUN curl -fsSL "https://github.com/Comfy-Org/ComfyUI/archive/${COMFY_REF}.tar.gz" | tar xz --strip-components=1
# Keep the NGC build of PyTorch: generic wheels do not provide the same GB10 build.
RUN sed -E '/^(torch|torchvision|torchaudio)([<=> ]|$)/d' requirements.txt > /tmp/comfy-requirements.txt && \
    pip install --no-cache-dir -r /tmp/comfy-requirements.txt
# nunchaku imports accelerate/diffusers/transformers/peft at package import time.
RUN pip install --no-cache-dir accelerate diffusers transformers peft
COPY nunchaku-*.whl /tmp/
RUN pip install --no-cache-dir /tmp/nunchaku-*.whl
RUN mkdir -p /opt/ComfyUI/custom_nodes/h3_rotnvfp4 && \
    cd /opt/ComfyUI/custom_nodes/h3_rotnvfp4 && \
    curl -fsSL "https://huggingface.co/pottokao/H3-RotNVFP4-ComfyUI-Loader/raw/${H3_LOADER_REV}/__init__.py" -o __init__.py && \
    curl -fsSL "https://huggingface.co/pottokao/H3-RotNVFP4-ComfyUI-Loader/raw/${H3_LOADER_REV}/nodes.py" -o nodes.py && \
    curl -fsSL "https://huggingface.co/pottokao/H3-RotNVFP4-ComfyUI-Loader/raw/${H3_LOADER_REV}/requirements.txt" -o requirements.txt
COPY workflows.py runtime.py models.yaml /opt/spark-media/
ENV COMFY_ROOT=/opt/ComfyUI MODEL_ROOT=/models STATE_ROOT=/state OUTPUT_ROOT=/outputs PYTHONUNBUFFERED=1
WORKDIR /opt/spark-media
EXPOSE 18890
ENTRYPOINT ["python", "runtime.py"]
