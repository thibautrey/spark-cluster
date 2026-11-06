FROM python:3.12-slim
ARG COMFY_REF=2c75dc1b379a59e0880619d029607af5169a62ef
RUN chmod 1777 /tmp && apt-get update && apt-get install -y --no-install-recommends curl ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/ComfyUI
RUN curl -fsSL "https://github.com/Comfy-Org/ComfyUI/archive/${COMFY_REF}.tar.gz" | tar xz --strip-components=1
RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu && \
    sed -E '/^(torch|torchvision|torchaudio)([<=> ]|$)/d' requirements.txt > /tmp/comfy-requirements.txt && \
    pip install --no-cache-dir -r /tmp/comfy-requirements.txt
COPY comfy_nodes /opt/ComfyUI/custom_nodes/multivibe
EXPOSE 8188
CMD ["python", "main.py", "--cpu", "--listen", "0.0.0.0", "--port", "8188", "--user-directory", "/state/user", "--output-directory", "/outputs", "--temp-directory", "/state/temp", "--disable-auto-launch"]
