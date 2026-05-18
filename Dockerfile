FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

# ---------------------------------------------------------------------------
# CUDA / PyTorch performance environment variables
# ---------------------------------------------------------------------------
# Lazy-load CUDA modules → faster cold start for serverless
ENV CUDA_MODULE_LOADING=LAZY
# Reduce VRAM fragmentation between serverless jobs
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Disable Python output buffering for cleaner RunPod logs
ENV PYTHONUNBUFFERED=1
# Prevent interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive
# Disable HF tokenizers parallelism warnings
ENV TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Python 3.10 + system dependencies:
#   - libgl1 / libglib2.0-0 for Pillow / OpenCV image IO
#   - libcairo2 (+ -dev) required by CairoSVG used by OmniSVG
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-dev \
    libgl1 \
    libglib2.0-0 \
    libcairo2 \
    libcairo2-dev \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && ln -sf /usr/bin/pip3 /usr/bin/pip \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Install PyTorch (CUDA 12.1) — matches OmniSVG reference environment
# ---------------------------------------------------------------------------
RUN python3 -m pip install --no-cache-dir \
    torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cu121

# ---------------------------------------------------------------------------
# OmniSVG source (decoder.py, tokenizer.py, deepsvg/, config.yaml) is
# vendored in this project under ./OmniSVG and gets copied below via `COPY . .`
# ---------------------------------------------------------------------------
ENV OMNISVG_REPO_PATH=/app/OmniSVG

# ---------------------------------------------------------------------------
# Install Python dependencies
# ---------------------------------------------------------------------------
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# Application code (includes ./OmniSVG)
COPY . .

CMD ["python3", "-u", "main.py"]
