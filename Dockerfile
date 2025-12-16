FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime

LABEL maintainer="masakaya"
LABEL description="CharacterGen 2D Stage - Multi-view image generation from single anime character"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone CharacterGen repository
RUN git clone https://github.com/zjp-shadow/CharacterGen.git /app/CharacterGen

# Install 2D Stage dependencies only
RUN pip install --no-cache-dir \
    gradio \
    torch \
    torchvision \
    xformers \
    accelerate \
    transformers \
    "diffusers==0.24.0" \
    einops \
    omegaconf \
    imageio \
    onnxruntime-gpu \
    "huggingface_hub>=0.19.4,<0.24.0" \
    pillow \
    numpy \
    opencv-python-headless \
    ipdb

# Install anime background remover
RUN pip install --no-cache-dir rm_anime_bg

# Set working directory to 2D_Stage
WORKDIR /app/CharacterGen/2D_Stage

# Create directories
RUN mkdir -p /app/models /input /output

# Copy inference scripts into image
COPY scripts/ /app/scripts/

# Set Python path
ENV PYTHONPATH=/app/CharacterGen/2D_Stage:$PYTHONPATH

# Default command
CMD ["python", "/app/scripts/inference_2d.py", "--help"]
