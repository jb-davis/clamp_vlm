FROM nvidia/cuda:12.8.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=automatic \
    CLAMP_DATA_ROOT=/workspace/data \
    HF_HOME=/workspace/hf_cache \
    CLAMP_RUNS_DIR=/workspace/runs \
    PATH="/opt/clamp-vlm/.venv/bin:/root/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
    python3-dev \
    tar \
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

# Install clamp-vlm + .venv under /opt/clamp-vlm (NOT /workspace, which Vast.ai mounts at runtime)
WORKDIR /opt/clamp-vlm
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

RUN uv python install 3.12 \
    && uv sync --python 3.12 --no-dev --no-cache \
    && python -c "import torch; assert torch.version.cuda and torch.version.cuda.startswith('12.8'), f'Expected CUDA 12.8 wheel, got {torch.__version__} (cuda={torch.version.cuda})'" \
    && rm -rf /root/.cache/uv \
    && chmod +x /opt/clamp-vlm/scripts/cloud_bootstrap.sh

CMD ["/bin/bash"]
