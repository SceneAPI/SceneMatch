FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    SFMAPI_VISMATCH_SERVICE_PORT=8097 \
    HF_HOME=/sfmapi/cache/huggingface \
    TORCH_HOME=/sfmapi/cache/torch

RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

ARG SFMAPI_REF=main
ARG TORCH_DEVICE=cuda
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG TORCH_CPU_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_PACKAGES="torch torchvision torchaudio"
ARG VISMATCH_DEVICE=cuda
ENV VISMATCH_DEVICE=${VISMATCH_DEVICE}
RUN uv pip install --system "sceneapi @ git+https://github.com/SceneAPI/SceneAPI.git@${SFMAPI_REF}"
RUN uv pip install --system --no-sources ".[engine,server]"
RUN if [ "${TORCH_DEVICE}" = "cuda" ]; then \
        uv pip install --system --reinstall --index-url "${TORCH_INDEX_URL}" ${TORCH_PACKAGES} \
        && python -c "import torch; assert torch.version.cuda, f'expected CUDA torch wheel, got {torch.__version__}'; print('torch', torch.__version__, 'cuda', torch.version.cuda)"; \
    elif [ "${TORCH_DEVICE}" = "cpu" ]; then \
        uv pip install --system --reinstall --index-url "${TORCH_CPU_INDEX_URL}" ${TORCH_PACKAGES} \
        && python -c "import torch; assert not torch.version.cuda, f'expected CPU torch wheel, got CUDA {torch.version.cuda}'; print('torch', torch.__version__, 'cpu')"; \
    else \
        echo "TORCH_DEVICE must be 'cpu' or 'cuda'" >&2; exit 2; \
    fi

EXPOSE 8097
CMD ["python", "-m", "sceneapi_match.vismatch.container_service"]
