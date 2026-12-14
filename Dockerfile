# One image for both roles: `python -m dogcam worker` and `python -m dogcam web`.
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv

# OpenCV (pulled in by ultralytics) needs these at import time.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    YOLO_OFFLINE=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Bake the model weights in so containers start without network downloads.
ARG YOLO_WEIGHTS=yolo11s.pt
RUN mkdir -p /models \
 && python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.4.0/${YOLO_WEIGHTS}', '/models/${YOLO_WEIGHTS}')" \
 && python -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/dinov2-small')"
ENV HF_HUB_OFFLINE=1 \
    DOGCAM__DETECTOR__WEIGHTS=/models/${YOLO_WEIGHTS} \
    DOGCAM__STORAGE__DATA_DIR=/data \
    DOGCAM_CONFIG=/config/config.yaml

COPY dogcam ./dogcam
VOLUME ["/data"]
EXPOSE 8000
CMD ["python", "-m", "dogcam", "web"]
