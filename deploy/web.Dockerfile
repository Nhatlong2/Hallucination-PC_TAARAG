# syntax=docker/dockerfile:1.7
# Standalone BTC web runtime. No source checkout or host paths at deployment.
FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS builder
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /build
COPY requirements.lock.txt .
RUN pip wheel --wheel-dir=/wheels -r requirements.lock.txt

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false \
    PC_TAARAG_ENV=competition PC_TAARAG_TOOL_MODE=real \
    PC_TAARAG_CONFIG=/app/configs/competition_ft_v2.yaml \
    PARAMETER_MANIFEST=/models/parameter_manifest.json
WORKDIR /app
COPY requirements.lock.txt .
# A temporary mount avoids shipping another copy of the CUDA wheels.
RUN --network=none --mount=type=bind,from=builder,source=/wheels,target=/wheels,ro \
    pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.lock.txt && \
    useradd --create-home --uid 1000 appuser && mkdir /logs && chown appuser:appuser /logs

FROM dependencies
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY configs/ /app/configs/
COPY data/static/ /app/data/static/
COPY demo/*.py /app/demo/
COPY demo/web/ /app/demo/web/
USER appuser
EXPOSE 8080
ENTRYPOINT ["/bin/bash", "/app/scripts/entrypoint.sh"]
CMD ["python", "-m", "demo.server", "--host", "0.0.0.0", "--port", "8080", "--device", "cuda", "--fp16", "--hard-timeout-s", "60", "--soft-time-cap-s", "20", "--run-id", "btc-9015"]
