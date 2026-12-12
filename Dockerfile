# syntax=docker/dockerfile:1.7
# PC-TAARAG - Production Offline Multi-Stage Runtime Image (M7-T01; MVP baseline M4-T05 / pc-taarag:mvp-0912)
# Supports BOTH the Batch CLI (scripts/run_batch.py) and the optional Local HTTP API
# (python -m src.adapters.http_server) behind docker-compose.offline.yml (network internal: true).
# References: docs/DEPLOYMENT_GUIDE.md section 3 and 5, ADR-009, CON-001, CON-004, CON-005, CON-009

FROM python:3.11-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /build
COPY requirements.lock.txt .

# Pre-build offline wheelhouse strictly from competition runtime lockfile (0 AGPL, 0 dev deps)
RUN pip wheel --wheel-dir=/wheels -r requirements.lock.txt

FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    VLLM_DO_NOT_TRACK=1 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false \
    PC_TAARAG_ENV=competition \
    PC_TAARAG_TOOL_MODE=real \
    PC_TAARAG_HTTP_HOST=127.0.0.1 \
    PC_TAARAG_HTTP_PORT=8080 \
    PC_TAARAG_CONFIG=/app/configs/runtime.yaml \
    PC_TAARAG_READY_FILE=/tmp/pc_taarag_ready.json

RUN useradd --create-home --shell /bin/bash appuser
WORKDIR /app

COPY --from=builder /wheels /wheels
COPY requirements.lock.txt .
RUN pip install --no-index --find-links=/wheels -r requirements.lock.txt \
    && rm -rf /wheels

# Copy ONLY runtime source, scripts, configs, and tiny static protocol catalog
# Strictly excludes tests, test fixtures, dev dependencies, raw data, and weights
COPY src/ /app/src/
COPY scripts/ /app/scripts/
COPY configs/ /app/configs/
COPY data/static/ /app/data/static/

# Normalize LF endings on shell scripts inside container and set least-privilege permissions
RUN sed -i 's/\r$//' /app/scripts/*.sh \
    && chmod +x /app/scripts/*.sh \
    && mkdir -p /models /data/index /io /logs \
    && chown -R appuser:appuser /app /io /logs

USER appuser

# Documentation only: the Local HTTP API port is NEVER published to the host; it is reachable
# solely over the isolated internal network (docker-compose.offline.yml --profile http).
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=5 \
    CMD python /app/scripts/healthcheck.py || exit 1

ENTRYPOINT ["/bin/bash", "/app/scripts/entrypoint.sh"]
CMD ["python", "/app/scripts/offline_smoke_test.py", "--stage", "OFF-S3", "--require-no-egress"]
