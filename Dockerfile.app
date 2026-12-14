# AI4Industry Challenge 2026 — L40S Hybrid Runtime Image (100% Offline Overlay)
# Built strictly offline (--network none) on top of the frozen base image
# nhatlong12cc/pc-taarag-app:1.0.1-btc-9015 (zero pip install, zero internet).
FROM nhatlong12cc/pc-taarag-app:1.0.1-btc-9015

USER root

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_DO_NOT_TRACK=1 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false \
    PC_TAARAG_ENV=competition \
    PC_TAARAG_TOOL_MODE=real \
    PC_TAARAG_CONFIG=/app/configs/competition_ft_v2.yaml \
    PC_TAARAG_FIGURES_DIR=/app/assets/figures \
    PC_TAARAG_MASCOT_DIR=/app/assets/mascot \
    PARAMETER_MANIFEST=/models/parameter_manifest.json

# Replace application code, configs, scripts, upgraded Combat UI, 125 textbook figures, and 0B mascot sprites
COPY app/configs /app/configs
COPY app/src /app/src
COPY app/scripts /app/scripts
COPY app/demo /app/demo
COPY assets/figures /app/assets/figures
COPY assets/mascot /app/assets/mascot

# Guarantee Unix LF line endings on entrypoint.sh and non-root ownership
RUN sed -i 's/\r$//' /app/scripts/entrypoint.sh && \
    chmod +x /app/scripts/entrypoint.sh && \
    chown -R appuser:appuser /app

USER appuser
WORKDIR /app
EXPOSE 8080

ENTRYPOINT ["/bin/bash", "/app/scripts/entrypoint.sh"]
CMD ["python", "-m", "demo.server", "--host", "0.0.0.0", "--port", "8080", "--device", "cuda", "--fp16", "--hard-timeout-s", "60", "--soft-time-cap-s", "20", "--run-id", "l40s-hybrid"]
