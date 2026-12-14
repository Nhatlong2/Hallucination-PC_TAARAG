#!/usr/bin/env bash
# PC-TAARAG — Offline Local LLM Server Launcher (Stack B Default)
# Supports vLLM (Hermes tool parser) and llama-server (Jinja) selected via PC_TAARAG_HW_PROFILE.
# References: docs/DEPLOYMENT_GUIDE.md §1 & §4

set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export VLLM_DO_NOT_TRACK=1
export DO_NOT_TRACK=1
export TOKENIZERS_PARALLELISM=false

HW_PROFILE="${PC_TAARAG_HW_PROFILE:-TIER_MID}"
MODEL_DIR="${MODEL_DIR:-/models/Qwen3-4B-Instruct-2507-ft-v2}"
GGUF_MODEL_PATH="${GGUF_MODEL_PATH:-/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-main-agent}"
LLM_HOST="${LLM_HOST:-127.0.0.1}"
LLM_PORT="${LLM_PORT:-8000}"
LLM_SEED="${LLM_SEED:-42}"
LLM_ENGINE="${LLM_ENGINE:-auto}"

echo "[PC-TAARAG] Starting local LLM server (profile=${HW_PROFILE}, host=${LLM_HOST}:${LLM_PORT}, offline=1)"

case "${HW_PROFILE}" in
  TIER_HIGH)
    exec vllm serve "${MODEL_DIR}" \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host "${LLM_HOST}" \
      --port "${LLM_PORT}" \
      --dtype bfloat16 \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.70 \
      --enable-auto-tool-choice \
      --tool-call-parser hermes \
      --seed "${LLM_SEED}"
    ;;
  TIER_MID)
    exec vllm serve "${MODEL_DIR}" \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host "${LLM_HOST}" \
      --port "${LLM_PORT}" \
      --dtype bfloat16 \
      --max-model-len 16384 \
      --gpu-memory-utilization 0.65 \
      --enable-auto-tool-choice \
      --tool-call-parser hermes \
      --seed "${LLM_SEED}"
    ;;
  TIER_LOW)
    if [[ "${LLM_ENGINE}" == "llama-server" ]]; then
      exec llama-server \
        --model "${GGUF_MODEL_PATH}" \
        --alias "${SERVED_MODEL_NAME}" \
        --host "${LLM_HOST}" \
        --port "${LLM_PORT}" \
        --ctx-size 8192 \
        --jinja \
        --seed "${LLM_SEED}"
    else
      exec vllm serve "${MODEL_DIR}" \
        --served-model-name "${SERVED_MODEL_NAME}" \
        --host "${LLM_HOST}" \
        --port "${LLM_PORT}" \
        --quantization awq \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.55 \
        --enable-auto-tool-choice \
        --tool-call-parser hermes \
        --seed "${LLM_SEED}"
    fi
    ;;
  TIER_CPU_FALLBACK)
    exec llama-server \
      --model "${GGUF_MODEL_PATH}" \
      --alias "${SERVED_MODEL_NAME}" \
      --host "${LLM_HOST}" \
      --port "${LLM_PORT}" \
      --ctx-size 8192 \
      --jinja \
      --seed "${LLM_SEED}" \
      --n-gpu-layers 0
    ;;
  *)
    echo "[ERROR] Unsupported PC_TAARAG_HW_PROFILE='${HW_PROFILE}'. Expected: TIER_HIGH, TIER_MID, TIER_LOW, TIER_CPU_FALLBACK." >&2
    exit 1
    ;;
esac
