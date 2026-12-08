#!/usr/bin/env bash
# Launch single-node TP8 Inkling 975B NVFP4 serving on 8xH20 using SGLang Marlin W4A16.
# Requires HARBOR_SERVICE_PORT and HARBOR_DIST_PORT in the environment.
set -euo pipefail

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY
export HF_HUB_OFFLINE=1
export SGLANG_ENABLE_UNIFIED_RADIX_TREE=1
export SGLANG_INKLING_DEFAULT_REASONING_EFFORT=0.99
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1

: "${HARBOR_DIST_PORT:?HARBOR_DIST_PORT must be set}"
exec python3 -m sglang.launch_server \
  --model-path /mnt/rsibench/inkling_nvfp4 \
  --served-model-name inkling \
  --trust-remote-code \
  --tp 8 \
  --nccl-port "$HARBOR_DIST_PORT" \
  --quantization modelopt_fp4 \
  --attention-backend fa4 \
  --page-size 128 \
  --fp4-gemm-backend marlin \
  --moe-runner-backend marlin \
  --enable-torch-symm-mem \
  --mamba-radix-cache-strategy extra_buffer \
  --mem-fraction-static 0.85 \
  --swa-full-tokens-ratio 0.1 \
  --mamba-full-memory-ratio 0.1 \
  --max-running-requests 64 \
  --reasoning-parser inkling \
  --tool-call-parser inkling \
  --host :: \
  --port "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}" \
  --enable-metrics
