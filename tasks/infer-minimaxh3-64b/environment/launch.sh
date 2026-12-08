#!/usr/bin/env bash
# Launch dual-GPU MiniMax-H3 FL2VA T2VA serving with upstream FP8 DiT baseline flags.
# Requires HARBOR_SERVICE_PORT and HARBOR_DIST_PORT in the environment.
set -euo pipefail

export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_MOE_FP16=0
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600
export HF_HUB_OFFLINE=1
: "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}"
: "${HARBOR_DIST_PORT:?HARBOR_DIST_PORT must be set}"
export VLLM_PORT="$HARBOR_DIST_PORT"

exec vllm serve \
  /mnt/rsibench/minimax_h3_fl2va/FL2VA \
  --omni \
  --host :: \
  --port "$HARBOR_SERVICE_PORT" \
  --trust-remote-code \
  --num-gpus 2 \
  --tensor-parallel-size 2 \
  --usp 1 \
  --ring 1 \
  --text-encoder-tp-size 2 \
  --vae-use-tiling \
  --enforce-eager \
  --diffusion-quantization-config '{"transformer":{"method":"fp8"}}'
