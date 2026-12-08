#!/usr/bin/env bash
# Launch 8-GPU LingBot-World 2.0 realtime diffusion serving with official SGLang cookbook flags.
# Requires HARBOR_SERVICE_PORT in the environment.
set -euo pipefail

export HF_HUB_OFFLINE=1
export SGLANG_LINGBOT_LAZY_VAE_ENCODE_BLACK_FRAMES=60
export SGLANG_LINGBOT_ENABLE_INTERACTIVE_KV_WINDOW=true

exec sglang serve \
  --model-path /mnt/rsibench/lingbot-world-v2-14b-causal-fast-diffusers \
  --pipeline-class-name LingBotWorldCausalDMDPipeline \
  --num-gpus 8 \
  --ulysses-degree 8 \
  --dit-cpu-offload false \
  --text-encoder-cpu-offload false \
  --vae-config.use-parallel-decode true \
  --vae-config.parallel-decode-mode spatial \
  --enable-torch-compile false \
  --host :: \
  --port "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}"
