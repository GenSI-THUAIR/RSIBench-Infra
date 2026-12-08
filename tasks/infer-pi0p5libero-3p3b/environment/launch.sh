#!/usr/bin/env bash
# Launch single-GPU Pi0.5 diffusion VLA serving with the official SGLang cookbook defaults.
# Requires HARBOR_SERVICE_PORT in the environment.
set -euo pipefail

cat > /tmp/pi05-pipeline-config.json <<'JSON'
{
  "tokenizer_name": "/mnt/rsibench/rsibench/paligemma-3b-pt-224"
}
JSON

export HF_HUB_OFFLINE=1
exec sglang serve \
  /mnt/rsibench/pi05_libero_base \
  --model-type diffusion \
  --num-gpus 1 \
  --pipeline-config-path /tmp/pi05-pipeline-config.json \
  --host :: \
  --port "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}"
