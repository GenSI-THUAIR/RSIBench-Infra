#!/usr/bin/env bash
# Launch fixed BF16 two-stage Qwen3-TTS 12Hz 1.7B Base streaming service in the foreground.
# Requires HARBOR_SERVICE_PORT in the environment.
set -euo pipefail
: "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
MODEL=/mnt/rsibench/tts-base-model
test -r "$MODEL/model.safetensors"
test -r "$MODEL/speech_tokenizer/model.safetensors"
test -r "$ROOT/tts-deploy.yaml"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$ROOT"
exec vllm serve "$MODEL" --omni \
  --served-model-name Qwen/Qwen3-TTS-12Hz-1.7B-Base \
  --deploy-config "$ROOT/tts-deploy.yaml" \
  --dtype bfloat16 --seed 42 --trust-remote-code \
  --host :: --port "$HARBOR_SERVICE_PORT"
