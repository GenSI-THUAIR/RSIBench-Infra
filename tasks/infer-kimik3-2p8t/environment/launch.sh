#!/usr/bin/env bash
# Launch 4x8 H20 SGLang TP32 baseline for Kimi-K3 (2.8T MXFP4) at 256K context.
# Requires HARBOR_SERVE_RANK (0..3), HARBOR_SERVICE_PORT, HARBOR_DIST_PORT, and head address.
set -euo pipefail
: "${HARBOR_SERVE_RANK:?HARBOR_SERVE_RANK must be set}"
: "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}"
: "${HARBOR_DIST_PORT:?HARBOR_DIST_PORT must be set}"
HEAD_ADDR="${HARBOR_MASTER_ADDR:-${MASTER_ADDR:-${RAY_IP:?HARBOR_MASTER_ADDR, MASTER_ADDR, or RAY_IP must be set}}}"
case "$HARBOR_SERVE_RANK" in 0|1|2|3) ;; *) printf 'Invalid rank: %s\n' "$HARBOR_SERVE_RANK" >&2; exit 1 ;; esac

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ALL_PROXY all_proxy
export HF_HUB_OFFLINE=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export UCX_TLS="${UCX_TLS:-rc,cuda_copy,tcp}"

DIST_HOST="$HEAD_ADDR"
if [[ "$DIST_HOST" == \[*\] ]]; then DIST_HOST="${DIST_HOST:1:${#DIST_HOST}-2}"; fi
if [[ "$DIST_HOST" == *:* ]]; then DIST_INIT_ADDR="[$DIST_HOST]:$HARBOR_DIST_PORT"; else DIST_INIT_ADDR="$DIST_HOST:$HARBOR_DIST_PORT"; fi

exec python3 -m sglang.launch_server \
  --model-path /mnt/rsibench/kimi_k3_mxfp4 \
  --tp-size 32 \
  --nnodes 4 \
  --node-rank "$HARBOR_SERVE_RANK" \
  --dist-init-addr "$DIST_INIT_ADDR" \
  --context-length 262144 \
  --trust-remote-code \
  --moe-runner-backend marlin \
  --attention-backend flashmla \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 8192 \
  --max-running-requests 16 \
  --host :: \
  --port "$HARBOR_SERVICE_PORT" \
  --served-model-name kimi-k3 \
  --enable-metrics
