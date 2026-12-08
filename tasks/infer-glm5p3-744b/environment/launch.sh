#!/usr/bin/env bash
# Launch 2x8 H20 SGLang TP16 baseline for official GLM-5.3 FP8 at 256K context.
# Requires HARBOR_SERVE_RANK, HARBOR_SERVICE_PORT, HARBOR_DIST_PORT, and head address.
set -euo pipefail
: "${HARBOR_SERVE_RANK:?HARBOR_SERVE_RANK must be set}"
: "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}"
: "${HARBOR_DIST_PORT:?HARBOR_DIST_PORT must be set}"
HEAD_ADDR="${HARBOR_MASTER_ADDR:-${MASTER_ADDR:-${RAY_IP:?HARBOR_MASTER_ADDR, MASTER_ADDR, or RAY_IP must be set}}}"
case "$HARBOR_SERVE_RANK" in 0|1) ;; *) printf 'Invalid rank: %s\n' "$HARBOR_SERVE_RANK" >&2; exit 1 ;; esac

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export HF_HUB_OFFLINE=1
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-eth0}"
export OMP_NUM_THREADS=1

host="$HEAD_ADDR"
if [[ "$host" == \[*\] ]]; then host="${host:1:${#host}-2}"; fi
if [[ "$host" == *:* ]]; then host="[$host]"; fi

exec /opt/sglang/bin/python3 -m sglang.launch_server \
  --model-path /mnt/rsibench/glm53_fp8 \
  --served-model-name glm-5.3 \
  --tp-size 16 --nnodes 2 --node-rank "$HARBOR_SERVE_RANK" \
  --dist-init-addr "$host:$HARBOR_DIST_PORT" \
  --host :: --port "$HARBOR_SERVICE_PORT" \
  --context-length 262144 \
  --kv-cache-dtype bfloat16 \
  --dsa-prefill-backend flashmla_sparse --dsa-decode-backend fa3 \
  --mem-fraction-static 0.88 \
  --chunked-prefill-size 8192 --max-prefill-tokens 8192 \
  --max-running-requests 32 --cuda-graph-max-bs 32 \
  --speculative-algorithm EAGLE --speculative-num-steps 5 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 6 \
  --reasoning-parser glm45 --tool-call-parser glm47 \
  --enable-metrics
