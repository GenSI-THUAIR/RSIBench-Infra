#!/usr/bin/env bash
# Launch single-node 8xH20 TensorRT-LLM TP8 serving for Nemotron 3 Ultra NVFP4.
# Requires HARBOR_SERVICE_PORT in the environment.
set -eo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd /tmp
unset PYTHONPATH https_proxy http_proxy HTTPS_PROXY HTTP_PROXY
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1

python3 -P -c "import grpc._channel, google.protobuf.runtime_version"

MODEL=/mnt/rsibench/nemotron3_ultra_nvfp4
EXTRA_CFG=/tmp/nemotron3-llm-extra.yml
cat > "$EXTRA_CFG" <<'YML'
cuda_graph_config:
  enable_padding: true
  max_batch_size: 16

enable_chunked_prefill: true
num_postprocess_workers: 4
return_perf_metrics: true
enable_iter_perf_stats: true

kv_cache_config:
  dtype: fp8
  enable_block_reuse: false
  free_gpu_memory_fraction: 0.7
  mamba_ssm_cache_dtype: float16
  mamba_ssm_philox_rounds: 5
  mamba_ssm_stochastic_rounding: true
  mamba_state_config:
    periodic_snapshot_interval: 16384
YML

export TLLM_ALLOW_LONG_MAX_MODEL_LEN=1
METRICS_DIR=$(mktemp -d /tmp/trtllm-window-metrics.XXXXXX)
cp "$SCRIPT_DIR/trtllm_window_metrics.py" "$METRICS_DIR/serve.py"
exec python3 -P "$METRICS_DIR/serve.py" serve "$MODEL" \
  --host :: \
  --port "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT must be set}" \
  --served_model_name nemotron-3-ultra \
  --tp_size 8 \
  --max_seq_len 262144 \
  --max_batch_size 16 \
  --max_num_tokens 16384 \
  --trust_remote_code \
  --reasoning_parser nano-v3 \
  --tool_parser qwen3_coder \
  --chat_template "$MODEL/chat_template.jinja" \
  --extra_llm_api_options "$EXTRA_CFG"
