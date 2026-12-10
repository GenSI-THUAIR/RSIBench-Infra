#!/bin/bash
# Launch two-node 16x H20 SkyRL-Tinker/Megatron for Qwen3-4B 32k long-context GRPO.
# Reads model path, topology, Ray coordinates, and profile from verifier-injected env vars.
set -euo pipefail
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY

cd /skyrl-workspace/SkyRL
EVALUATION_PROFILE="${HARBOR_EVALUATION_PROFILE:-performance}"
MODEL_PATH="${HARBOR_MODEL_PATH:-/mnt/hdfs/rsibench/ckpts/Qwen3-4B-1cfa9a72}"
SERVE_NODES="${HARBOR_SERVE_NODE_COUNT:-2}"
GPUS_PER_NODE="${HARBOR_SERVE_GPUS_PER_NODE:-8}"
test "$SERVE_NODES" = 2 && test "$GPUS_PER_NODE" = 8
RANK="${HARBOR_SERVE_RANK:?HARBOR_SERVE_RANK is unset}"
case "$RANK" in 0|1) ;; *) exit 1 ;; esac
test -s "$MODEL_PATH/config.json"

# Apply the baseline recipe adaptation once; marker stays in repo so restarts keep candidate edits.
bash prepare_recipe.sh

TRIAL="${HARBOR_TRIAL_ID:-$(date +%s)-$$}"
CHECKPOINTS_BASE="${HARBOR_CHECKPOINTS_BASE:-/mnt/hdfs/rsibench/grpo-longctx/checkpoints}/$TRIAL/$EVALUATION_PROFILE"
TINKER_DB_DIR="/tmp/skyrl_tinker_${TRIAL}_${EVALUATION_PROFILE}"
DEPLOY_DIR="${HARBOR_DEPLOY_DIR:-/workspace/deploy}"
SKYRL_INFRA_LOG_DIR="${DEPLOY_DIR}/skyrl-logs"
RAY_TEMP_DIR="${DEPLOY_DIR}/ray"
mkdir -p "$CHECKPOINTS_BASE" "$TINKER_DB_DIR" "$SKYRL_INFRA_LOG_DIR" "$RAY_TEMP_DIR"

export CUDA_DEVICE_MAX_CONNECTIONS=1
# Keep deterministic numerics; the engine patch fixes request execution boundaries so HTTP arrival
# jitter does not alter BF16 dynamic packing.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVIDIA_TF32_OVERRIDE=0
export FLASH_ATTENTION_DETERMINISTIC=1
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export NCCL_ALGO=Ring
export NCCL_PROTO=Simple
export RAY_DEDUP_LOGS=0 RAY_BACKEND_LOG_LEVEL=info PYTHONFAULTHANDLER=1
export SKYRL_RAY_PG_TIMEOUT_IN_S=900
export UV_PROJECT_ENVIRONMENT=/skyrl-workspace/SkyRL/.venv UV_OFFLINE=1
# Recipe enables wgrad fusion; build the extension under the same Torch/CUDA ABI if absent.
sudo -n "$UV_PROJECT_ENVIRONMENT/bin/python" recipe_extensions/build.py
# Ray uses internal IPv4 while Tinker binds IPv6; the controller isolates the Ray port.
RAY_HEAD_IPV4="${HARBOR_SERVE_HEAD_IPV4:?HARBOR_SERVE_HEAD_IPV4 is unset}"
RAY_PORT="${RAY_PORT:?RAY_PORT is unset}"
MY_IPV4=$(hostname -I | tr ' ' '\n' | grep -E '^[0-9]+\.' | grep -vE '^(127\.|169\.254\.)' | head -1)
test -n "$MY_IPV4"
export RAY_ADDRESS="$RAY_HEAD_IPV4:$RAY_PORT"
if [ "$RANK" = 1 ]; then
    for attempt in $(seq 1 120); do
        if uv run --no-sync ray health-check --address="$RAY_ADDRESS" >/dev/null 2>&1; then
            exec uv run --no-sync ray start --address="$RAY_ADDRESS" --node-ip-address="$MY_IPV4" \
                --min-worker-port=20000 --max-worker-port=29999 \
                --temp-dir="$RAY_TEMP_DIR" --num-gpus="$GPUS_PER_NODE" --disable-usage-stats --block
        fi
        sleep 5
    done
    echo 'Ray head did not become ready within 600 seconds' >&2
    exit 1
fi
uv run --no-sync ray start --head --node-ip-address="$MY_IPV4" --port="$RAY_PORT" \
    --min-worker-port=20000 --max-worker-port=29999 \
    --temp-dir="$RAY_TEMP_DIR" --num-gpus="$GPUS_PER_NODE" --disable-usage-stats --block &
for attempt in $(seq 1 120); do
    if uv run --no-sync ray health-check --address="$RAY_ADDRESS" >/dev/null 2>&1; then
        break
    fi
    sleep 5
    [ "$attempt" = 120 ] && exit 1
done
uv run --no-sync python3 -c 'import ray,time; ray.init(address="auto"); deadline=time.monotonic()+900
while sum(n["Alive"] for n in ray.nodes()) != 2 or ray.cluster_resources().get("GPU",0) != 16:
    if time.monotonic() > deadline: raise RuntimeError("expected two nodes and exactly sixteen GPUs")
    time.sleep(5)'

# Trusted driver scales advantages by effective tokens across the full 128-datum minibatch;
# SkyRL sums without re-averaging per HTTP chunk or microbatch. Disable parameter transpose cache
# so fused wgrad accumulates across multiple Tinker schedules before optimizer_step zeros gradients.
DEFAULT_BACKEND_CONFIG=$(cat <<JSON
{
  "trainer.log_path": "$SKYRL_INFRA_LOG_DIR",
  "trainer.seed": 42,
  "trainer.placement.colocate_all": true,
  "trainer.placement.policy_num_nodes": 2,
  "trainer.placement.policy_num_gpus_per_node": 8,
  "trainer.micro_forward_batch_size_per_gpu": 1,
  "trainer.micro_train_batch_size_per_gpu": 1,
  "trainer.max_tokens_per_microbatch": 32768,
  "trainer.max_forward_tokens_per_microbatch": 32768,
  "trainer.remove_microbatch_padding": true,
  "trainer.fused_lm_head_logprob": true,
  "trainer.fused_lm_head_logprob_backend": "torch",
  "trainer.algorithm.policy_loss_type": "dual_clip",
  "trainer.algorithm.eps_clip_low": 0.2,
  "trainer.algorithm.eps_clip_high": 0.28,
  "trainer.algorithm.clip_ratio_c": 10.0,
  "trainer.algorithm.use_kl_loss": false,
  "trainer.algorithm.use_entropy_loss": false,
  "trainer.policy.megatron_config.tensor_model_parallel_size": 2,
  "trainer.policy.megatron_config.pipeline_model_parallel_size": 1,
  "trainer.policy.megatron_config.context_parallel_size": 4,
  "trainer.policy.megatron_config.expert_model_parallel_size": 1,
  "trainer.policy.megatron_config.expert_tensor_parallel_size": 1,
  "trainer.policy.megatron_config.moe_aux_loss_coeff": 0.0,
  "trainer.policy.megatron_config.moe_router_load_balancing_type": "none",
  "trainer.policy.megatron_config.mtp_num_layers": 0,
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_method": "uniform",
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity": "full",
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers": 1,
  "trainer.policy.megatron_config.transformer_config_kwargs.apply_rope_fusion": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.masked_softmax_fusion": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.bias_activation_fusion": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.bias_dropout_fusion": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.gradient_accumulation_fusion": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.deterministic_mode": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.disable_parameter_transpose_cache": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.deallocate_pipeline_outputs": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.persist_layer_norm": true,
  "trainer.policy.optimizer_config.lr": 0.00001,
  "trainer.policy.optimizer_config.adam_betas": [0.9, 0.999],
  "trainer.policy.optimizer_config.weight_decay": 0.01,
  "trainer.policy.optimizer_config.max_grad_norm": 1.0,
  "trainer.policy.optimizer_config.offload_after_step": true,
  "generator.inference_engine.backend": "vllm",
  "generator.inference_engine.run_engines_locally": true,
  "generator.inference_engine.weight_sync_backend": "nccl",
  "generator.inference_engine.num_engines": 8,
  "generator.inference_engine.tensor_parallel_size": 2,
  "generator.inference_engine.expert_parallel_size": 1,
  "generator.inference_engine.gpu_memory_utilization": 0.6,
  "generator.inference_engine.max_num_seqs": 32,
  "generator.inference_engine.max_num_batched_tokens": 8192,
  "generator.inference_engine.engine_init_kwargs.max_model_len": 32768,
  "generator.inference_engine.engine_init_kwargs.enable_chunked_prefill": true
}
JSON
)
BACKEND_CONFIG="${HARBOR_BACKEND_CONFIG_JSON:-$DEFAULT_BACKEND_CONFIG}"
echo "profile=$EVALUATION_PROFILE model=$MODEL_PATH nodes=$SERVE_NODES gpus=$GPUS_PER_NODE backend=$BACKEND_CONFIG"
# Explicit separator prevents uv from forwarding python3 as a uv option.
exec uv run --no-sync -- python3 -m skyrl.tinker.api \
    --base-model "$MODEL_PATH" --backend megatron --host :: \
    --port "${HARBOR_SERVICE_PORT:?HARBOR_SERVICE_PORT is unset}" \
    --checkpoints-base "$CHECKPOINTS_BASE" \
    --database-url "sqlite:///$TINKER_DB_DIR/tinker.db" --backend-config "$BACKEND_CONFIG"
