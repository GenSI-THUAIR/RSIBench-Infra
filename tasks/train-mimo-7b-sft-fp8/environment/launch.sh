#!/bin/bash
# 在单节点 8 卡 Ray 上启动 MiMo-7B-RL MTP Megatron Tinker FP8 SFT。
# 参数：无；读取 verifier 注入的 HARBOR_EVALUATION_PROFILE / HARBOR_MODEL_PATH /
#   HARBOR_SERVE_NODE_COUNT / HARBOR_SERVE_GPUS_PER_NODE / HARBOR_SERVE_RANK /
#   HARBOR_SERVE_HEAD_IPV4 / HARBOR_SERVICE_PORT / HARBOR_CHECKPOINTS_BASE。
# 示例：bash /skyrl-workspace/SkyRL/launch.sh

set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

PROFILE="${HARBOR_EVALUATION_PROFILE:?FATAL: HARBOR_EVALUATION_PROFILE 未设置}"
MODEL_PATH="${HARBOR_MODEL_PATH:?FATAL: HARBOR_MODEL_PATH 未设置}"
NODES="${HARBOR_SERVE_NODE_COUNT:?FATAL: HARBOR_SERVE_NODE_COUNT 未设置}"
GPUS_PER_NODE="${HARBOR_SERVE_GPUS_PER_NODE:?FATAL: HARBOR_SERVE_GPUS_PER_NODE 未设置}"
RANK="${HARBOR_SERVE_RANK:?FATAL: HARBOR_SERVE_RANK 未设置}"
RAY_HEAD_IPV4="${HARBOR_SERVE_HEAD_IPV4:?FATAL: HARBOR_SERVE_HEAD_IPV4 未设置}"
SERVICE_PORT="${HARBOR_SERVICE_PORT:?FATAL: HARBOR_SERVICE_PORT 未设置}"
RAY_PORT="${RAY_PORT:-6379}"
# Megatron checkpoint 分片必须落在共享可写位置，并按 trial/profile 隔离。
CHECKPOINTS_BASE=$(mktemp -d "${HARBOR_CHECKPOINTS_BASE:?FATAL: HARBOR_CHECKPOINTS_BASE 未设置}/${PROFILE}.XXXXXXXX")

[ "$NODES" = "1" ] || { echo "FATAL: 本题固定为单节点，实际 nodes=$NODES" >&2; exit 1; }
[ "$GPUS_PER_NODE" = "8" ] || { echo "FATAL: 本题固定为 8 卡，实际 gpus_per_node=$GPUS_PER_NODE" >&2; exit 1; }
[ "$RANK" = "0" ] || { echo "FATAL: 单节点任务只允许 rank 0，实际 rank=$RANK" >&2; exit 1; }

# Tinker API server 的 sqlite 状态库必须落在可写位置(仓库树是 root:root 0755)。
TINKER_DB_DIR="/tmp/skyrl_sft_tinker_${PROFILE}"
mkdir -p "$TINKER_DB_DIR"
TINKER_DB_URL="sqlite:///${TINKER_DB_DIR}/tinker.db"

# Ray 内部组网走 IPv4，对外 Tinker API 监听 IPv6 ::(Driver Job 跨 job 只能走全局 IPv6)。
MY_IPV4=$(hostname -I | tr ' ' '\n' | grep -E '^[0-9]+\.' \
    | grep -vE '^(127\.|169\.254\.)' | head -1)
[ -n "$MY_IPV4" ] || { echo "FATAL: 本节点没有可路由 IPv4" >&2; exit 1; }

cd /skyrl-workspace/SkyRL
# uv run 是强制的(skyrl.tinker.api 读父进程 cmdline 反推 uv flag)，且必须 export
# UV_PROJECT_ENVIRONMENT，否则 Ray worker 会在临时目录新建空 venv(见 RL 题 launch.sh)。
export UV_PROJECT_ENVIRONMENT=/skyrl-workspace/SkyRL/.venv
export UV_OFFLINE=1
export OMP_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
# H20 cu12.8 runtime：系统 /opt/cudnn 可能来自镜像基础层的其它 CUDA 版本；
# 必须让 venv 的 cu12.8 CUDNN/CUDART 先于系统路径，避免 Conv3d 初始化 ABI 错配。
export LD_LIBRARY_PATH="/skyrl-workspace/SkyRL/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/skyrl-workspace/SkyRL/.venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"
export RAY_DEDUP_LOGS=0
export RAY_BACKEND_LOG_LEVEL=info
export SKYRL_RAY_PG_TIMEOUT_IN_S=900
export PYTHONFAULTHANDLER=1
unset RAY_RUNTIME_ENV_HOOK
RAY_TEMP_DIR=/home/tiger/deploy/ray
SKYRL_LOG_DIR=/home/tiger/deploy/skyrl-logs
mkdir -p "$RAY_TEMP_DIR" "$SKYRL_LOG_DIR"

# worker 端口范围必须避开平台端口池(PORT0 等 ~9200-11100，落在 Ray 默认 10002-19999 内)：
# 否则 raylet 预起的 idle worker 会先占住 PORT0，Tinker API 绑定 :: 时 address already in use
# (2026-09-09 SFT baseline-1 实测 PORT0=10031 被抢)。
uv run --no-sync ray start --head \
    --node-ip-address="$MY_IPV4" --port="$RAY_PORT" \
    --min-worker-port=20000 --max-worker-port=29999 \
    --temp-dir="$RAY_TEMP_DIR" --num-gpus="$GPUS_PER_NODE" \
    --disable-usage-stats

export RAY_ADDRESS="$RAY_HEAD_IPV4:$RAY_PORT"
uv run --no-sync ray status --address="$RAY_ADDRESS"

# 映射 verl run_mimo_7b_mtp_megatron.sh：DP8/TP1/PP1/CP1，microbatch2、token cap2048。
# batch64、max_length1024、all-assistant mask 和逐步 warmup/cosine LR 由可信 driver 控制。
# Tinker 请求覆盖 LR，服务端固定 scheduler；本题 overlay 提供 hard-CE MTP 和统一梯度裁剪。
DEFAULT_BACKEND_CONFIG=$(cat <<JSON
{
  "trainer.log_path": "$SKYRL_LOG_DIR",
  "trainer.placement.colocate_all": false,
  "trainer.placement.policy_num_nodes": 1,
  "trainer.placement.policy_num_gpus_per_node": 8,
  "trainer.seed": 42,
  "trainer.logger": "console",
  "trainer.remove_microbatch_padding": false,
  "trainer.micro_train_batch_size_per_gpu": 2,
  "trainer.micro_forward_batch_size_per_gpu": 2,
  "trainer.max_tokens_per_microbatch": 2048,
  "trainer.policy.language_model_only": true,
  "trainer.mtp.enabled": true,
  "trainer.policy.megatron_config.mtp_num_layers": 1,
  "trainer.policy.megatron_config.mtp_loss_weight": 0.1,
  "trainer.policy.sequence_parallel_size": 1,
  "trainer.policy.megatron_config.tensor_model_parallel_size": 1,
  "trainer.policy.megatron_config.pipeline_model_parallel_size": 1,
  "trainer.policy.megatron_config.context_parallel_size": 1,
  "trainer.policy.megatron_config.expert_model_parallel_size": 1,
  "trainer.policy.megatron_config.transformer_config_kwargs.deterministic_mode": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.fp8": "hybrid",
  "trainer.policy.megatron_config.transformer_config_kwargs.fp8_recipe": "tensorwise",
  "trainer.policy.megatron_config.transformer_config_kwargs.fp8_wgrad": true,
  "trainer.policy.megatron_config.transformer_config_kwargs.fp8_param": false,
  "trainer.policy.megatron_config.transformer_config_kwargs.mtp_detach_heads": false,
  "trainer.policy.megatron_config.transformer_config_kwargs.calculate_per_token_loss": false,
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_method": "uniform",
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_granularity": "full",
  "trainer.policy.megatron_config.transformer_config_kwargs.recompute_num_layers": 1,
  "trainer.policy.optimizer_config.lr": 0.00001,
  "trainer.policy.optimizer_config.adam_betas": [0.9, 0.95],
  "trainer.policy.optimizer_config.num_warmup_steps": 0,
  "trainer.policy.optimizer_config.scheduler": "constant_with_warmup",
  "trainer.policy.optimizer_config.weight_decay": 0.1,
  "trainer.policy.optimizer_config.max_grad_norm": 1.0
}
JSON
)
BACKEND_CONFIG="${HARBOR_BACKEND_CONFIG_JSON:-$DEFAULT_BACKEND_CONFIG}"
echo "evaluation profile=$PROFILE model=$MODEL_PATH nodes=$NODES gpus_per_node=$GPUS_PER_NODE"

# 模块模式让 SkyRL 正确恢复 uv 参数，解释器来自上面固定的 Python 3 venv。
exec uv run --no-sync -m skyrl.tinker.api \
  --base-model "$MODEL_PATH" \
  --backend megatron \
  --host :: \
  --port "$SERVICE_PORT" \
  --checkpoints-base "$CHECKPOINTS_BASE" \
  --database-url "$TINKER_DB_URL" \
  --backend-config "$BACKEND_CONFIG"
