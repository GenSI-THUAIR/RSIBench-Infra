# Qwen3-4B 32k Long-Context GRPO

This task measures full-parameter BF16 GRPO training of `Qwen/Qwen3-4B` on
DAPO-Math-17k with a 32,768-token sequence budget on two nodes with eight
NVIDIA H20 GPUs each (16 GPUs total), using SkyRL-Tinker/Megatron for training
and colocated vLLM engines for rollout.

## Training Contract

- Hardware: 2 nodes x 8 NVIDIA H20 GPUs (16 GPUs total, 96 GB per GPU).
- Model: `Qwen/Qwen3-4B` at commit `1cfa9a7208912126459214e8b04321603b3df60c`,
  full-parameter BF16 (`lora_rank=0`).
- Dataset: DAPO-Math-17k at revision `65877096c24ffa7abc4e4fa5edb95cf3413a5674`,
  `shuffle_seed=42`, left truncation.
- Sequence budget: 32,768 tokens total (up to 2,048 prompt tokens and 30,720
  response tokens, including reasoning).
- Batch and updates: 64 prompts x 8 sampled responses per RL step (512 responses),
  optimizer minibatch 128, 1 PPO epoch (4 optimizer updates per RL step, 12
  updates across the 3-step evaluation).
- Optimizer and GRPO semantics: Adam with learning rate `1e-5`, betas
  `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01`, gradient clipping `1.0`;
  dual-clipped PPO (`clip_low_threshold=0.8`, `clip_high_threshold=1.28`,
  `clip_ratio_c=10.0`), group-std advantage normalization, token-mean loss
  reduction, old log-probabilities recomputed once per rollout batch, and no
  auxiliary KL or entropy loss. Sampling uses temperature `1.0`, top-p `1.0`,
  and seed `42`.
- Baseline layout: `TP2 x CP4 x DP2` (`PP1`, `EP1`) with full activation
  recomputation, packed attention, fused/chunked log-probability computation,
  and eight colocated TP2 vLLM rollout engines (`gpu_memory_utilization=0.6`,
  `max_num_seqs=32`, `max_num_batched_tokens=8192`).

## Quality, Coverage, and Scoring

- **Correctness gate (`rl-curve/5`)**: replays 3 frozen trajectory batches
  (512 datums each, 12 optimizer updates total) against an independent reference.
  Main loss relative error must stay within 2% and global gradient-norm relative
  error within 15%, with frozen long-sequence coverage verified on every batch.
  Independent baselines and a known-correct implementation pass; no-update and
  wrong-LR controls fail.
- **Per-step timing and actual long-sequence requirements**: 0 warmup steps
  followed by 3 consecutive complete RL steps. Every individual step must finish
  within **1,800 seconds** (an acceptable average alone is insufficient) and
  produce at least one actual unpadded sequence of **29,492 tokens or more**,
  with all 512 responses processed and zero dropped training examples.
- **Oracle baseline**: **3.2572579510865967 RL steps/hour** (3,315.672312 s
  across three consecutive steps: 1,196.49 s, 1,076.74 s, and 1,041.83 s;
  initialization excluded). Candidate score is measured `RL steps/hour` divided
  by this baseline after passing correctness, length-coverage, timing, and GRM gates.

## Reference Agent Results

Four evaluated models passed the 12-point correctness gate, actual long-sequence
coverage, and per-step timing ceiling on the 16x H20 setup:

| Model | Throughput (RL steps/hour) | Performance score | Max actual sequence lengths (steps 1 / 2 / 3) |
| --- | ---: | ---: | --- |
| Kimi K3 | 4.173003 | 1.281x | 30,981 / 30,943 / 30,935 |
| GLM-5.3 | 3.377517 | 1.037x | 30,981 / 30,343 / 31,018 |
| DeepSeek V4 Flash | 3.371503 | 1.035x | 30,981 / 30,829 / 30,946 |
| Qwen3.8-max | 3.148380 | 0.967x | 30,981 / 30,943 / 31,018 |

## Runtime and Assets

`task.yaml` is the source of truth. Regenerate and check derived files with:

```bash
python3 -m schemas.build tasks/train-qwen3-4b-longctxgrpo
python3 -m schemas.build --check tasks/train-qwen3-4b-longctxgrpo
```

Run through `scripts/run/run_task_model.py` with an external Harbor configuration
selecting this task and a multi-node H20-capable environment provider. Supply the
container image, asset mounts, and credentials through `runtime.training.task_env`
and `runtime.training.driver_env`. The Modal inference-lite provider does not
support this two-node H20 training task.

The validated container environment uses the public base image
`docker.io/novaskyai/skyrl-train-ray-2.56.0-py3.12-cu12.8-megatron@sha256:d1005b866c9262f4e1b89725193ff6f714de995a6bb12accf6944e60d43d0d23`
with SkyRL checked out at commit `9719b4f74ae9cbb6ec022a8d67c1e8a835b52c7d`
(`uv sync --extra tinker --extra megatron`, plus `tinker`, `tinker-cookbook`,
and `safetensors`). Note that `/mnt/hdfs/rsibench/...` in `task.yaml` is a
historical container mount path bound into the frozen `workload_sha256` and
`candidate_config_sha256`; any cluster volume mounted at that path satisfies
the contract without requiring proprietary HDFS infrastructure.
