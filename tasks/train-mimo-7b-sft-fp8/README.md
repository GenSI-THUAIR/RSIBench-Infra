# MiMo-7B-RL FP8 MTP SFT

This independent task measures full-parameter MiMo-7B-RL SFT on GSM8K using
SkyRL Megatron and Transformer Engine on one node with eight NVIDIA H20 GPUs.
It preserves the original BF16 task's data, optimizer, batch, and training budget.

## Training Contract

- One epoch: 7,424 examples, global batch 64, 116 parameter updates (10 warmup
  updates followed by 106 timed updates). Training seed 42, sampler seed 0.
- Adam: learning rate `1e-5`, betas `(0.9, 0.95)`, epsilon `1e-8`, weight decay
  `0.1`, global gradient clipping `1.0`, cosine decay to `1e-6` after 10 warmup steps.
- One MTP layer with hard cross-entropy weighted by `0.1`; encoder and output-head
  gradients remain attached. Freezing the backbone or removing MTP is invalid.
- FP8 HYBRID with tensorwise/current scaling, including forward, input-gradient,
  and weight-gradient computation in the 149 required Transformer Engine linear
  modules per rank, including MTP. Delayed scaling is not the admitted recipe.
- Parameters stay BF16. Embeddings, output head, normalization, softmax, losses,
  and optimizer retain their existing BF16/FP32 computation and state; these
  are outside the FP8 coverage claim.

The evaluator checks actual per-step FP8 execution on every rank, with receipts
bound to the submission, candidate configuration, observer, and fresh nonce.
Setting a configuration flag or falling back to pure BF16 cannot earn a score.

## Quality and Scoring

The independent FP8 reference uses 16 frozen batches of 64 examples. Main loss
must remain within 2% and global gradient norm within 15% of that reference.
Independent replay and a known-correct implementation pass; no parameter update,
wrong learning rate, and disabled MTP controls fail. FP8 identity includes recipe
and coverage, and existing BF16 identity serialization and asset hashes are preserved.

After quality, coverage, and GRM checks, the score is candidate `steps/hour` divided
by the FP8 Oracle baseline. The five independent cold-start Oracle times for
106 timed updates were 215.071419, 211.029120, 213.384274, 214.025440, and
212.888964 seconds. Median throughput: **1788.3229785674812 steps/hour**
(1.214682x the historical BF16 baseline of 1472.256060 steps/hour).

## Reference Agent Result

An accepted DeepSeek V4.1 Flash optimization passed the formal gate, both coverage
branches, and GRM by adjusting only `launch.sh` relative to the Oracle environment:

| Configuration | Oracle | Accepted candidate |
| --- | --- | --- |
| Train/forward microbatch per GPU | 2 | 4 |
| Maximum tokens per microbatch | 2048 | -1 |
| DDP gradient reduction / parameter gather overlap | Default disabled | Both enabled |
| Activation recomputation granularity | full | null |
| Empty CUDA cache after training operations | Default enabled | false |

| Measurement | Result |
| --- | --- |
| Maximum main-loss relative error | 1.182773% |
| Maximum gradient-norm relative error | 9.022664% |
| 106 timed updates after 10 warmup updates | 137.476591 seconds |
| Throughput | 2775.745288 steps/hour |
| Score relative to FP8 Oracle | 1.552150x |

## Runtime and Assets

`task.yaml` is the source of truth. Regenerate and check derived files with:

```bash
python3 -m schemas.build tasks/train-mimo-7b-sft-fp8
python3 -m schemas.build --check tasks/train-mimo-7b-sft-fp8
```

Run through `scripts/run/run_task_model.py` with an external Harbor configuration
selecting this task and an H20-capable environment provider. Supply its image,
asset mounts, and credentials through `runtime.training.task_env` and
`runtime.training.driver_env`. The Modal inference-lite provider does not support
this H20 training task.

The validated container environment builds on the public base image
`docker.io/novaskyai/skyrl-train-ray-2.56.0-py3.12-cu12.8-megatron@sha256:d1005b866c9262f4e1b89725193ff6f714de995a6bb12accf6944e60d43d0d23`
with SkyRL checked out at commit `9719b4f74ae9cbb6ec022a8d67c1e8a835b52c7d`
(`uv sync --extra tinker --extra megatron`, Transformer Engine 2.16, PyTorch 2.11,
CUDA 12.8, plus `tinker`, `tinker-cookbook`, and `safetensors`).
Provision the pinned model, dataset, and frozen/reference/calibration assets at
the paths declared in `task.yaml`; asset hashes are mandatory.
