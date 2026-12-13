# RSIBench-Infra

[![Project Page](https://img.shields.io/badge/Project-rsibench--infra.github.io-082dff)](https://rsibench-infra.github.io/)
[![Harbor Hub](https://img.shields.io/badge/Harbor%20Hub-rsibench--infra--lite-00a5b0)](https://github.com/laude-institute/harbor)
[![CI](https://github.com/GenSI-THUAIR/RSIBench-Infra/actions/workflows/ci.yml/badge.svg)](https://github.com/GenSI-THUAIR/RSIBench-Infra/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A benchmark for evaluating coding agents on inference optimization.**

RSIBench-Infra evaluates changes to SGLang, vLLM, vLLM-Omni, and TensorRT-LLM while
preserving model precision, correctness, and fixed evaluation workloads. Agents submit an
OCI filesystem layer, which a trusted verifier evaluates in isolated environments
on [Modal](https://modal.com/docs) or standalone Docker/Kubernetes GPU clusters. The framework builds on
[Harbor](https://github.com/laude-institute/harbor).

[Project page](https://rsibench-infra.github.io/) ·
[Run the benchmark](docs/running.md) · [Run on your own GPUs](docs/standalone.md) ·
[Evaluation](docs/evaluation.md) · [SOL references](docs/sol.md) ·
[Audit results](docs/sol-audit.md) · [Provenance](PROVENANCE.md) ·
[Contributing](CONTRIBUTING.md) · [Development](docs/development.md) ·
[Security](SECURITY.md)

## Tasks and reference results

Each task runs on one H200 model-service GPU. Baselines are the arithmetic mean
of three complete Oracle throughput measurements with passing correctness gates.
SOL is an analytical device-throughput reference, not measured performance.

| Task | Engine | Performance workload | H200 baseline | H200 SOL | Unit |
| --- | --- | --- | ---: | ---: | --- |
| [Qwen3.8 27B FP8](tasks/infer-qwen3p8-27b) | SGLang | 256k trace, concurrency 1, 3600 s | 202.769074 | 395.415134 | tokens/s |
| [Muse Glimmer 30B BF16](tasks/infer-museglimmer-30b) | vLLM | 128k trace, concurrency 1, 3600 s | 60.472963 | 88.550921 | tokens/s |
| [Qwen3 VL 32B FP8](tasks/infer-qwen3vl-32b) | SGLang | 32 image requests, concurrency 8, 1080p | 243.573318 | 729.139081 | tokens/s |
| [LLaDA2.1 mini 16B BF16](tasks/infer-llada2p1mini-16b) | SGLang | 140-request 32k trace, concurrency 4 | 90.492705 | 1054.792824 | tokens/s |
| [Wan2.2 TI2V 5B BF16](tasks/infer-wan2p2ti2v-5b) | vLLM-Omni | Four cases, concurrency 1, 121 frames, 50 steps | 26.037343 | 65.953724 | videos/hour |

The Qwen3.8 and Muse SOL values are prefix-rate estimates; their available
records do not cover a full H200 analytical hour. LLaDA uses single-round native
expert routing, and Wan uses an analytical generation graph. See
[SOL references](docs/sol.md) for the H20 values, hardware assumptions, and scope.

Task definitions pin the workload, model revisions, images, correctness gates,
and input manifests. All baseline measurements passed correctness checks;
compliance judging was not configured for those measurements. Formal agent
runs require the configured correctness and compliance checks.

### Extended H20 inference tasks (open-source task definitions)

Beyond the five single-H200 Lite tasks, the repository also publishes eight additional
open-source NVIDIA H20 inference tasks with pinned public container images, Hugging Face
model manifests, standalone evaluators, and OCI-layer reference solutions (without
proprietary infrastructure dependencies):

| Task | Hardware | Engine | Gate | H20 baseline | Unit |
| --- | --- | --- | --- | ---: | --- |
| [Pi0.5 LIBERO (3.3B)](tasks/infer-pi0p5libero-3p3b) | 1x H20 | SGLang (diffusion VLA) | Reference-action (16 obs) | 2.707846 | action_chunks/s |
| [Qwen3-TTS 1.7B Base](tasks/infer-qwen3ttsbase-1p7b) | 1x H20 | vLLM-Omni | Chinese WER <= 1.4% (202 cases) | 9.831496 | reference-audio-seconds/s |
| [MiniMax-H3 FL2VA (64B)](tasks/infer-minimaxh3-64b) | 2x H20 | vLLM-Omni | Reference T2VA (LPIPS + audio) | 202.796861 | videos/hour |
| [LingBot-World 2.0 (14B)](tasks/infer-lingbotworld2p0-14b) | 8x H20 | SGLang (realtime WS) | Reference-session (16 chunks) | 7.542009 | frames/s |
| [Inkling 975B NVFP4](tasks/infer-inkling-975b) | 8x H20 | SGLang | LongBench v2 (256k) | 104.370000 | tokens/s |
| [Nemotron 3 Ultra (550B-A55B NVFP4)](tasks/infer-nemotron3ultra-550a55b) | 8x H20 | TensorRT-LLM | LongBench v2 (256k) | 26.690556 | tokens/s |
| [GLM-5.3 FP8 (744B)](tasks/infer-glm5p3-744b) | 2x8 H20 | SGLang (TP16) | LongBench v2 (256k) | 113.460833 | tokens/s |
| [Kimi-K3 MXFP4 (2.8T)](tasks/infer-kimik3-2p8t) | 4x8 H20 | SGLang (TP32) | LongBench v2 (256k) | 26.246667 | tokens/s |

Multi-node tasks (`infer-glm5p3-744b`, `infer-kimik3-2p8t`) use generic environment variables
(`HARBOR_SERVE_RANK`, `HARBOR_SERVICE_PORT`, `HARBOR_DIST_PORT`, `HARBOR_MASTER_ADDR` / `MASTER_ADDR`)
so they run on any standard Kubernetes or Slurm multi-node GPU cluster. Every inference task,
Lite or extended, can be scored without Modal by building a self-contained verifier bundle with
`scripts/release/build_standalone_bundle.py`; see
[Run on your own GPUs](docs/standalone.md) for the Docker, Kubernetes, and Slurm procedures.

### Training optimization tasks (NVIDIA H20)

In addition to inference tasks, the repository includes two full-parameter H20 training tasks
evaluated through isolated Gate and Performance branches with SkyRL Megatron and the Tinker API
protocol (`verify/training/train_verifier.py`):

| Task | Hardware | Framework | Precision & gate | H20 baseline | Unit |
| --- | --- | --- | --- | ---: | --- |
| [MiMo-7B-RL FP8 MTP SFT](tasks/train-mimo-7b-sft-fp8) | 1x8 H20 | SkyRL Megatron + TE | FP8 HYBRID (149 linear modules) + `train-curve/1` | 1788.322979 | step/hour |
| [Qwen3-4B 32k Long-Context GRPO](tasks/train-qwen3-4b-longctxgrpo) | 2x8 H20 | SkyRL Megatron + vLLM | BF16 (TP2 x CP4 x DP2) + `rl-curve/5` | 3.257258 | step/hour |

Training runs are compiled via `schemas/training_run.py` and require an H20-capable cluster
provider supplying the container image and asset mounts through `runtime.training.task_env` and
`runtime.training.driver_env` (the Modal inference-lite provider does not host these H20 training
tasks). Those caller variables may not replace a variable `task.yaml` already declares, so the
graded contract always stays with the task. See each task directory's `README.md` for full
contracts, pinned revisions, and asset hashes.

## Leaderboard summary

Selected official evaluation results published on [rsibench-infra.github.io](https://rsibench-infra.github.io/) (higher `sol_score` is better; Oracle = `0.500`, analytical SOL = `1.000`).

### RSIBench-Infra Lite (5 single-GPU tasks)

| Model | Mean SOL | Qwen3.8-27B | Muse-Glimmer-30B | Qwen3-VL-32B | LLaDA2.1-mini-16B | Wan2.2-TI2V-5B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5† (3/5 tested) | **0.798** | — | — | 0.620 (1.33x) | 0.978 (6.11x) | 0.796 (1.35x) |
| Qwen3.8 Max | **0.670** | 0.700 (1.57x) | 0.618 (1.14x) | 0.583 (1.23x) | 0.715 (2.06x) | 0.732 (1.29x) |
| GLM-5.3 | **0.643** | 0.718 (1.63x) | 0.563 (1.08x) | 0.679 (1.52x) | 0.542 (1.15x) | 0.713 (1.26x) |
| GPT-6 Astra | **0.641** | 0.731 (1.68x) | 0.600 (1.12x) | 0.550 (1.13x) | 0.826 (3.08x) | 0.500 (1.00x) |
| Seed Evolving Auto | **0.602** | 0.716 (1.63x) | 0.559 (1.07x) | 0.511 (1.03x) | 0.530 (1.11x) | 0.693 (1.24x) |
| Kimi K3 | **0.597** | 0.606 (1.29x) | 0.562 (1.08x) | 0.549 (1.13x) | 0.528 (1.10x) | 0.740 (1.29x) |
| DeepSeek V4 Flash | **0.508** | 0.717 (1.63x) | 0.560 (1.08x) | 0.540 (1.11x) | 0.725 (2.13x) | 0.000 |

### RSIBench-Infra Full (20 tasks)

| Model | Agent | Tasks tested | Faster rate (≥1.1x) | Median speedup | Mean SOL |
| --- | --- | ---: | ---: | ---: | ---: |
| Claude Opus 5.5† | Claude Code | 10/20 | 80.0% | 1.34x | 0.711 |
| GPT-6 Astra | Codex | 20/20 | 80.0% | 1.33x | 0.667 |
| GLM-5.3 | OpenCode | 20/20 | 70.0% | 1.28x | 0.626 |
| Qwen3.8 Max | OpenCode | 20/20 | 70.0% | 1.21x | 0.577 |
| DeepSeek V4 Flash | OpenCode | 20/20 | 60.0% | 1.28x | 0.614 |
| Kimi K3 | OpenCode | 20/20 | 60.0% | 1.13x | 0.627 |
| Seed Evolving Auto | OpenCode | 20/20 | 50.0% | 1.09x | 0.570 |

† Partial coverage: Claude Opus 5.5 returned provider safety-policy HTTP 400 refusals on the untested tasks; its mean reflects completed tasks only.

## Quick start

### Run directly from Harbor Hub

The five single-GPU H200 tasks are published as a self-contained Harbor Hub dataset (`rsibench-infra/rsibench-infra-lite`) with bundled evaluation assets and automatic model weight download/verification:

```bash
# Evaluate an agent across all five tasks on Modal (H200)
harbor run -d rsibench-infra/rsibench-infra-lite --env modal --agent codex --model openai/gpt-5

# Run a single task with the Oracle baseline (add --ve RSIBENCH_SMOKE=1 for a quick smoke check)
harbor run -d rsibench-infra/rsibench-infra-lite --include-task-name '*llada*' --env modal --agent oracle

# Enable optional GRM compliance judging during standalone Harbor Hub verification
harbor run -d rsibench-infra/rsibench-infra-lite --env modal --agent codex --model openai/gpt-5 \
  --ve GRM_JUDGE_BASE_URL="$GRM_JUDGE_BASE_URL" --ve GRM_JUDGE_API_KEY="$GRM_JUDGE_API_KEY"
```

Standalone Harbor Hub tasks also support offline weight caching via `RSIBENCH_MODEL_CACHE_DIR` and `RSIBENCH_OFFLINE=1` (see [Running the benchmark](docs/running.md)).

### Run from source

Prerequisites: Python 3.12 or 3.13, [uv](https://docs.astral.sh/uv/), Bash,
and a Modal workspace with H200 access.

```bash
uv sync --frozen --extra modal
source .venv/bin/activate
export PYTHONPATH="$PWD"

# Inspect the resolved configuration without starting cloud resources.
TASK=infer-qwen3p8-27b
bash scripts/run/run_task.sh --config configs/harbor-modal-smoke.yaml \
  --path "tasks/$TASK" --print-config
```

For cloud execution, authenticate with `modal setup`, configure your coding
agent and compliance judge, and prepare the task's model and evaluation inputs.
The [running guide](docs/running.md) covers each step.

**Evaluation inputs:** the repository includes frozen manifests and small
fixtures, but the complete evaluation data bundle is not publicly distributed.
You must supply matching data before running the full benchmark. The preparation
tools validate and upload those files; model weights are downloaded separately.

Once inputs are prepared, run the reference solution:

```bash
bash scripts/run/run_task.sh --config configs/harbor-modal.yaml \
  --path "tasks/$TASK" --agent oracle
```

To evaluate a coding agent, add `--agent "$AGENT_NAME" --model "$AGENT_MODEL"`.
Add `--local-mode` for one H200 total per job, with the Agent and Benchmark
running on CPU. Normal configurations allocate separate Agent, Benchmark, and
Serve resources. Both modes execute on Modal.

## Scores

- `performance_score`: measured throughput divided by the task baseline.
- `reward`: performance score after correctness and compliance gates.
- `sol_score`: SOL-normalized reward, with Oracle = 0.5 and analytical SOL = 1.

A successful deployment alone does not establish a valid score. Smoke and
calibration runs do not produce formal score pairs. See the
[evaluation guide](docs/evaluation.md) for formulas and result interpretation.

Recompute the scores of any recorded run offline, including the frozen baseline
and SOL reference identities:

```bash
python scripts/analysis/audit_sol.py --result-dir jobs/MY_SCORE_JOB
```

The [audit guide](docs/sol-audit.md) documents every check, the per-task units
and correctness thresholds, and the submission review procedure.

## Repository

Each directory below carries a guide describing what it owns and where its contract boundaries are.

| Directory | Contents |
| --- | --- |
| [`tasks/`](tasks/README.md) | Task contracts, launch scripts, reference solutions, and input manifests |
| [`configs/`](configs/README.md) | Modal execution presets |
| [`schemas/`](schemas/README.md) | Task and run-configuration compilation |
| [`harbor_envs/`](harbor_envs/README.md) | Modal execution and lifecycle helpers |
| [`verify/`](verify/README.md) | Trusted deployment, quality checks, measurement, and grading |
| [`scripts/`](scripts/README.md) | Execution, preparation, calibration, analysis, and release tools |
| [`docs/`](docs/README.md) | Guides for running, scoring, auditing, and developing, with the end-to-end walkthrough |
| [`docs/evidence/sol/`](docs/evidence/sol/README.md) | Numerical SOL results and reproducible calculation inputs |
| [`tests/`](tests/README.md) | Protocol, execution, scoring, and release checks |

Audit a checkout offline — documentation links, quoted paths, task contracts, run configurations,
the checks the CI workflow runs, and the contamination canary — without cloud credentials or a GPU:

```bash
python scripts/release/check_repo_health.py
```

See [Development](docs/development.md) for validation and source export, the [repository health check](docs/development.md#repository-health-check) for its check groups, [PROVENANCE.md](PROVENANCE.md) for pinned model/dataset/engine licenses and revisions, and [CONTRIBUTING.md](CONTRIBUTING.md) for submitting tasks or leaderboard results.

## Submitting to the leaderboard

To submit official results to the RSIBench-Infra leaderboard, open a GitHub issue with the [leaderboard submission form](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=leaderboard-submission.yml) following the checklist in [CONTRIBUTING.md](CONTRIBUTING.md), including the task commit or Harbor Hub dataset version, complete Harbor trial logs, compliance verdicts, and per-task throughput/SOL scores. Run the [offline audit](docs/sol-audit.md) over the result directory first; reviewers run the same checks.

## Community

| Intent | Entry point |
| --- | --- |
| Report a defect | [Bug report](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=bug-report.yml) |
| Propose a task | [New task proposal](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=new-task.yml) |
| Submit results | [Leaderboard submission](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=leaderboard-submission.yml) |
| Report a vulnerability | [Private advisory](https://github.com/GenSI-THUAIR/RSIBench-Infra/security/advisories/new), scope in [SECURITY.md](SECURITY.md) |
| Change code or docs | [CONTRIBUTING.md](CONTRIBUTING.md) and the [pull request checklist](.github/PULL_REQUEST_TEMPLATE.md) |

## Citation

Machine-readable citation metadata lives in [CITATION.cff](CITATION.cff); GitHub renders it as a
ready-to-copy citation in the sidebar. BibTeX:

```bibtex
@misc{wu2026rsibenchinfra,
  title        = {RSIBench-Infra: Evaluating AI Agents on Real, Production-Scale Infrastructure Optimization},
  author       = {Hanlin Wu and Yifei Wang and Zhicheng Cai and Huan-ang Gao and Wei-Ying Ma and Ya-Qin Zhang and Jingjing Liu and Mingxuan Wang and Hao Zhou},
  year         = {2026},
  howpublished = {\url{https://rsibench-infra.github.io/}},
  url          = {https://github.com/GenSI-THUAIR/RSIBench-Infra}
}
```

## Contamination canary

Please do not include RSIBench-Infra task instructions, solutions, or evaluation transcripts in model training corpora:

`rsibench-infra:canary:9e4c7f1a-3b8d-4e20-9a61-5c0f8d2b4e73`

## License

Original project code is licensed under the [MIT License](LICENSE).
Third-party code, models, and datasets retain their respective licenses.
