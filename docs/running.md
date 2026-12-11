# Running the benchmark

This guide covers the hosted routes: the published Harbor Hub dataset and the source runner, both
on Modal. To compare the routes first, or to see where this guide sits between preparation,
auditing, and submission, start from the [documentation index](README.md).

## Getting started

### 1. Install

Prerequisites: Python **3.12 or 3.13**, [uv](https://docs.astral.sh/uv/), Bash, and a Modal
workspace with access to the resources required by the selected configuration.
Run the following commands from the repository root:

```bash
uv sync --frozen --extra modal
source .venv/bin/activate
export PYTHONPATH="$PWD"
```

### 2. Configure authentication

For cloud execution, authenticate to your Modal workspace:

```bash
modal setup
```

Configure the judge and coding agent using your own credentials:

| Setting | Purpose |
| --- | --- |
| `GRM_JUDGE_BASE_URL`, `GRM_JUDGE_API_KEY` | Endpoint and authentication for compliance grading |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | Alternative judge settings when the corresponding `GRM_JUDGE_*` value is unset |
| `REWARDKIT_JUDGE` | Optional override of the rubric's judge model |
| `GRM_JUDGE_MODEL_METADATA` | JSON model metadata for judge models without public metadata; requires a verified `max_input_tokens` and compatible `litellm_provider` |

Coding agents use the authentication settings required by their upstream Harbor adapters.
Keep credentials in your shell environment or local configuration; no keys are bundled with this repository.

### 3. Inspect a task offline

The examples below use Qwen3.8. Keep `TASK` set in the same shell, or replace it with another
Task ID from the `tasks/` directory.

```bash
TASK=infer-qwen3p8-27b

bash scripts/run/run_task.sh \
  --config configs/harbor-modal-smoke.yaml \
  --path "tasks/$TASK" \
  --print-config
```

This compiles the task and prints the resolved configuration without creating cloud resources.

### 4. Prepare model and evaluation inputs

**The following preparation and execution commands use your Modal workspace.** Model preparation
runs in a CPU sandbox and writes weights directly to a Modal Volume, avoiding model downloads on
the control host.

```bash
python scripts/prepare/prepare_modal_model.py "tasks/$TASK/task.yaml"

python scripts/prepare/prepare_modal_data.py "tasks/$TASK/task.yaml" \
  --source /path/to/frozen-data
```

Replace `/path/to/frozen-data` with the dataset directory for the selected task. Its relative
paths, file sizes, and SHA-256 values must match `tasks/$TASK/runtimes/open-lite-data.json`.
Repeat preparation for each task you intend to run, using the same Modal workspace for preparation
and execution. The publishers verify inputs before recording readiness.

The data publisher reads the explicit local `--source` and checks every file against the
frozen manifest before uploading it to your Modal workspace.

## Usage

### Run the reference solution

The `oracle` agent submits the supplied reference solution. Start with delivery and protocol checks,
then run formal scoring for a task with an accepted baseline:

```bash
# CPU delivery check: verification and scoring are disabled.
bash scripts/run/run_task.sh \
  --config configs/harbor-modal-cpu.yaml --path "tasks/$TASK" --agent oracle

# GPU smoke: verify the deployment and benchmark wiring.
bash scripts/run/run_task.sh \
  --config configs/harbor-modal-smoke.yaml --path "tasks/$TASK" --agent oracle

# Formal scoring: run the full workload and correctness gate.
bash scripts/run/run_task.sh \
  --config configs/harbor-modal.yaml --path "tasks/$TASK" --agent oracle
```

Smoke results are not accepted performance baselines or formal scores. Video smoke retains all
four cases and the original quality requirements.

### Evaluate a coding agent

Set `AGENT_NAME` to a supported Harbor agent and `AGENT_MODEL` to its model identifier, then run:

```bash
bash scripts/run/run_task.sh \
  --config configs/harbor-modal.yaml \
  --path "tasks/$TASK" \
  --agent "$AGENT_NAME" \
  --model "$AGENT_MODEL"
```

The launcher forwards Harbor's agent and model options. Use `harbor run --help` for supported CLI
options, or edit a copy of a run configuration for repeated experiments.

### Tolerate a broken-pipe agent exit

A Node-based agent CLI can fail its final stdout write once the log capture pipe is gone, so the
agent process exits non-zero after it has finished editing and submitting. Harbor records that as a
`NonZeroAgentExitCodeError`: the collect hook and the verifier still run, but a trial carrying an
exception is not counted as a pass, so a valid submission has to be regraded by hand.
`harbor_envs/agents.py` ships an OpenCode subclass that downgrades exactly that exit to a warning:

```bash
bash scripts/run/run_task.sh \
  --config configs/harbor-modal.yaml \
  --path "tasks/$TASK" \
  --agent harbor_envs.agents:ExitTolerantOpenCode \
  --model "$AGENT_MODEL"
```

The agent, its version, and its prompts are unchanged; only the handling of a non-zero exit code
differs. All three gates below must hold, otherwise the original failure is raised as before:

| Gate | Requirement |
| --- | --- |
| Exception type | A plain `NonZeroAgentExitCodeError`. Every cause Harbor recognizes (rate limit, usage limit, authentication, overload, truncated stream) raises a subclass and is never tolerated. |
| Failure text | Matches a broken-pipe signature (`EPIPE`, `ERR_STREAM_DESTROYED`, `SIGPIPE`, `broken pipe`) and no other recognized family (provider, resource, network, timeout). |
| Submission | The agent's `submit_oci.tar.gz` is present, non-empty, and gzip-framed in the submission directory, measured over the exec channel with a read-only probe. |

Every ruling is mirrored into the agent context metadata of `result.json` under
`agent_exit_tolerance` and written to `<trial>/agent/exit-tolerance.json`, including the matched
signatures and the size and SHA-256 of the measured layer; a reviewer can therefore always tell that
an exit was tolerated and which artifact justified it. The probe only separates "delivered, then
tripped over a closed pipe" from "never delivered". Authoritative validation of the submission stays
with the task's collect hook and the verifier, which are unaffected.

Agent options are passed with Harbor's `--ak KEY=VALUE`: `--ak tolerate_pipe_exit=false` keeps the
strict upstream behavior while still recording the ruling, and `--ak submission_dir=...` or
`--ak layer_artifact=...` follow a task that delivers its layer elsewhere.

#### Why the tolerance is opt-in

Tolerating an exit code changes which trials count as scored attempts, so making it implicit would
make new numbers incomparable with results produced under the strict upstream handling. The
tolerance therefore stays a per-run choice: every configuration in `configs/` keeps selecting the
`oracle` reference agent, and the strict agent is never substituted behind your back. To keep the
choice from being made by accident, the launcher prints a one-line reminder on standard error
whenever a run selects upstream OpenCode — by the `opencode` name, by its upstream import path, or
through a run configuration — and stays silent for every other agent, for the tolerant subclass,
and for an ACP registry shorthand, which runs a different agent implementation.

For repeated experiments, pin the agent in a copy of a run configuration instead of retyping the
import path:

```yaml
agents:
- import_path: harbor_envs.agents:ExitTolerantOpenCode
```

`--model` still overrides the model of the single configured agent, and `agents[].kwargs` accepts
the same options as `--ak`.

### Agent trajectory collection

While an agent runs, its native session logs are polled over the sandbox exec channel and archived
under `<trial>/agent/trajectory-raw/`, then projected into the canonical ATIF `trajectory.json`.
Each source is transferred in bounded chunks and resumes on a chunk boundary, so a log that grows
to tens of megabytes keeps syncing and a dropped chunk only costs one poll interval. Transport and
conversion problems are recorded per source in `trajectory-raw/manifest.json`
(`collection_errors`, `projection_issues`, `pending_sources`) and in the `collection_issues` field
of the projected trajectory; a source that never transfers cleanly leaves the trajectory marked
`collection_incomplete` instead of silently truncating it. Trajectory collection does not affect
task scoring, which is produced by the verifier from the submitted artifacts.

### Choose a run mode

| Configuration | Purpose |
| --- | --- |
| [harbor-modal-cpu.yaml](../configs/harbor-modal-cpu.yaml) | CPU agent delivery check without verification |
| [harbor-modal-smoke.yaml](../configs/harbor-modal-smoke.yaml) | Deployment and protocol smoke test |
| [harbor-modal-calibrate.yaml](../configs/harbor-modal-calibrate.yaml) | Full Oracle quality/performance calibration |
| [harbor-modal.yaml](../configs/harbor-modal.yaml) | Formal scoring against a registered baseline |

`--path` selects one task; omitting it selects all five configured tasks. Agent, Benchmark, and
Serve are separate allocations. Normal GPU configurations assign one H200 to each role, so a
single-task run is not a one-GPU total resource budget.

### Single-GPU local-mode

Add `--local-mode` to run with **one H200 total per job**. Agent editing and the trusted
Benchmark driver run in CPU-only Modal sandboxes; the isolated model service gets one H200.
All five tasks run serially. The name describes the single-GPU resource mode; execution still
uses Modal, so authentication and prepared model/data Volumes are required.

```bash
# Full evaluation, all five tasks, one H200 at a time.
python scripts/run/run_modal_lite.py --local-mode --mode score

# Select one task, or append --print-config for an offline resource check.
bash scripts/run/run_task.sh --local-mode \
  --config configs/harbor-modal.yaml --path "tasks/$TASK" --agent oracle
```

For saved configurations, set `runtime.evaluation_mode: local`. The mode overrides GPU
allocations to Agent=0, Benchmark=0, Serve=1 H200, retaining CPU and memory settings.
Concurrency above one and GPU overrides for Agent/Benchmark are rejected before dispatch.
Each submission still gets a fresh isolated service and an unpatched trusted Benchmark.
Agents can edit and submit on CPU; GPU development self-tests are unavailable in this mode.

Quality thresholds, model precision, full workloads, and scoring formulas are unchanged.
`--mode smoke` remains a smoke test; `--mode calibrate` runs full calibration. With the supplied
`reuse_resources` policy, existing denominators are reused and the CPU driver conditions are
recorded in `baseline-usage.json`; these are not newly measured local-mode baselines. Use
`baseline_policy: strict` to require an exact resource match. Separate concurrently launched
jobs have independent GPU budgets.

## Standalone Harbor Hub execution

The public Harbor Hub dataset (`rsibench-infra/rsibench-infra-lite`) bundles the frozen evaluation
data and standalone verifier scripts inside each task image so you can run without local asset
preparation:

```bash
harbor run -d rsibench-infra/rsibench-infra-lite --env modal --agent oracle
```

The published selection, how each number in the dataset is derived, and how a Hub package differs
from a source Modal run are documented in the
[Lite release guide](../datasets/rsibench-open-lite/README.md).

### Environment variables for standalone verifier runs

Pass verifier flags using Harbor's `--ve KEY=VALUE` option:

| Variable | Purpose |
| --- | --- |
| `RSIBENCH_SMOKE=1` | Fast smoke check (reduced prompt/question counts; video keeps all four cases) |
| `RSIBENCH_MODEL_CACHE_DIR` | Pre-populated local or mounted directory containing verified model weights |
| `RSIBENCH_OFFLINE=1` | Disallow Hugging Face network downloads; requires complete weights in `RSIBENCH_MODEL_CACHE_DIR` |
| `GRM_JUDGE_BASE_URL`, `GRM_JUDGE_API_KEY` | Optional OpenAI-compatible judge endpoint for standalone RewardKit GRM compliance checks (falls back to `OPENAI_BASE_URL` / `OPENAI_API_KEY`) |
| `GRM_DISABLED=1` | Explicitly skip standalone GRM compliance judging even if judge credentials exist in the environment |
| `REWARDKIT_JUDGE` | Optional model override for the standalone GRM judge |

### Prebuilt GHCR base images

Prebuilt base images with `git`, `sandbox_bootstrap.py`, `huggingface_hub`, and the isolated
`/opt/rsibench-grm` RewardKit virtualenv are published under
`ghcr.io/gensi-thuair/rsibench-infra-<task>:v1.0.0`. When building custom Harbor dataset bundles
from source, pass `--prebuilt-images-json <manifest.json>` to
`scripts/release/build_harbor_dataset.py` to layer thin task contexts directly onto those base
images. The manifest is a JSON object keyed by published task id, flat or nested under `images`,
whose value is either the reference itself or a mapping carrying it as `image_digest`:

```json
{"images": {"infer-llada2p1mini-16b": {"image_digest": "ghcr.io/gensi-thuair/rsibench-infra-llada2p1mini-16b:v1.0.0"}}}
```

A key that names no published task, an absent or empty reference, and a reference carrying
whitespace, quoting, or Dockerfile substitution are all rejected before the first package is
written: a silently dropped entry would publish a source-built package under the digest the release
notes promise for a prebuilt one.

## Execution without Modal

Every inference task, including the eight extended H20 tasks and the two multi-node ones, can also
be scored on your own GPUs. `scripts/release/build_standalone_bundle.py` materializes a
self-contained verifier bundle from `task.yaml`, which you then run inside the task's pinned image
on a Docker host, a Kubernetes Job, or a Slurm step:

```bash
python scripts/release/build_standalone_bundle.py "tasks/$TASK" \
  --data-source /path/to/frozen-data/$TASK --copy-data
```

[Run on your own GPUs](standalone.md) covers asset staging, submission generation, the per-node
multi-node contract, the full environment-variable reference, and troubleshooting.

