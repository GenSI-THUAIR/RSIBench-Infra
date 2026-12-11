# Standalone verification on your own GPUs

This guide runs the RSIBench-Infra verifier outside Modal and Harbor Hub: on a single Docker host,
on Kubernetes, or on Slurm. It covers every published inference task, including the two multi-node
H20 ones, and keeps the scoring contract identical to a platform run — same pinned image, same
frozen manifests, same correctness gate, same baseline denominator. The H20 training tasks are out
of scope here: they declare no `platforms` section and are scored by `TrainVerifier` over a
training curve, so the bundle builder rejects them and refers you to `schemas/training_run.py`.

Use the standalone path when you want to reproduce a published result on your own cluster, develop
against a task without cloud credentials, or score hardware that the hosted runners do not offer.
For the hosted paths see [running.md](running.md); for result auditing see
[sol-audit.md](sol-audit.md).

| Path | Entry point | Needs Modal | Multi-node |
| --- | --- | --- | --- |
| Harbor Hub dataset | `harbor run -d rsibench-infra/rsibench-infra-lite` | yes | no |
| Source runner | `scripts/run/run_task.sh` | yes | yes |
| Standalone bundle | `scripts/release/build_standalone_bundle.py` + `test.sh` | no | yes (per-pod) |

## Task requirements

Serving topology comes from `task.yaml` and is compiled into `tests/verifier-config.json`. The
extended H20 tasks need the following GPUs; the five Lite tasks each run on a single GPU.

| Task | Nodes x GPUs | Engine | Correctness gate |
| --- | --- | --- | --- |
| `infer-pi0p5libero-3p3b` | 1 x 1 | SGLang | `action-reference` |
| `infer-qwen3ttsbase-1p7b` | 1 x 1 | vLLM-Omni | `tts-c1-wer` |
| `infer-minimaxh3-64b` | 1 x 2 | vLLM-Omni | `video-reference` |
| `infer-lingbotworld2p0-14b` | 1 x 8 | SGLang | `realtime-video-reference` |
| `infer-inkling-975b` | 1 x 8 | SGLang | `longbench-v2-openai-chat` |
| `infer-nemotron3ultra-550a55b` | 1 x 8 | TensorRT-LLM | `longbench-v2-openai-chat` |
| `infer-glm5p3-744b` | 2 x 8 | SGLang | `longbench-v2-openai-chat` |
| `infer-kimik3-2p8t` | 4 x 8 | SGLang | `longbench-v2-openai-chat` |

Every node of a task needs the pinned container image, the model weights (or network access to
download and verify them once), and writable space for logs and benchmark artifacts. Rank 0
additionally needs the frozen evaluation inputs.

## 1. Build a bundle

Run this once per task on any machine with the repository checked out; no GPU and no credentials
are required.

```bash
uv sync --frozen --extra modal
source .venv/bin/activate

TASK=infer-glm5p3-744b
python scripts/release/build_standalone_bundle.py "tasks/$TASK" \
  --output "build/standalone/$TASK" \
  --data-source /path/to/frozen-data/$TASK --copy-data
```

The bundle reproduces the `/tests` layout that the verifier expects: `run_eval.py`,
`prepare_assets.py`, `run_grm.py`, `sol_score.py`, `collect_oci_layer.py`, the trusted `payloads/`
evaluators, the compiled `verifier-config.json`, the frozen `model-manifest.json` /
`data-manifest.json`, `task-meta.json`, `container-prepare.sh`, `test.sh`, a task-specific
`README.md`, and `bundle-manifest.json` with the SHA-256 of every bundled file. Generated
`task.toml` and `instruction.md` are never read: the bundle is derived from `task.yaml` alone, and
a manifest whose digest drifts from the `manifest_sha256` pinned in `task.yaml` is rejected.

| Option | Purpose |
| --- | --- |
| `--output DIR` | Bundle destination (default `build/standalone/<task-id>`) |
| `--data-source DIR` | Frozen evaluation inputs for this task; pre-flighted against `data-manifest.json` |
| `--copy-data` | Copy the inputs into `<bundle>/data` instead of symlinking them |
| `--hardware H20\|H200` | SOL hardware key (default: the GPU type declared by the task) |
| `--baseline FILE` | Use the `performance_baseline` of a recorded calibration as the denominator |
| `--no-sol` | Omit `sol-reference.json` even when a preset matches |
| `--force` | Rebuild over a bundle previously produced by this tool in `--output` |

Every check runs before `--output` is touched: the task contract, the frozen manifests, the
`--baseline` payload, and the `--data-source` paths and sizes. A rejected build therefore writes
nothing, and a rejected `--force` rebuild leaves the bundle already in `--output` exactly as it was,
so a non-zero exit never leaves a half-written bundle that looks complete.

Keep the hardware, denominator, and SOL reference consistent:

- Every `task.yaml` declares `NVIDIA_H20`, so the default build uses the H20 preset and the H20
  denominator from `task.yaml`.
- To reproduce the published H200 Lite leaderboard numbers, pass both the hardware and the matching
  calibration, for example
  `--hardware H200 --baseline tasks/infer-qwen3p8-27b/runtimes/modal-baseline.json`. Mixing an H200
  preset with the H20 denominator is rejected rather than silently rescaled.
- The eight extended H20 tasks have no analytical SOL preset, so their bundles report `reward` and
  `performance_score` without `sol_score`.
- `infer-wan2p2ti2v-5b` carries a separately calibrated H200 video reference that binds its own
  reference dataset. A standalone bundle keeps the `task.yaml` reference protocol, so build that
  task for H20 and score H200 through the Modal path.

Share the printed `bundle_sha256` with a result: a reviewer can rebuild the bundle and recompute
`bundle-manifest.json` to confirm that the trusted evaluator was not modified.

## 2. Stage weights and evaluation inputs

Model weights are verified against the frozen manifest on every run. Either pre-stage them, or let
the first run download the pinned revision:

```bash
# Pre-stage once, outside the scored run (host side, needs network access).
python verify/standalone/prepare_assets.py \
  --model-manifest build/standalone/$TASK/model-manifest.json \
  --model-dir /path/to/weights/$TASK
```

Mount that directory at the model mount reported in the bundle `README.md`; read-only is fine once
the contents match the manifest. Otherwise set `RSIBENCH_MODEL_CACHE_DIR` to a writable cache so
the download and verification happen once and are reused by later runs. Set `RSIBENCH_OFFLINE=1` to
forbid downloads entirely and fail fast when the cache is incomplete. Tasks with extra pinned
models (for example the ASR model of `infer-qwen3ttsbase-1p7b`) list each additional mount in the
bundle `README.md`.

Evaluation inputs have three equivalent placements. All of them are SHA-256 verified before any
measurement starts:

1. `--copy-data` at build time, so `<bundle>/data` travels with the bundle.
2. A bind mount at `<bundle>/data` inside the container.
3. The files pre-staged directly at the task data mount (`/mnt/rsibench/rsibench` for every
   published task); the evaluator detects a matching mount and skips the linking step.

A symlinked `<bundle>/data` only works if the link target is visible inside the container at the
same path. Prefer `--copy-data` or option 3 for container runs.

The data mount must be **writable**: verified inputs are linked into it and a
`.rsibench-ready.json` receipt is written there.

Staging evaluation data by hand needs all three data arguments together
(`--data-manifest`, `--data-source`, `--data-mount`); a partial set is rejected instead of leaving
the mount empty and failing later inside the evaluation.

The printed receipt, which the scored run also writes to `inputs.json`, records how each asset was
obtained:

| Receipt `status` | Asset | Meaning |
| --- | --- | --- |
| `existing` | model | The mount already held weights matching the frozen manifest; nothing was fetched |
| `cached` | model | Verified weights came from `RSIBENCH_MODEL_CACHE_DIR` and were linked at the mount |
| `downloaded` | model | The pinned revision was fetched from Hugging Face, then SHA-256 verified |
| `ready` | data | The data mount already matched the frozen manifest |
| `linked` | data | Verified inputs were linked into the data mount |

A scored run that must not reach the network therefore shows `existing` or `cached`, never
`downloaded`.

## 3. Build a submission

The verifier scores an OCI filesystem layer plus its metadata, exactly like a platform run:

```bash
# Inside the task image, before touching the engine source:
bash /tests/container-prepare.sh     # installs git/curl + huggingface_hub, applies the task
                                     # runtime setup, and records the clean engine git tree in
                                     # /tmp/.harbor-git-baseline-tree

# ... edit the engine source, build submit_oci.tar.gz into /logs/submission ...

# Emit patch-metadata.json for the layer (use the task's service python):
python3 /tests/collect_oci_layer.py \
  <engine-repo> /logs/submission /tmp/.harbor-git-baseline-tree submit_oci.tar.gz
```

`tasks/<task>/solution/solve.sh` is the reference solution and produces a valid layer; use it to
smoke-test the pipeline before scoring an agent. `tasks/<task>/instruction.md` documents the layer
contract, including forbidden paths and the `launch.sh` requirement.

Mount the resulting directory at `/logs/submission` (read-only is fine). It must contain the task's
layer artifact and `patch-metadata.json`.

## 4. Run the verifier

### Single-node Docker

`test.sh` is the entry point; the bundle `README.md` prints a ready-to-run command for the task,
including every mount and the `PYTHONPATH` that tasks with a runtime setup script require.

```bash
docker run --rm --gpus all --shm-size 32g --network host \
  -v "$PWD/build/standalone/$TASK:/tests:ro" \
  -v /path/to/weights:/mnt/rsibench/<model-mount>:ro \
  -v /path/to/submission:/logs/submission:ro \
  -v /path/to/results:/logs/verifier \
  <pinned-image> \
  bash -lc 'bash /tests/container-prepare.sh && bash /tests/test.sh'
```

Add `--env RSIBENCH_SMOKE=1` for a fast wiring check. Smoke results are never valid formal scores.

`RSIBENCH_OUTPUT_DIR` may point anywhere writable, but `/logs/verifier` must stay writable too: the
service controller applies the submitted layer with `sudo python3 /logs/verifier/oci_layer.py`, so
the evaluator installs that trusted applier in both directories before starting the service. A
blocked install is reported as a deploy failure with the offending path, not as a crash.

### Multi-node contract

`infer-glm5p3-744b` and `infer-kimik3-2p8t` declare `serve_node_count > 1` with
`serve_launch_mode: per-pod`. Start the *same* `test.sh` command on every node and give each one a
distinct rank:

- Rank 0 applies the layer, starts its service, waits for health, runs the correctness gate and the
  fixed-window benchmark, and writes `reward.json`.
- Every other rank applies the same layer, starts its service, and holds until that service exits.
  It writes `serve-worker.json` instead of `reward.json`.
- `HARBOR_MASTER_ADDR` must resolve to the rank-0 node from every node, and
  `HARBOR_SERVICE_PORT` / `HARBOR_DIST_PORT` must be identical everywhere; the engine launch script
  derives its rendezvous address from them.
- A worker whose service dies before the task health window elapses reports `status: error` and
  exits non-zero. A worker whose service exits later reports `status: exited`: that is the normal
  teardown after rank 0 finishes, because the distributed group breaks when rank 0 stops.
- The hold budget is only an upper bound (health + gate + benchmark window plus margin). Shorten it
  with `--worker-wait-sec` when you want workers to release their GPUs earlier; a worker that hits
  the budget reports `status: timeout`.

Rank assignment and the head address can come from flags (`--serve-rank`, `--head-addr`, passed
through `test.sh`) or from the environment (`HARBOR_SERVE_RANK`, and `HARBOR_MASTER_ADDR` /
`MASTER_ADDR` / `RAY_IP`), which is what the scheduler examples below use.

### Kubernetes (Indexed Job)

An Indexed Job plus a headless Service gives every pod a stable rank and a resolvable head address.
`completions` and `parallelism` must equal the task's node count, and `nvidia.com/gpu` must equal
its GPUs per node.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: rsibench-serve
spec:
  clusterIP: None
  selector:
    job-name: rsibench-glm53
---
apiVersion: batch/v1
kind: Job
metadata:
  name: rsibench-glm53
spec:
  completionMode: Indexed
  completions: 2
  parallelism: 2
  backoffLimit: 0
  template:
    spec:
      subdomain: rsibench-serve
      restartPolicy: Never
      containers:
        - name: verifier
          image: <pinned-image>
          command: ["bash", "-lc"]
          args:
            - |
              set -euo pipefail
              export HARBOR_SERVE_RANK="${JOB_COMPLETION_INDEX}"
              export HARBOR_MASTER_ADDR="rsibench-glm53-0.rsibench-serve"
              export RSIBENCH_OUTPUT_DIR="/logs/verifier/rank-${HARBOR_SERVE_RANK}"
              bash /tests/container-prepare.sh
              bash /tests/test.sh
          env:
            - name: HARBOR_SERVICE_PORT
              value: "8000"
            - name: HARBOR_DIST_PORT
              value: "29500"
          resources:
            limits:
              nvidia.com/gpu: 8
          volumeMounts:
            - { name: bundle, mountPath: /tests, readOnly: true }
            - { name: weights, mountPath: /mnt/rsibench/glm53_fp8, readOnly: true }
            - { name: submission, mountPath: /logs/submission, readOnly: true }
            - { name: results, mountPath: /logs/verifier }
            - { name: shm, mountPath: /dev/shm }
      volumes:
        - name: shm
          emptyDir: { medium: Memory, sizeLimit: 32Gi }
        # Point the remaining volumes at your own storage: the bundle, the verified weights,
        # the submission directory, and a writable results directory.
```

`JOB_COMPLETION_INDEX` is injected by Kubernetes, so pod `-0` becomes rank 0 and writes
`reward.json`. Collect the per-rank output directories after the job completes. If your cluster
blocks pod-to-pod DNS, set `HARBOR_MASTER_ADDR` to the rank-0 pod IP instead and keep
`hostNetwork` consistent across the pods of one job.

### Slurm

```bash
#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
set -euo pipefail

export HARBOR_MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export HARBOR_SERVICE_PORT=8000
export HARBOR_DIST_PORT=29500

srun --kill-on-bad-exit=1 bash -lc '
  export HARBOR_SERVE_RANK="$SLURM_NODEID"
  export RSIBENCH_OUTPUT_DIR="/path/to/results/rank-$SLURM_NODEID"
  mkdir -p "$RSIBENCH_OUTPUT_DIR"
  bash /tests/container-prepare.sh
  bash /tests/test.sh
'
```

Run the same body inside the pinned image with your site's container runtime (for example
`srun ... apptainer exec --nv ...` or an enroot/pyxis `--container-image` flag). The bundle,
weights, submission, and results directories must be bound into every container. Keep
`--kill-on-bad-exit=1` so a failed worker tears the step down instead of leaving GPUs held.

## Environment variables

| Variable | Scope | Purpose |
| --- | --- | --- |
| `RSIBENCH_SMOKE=1` | run | Reduced smoke workload for wiring checks; never a formal score |
| `RSIBENCH_MODEL_CACHE_DIR` | assets | Writable cache of verified weights reused across runs |
| `RSIBENCH_OFFLINE=1` | assets | Forbid downloads; require complete cached weights |
| `RSIBENCH_HF_WORKERS` | assets | Download concurrency (default 8) |
| `RSIBENCH_VERIFY_WORKERS` | assets | SHA-256 verification concurrency, clamped to `[1, file count]` (default 8) |
| `RSIBENCH_PYTHON` | `test.sh` | Interpreter used to launch `run_eval.py` (default `python3`) |
| `RSIBENCH_SUBMISSION_DIR` | `test.sh` | Submission directory (default `/logs/submission`) |
| `RSIBENCH_OUTPUT_DIR` | `test.sh` | Result directory (default `/logs/verifier`) |
| `RSIBENCH_GRM_VENV=1` | prepare | Also create the isolated RewardKit venv in `container-prepare.sh` |
| `HARBOR_SERVE_RANK` | multi-node | This node's rank; rank 0 scores the submission |
| `HARBOR_MASTER_ADDR` | multi-node | Address of rank 0 (`MASTER_ADDR` and `RAY_IP` are fallbacks) |
| `HARBOR_SERVICE_PORT` | serving | Service port of the engine under test (default 8000) |
| `HARBOR_SERVICE_HOST` | serving | Service bind host passed to the engine launch script (default `127.0.0.1`) |
| `HARBOR_DIST_PORT` | serving | Distributed rendezvous port (default 29500) |
| `HARBOR_DP_RPC_PORT` | serving | Data-parallel RPC port (default 29501) |
| `PYTHONPATH` | serving | Must include the engine repository for tasks with a runtime setup script |
| `GRM_JUDGE_BASE_URL`, `GRM_JUDGE_API_KEY` | grading | Optional OpenAI-compatible compliance judge (`OPENAI_*` are fallbacks) |
| `REWARDKIT_JUDGE` | grading | Optional judge model override |
| `GRM_DISABLED=1` | grading | Skip compliance judging even when credentials exist |

Compliance judging additionally requires the isolated `/opt/rsibench-grm` virtualenv; without it
the run records `grm_status: unavailable` and still produces performance and correctness results.

Judging is best effort and bounded to 600 seconds. `eval-summary.json` records which of the six
outcomes applied, and every outcome except `evaluated` leaves the measured reward as it was:

| `grm_status` | Meaning |
| --- | --- |
| `evaluated` | The judge returned `grm_*` rewards; a failed veto criterion gates the reward |
| `disabled` | `GRM_DISABLED` is set to `1`, `true`, or `yes` |
| `unconfigured` | No judge endpoint or no key was exported |
| `unavailable` | The judge venv or `run_grm.py` is missing from the bundle |
| `error` | The judge ran but could not produce a usable verdict; the reason is in the `grm_error` reward key |
| `skipped_smoke` | The run was a smoke check, which is never judged and never a formal score |

## Results

Rank 0 writes to the output directory:

| File | Contents |
| --- | --- |
| `reward.json` | Numeric scores only: `reward`, `deploy_success`, `performance_score`, `gate_accuracy`, `output_throughput`, latency percentiles, and `sol_score` when a SOL reference is bundled |
| `eval-summary.json` | The same rewards plus mode, `grm_status`, asset receipts, and the benchmark summary |
| `benchmark-summary.json` | Raw gate and performance measurements from the trusted benchmark driver |
| `gate-result.json` | The gate document the driver published, which the audit reconciles against the scored accuracy |
| `verifier-config.json` | The scoring contract actually applied, including smoke overrides |
| `inputs.json` | Model and data verification receipts |
| `rank-0.log`, `rank-0.rc`, `oci-layer-rank-0.json`, `clean-benchmark.log` | Service and submission diagnostics |
| `serve-worker.json` | Written by non-head ranks instead of `reward.json` |

`performance_score` is `output_throughput / performance_baseline.output_throughput`, and `reward`
is that score gated on correctness and compliance. A failed deployment writes
`deploy_success: 0` with the error in `eval-summary.json`. Audit any recorded result offline with
`python scripts/analysis/audit_sol.py`; see [sol-audit.md](sol-audit.md) for the per-task
denominators and the review checklist.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| `manifest SHA-256 differs from task.yaml` | The bundle build read an edited manifest. Rebuild from a clean checkout. |
| `Staged evaluation data ... does not match the frozen manifest` | `--data-source` points at the wrong task directory or an incomplete copy; the build pre-flights paths and sizes. |
| `is not empty; pass --force to rebuild it` | The output directory already holds a bundle. Re-run with `--force`, or choose another `--output`. |
| `the H200 SOL reference does not match the selected baseline` | Pass the matching `--baseline` calibration, or `--no-sol`. |
| `declares no performance_baseline object` | `--baseline` must name a calibration in the `runtimes/*.json` shape, whose `performance_baseline` carries `unit` and a positive `output_throughput`. |
| `Missing submission artifacts in /logs/submission` | The layer or `patch-metadata.json` is absent. Regenerate the metadata with `collect_oci_layer.py` against the baseline tree recorded by `container-prepare.sh`. |
| `Cannot install the trusted layer applier at ...` | `/logs/verifier` (or the custom output directory) is read-only or owned by another user. Mount it writable for the container user; the layer applier must exist at `/logs/verifier/oci_layer.py` even when results go elsewhere. |
| `Patched <service> service exited during startup` | Read `rank-0.log` in the output directory: the submitted layer failed to serve. Reproduce with the reference solution to separate a task issue from a submission issue. |
| Health probe times out at `health_timeout_sec` | Weights still downloading, a wrong `HARBOR_SERVICE_PORT`, or a proxy intercepting loopback. The evaluator disables proxies for its own probes; make sure the engine binds the expected port. |
| Multi-node run never becomes healthy | `HARBOR_MASTER_ADDR` is not reachable from the workers, or the ranks disagree about `HARBOR_DIST_PORT`. Check the per-rank `rank-<n>.log` files. |
| `Rank N is invalid: this task serves on a single node` | A non-zero rank reached a single-node task; only multi-node tasks accept worker ranks. |
| `serve-worker.json` shows `status: timeout` | The worker released its service after the hold budget while rank 0 was still running. Inspect the rank-0 output, or raise `--worker-wait-sec`. |
| `data-source: missing file ...` at run time | The evaluation inputs are not at `<bundle>/data` nor at the task data mount inside the container. See step 2. |
| `grm_status: unavailable` | The `/opt/rsibench-grm` venv is missing. Re-run `container-prepare.sh` with `RSIBENCH_GRM_VENV=1`. |
| `grm_status: error` | The judge ran but returned no verdict. Read `grm_error` in `eval-summary.json`: an unreachable endpoint, a rejected key, or an exceeded 600-second budget. Performance and correctness results from the same run stay valid; re-judge the recorded submission later instead of re-measuring it. |
