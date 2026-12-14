# Operator and maintainer tools

Every script here is a command-line entry point, run from the repository root with the project
virtual environment active. Scripts read task contracts and recorded results; they are not imported
by the benchmark runtime, and none of them may rewrite a `task.yaml`, a recorded result, or a
generated task artifact.

## `run/` — launch an evaluation

| Script | Purpose |
| --- | --- |
| `scripts/run/run_task.sh` | Thin wrapper that compiles the task snapshot and launches one native Harbor Modal run |
| `scripts/run/run_task_model.py` | Derives the runtime Harbor job configuration, injects network settings, and reuses Harbor CLI parsing |
| `scripts/run/run_modal_lite.py` | Runs the five Lite tasks in one job, selecting a smoke, score, calibrate, or CPU mode |

Add `--print-config` to inspect the resolved configuration without starting cloud resources.

## `prepare/` — freeze and publish evaluation inputs

| Script | Purpose |
| --- | --- |
| `scripts/prepare/freeze_hf_manifest.py` | Pins a public model repository to one commit and records per-file digests without downloading weights |
| `scripts/prepare/prepare_modal_model.py` | Downloads the pinned revision inside a CPU sandbox, verifies digests, and marks the Volume ready |
| `scripts/prepare/prepare_modal_data.py` | Uploads frozen evaluation data to a Volume with SHA-256 verification before readiness |
| `scripts/prepare/build_longbench_gate_data.py` | Rebuilds the context-tiered accuracy-gate subsets from official LongBench v2 data |

Model weights and the complete evaluation data bundle are supplied by the operator; the repository
ships only manifests and small fixtures.

## `calibration/` — register a baseline

| Script | Purpose |
| --- | --- |
| `scripts/calibration/record_harbor_baseline.py` | Validates a completed Oracle calibration job and writes the per-task baseline, rejecting smoke or failed runs |
| `scripts/calibration/train_record_curve.py` | Records frozen inputs and independent reference curves for `train-curve/1` training tasks |
| `scripts/calibration/admit_sft_curve.py` | Validates reference replay and positive/negative control receipts to admit a `train-curve/1` policy |
| `scripts/calibration/compare_sft_precision.py` | Compares BF16 and FP8 SFT curve trajectories and throughput summaries offline |

## `analysis/` — recompute scores offline

| Script | Purpose |
| --- | --- |
| `scripts/analysis/audit_sol.py` | Recomputes speedup, reward, and SOL for a measured throughput or a recorded result directory, and audits the gates behind it |
| `scripts/analysis/summarize_results.py` | Audits several runs of the same configuration and aggregates them per task into the mean, deviation, pass rate, and mean `sol_score` a submission reports |
| `scripts/analysis/reprice_lite_sol.py` | Reprices retained numerical Lite workloads on different hardware with an external analytical build |
| `scripts/analysis/reprice_llada_routing_sol.py` | Reprices the audited single-round LLaDA work with native expert counts, without an external simulator |

See [Audit results](../docs/sol-audit.md) for the submission review procedure and
[SOL references](../docs/sol.md) for the analytical method and its limits.

## `release/` — publish and audit a checkout

| Script | Purpose |
| --- | --- |
| `scripts/release/export_source.py` | Scans tracked files for credentials, private paths, and symlinks, and optionally exports a byte-reproducible source archive and prints its size and SHA-256 |
| `scripts/release/check_repo_health.py` | Offline audit, one group per `--only`: documentation `links` and quoted repository `paths`, the `modules` a page names by file name, the `records`, `fields`, and `constants` it quotes, the `callables` its own modules still name, the public `tasks` contracts, the Harbor run `configs`, the `workflows` the CI gate and the contributor checklist share, the contamination `canary`, and the English-only `language` rule |
| `scripts/release/build_standalone_bundle.py` | Assembles the verifier `/tests` layout of one task so it can be scored outside Modal |
| `scripts/release/build_harbor_dataset.py` | Builds the self-contained Harbor Hub dataset directory for the Lite task set ([release guide](../datasets/rsibench-open-lite/README.md)) |

## Contract boundaries

- Analysis and release scripts are strictly offline: they read local files and the Git index, and
  they allocate no cloud resources.
- Preparation scripts touch the network and Modal Volumes but never request a GPU, and they refuse
  inputs that do not match the frozen manifest layout and digests.
- Baseline registration is the only path that may change a denominator, and only from a verified
  full-workload Oracle run.
- Nothing here edits `task.yaml`, `task.toml`, `instruction.md`, or `tests/verifier-config.json`;
  task compilation belongs to [`schemas/`](../schemas/README.md).
