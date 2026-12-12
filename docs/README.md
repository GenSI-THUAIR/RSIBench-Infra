# Documentation

These guides cover running RSIBench-Infra, reading a score, auditing a recorded result, and
changing the repository. Use the route table to find the path that matches the hardware you have,
the walkthrough to take one evaluation from an empty checkout to a leaderboard submission, and the
guide index to jump straight to the page that owns a question.

No document here is a contract. `tasks/<task>/task.yaml` and
`schemas/templates/instruction.md.tmpl` are authoritative and the compiled task artifacts are
generated from them; these guides describe that contract and are corrected when it changes.

## Pick a route

| Route | Tasks | Hardware | Needs a Modal workspace | Guide |
| --- | --- | --- | --- | --- |
| Harbor Hub dataset | The five Lite tasks | Hosted H200 | Yes | [Standalone Harbor Hub execution](running.md#standalone-harbor-hub-execution) and the [Lite release guide](../datasets/rsibench-open-lite/README.md) |
| Source runner | The five Lite tasks | Hosted H200 | Yes | [Running the benchmark](running.md) |
| Standalone bundle | Every inference task, including the multi-node ones | Your own GPUs | No | [Run on your own GPUs](standalone.md) |
| Training compilation | The two training tasks | Your own H20 cluster | No | [Train on your own H20 cluster](training.md) |

The Hub route needs no local asset preparation: the frozen evaluation inputs and the verifier ship
inside each task image, and model weights are downloaded and verified on first use. The source
runner reads the task contract of this checkout, so it is the route for developing or changing a
task. The standalone route is the only one that scores the eight extended H20 inference tasks, and
the first three routes are the only ones that score an inference task at all.

The last row shares nothing with the others. Its tasks declare no `platforms` section, so
`scripts/release/build_standalone_bundle.py` rejects them, and the Modal lite provider does not
implement H20 training environments. They are compiled by `schemas/training_run.py` from a
`runtime.training` run configuration and scored by `TrainVerifier` on an H20-capable cluster
provider that supplies the image and asset mounts. See
[Train on your own H20 cluster](training.md) for the operator procedure, the training section of
the [root README](../README.md#training-optimization-tasks-nvidia-h20), the
[task guide](../tasks/README.md), and each `tasks/train-*/README.md`.

## Walk one evaluation end to end

| Stage | Entry point | Owned by |
| --- | --- | --- |
| 1. Install the toolchain | `uv sync --frozen --extra modal` | [Install](running.md#1-install) |
| 2. Configure agent and judge credentials | `modal setup` | [Configure authentication](running.md#2-configure-authentication) |
| 3. Read the compiled task offline | `scripts/run/run_task.sh` with `--print-config` | [Inspect a task offline](running.md#3-inspect-a-task-offline) |
| 4. Stage model weights and evaluation inputs | `scripts/prepare/prepare_modal_model.py`, `scripts/prepare/prepare_modal_data.py` | [Prepare model and evaluation inputs](running.md#4-prepare-model-and-evaluation-inputs) |
| 5. Check the wiring before a scored run | `configs/harbor-modal-smoke.yaml` with the `oracle` agent | [Run the reference solution](running.md#run-the-reference-solution) |
| 6. Score an agent on the full workload | `configs/harbor-modal.yaml` with `--agent` and `--model` | [Evaluate a coding agent](running.md#evaluate-a-coding-agent) |
| 7. Read what the verifier recorded | `reward.json` in the trial's verifier directory | [Outputs](evaluation.md#outputs) |
| 8. Recompute the score from the recorded evidence | `scripts/analysis/audit_sol.py` | [Auditing speedup and SOL scores](sol-audit.md) |
| 9. Aggregate the seeds of one submission | `scripts/analysis/summarize_results.py` | [Summarizing several runs](sol-audit.md#summarizing-several-runs) |
| 10. Submit the result | The leaderboard submission form | [Submitting leaderboard results](../CONTRIBUTING.md#submitting-leaderboard-results) |

Stages 1 to 4 are done once per workspace and task; stages 5 to 9 repeat for every evaluation. A
smoke or calibration receipt is never a formal score, so stage 5 can never stand in for stage 6.

On the standalone route, stages 3 to 6 become [Build a bundle](standalone.md#1-build-a-bundle),
[Stage weights and evaluation inputs](standalone.md#2-stage-weights-and-evaluation-inputs),
[Build a submission](standalone.md#3-build-a-submission) and
[Run the verifier](standalone.md#4-run-the-verifier). Stages 7 to 10 are unchanged: a standalone run
writes the same `reward.json`, and `scripts/analysis/audit_sol.py` accepts its output directory.

On the training route, stages 3 to 6 become
[Implement a cluster environment provider](training.md#1-implement-a-cluster-environment-provider),
[Write the run configuration](training.md#2-write-the-run-configuration),
[Compile the run offline](training.md#3-compile-the-run-offline) and
[Launch the scored run](training.md#4-launch-the-scored-run): asset preparation moves into the
cluster provider, which supplies the image and the mounts the contract pins. Stages 7 to 10 again
stay as they are, and the training reward keys are listed in
[Read what the verifier recorded](training.md#5-read-what-the-verifier-recorded).

Changing the repository instead of scoring a model? Run the
[local validation checklist](../CONTRIBUTING.md#local-validation-checklist), read the
[directory guide](development.md#directory-guides) of what you are about to touch, and keep the
[repository health check](development.md#repository-health-check) passing.

## Guide index

| Guide | Answers |
| --- | --- |
| [running.md](running.md) | How to install, authenticate, prepare assets, pick a run mode, and launch a hosted evaluation, including single-GPU local mode and the Hub path |
| [standalone.md](standalone.md) | How to score any inference task on your own Docker host, Kubernetes cluster, or Slurm partition, including the per-node multi-node contract |
| [training.md](training.md) | How to score a training task on your own H20 cluster: the environment provider contract, the `runtime.training` run configuration, what compilation checks and records, and the reward keys and artifacts a graded run leaves behind |
| [evaluation.md](evaluation.md) | What the verifier produces, how `performance_score`, `reward`, and `sol_score` are defined, how a baseline is measured and registered, and which message each stage of an inference run raises when it refuses to score |
| [sol.md](sol.md) | What an analytical SOL reference is, how it is computed, and what it does not claim |
| [sol-audit.md](sol-audit.md) | How to recompute a recorded score offline, every check the auditor runs, the per-task units and thresholds, and how a submission is reviewed |
| [development.md](development.md) | The offline validation commands, the directory guides, the repository health check groups, source export, and standalone bundle builds |
| [evidence/sol/README.md](evidence/sol/README.md) | The published SOL inputs and receipts, which tool reads each file, and what binds them to the scorer |

## Where to look when something fails

| Symptom | Start here |
| --- | --- |
| A run is rejected before dispatch, or the resolved configuration is not what you expected | [Choose a run mode](running.md#choose-a-run-mode), [configs/README.md](../configs/README.md) |
| Asset preparation refuses a file or reports a manifest mismatch | [Prepare model and evaluation inputs](running.md#4-prepare-model-and-evaluation-inputs) |
| `reward` is zero while `performance_score` is positive | [Outputs](evaluation.md#outputs) |
| `sol_score` is `null`, or the auditor reports it as unavailable | [Outputs](evaluation.md#outputs), [Hardware, denominators, and SOL references](sol-audit.md#hardware-denominators-and-sol-references) |
| The audit disagrees with the score the run published | [Checks](sol-audit.md#checks) |
| A standalone pod never becomes healthy, or a worker exits before rank 0 | [Troubleshooting](standalone.md#troubleshooting) |
| A hosted inference trial fails with a message you cannot place in a run stage | [Troubleshooting](evaluation.md#troubleshooting) |
| The failure text names the Serve controller or the clean benchmark driver | [Inside the Serve or Benchmark job](evaluation.md#inside-the-serve-or-benchmark-job) |
| A training run is refused before a snapshot exists, or its gate verdict cannot be scored | [Troubleshooting](training.md#troubleshooting), [Training gate verdicts](../verify/README.md#training-gate-verdicts) |
| A training gate reports `performance_contract_failures` and nothing was raised | [Performance contract failures](training.md#performance-contract-failures) |
| An agent exit code or a trajectory transfer voided an otherwise complete trial | [Tolerate a broken-pipe agent exit](running.md#tolerate-a-broken-pipe-agent-exit), [Agent trajectory collection](running.md#agent-trajectory-collection) |
| A trial ends with no `reward.json`, or a verifier phase reports `TIMED_OUT` | [Verifier phases and infrastructure receipts](../verify/README.md#verifier-phases-and-infrastructure-receipts), [Phases of a scored run](evaluation.md#phases-of-a-scored-run) |
| A documentation link or a task contract rotted after a rename | [Repository health check](development.md#repository-health-check) |

## Contract boundaries

- These documents describe the task contracts; they never redefine them. A statement here that
  disagrees with `task.yaml`, the instruction template, or the verifier is a documentation defect.
- Model precision, full workloads, calibrated correctness thresholds, and baseline denominators are
  identical on all three routes. A guide that proposes relaxing one of them is wrong.
- Smoke and calibration runs are wiring and baseline tooling. Neither produces a formal score pair
  on any route.
- Every relative link, heading anchor, and quoted repository path in this directory is verified
  offline by `scripts/release/check_repo_health.py`, and the navigation page itself is pinned by
  `tests/test_directory_readmes.py`.
- Keep these pages free of credentials, private paths, internal endpoints, and dated internal
  experiment narratives; `scripts/release/export_source.py` rejects them.
