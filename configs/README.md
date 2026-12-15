# Harbor run configurations

A run configuration selects *how* a task is executed: the task list, the execution environment, the
verifier module, and the verifier mode. It never defines *what* is measured — resources, timeouts,
mounts, workloads, correctness gates, and the baseline denominator all live in
`tasks/<task>/task.yaml` and are merged in at launch time by `schemas/run_config.py`.

```bash
bash scripts/run/run_task.sh --config configs/harbor-modal-smoke.yaml \
  --path tasks/infer-qwen3p8-27b --print-config
```

| Configuration | Verifier mode | Intended use |
| --- | --- | --- |
| `harbor-modal.yaml` | `score` | Formal scoring against the registered baseline |
| `harbor-modal-smoke.yaml` | `smoke` | Deployment and protocol wiring check with reduced gate sampling |
| `harbor-modal-calibrate.yaml` | `calibrate` | Full Oracle run that records a verified performance baseline |
| `harbor-modal-cpu.yaml` | disabled | CPU-only check of agent layer delivery, with verification switched off |

`--path` selects a single task; omitting it runs every task listed in the configuration. See
[Choose a run mode](../docs/running.md#choose-a-run-mode) for the operator procedure and
[Evaluation](../docs/evaluation.md) for what each mode is allowed to report.

## Agent selection

Every configuration here selects the `oracle` reference agent, which applies the task's own
reference solution. A coding agent is selected per run with `--agent` and `--model`, so no
configuration silently decides which agent — or which exit-code handling — a scored run uses. For
OpenCode, `--agent harbor_envs.agents:ExitTolerantOpenCode` adds broken-pipe exit tolerance, and
the launcher reminds you when a run selects the strict upstream agent instead; see
[Why the tolerance is opt-in](../docs/running.md#why-the-tolerance-is-opt-in). Pinning a coding
agent in a configuration is supported through `agents[].import_path`, but keep such a copy out of
the calibration path: `scripts/calibration/record_harbor_baseline.py` records a baseline only from
an unmodified `oracle` run.

## Environment selection

Every configuration here names this repository's Modal adapter,
`harbor_envs.modal:ModalEnvironment`, which adds the isolated model service, the read-only model and
data Volumes, and the service network convention to the upstream provider; see
[Modal environment](../harbor_envs/README.md). A run may also select it on the command line, and
`scripts/run/run_task_model.py` forwards `--env modal` as that import path rather than as the bare
environment type: the Harbor CLI applies `--env` after every configuration file, and a bare type
clears `import_path`, so an unrewritten run would silently fall back to the upstream provider after
the derived configuration had already been written — without the mounts and the published service
port a scored run depends on. Any other selection is forwarded untouched: an import path you name
yourself stays your choice and only picks up the service network convention when it is a Modal
backend, and a non-Modal environment such as `--env docker` derives nothing at all.

## Contract boundaries

- Resources inherit from `task.yaml`. A configuration may override only `nodes`, `gpus`,
  `gpu_types`, `cpus`, `memory_mb`, and `storage_mb` per role (`agent`, `benchmark`, `serve`);
  unknown resource fields are rejected at compile time.
- `baseline_policy: reuse_resources` allows reusing a calibrated baseline when only CPU and memory
  allocations differ. The default, `strict`, requires identical baseline conditions.
- `jobs_dir` stays a relative path, so job output never escapes the checkout.
- `score` mode refuses to run without a `CALIBRATED` baseline and a frozen SOL reference. Smoke and
  calibration runs do not emit formal score pairs and cannot be submitted to the leaderboard.
- Every configuration here targets the five single-GPU Lite tasks on H200. The extended H20 tasks
  are scored through the standalone bundle path instead; see
  [Run on your own GPUs](../docs/standalone.md).

`scripts/release/check_repo_health.py --only configs` verifies that each configuration points at
tracked task directories, importable environment and verifier modules, and a relative jobs
directory. `tests/test_run_config_reads.py` reads the same files in the other direction - every key
one declares, back against the modules that compile it, the Harbor job model it is validated
against, and the keywords the class each import path names accepts - so a key that no longer
reaches a run is reported here rather than accepted in silence by one.
