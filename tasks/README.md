# Task definitions

One directory per task, named after the task id. Each directory is a complete, self-describing
inference-optimization contract: which engine and model are served, which workload is measured,
which correctness gate must pass, and which calibrated throughput is the denominator. The task
tables in the [repository overview](../README.md#tasks-and-reference-results) list the published
engines, workloads, and baselines.

## Directory layout

| Entry | Owner | Contents |
| --- | --- | --- |
| `task.yaml` | authoritative | The whole contract: resources, mounts, timeouts, image and model pins, workload, gates, and the performance baseline |
| `task.toml` | generated | Harbor task metadata and resource allocations |
| `instruction.md` | generated | The agent-facing statement rendered from the shared instruction template |
| `tests/verifier-config.json` | generated | The trusted verifier contract handed to the benchmark role |
| `README.md` | authoritative | Per-task overview documenting contracts, pinned revisions, and runtime provisioning for training tasks |
| `tests/` | authoritative | Static per-task verification assets such as pinned FP8 module lists alongside generated verifier config |
| `environment/` | authoritative | `launch.sh`, the clean baseline service launch, plus any trusted environment payload the engine needs |
| `solution/` | authoritative | `solve.sh`, the Oracle reference solution that packs the submitted OCI layer |
| `runtimes/` | authoritative | Frozen model and data manifests, the optional in-image setup script, recorded baselines, and `baseline-history/` |
| `calibration/` | evidence | Measurement manifests that the baseline references by path and SHA-256 |
| `profile/` | evidence | Retained workload traces and profiling helpers used while calibrating |
| `prepare/` | tooling | Per-task preparation steps, such as the image install script under `prepare/images/` |

The three generated entries are ignored by Git and compiled by
[`schemas/`](../schemas/README.md). Run `python -m schemas.build tasks/*/` after changing a
`task.yaml` or the shared template, and never hand-edit a generated file. `calibration/`, `profile/`,
and `prepare/` exist only where a task needs them.

## Contract boundaries

- `task.name` is `rsibench/<directory name>`, and `environment.gpu_types` declares exactly
  `NVIDIA_H20`. A verifier environment that only orchestrates a remote service is CPU-only.
- Container images are pinned by digest on a public registry, model revisions are 40-character
  commits, and every asset manifest digest matches the `manifest_sha256` recorded in `task.yaml`.
- All mounts stay under `/mnt/rsibench`, so no task depends on a private storage location.
- The baseline denominator is positive, carries its unit and optimization direction, and must be
  `CALIBRATED` before a formal scoring run is allowed.
- `environment/launch.sh` and `solution/solve.sh` are tracked executable (mode 100755) with a bash
  shebang; `solve.sh` produces the `layer_artifact` named in the scoring contract. In-image setup
  scripts under `runtimes/` are invoked as `bash <script>`, so their executable bit carries no
  meaning.
- Model precision, workload identity, correctness thresholds, and the contamination canary are
  preserved across changes. A reduced workload is a wiring check, never a score.

## Changing or adding a task

```bash
python -m schemas.build tasks/<task>/          # compile the contract
python -m schemas.build --check tasks/*/       # confirm nothing is stale
python -m pytest tests -q
python scripts/release/check_repo_health.py --only tasks
python scripts/release/build_standalone_bundle.py tasks/<task>   # inference tasks only
```

Freeze model and data identities with the tools in [`scripts/`](../scripts/README.md) before
compiling, and register a denominator only from a verified full-workload Oracle run. New tasks start
from the [new task proposal form](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=new-task.yml);
see [CONTRIBUTING.md](../CONTRIBUTING.md) for the review rules and
[Run on your own GPUs](../docs/standalone.md) for scoring a task without Modal.
