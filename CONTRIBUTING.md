# Contributing to RSIBench-Infra

Contributions that add tasks, improve verification reliability, or submit verified leaderboard runs are welcome.

## Local Validation Checklist

Before opening a pull request, run the offline verification suite from the repository root:

```bash
uv sync --frozen --extra modal
source .venv/bin/activate
python -m schemas.build --check tasks/*/
python -m pytest tests -q
python scripts/release/export_source.py
```

## Task Contract Rules

- Keep `task.yaml` and `schemas/templates/instruction.md.tmpl` authoritative. Do not hand-edit generated `task.toml`, `instruction.md`, or `tests/verifier-config.json` files.
- Pin upstream model revisions (40-character Git commits), container image digests (`@sha256:...`), and evaluation input SHA-256 manifests.
- Preserve model numerical precision, full evaluation workloads, and calibrated correctness thresholds. Smoke configurations (`RSIBENCH_SMOKE=1` or `harbor-modal-smoke.yaml`) are strictly for wiring checks and cannot be submitted as formal scores.
- Keep all new code, comments, error messages, and documentation in English and free of private paths, credentials, or internal endpoints.
- A task must stay scoreable without Modal. After changing a task contract, the standalone evaluator, or a trusted payload, rebuild the task bundle with `python scripts/release/build_standalone_bundle.py tasks/<task>` and keep [docs/standalone.md](docs/standalone.md) accurate.

## Submitting Leaderboard Results

Official leaderboard results and interactive trajectories are published at [rsibench-infra.github.io](https://rsibench-infra.github.io/). To submit a new model or agent evaluation on RSIBench-Infra (Lite):

1. Run all five tasks using the published Harbor Hub dataset (`harbor run -d rsibench-infra/rsibench-infra-lite --env modal --agent <agent> --model <model>`) or the source runner (`configs/harbor-modal.yaml`) with full workloads and correctness gates enabled.
2. Retain the complete Harbor job directory (`config.json`, `result.json`, per-trial `lock.json`, `verifier/reward.json`, `verifier/verifier-config.json`, `verifier/runtime.json`, `verifier/benchmark-summary.json`, `artifacts/submit_oci.tar.gz`, and ATIF agent trajectories).
3. Audit the recorded scores offline with `python scripts/analysis/audit_sol.py --result-dir <job directory>` and resolve every reported failure. Reviewers run the same checks; see [docs/sol-audit.md](docs/sol-audit.md).
4. Open a GitHub Issue on `GenSI-THUAIR/RSIBench-Infra` using the `[Leaderboard Submission]` prefix with the model/agent version, hardware SKU, per-task speedup and SOL scores, and a Harbor Hub job link or downloadable archive for verification.
