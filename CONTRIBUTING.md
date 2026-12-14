# Contributing to RSIBench-Infra

Contributions that add tasks, improve verification reliability, or submit verified leaderboard runs are welcome.

## Where to Start

| Intent | Entry point |
| --- | --- |
| Report a defect in the harness, verifier, scripts, or docs | [Bug report form](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=bug-report.yml) |
| Propose a new inference-optimization task | [New task proposal form](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=new-task.yml) |
| Submit an evaluation for the leaderboard | [Leaderboard submission form](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=leaderboard-submission.yml) |
| Report a sandbox escape, verifier trust issue, or leaked credential | [Private vulnerability report](https://github.com/GenSI-THUAIR/RSIBench-Infra/security/advisories/new), see [SECURITY.md](SECURITY.md) |
| Run one evaluation end to end, from installing to submitting | [Documentation index](docs/README.md) |
| Learn what a directory owns before changing it | [Directory guides](docs/development.md#directory-guides) |
| Open a pull request | Run the checklist below; the [pull request template](.github/PULL_REQUEST_TEMPLATE.md) is applied automatically |

## Local Validation Checklist

Before opening a pull request, run the offline verification suite from the repository root:

```bash
uv sync --frozen --extra modal
source .venv/bin/activate
python -m schemas.build tasks/*/
python -m schemas.build --check tasks/*/
python -m pytest tests -q
python scripts/release/export_source.py
python scripts/release/check_repo_health.py
```

`task.toml`, `instruction.md`, and `tests/verifier-config.json` are compiled from `task.yaml` and
stay untracked, so the first command is what a fresh clone needs before anything can compare them:
`--check` and the health check both report every compiled artifact as missing until it has run. The
[CI workflow](.github/workflows/ci.yml) runs this same list on every pull request, and the
`workflows` group of the health check reports a gate and a checklist that stop agreeing.

[tests/README.md](tests/README.md) maps the suite to its areas and explains how to run one module or
one topic, which fixtures are committed, and which cases skip when an optional dependency is absent.

The health check is the fastest way to catch documentation and contract rot, and `--only <group>`
runs one of its groups at a time: `links` and `paths` resolve every relative documentation link,
anchor, and quoted repository path; `modules`, `records`, `fields`, and `constants` hold every
module a page names by file name alone, every versioned record or protocol name, every contract
field path, and every module constant to the module that still carries, declares, reads, or binds
it; `callables` holds every function and method this repository's own modules define to a reference
the checkout still makes; `tasks` re-reads each task contract for pinned digests, public mount
prefixes, and a positive baseline denominator; `configs` resolves every Harbor run configuration;
`workflows` holds the checks a workflow runs to the checklist above and back; `canary` keeps the
contamination marker in the documents and in every compiled instruction; and `language` holds every
tracked file to the English-only rule below. See
[docs/development.md](docs/development.md#repository-health-check) for what each group reads.

## Task Contract Rules

- Keep `task.yaml` and `schemas/templates/instruction.md.tmpl` authoritative. Do not hand-edit generated `task.toml`, `instruction.md`, or `tests/verifier-config.json` files.
- Pin upstream model revisions (40-character Git commits), container image digests (`@sha256:...`), and evaluation input SHA-256 manifests.
- Preserve model numerical precision, full evaluation workloads, and calibrated correctness thresholds. Smoke configurations (`RSIBENCH_SMOKE=1` or `harbor-modal-smoke.yaml`) are strictly for wiring checks and cannot be submitted as formal scores.
- Keep all new code, comments, error messages, and documentation in English and free of private paths, credentials, or internal endpoints. The `language` group of the health check enforces this; a line that must keep a non-English literal, such as a frozen protocol string, carries an inline `non-english-ok: <reason>` comment.
- An inference task must stay scoreable without Modal. After changing a task contract, the standalone evaluator, or a trusted payload, rebuild the task bundle with `python scripts/release/build_standalone_bundle.py tasks/<task>` and keep [docs/standalone.md](docs/standalone.md) accurate. Training tasks declare no `platforms` section and are not bundled; validate them with `python -m schemas.build tasks/<task>/` and the repository health check.

## Submitting Leaderboard Results

Official leaderboard results and interactive trajectories are published at [rsibench-infra.github.io](https://rsibench-infra.github.io/). To submit a new model or agent evaluation on RSIBench-Infra (Lite):

1. Run all five tasks using the published Harbor Hub dataset (`harbor run -d rsibench-infra/rsibench-infra-lite --env modal --agent <agent> --model <model>`) or the source runner (`configs/harbor-modal.yaml`) with full workloads and correctness gates enabled.
2. Retain the complete Harbor job directory (`config.json`, `result.json`, per-trial `lock.json`, `verifier/reward.json`, `verifier/verifier-config.json`, `verifier/runtime.json`, `verifier/benchmark-summary.json`, `verifier/gate-result.json`, `artifacts/submit_oci.tar.gz`, and ATIF agent trajectories).
3. Audit the recorded scores offline with `python scripts/analysis/audit_sol.py --result-dir <job directory>` and resolve every reported failure. Reviewers run the same checks; see [docs/sol-audit.md](docs/sol-audit.md). For a submission of several seeds, `python scripts/analysis/summarize_results.py <job directory>...` audits every trial and reports the per-task mean, deviation, and pass rate as the table the form asks for.
4. Open a GitHub Issue on `GenSI-THUAIR/RSIBench-Infra` with the [leaderboard submission form](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=leaderboard-submission.yml), which keeps the `[Leaderboard Submission]` prefix and collects the model/agent version, hardware SKU, per-task speedup and SOL scores, the audit output, and a Harbor Hub job link or downloadable archive for verification.

## Citing RSIBench-Infra

Cite the benchmark with the metadata in [CITATION.cff](CITATION.cff), which GitHub renders as a
ready-to-copy citation, or with the BibTeX entry in [README.md](README.md#citation).
