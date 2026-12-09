# Security Policy

## Supported Versions

Security fixes land on the `main` branch of `GenSI-THUAIR/RSIBench-Infra`. There are no
long-lived maintenance branches; please reproduce a report against current `main` or name the
commit you tested.

## Reporting a Vulnerability

Report suspected vulnerabilities privately through GitHub Security Advisories:
[Report a vulnerability](https://github.com/GenSI-THUAIR/RSIBench-Infra/security/advisories/new).
Do not open a public issue for an unfixed vulnerability, and do not attach credentials,
access tokens, or private endpoints to any report.

A useful report contains:

- The commit you tested and the execution environment (Modal, Docker, Kubernetes, or Slurm).
- The affected component path, for example `verify/standalone/run_eval.py` or `harbor_envs/modal/`.
- Reproduction steps that run offline where possible, plus the observed and expected behaviour.
- The impact you believe the issue has on verifier trust, score integrity, or host isolation.

Maintainers acknowledge reports through the advisory thread, confirm or reject the finding,
and coordinate a fix and disclosure with the reporter. Please allow a fix to ship before
publishing details.

## In Scope

Issues that break the trust boundary between an evaluated agent and the verifier are the
highest priority:

- Escapes from an agent sandbox or container into the host, the Modal workspace, or the
  verifier runtime.
- Paths that let a submitted OCI layer influence measurement, grading, or recorded scores
  beyond the engine changes the task permits, including tampering with
  `verifier-config.json`, `reward.json`, baselines, or SOL references.
- Bypasses of the correctness, compliance, rollout, or request-success gates, or of the
  precision and workload constraints a task pins.
- Credentials, tokens, private endpoints, or private filesystem paths committed to the
  repository, bundled into a release archive, or leaked into logs and trajectories.
- Weaknesses in artifact integrity: unpinned model revisions, unpinned image digests, or
  missing SHA-256 verification on downloaded evaluation inputs.

## Out of Scope

- Agent-authored code executing inside its own task sandbox. That is the benchmark's purpose;
  the isolation boundary, not the execution itself, is what must hold.
- Vulnerabilities in upstream inference engines, container base images, model weights, or
  datasets. Report those to the upstream project and, if a task pins the affected artifact,
  open a repository issue so the pin can be moved. See [PROVENANCE.md](PROVENANCE.md) for the
  pinned revisions and their upstream sources.
- Denial of service that only consumes your own cloud quota, and cost overruns from running
  the benchmark.
- Disputes about published leaderboard numbers. Those belong in a
  [leaderboard submission issue](https://github.com/GenSI-THUAIR/RSIBench-Infra/issues/new?template=leaderboard-submission.yml)
  with an offline audit attached; see [docs/sol-audit.md](docs/sol-audit.md).

## Hardening Expectations for Contributions

Contributors are expected to keep the repository free of secrets and private infrastructure
references. The release scan enforces part of this automatically:

```bash
python scripts/release/export_source.py
```

It rejects credential patterns, private keys, credential URLs, internal endpoints, and
private workspace paths in every tracked file, including supported nested archives. Keep your
own credentials in the shell environment or an untracked local file; no keys ship with this
repository. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full validation checklist.
