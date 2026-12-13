## Summary

<!-- What changes and why. Link the issue this closes, if any. -->

## Change type

<!-- Keep the lines that apply. -->

- Bug fix or reliability improvement
- New or updated task contract (`tasks/<task>/task.yaml`)
- Verifier, evaluator, or scoring change
- Tooling, scripts, or CI
- Documentation only

## Local validation

Paste the outcome of each command you ran from the repository root
(see [CONTRIBUTING.md](../CONTRIBUTING.md)):

```text
python -m schemas.build tasks/*/
python -m schemas.build --check tasks/*/
python -m pytest tests -q
python scripts/release/export_source.py
python scripts/release/check_repo_health.py
```

- [ ] `python -m schemas.build --check tasks/*/` passes, after `python -m schemas.build tasks/*/`
      compiled the artifacts this checkout does not track.
- [ ] `python -m pytest tests -q` passes, and new or changed executable logic has targeted tests.
- [ ] `python scripts/release/export_source.py` reports no release blockers.
- [ ] `python scripts/release/check_repo_health.py` reports no problems (documentation links,
      quoted paths, task contracts, run configurations, the checks the CI workflow runs,
      contamination canary).

## Contract and release checklist

- [ ] `task.yaml` and `schemas/templates/instruction.md.tmpl` remain authoritative; no generated
      `task.toml`, `instruction.md`, or `tests/verifier-config.json` was hand-edited.
- [ ] Model precision, evaluation workloads, calibrated correctness thresholds, and baseline
      provenance are unchanged, or the change is justified above with new calibration evidence.
- [ ] Model revisions, image digests, and evaluation input SHA-256 manifests stay pinned.
- [ ] Affected tasks still score without Modal; standalone bundles rebuilt with
      `python scripts/release/build_standalone_bundle.py tasks/<task>` where relevant
      (see [docs/standalone.md](../docs/standalone.md)).
- [ ] Code, comments, error messages, and docs are in English and carry no private paths,
      credentials, internal endpoints, or dated experiment narratives.
- [ ] Documentation updated for user-visible behaviour, and the contamination canary is intact
      in `README.md`, `PROVENANCE.md`, and `schemas/templates/instruction.md.tmpl`.

## Score impact

<!-- Does this change any recorded number (baseline, SOL reference, reward, sol_score)?
     If yes, show the offline audit:
     python scripts/analysis/audit_sol.py --task <task> --hardware <SKU> --throughput <value> -->
