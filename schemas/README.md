# Task compilation

`task.yaml` is the single authoritative source of a task contract. This package is the only writer
of the artifacts Harbor consumes: `task.toml` (Harbor task metadata and resources),
`tests/verifier-config.json` (the trusted verifier contract), and `instruction.md` (the agent-facing
statement). All three are generated, ignored by Git, and must never be hand-edited.

```bash
python -m schemas.build tasks/*/            # compile or refresh every task
python -m schemas.build --check tasks/*/    # fail when any artifact is stale
python -m schemas.build --clean tasks/*/    # remove the generated artifacts
python -m schemas.sol_presets --hardware H200 --json
```

| Module | Responsibility |
| --- | --- |
| `schemas/build.py` | Strict `task.yaml` loader and compiler; the CLI entry point for generate, check, and clean |
| `schemas/instruction_template.py` | Renders `schemas/templates/instruction.md.tmpl` and `schemas/templates/training-instruction.md.tmpl` with Jinja2 `StrictUndefined`, so a missing field fails loudly instead of rendering blank |
| `schemas/performance_baseline.py` | Validates the baseline metric key, unit, and optimization direction for each gate kind |
| `schemas/sol_presets.py` | Reads analytical SOL references from `assets/sol-presets.json` and derives the SOL/baseline ratio from the current denominator |
| `schemas/run_config.py` | Compiles a run configuration plus `task.yaml` into an isolated per-run task snapshot at launch time |
| `schemas/training_run.py` | Compiles H20 training run configurations (`runtime.training`) into isolated Harbor snapshots without mutating `tasks/<task>/` |
| `schemas/modal_recipe.py` | Deterministic Dockerfile recipe for the CPU sandbox image used by that snapshot, and the shared model and data mount targets every packager must agree on |

## Contract boundaries

- Compilation is offline and allocates nothing: no cloud resources, no downloads, no writes outside
  the task directory, and no rewrite of `task.yaml`.
- `schemas/run_config.py` materializes a temporary snapshot, so launching a run never mutates
  `tasks/<task>/`.
- The instruction template is authoritative for all agent-facing wording, including the
  contamination canary. Change the template and recompile; never patch a generated `instruction.md`.
- Workload identity, model precision, correctness thresholds, and the baseline denominator come
  from `task.yaml`. The compiler validates them and refuses a `score` run without a `CALIBRATED`
  baseline.
- A SOL reference is resolved per hardware and task, with absolute throughput tied to that pair. It
  normalizes a reported score for reading; it never changes a reward.

See [Development](../docs/development.md), [tasks/README.md](../tasks/README.md), and
[SOL references](../docs/sol.md).
