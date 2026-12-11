# Task compilation

`task.yaml` is the single authoritative source of a task contract. This package is the only writer
of the artifacts Harbor consumes: `task.toml` (Harbor task metadata and resources),
`tests/verifier-config.json` (the trusted verifier contract), and `instruction.md` (the agent-facing
statement). All three are generated, ignored by Git, and must never be hand-edited.

```bash
python -m schemas.build tasks/*/            # compile or refresh every task
python -m schemas.build --check tasks/*/    # fail on a stale, hand-edited, or missing artifact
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
- `verifier.disable` is resolved through Harbor's own `VerifierConfig`, because that is what grades
  the run. The strings `false`, `no`, `0`, and `off` all leave the verifier enabled, so a plain
  truthy test would have compiled an unscored smoke snapshot, without a calibrated baseline or a
  SOL reference, for a run Harbor then scored. A value Harbor could not parse is refused at
  compile time rather than at launch.
- Every run configuration section the launcher reads before Harbor validates it (`runtime`,
  `runtime.resources`, each `runtime.resources.<phase>`, `environment`, `environment.kwargs`,
  `verifier`, and `verifier.kwargs`) is named in the refusal when it is written as a scalar, a
  list, or an empty section, instead of surfacing as `'str' object has no attribute 'get'` or as a
  report of unknown single-character fields. A section the run YAML leaves out keeps its default.
  The route is chosen from the resolved `runtime` mapping, so a string holding the word `training`
  cannot send an inference run configuration to the training compiler; `environment` and
  `environment.kwargs` are resolved before `runtime.evaluation_mode: local` installs its resource
  guard in those same sections; and the verification mode is resolved once for the run before any
  task directory is created, so a typo leaves no half-built snapshot behind.
- The task entries are resolved to one source directory each before any task compiles. An entry
  that is not a single local path is named there rather than surfacing while the task directory is
  resolved, and because a snapshot holds one directory per task name, two entries claiming one
  name, such as two spellings of one task path, are refused there too. That check used to run
  inside the compile loop, where it left the run source and the first compiled task on disk and
  made the next compilation of the same configuration fail with `FileExistsError`.
- `schemas/training_run.py` compiles only a task whose contract declares the training curve, which
  is the contract `TrainVerifier` grades. An inference task, a training kind the compiler does not
  implement, a task path holding no `task.yaml`, and every mis-shaped run section are refused
  before the snapshot directory exists, so a mistake leaves no half-built snapshot and never
  surfaces as a message about a unit the task never declared. Both routes read a run YAML of one
  syntax, which an author does not think of as two dialects, so this route names a mis-shaped
  section and an unusable task entry through the same helpers as the inference route, in the same
  words.
- A training caller owns the cluster-specific image, mounts, and credentials it injects through
  `runtime.training.task_env` and `runtime.training.driver_env`; `task.yaml` owns everything the
  verifier grades. A caller variable that collides with one the contract declares is refused
  instead of replacing it. The compiled `sources.json` records both `task.yaml` digests, the
  provider, the training kind, the resolved verifier state, and the injected key names, never the
  values, which may carry credentials.
- Every read-only Modal input group (`platforms.modal.model`, `platforms.modal.data`, and each
  `platforms.modal.extra_models` entry) is resolved at launch time into one runtime input with a
  pinned volume, a manifest verified against its recorded digest, and an absolute mount path. The
  primary model and data groups fall back to the scoring model path and the shared data mount; an
  extra model has no default and declares its own `mount`. An unknown field inside a group is
  refused instead of ignored, so a mistyped `mount` key cannot silently leave a volume at the
  default path, and two groups may not resolve to the same mount path, which the read-only Volume
  plan could honour only by dropping one of them.
- The compiled allocation keeps a fixed field order, so one run configuration and `task.yaml`
  compile to the same snapshot bytes in any interpreter.
- `schemas/modal_recipe.py` renders one Dockerfile that builds both the agent sandbox and the
  trusted verifier image, pinned by `dockerfile_sha256`. The base image reference and the engine
  repository land verbatim in `FROM` and `ENV`, so each must be a single registry reference or
  absolute container path: a value carrying whitespace, quoting, a shell metacharacter, or a `$`
  the image builder would substitute is refused rather than reshaping a directive of an image the
  verifier trusts. An `entrypoint` override must be a list of strings, where the empty list is a
  deliberate reset of an inherited engine entrypoint.
- A resolved mount is an absolute path for both shared asset groups, including the defaults taken
  from the scoring model path and the shared data mount. The standalone bundle manifest and the
  Harbor Hub `task-meta.json` publish that path as the asset location without re-checking it.
- `--check` writes nothing and fails when an artifact the contract would generate is missing, when
  `task.toml` or `tests/verifier-config.json` differs from `task.yaml` in meaning, or when
  `instruction.md` differs from the rendered template by a single byte. A path that holds no
  `task.yaml` is an error, not a skip, so a typo or a glob the shell never expanded cannot pass as a
  successful check.
- Every key compiled into `task.toml` must be a TOML bare key (`[A-Za-z0-9_-]+`); the compiler
  refuses anything else instead of emitting a file that reads back differently from what `task.yaml`
  declared. A mapping keyed by paths belongs under `verifier.scoring`, which is emitted as JSON.
- The instruction template is authoritative for all agent-facing wording, including the
  contamination canary. Change the template and recompile; never patch a generated `instruction.md`.
- A task declares at most one of the dedicated performance protocols (`agentic_rollout`,
  `video_benchmark`, `action_benchmark`, `realtime_video_benchmark`, `tts_benchmark`); a task that
  declares none is measured by `bench_serving`. Each protocol renders its own success criteria and
  its own final-reward definition, so a second declaration is refused instead of publishing two
  contradictory rewards in one instruction.
- `bench_serving.extra_args` is indexed by option name, because the replay trace file and its
  slowdown factor, the context budget, the prompt protocol that budget selects, and the image
  geometry are all published into the instruction out of that list.
  `--option value`, `--option=value`, and a valueless boolean flag are all read; a token that is
  not an option name is refused, so a mis-shaped list cannot shift a value onto the wrong option.
  Arrival scheduling stays out of that list and comes from `bench_serving.arrival_mode`.
- Workload identity, model precision, correctness thresholds, and the baseline denominator come
  from `task.yaml`. The compiler validates them and refuses a `score` run without a `CALIBRATED`
  baseline.
- A SOL reference is resolved per hardware and task, with absolute throughput tied to that pair. It
  normalizes a reported score for reading; it never changes a reward.

See [Development](../docs/development.md), [tasks/README.md](../tasks/README.md), and
[SOL references](../docs/sol.md).
