# Development

Run commands from the repository root:

```bash
uv sync --frozen --extra modal
source .venv/bin/activate
python -m pytest tests -q
python -m schemas.build tasks/*/
python -m schemas.build --check tasks/*/
```

`task.yaml` and the shared instruction template are authoritative. Do not edit
generated `task.toml`, `instruction.md`, or `tests/verifier-config.json` files
directly. The launcher compiles isolated task snapshots for execution.
`python -m schemas.build --check tasks/*/` is where a hand edit surfaces: it
reports a `task.toml` or `tests/verifier-config.json` that differs from
`task.yaml` in meaning, an `instruction.md` that differs from the rendered
template by a single byte, a missing artifact, and a path that holds no
`task.yaml` at all.

Contributions should preserve workload identity, model precision, correctness
thresholds, and baseline provenance. Changes to bound inputs require updated
hashes and validation of the affected task compilation and scoring paths.

## Directory guides

Each top-level directory with its own contract carries a short guide. Read the guide of the
directory you are about to change before changing it:

| Guide | Owns |
| --- | --- |
| [tasks/README.md](../tasks/README.md) | Task contracts, the per-task directory layout, and the rules a task must keep |
| [configs/README.md](../configs/README.md) | Harbor run configurations and what a run may override |
| [schemas/README.md](../schemas/README.md) | Compilation from `task.yaml` into the generated task artifacts |
| [scripts/README.md](../scripts/README.md) | Run, preparation, calibration, analysis, and release entry points |
| [verify/README.md](../verify/README.md) | The trusted verifier: deployment, gates, measurement, and grading |
| [harbor_envs/README.md](../harbor_envs/README.md) | Modal execution, lifecycle, and trajectory collection |
| [tests/README.md](../tests/README.md) | The offline check suite: areas, selectors, fixtures, and optional requirements |
| [docs/README.md](README.md) | The documentation index: execution routes, the end-to-end walkthrough, and which guide answers what |
| [docs/evidence/sol/README.md](evidence/sol/README.md) | Analytical SOL inputs and receipts, and what binds them to the scorer |

`tests/test_directory_readmes.py` keeps the guides honest: it fails when a documented module,
script, or run configuration is missing from its guide, or when a guide lists one that no longer
exists.

## Repository health check

`scripts/release/check_repo_health.py` is an offline audit of the things that silently rot when a
file is renamed or a caller goes: documentation links, task contracts, and the callables the code
still names. It reads the Git index and the working tree only, so it needs no credentials, no GPU,
and no network access:

```bash
python -m schemas.build tasks/*/          # compiled artifacts are inputs to the tasks group
python scripts/release/check_repo_health.py
python scripts/release/check_repo_health.py --only links
```

| Group | What it verifies |
| --- | --- |
| `links` | Every relative link in tracked `*.md` files resolves to a tracked file or directory, and every `#anchor` matches a heading of the linked document. |
| `paths` | Every repository path quoted in documentation — runner scripts, configs, evaluators, task artifacts — is tracked, at the root or inside `tasks/<task>/`. |
| `modules` | Every module a document names by its file name alone — `run_eval.py` — or relative to the directory guide quoting it — `grading/grm_verifier.py` — is still carried by a tracked module of this repository. A quote the `paths` group reads as a repository path is left to that group, and an absolute path names a file inside a running job rather than a module of the checkout. |
| `records` | Every versioned record or protocol name quoted in documentation — `service-failure/1`, or the span `rl-curve/4..6` — is still declared by a module of this repository, as the `schema` key of a record it builds or as the constant its protocol module binds. |
| `fields` | Every contract field path quoted in documentation — `verifier.timeout_sec`, `agentic_rollout.rollout_timeout_sec` — is still read by a module of this repository, which reaches the key the path ends in and names every section above it, whether it spells that name in a literal or reaches it through the constant that spells it. |
| `constants` | Every module constant quoted in documentation — `rl_gate.NON_SCOREABLE_STATUSES` — is still bound by a module of this repository named by the quote itself. A bare upper-case name is left unread: the guides spell environment variables, receipt statuses, and keywords of upstream tools that way. |
| `callables` | Every function or method this repository's own modules define is still named by a reference the checkout makes — a call, an attribute, or an import — so a helper nothing reaches is reported instead of outliving its last caller. |
| `tasks` | Every task keeps the public contract: compiled artifacts present, digest-pinned public image, 40-character model revision, manifest digests matching `runtimes/`, mounts under `/mnt/rsibench`, a positive baseline denominator, and an executable oracle solution that packs the layer artifact. |
| `configs` | Every `configs/harbor-*.yaml` points at tracked task directories, tracked environment and verifier modules, and a relative jobs directory. |
| `workflows` | Every check the contributor checklist publishes is run by a workflow that triggers on a pull request, and every check a workflow runs is published by that checklist. The paths a workflow runs stay tracked, a grep of a canary document quotes the canary itself, and the pinned interpreter stays inside the `requires-python` range of `pyproject.toml`. |
| `canary` | The contamination canary stays in `README.md`, `PROVENANCE.md`, the instruction template, and every compiled instruction. |
| `language` | Every tracked text file keeps the English-only rule: no CJK or fullwidth characters outside the exemptions listed in the script, and no exemption that has stopped covering a file. |

The `modules` group covers the way prose actually points at code. A sentence tells a reader which
module to open, and it names it the way that reader would grep for it — the file name alone, or as
much of the path as the page needs — rather than spelling the path from the repository root, which
is the only shape the `paths` group can resolve. Both shortened spellings are answered by any
tracked module whose path ends in the quoted one, so a module moved to another tree keeps answering
for its file name: that is what the sentence states, and the reader still lands on it. What the
group reports is the spelling nothing carries — a module renamed, retired, or never tracked at all
— which is the state in which the sentence sends the reader nowhere. One page is held to more than
this group asks: the index of [the tests guide](../tests/README.md) is additionally compared, module
for module, against the tracked test files by `tests/test_directory_readmes.py`, so a renamed test
module is reported there as well as here.

The group answers out of this checkout alone, which is the one quote it would read too strictly: a
file of an upstream project a task patches, spelled the way that project spells it, is carried by
nothing here and would be reported like a module this repository renamed. No tracked page quotes
one today — the only upstream source file this repository pins is named by a task contract rather
than by prose — and what to add when a guide needs to is an exemption naming that project, not a
looser match that would stop reporting renames of this repository's own modules.

The `records` group covers the names that look like nothing in the checkout: no file is called
`service-failure/1`, so neither the `links` nor the `paths` group can see a sentence that still
quotes a schema version a trial stopped carrying. A name counts as declared where a module stamps it
into a record, under the `schema` key, or where the module implementing a protocol binds it to a
constant of its own — a module that merely compares a value against the name is a reader of that
protocol, and the test suite declares nothing, so a fixture that goes on asserting a retired schema
does not keep it documented. Bumping a version therefore reports every page quoting the old one,
including a page writing a span of versions, which is read version by version.

The `fields` group covers the other half of what a guide quotes without naming a file: the field of
`task.yaml`, of a run configuration, or of a published record that decides a budget, a gate, or a
staged asset. No file is called `agentic_rollout`, and a field an optional section declares — that
one among them — appears in no shipped contract at all, so the answer is held by the module that
reads the section rather than by the checkout. A quoted path is answered when one module reaches
the key it ends in and names every section above it: a key is a mapping subscript, an attribute the
module reads, a `get`/`pop`/`setdefault` argument, the field argument of a
`check_repo_health.FIELD_CALLS` helper — which is how a trusted driver reads a field it owes and
names the block declaring none of it, so the field reaches no subscript of that module — a key of a
mapping the module builds, a member of the literal collection a validator enumerates its accepted
keys with, or a key the module spells into a record it writes as text; a section may instead be a
name the module binds, because a helper
usually receives the block as a parameter named after it. A subscript, a `get`/`pop`/`setdefault`
argument, or a field argument written as a module constant — `config[POLICY_BLOCK]`, which is how
`rl_curve_protocol.POLICY_BLOCK` keeps the name a curve gate block is read under and the name every
refusal raised under it carries as one spelling — is read as the key that constant spells. The
spellings of every tracked module answer for such a name, because the module binding it and the
modules handed it are rarely the same one and neither a subscript nor an import says what the name
stands for. A method the module calls is not a key —
`failures.append(...)` answers for no field named `append` — which is what keeps a path ending in
the name of some method from being answered by every module that calls it. Only paths are read, so
a token with a trailing extension stays with the `paths` group and one led by a module the code
imports — `sys.executable`, `schemas.build` — stays with the import. The reading stops short of
proving that the chain resolves, which would take dataflow the audit refuses to do: a module that
handles both names answers for both, and two near-identical keys answer for each other. It reports a
field the code no longer spells, not every sentence whose field has moved.

The `constants` group covers what a guide quotes where neither a file nor a contract holds the
answer: one assignment is the single definition of something the prose can only describe — the
verdicts a gate refuses to score, the path globs an exemption list covers — and a sentence points at
it rather than repeating a value that would go stale the moment the assignment changed. A quote
states the module as well as the name, `rl_gate.NON_SCOREABLE_STATUSES`, and that module has to bind
it at its top level; renaming either half is reported. The qualified spelling is what keeps the
reading narrow. A bare upper-case token is left unread: the guides spell environment variables
(`RSIBENCH_SMOKE`), the statuses a receipt carries (`TIMED_OUT`), SKUs, and keywords of upstream
tools (`FROM`, `EPIPE`) that way, and holding those to an assignment would be wrong twice over —
nearly every one of them is bound nowhere, so sentences that are perfectly current would be
reported, while the few words some module happens to reuse, a fixture's `TASK` or the audit tool's
own `FAILED` verdict, would be answered out of an assignment the sentence has nothing to do with.
The test suite is read here, unlike in the `records` group: a quote names its own module, so a
fixture cannot stand in for one that retired a name.

The `callables` group covers the opposite rot: not a sentence that has lost its code, but code no
sentence and no caller has any reason to mention. A helper outlives its last caller silently — it
keeps parsing, keeps passing every other group, and keeps reading to a reviewer as part of the route
it sits in — and one the checkout cannot even run is worse: the method this group was written for
named a module its own file never imported, so its single error branch would have raised `NameError`
had anything reached it, and no test can report what no test drives. Definitions are read out of
`check_repo_health.OWN_MODULE_TREES` only. A task environment patches an upstream framework that
calls the methods it defines from outside this checkout, and pytest calls a test by collecting it,
so holding either to a reference made here would report modules doing exactly their job — but the
calls those modules make still answer, because a call a test makes is a call, and most of these
modules are driven by the suite and by nothing else. `check_repo_health.REGISTERING_DECORATORS`
lists the decorators that hand a callable to pydantic, which then calls it under no name at all;
`property` and `staticmethod` are not among them, because those leave the name a caller still
writes. A function defined inside another body and a dunder are left unread for the same reason a
validator is: neither is reached by a name another module could spell.
`check_repo_health.UNREACHED_EXEMPTIONS` maps a vendored module, entered by the command line it
ships with, to that reason, and an exemption naming no tracked module is reported so the list
shrinks the way the language allowlist does. Three readings stay deliberately wide, each of which
can only answer where the group would otherwise report: a name is matched without regard for what
defines it, so one module's reference answers for another module's callable of the same name; a call
a function makes to itself answers it, recursion being indistinguishable here from a call from
outside; and a string literal is not read at all, or the wording of a log message would answer for
the helper it names. What the group reports is therefore a callable this repository names nowhere,
not every callable whose last real caller has gone.

The `workflows` group covers the one file whose rot is silent in both directions. A gate that stops
running a check stays green, so nothing reports the check it dropped; a gate that gains one fails a
contributor on a command the documentation never told them to run. The two sides are therefore read
as commands and compared both ways: the fenced block under
[Local Validation Checklist](../CONTRIBUTING.md#local-validation-checklist) against the shell bodies
of every step of every job under `.github/workflows/`. Only commands entering this repository are
read — a module entry point or a tracked script — so the installer, the shell, and the runner prefix
a workflow wraps the same command in stay out of the comparison, and a command is normalized to
single spaces and cut at the first shell operator before the two sides meet. The arguments are part
of the command: a gate that runs a narrower selection than the checklist publishes is reported
rather than accepted, which is what makes the pair of readings a contract instead of a spell check.
This group is what reported the checklist that could not be run from a fresh clone at all — the
compiled task artifacts are untracked by design, the gate compiled them, and the published checklist
went straight to `--check`, which reports every one of them as missing until a compile has run.
Three narrower readings travel with it, each about a workflow rather than about the pair: a path a
step runs is resolved the way the `paths` group resolves a quoted one, a `grep` of a canary document
has to quote the canary itself rather than a prefix of it, and a pinned interpreter has to fall
inside the `requires-python` range — including the quoting, because YAML reads an unquoted `3.10` as
the number `3.1` and installs an interpreter the workflow never asked for. A workflow running none
of these checks is not reported for its own sake; what is reported is a repository where no workflow
runs the published checks on a pull request at all.

The `language` group enforces the English-only rule of [CONTRIBUTING.md](../CONTRIBUTING.md#task-contract-rules)
without touching the published protocol. `check_repo_health.NON_ENGLISH_EXEMPTIONS` maps a path glob
to the reason it is exempt: the byte-frozen `environment/launch.sh`, `solution/solve.sh`, and `runtimes/*.json`
files of the Lite protocol, plus the published MuseGlimmer task statement that is compiled into its
`instruction.md`. Everything else, including the per-task preparation and profiling tooling under
`tasks/<task>/prepare/` and `tasks/<task>/profile/`, is English. An exemption that no longer covers any
file is reported as a problem too, so the list shrinks as translations land. A single line that must keep
a non-English literal — such as the frozen delivery-block header asserted by
`tests/test_solve_oci_packing.py` — carries an inline `non-english-ok: <reason>` comment instead of a new
exemption. Latin-1 punctuation, accented names, and symbols such as `×` or `≈` stay allowed everywhere.
This is the only group that reads every tracked path, so it keeps two kinds of unreadable file apart:
an image or an archive is a necessary skip, while an index entry the working tree cannot read is named
here — for a file no document, contract, or run configuration refers to, no other group would name it.

Problems are printed as `<path>[:<line>]: <description>` and the exit code is 1 when any group
reports one, so the check runs in CI next to the release scan. A checkout the audit cannot read at
all — no Git index, an empty index, or an unresolved merge conflict whose stages disagree about the
published file — is reported as `error: <description>` on stderr with exit code 2 instead, which
keeps an operator mistake distinct from a readable repository that has problems.

Every other unusable input is one more problem rather than a crash: a tracked file the working tree
cannot read, a file that is not valid UTF-8 text, and a `task.yaml` node that is not the mapping or
list the contract expects are each named once, and the remaining documents and tasks are still
checked, so one bad file never hides the rest. A `task.yaml` or `configs/harbor-*.yaml` that does not
load is reported with the cause rather than the bare fact, because the three causes need three
different fixes: a file deleted with `rm` instead of `git rm`, one saved in another encoding, and one
whose YAML the strict loader refuses. The last carries the rejection `schemas.build` names, folded
onto the one line the report allows, so the line number an author needs to fix the file survives.
Tracked text is decoded as UTF-8 by contract — here and in `schemas.build` — so neither verdict
depends on the operator's locale. The check complements rather than replaces
`python -m schemas.build --check tasks/*/` (which compiles contracts) and
`python scripts/release/export_source.py` (which scans for credentials and private paths).

## Source release

Stage the intended public files, scan them, and export a source snapshot:

```bash
python scripts/release/export_source.py
python scripts/release/export_source.py --output /tmp/rsibench-lite.tar.gz
```

The exporter reads indexed paths from the working tree, rejects credentials,
private runtime files, symlinks, and an unmerged index, and scans supported
nested archives. A compressed file it cannot open, or cannot finish reading, is
reported as one more finding instead of ending the run, so a corrupt file never
hides the other blockers. Each such finding names the cause by its exception
class — `gzip.BadGzipFile` for bytes that were never a gzip stream or a
checksum that disagrees with them, `EOFError` for a stream that ends before its
marker, `zlib.error` for a damaged block inside one, and `tarfile.ReadError`
for an unreadable archive header — because a stream that breaks deep inside is
otherwise indistinguishable from one that was never compressed at all.
New files must be added to the index to enter the export. Git history and
untracked runtime files are not exported. Review the archive before publishing.

The archive is byte-reproducible: member order, permissions, ownership, and
both the tar and gzip timestamps come from the Git index rather than from the
checkout, so one index exports the same bytes from any clone, output path,
umask, or clock. Two exports of the same commit can be compared by SHA-256: a
run with `--output` prints the size and SHA-256 of the archive it wrote beside
the scan verdict, so the comparison needs no separate hashing tool. A scan-only
run prints the verdict alone.

The public documentation presents current results and methods. Keep private
storage locations, resource identifiers, dated experiment narratives, and
local workspace paths out of published documentation and evidence metadata.
Numerical inputs, model specifications, hardware assumptions, and SHA-256
identities support reproducibility without exposing those details.

## Standalone bundles

`scripts/release/build_standalone_bundle.py` materializes the verifier `/tests` layout of one task
from its `task.yaml`, so the task can be scored on your own Docker, Kubernetes, or Slurm GPUs:

```bash
python scripts/release/build_standalone_bundle.py tasks/infer-glm5p3-744b
```

The builder reads only `task.yaml`, the frozen manifests it pins, and repository evaluator sources;
it rejects manifest drift and records a `bundle_sha256` over every bundled file. Changes to the
standalone evaluator or the delivery payloads therefore reach standalone users through a rebuild.
It bundles inference tasks only: a training task declares no `platforms` section and is graded by
`TrainVerifier` over a training curve, so the builder rejects it and names `schemas/training_run.py`
as the route that scores it.
See [Run on your own GPUs](standalone.md) for the operator-facing procedure.

## Analysis

[SOL references](sol.md) documents the analytical inputs and calculation tools.
AISimulate is an optional external analysis dependency, separate from the
benchmark runtime. Reproducing an analytical reference does not run a GPU
benchmark or validate native H200 scheduling.
