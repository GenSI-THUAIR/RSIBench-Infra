# Auditing speedup and SOL scores

`scripts/analysis/audit_sol.py` recomputes `speedup`, `reward`, and `sol_score`
from the repository contract and compares them with what a run recorded. It is
the review tool for a leaderboard submission, a reproduction attempt, or a
locally executed task.

The tool reads only local files. It launches no cloud resources, downloads
nothing, and never writes to task definitions or recorded results. Exit code `0`
means every executed check passed; `1` means at least one check failed.

An input that cannot be audited at all — an absent result path, an unknown task,
a recorded document that is unreadable, or a frozen scoring contract that is
absent or names none of the denominator, its unit, or the gate the audit prices
against — is reported as `error: <description>` on stderr with exit code `2`
instead. A mistyped invocation therefore stays apart from a result that was
audited and did fail, which is the only thing exit code `1` means.

## Two input modes

Price one measured throughput against the frozen contract:

```bash
python scripts/analysis/audit_sol.py --task infer-qwen3p8-27b --hardware H200 \
  --throughput 420.5 --gate-accuracy 0.7412
```

Re-derive the scores of a recorded run from its result directory:

```bash
# A complete Harbor job directory, a single trial, or one verifier directory.
python scripts/analysis/audit_sol.py --result-dir jobs/my-score-job
# A standalone verifier output directory.
python scripts/analysis/audit_sol.py --result-dir ./verifier-output --json
```

A result directory is any path containing `reward.json`; every such directory
below `--result-dir` is audited. The frozen `verifier-config.json` written
beside it is required, because it carries the scoring contract, the gate, and
the denominator the run actually applied together with the unit that denominator
was measured in. `runtime.json`, `benchmark-summary.json`,
`gate-result.json`, and `eval-summary.json` are used when present. Pass `--task` when the path does
not name a task and carries no Harbor `result.json`, and `--hardware` to audit
against a different published preset than the run recorded. `--root` audits
against another checkout of this repository, for example the commit a submission
was scored against.

`--throughput` and `--gate-accuracy` belong to the manual mode only. Both are
refused with exit code `2` when they accompany `--result-dir`, because a recorded
result carries the throughput and gate accuracy its own run measured; one typed
number must not silently replace that evidence for every audited directory.

## What the report contains

| Field | Meaning |
| --- | --- |
| `baseline` | Denominator the audited result applied, with the file that defines it |
| `measured` | Measured throughput in the task's unit |
| `speedup` | `measured / baseline` |
| `correctness gate` | Gate kind and the recomputed verdict, with the quantities that gate kind defines: a scalar gate reports the recorded accuracy and its threshold, a training curve gate the status and failure count recomputed from its gate result |
| `reward` | Speedup after the correctness, rollout, and request-success conditions |
| `SOL estimate` | Analytical SOL throughput, its ratio to the denominator, protocol, and evidence status |
| `sol_score` | SOL-normalized reward: Oracle = 0.5, analytical SOL = 1 |

## Checks

| Check | Fails when | Skipped when |
| --- | --- | --- |
| `sol_evidence_sha256` | Never: evidence that no longer matches its recorded digest is refused by the preset's own integrity checks, and reported as `sol_reference_resolved` | No reference resolved for the audited hardware, whether none is published for it or the published one was refused |
| `sol_reference_resolved` | A published preset exists but its integrity checks reject it | No preset exists for the hardware |
| `baseline_denominator` | The run's denominator differs from the repository baseline | No recorded run (manual pricing) |
| `baseline_unit` | The run's throughput unit differs from the task contract | No recorded run |
| `baseline_direction` | A task contract baseline is not `higher_is_better` | A published preset supplies the baseline |
| `correctness_gate` | The recomputed verdict contradicts the recorded `accuracy_within_tolerance`, or a training result's recorded verdict contradicts its gate result or is not scorable | Neither a gate accuracy nor a training gate result is available |
| `gate_failure_count` | A training result's recorded failure count differs from the one its gate result names, or a failing verdict names no failure at all | The task has a scalar gate, or the result records no gate result |
| `gate_accuracy_evidence` | Any published copy of an inference result's gate document differs from the scored accuracy, names no usable accuracy, or records one the receipt never published | The task gates a curve, the result records no published gate document, or it records a failed deployment |
| `gate_document_copies` | The published copies of an inference result's gate document are not the same document, field for field | The task gates a curve, the result records fewer than two published copies, or it records a failed deployment |
| `rollout_gate` | The recorded rollout verdict contradicts the solved-episode counts | The task configures no agentic rollout |
| `sol_reference_identity` | The run's frozen SOL reference differs from the current repository preset | The result carries no frozen reference |
| `sol_reference_sha256` | The frozen reference disagrees with the digest in `runtime.json` | The result carries no runtime snapshot |
| `sol_ratio_above_baseline` | The SOL estimate does not exceed the denominator, leaving normalization undefined | The ratio is above the baseline |
| `performance_score_recomputed`, `reward_recomputed`, `sol_score_recomputed` | A recomputed value differs from the recorded one | The value is not recorded |
| `formal_score_eligible` | The result is a smoke/calibration receipt, a deployment failure, an incomplete request set, or a compliance-gated run | No recorded run to classify |

`sol_reference_identity` compares the published identity of the reference:
hardware, GPU count, task, unit, SOL and baseline throughput, ratio, protocol,
evidence status, limitations, the baseline file's SHA-256, and the cited evidence
file. It deliberately ignores `baseline_source.path`, which compilation rewrites
to the absolute location of the task snapshot it priced.

`reward_recomputed` compares against `reward_before_grm_gate` when a compliance
gate zeroed the published reward, so a vetoed run is still reproducible.

When no gate accuracy is available, the tool reports `assumed pass` and prices
the throughput as if the correctness gate had passed. That is a pricing
convenience, not a verdict: a formal score requires the recorded gate outcome.

The scored accuracy has several independent published copies. Every inference
gate writes its summary to `gate-result.json`, the `gate` block of
`benchmark-summary.json` is that same object, a standalone run records a third
copy inside the `summary` block of `eval-summary.json`, and `gate_accuracy` in
the reward record is derived from it. `gate_accuracy_evidence` reconciles every
copy the result recorded with the accuracy the audit priced, so editing any one
of them is a failure; reconciling a single copy would leave the others editable
without consequence. A copy the run never recorded is not reconciled, and the
passing detail names the copies that did corroborate the accuracy, so a reviewer
can see how much corroboration a receipt carries. Scoring already rejects a
disagreement between the two copies a benchmark run publishes before it computes
a reward
([verifier phases](../verify/README.md#verifier-phases-and-infrastructure-receipts)),
so this check covers a receipt edited after the run was published.

`gate_document_copies` reconciles those copies against each other instead of
against the accuracy, which is the other half of the same evidence. A gate
publishes more than the one number that is priced: the reference gates (video,
action, realtime video) publish per-case verdicts, the C1 speech gate publishes
a word-error rate and a case count, and the text gates publish per-sample
counts. Every copy is written from one object measured inside the sandbox, so
the copies are the same document field for field, and comparing them whole
catches an edit the accuracy comparison cannot see. The comparison is by
canonical JSON, like the one scoring performs, because a reference gate can
publish a non-finite metric and Python equality on `NaN` holds only by way of a
shared parser constant. The audit does not recompute any of those fields: it
holds the published copies to each other, and the gate itself is scored inside
the sandbox. A result that recorded fewer than two copies has nothing to
compare, and the detail then names the single copy it did record.

The two training tasks gate a replayed optimizer curve, which the audit cannot
replay. It reconciles the receipt instead: the train verifier writes the gate
result it scored to `gate-result.json` beside `reward.json` and derives
`gate_passed`, `gate_status`, and `gate_failure_count` from that one object, so
both published quantities are recomputed from it. A verdict or a failure count
that disagrees with the gate result is a failure, and so is a published score
whose gate result is `INCONCLUSIVE` or `INFRA_ERROR`, because
[scoring raises on those statuses](../verify/README.md#training-gate-verdicts)
instead of publishing a reward. Without that file only the recorded verdict is
available, and both checks are skipped rather than trusted.

A curve defines no accuracy, center, or tolerance, so the `correctness gate` row
of a training result reports the status and the number of failures recomputed
from the gate result, for example `train-curve/1 status=FAIL failures=1 -> fail`.
Both read `unverified` when no usable gate result was recorded, and the
`correctness_gate` check row below the summary says why.

## Hardware, denominators, and SOL references

Hardware selects the denominator and the analytical reference. Without
`--hardware`, the tool uses the GPU type that `task.yaml` declares for the model
service, which is H20 for every task in this repository.

- The five Lite tasks have published H20 and H200 presets. The H20 preset binds
  the baseline in `task.yaml`; the H200 preset binds the calibrated Modal
  baseline under `tasks/<task>/runtimes/`. Official Lite leaderboard results are
  H200 runs, so audit them with `--hardware H200`.
- The eight extended H20 tasks have no published SOL preset. They are audited
  against the `performance_baseline` in `task.yaml`, and `sol_score` is reported
  as unavailable rather than guessed.

Compilation freezes the selected hardware, denominator, SOL reference, and
hashes into each run's snapshot, and records the reference digest in
`runtime.json`. A result that was scored against a different denominator or a
different reference than the current repository publishes is reported as a
failure, never silently repriced. `python -m schemas.sol_presets --json` prints
the presets and the ratios derived from the current baseline files.

## Per-task metrics and thresholds

`task.yaml` is authoritative; the table below is the review summary. Gate
thresholds are calibrated and frozen. A `lower_bound` gate passes at
`accuracy >= center - tolerance`; a two-sided gate requires
`|accuracy - center| <= tolerance`.

| Task | Service hardware | Throughput unit | Correctness gate | Center | Tolerance | Comparison | SOL preset |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `infer-qwen3p8-27b` | 1x H200 (Lite) / 1x H20 | tokens/s | LongBench v2 (256k) | 0.73 | 0.05 | lower bound | H20, H200 |
| `infer-museglimmer-30b` | 1x H200 (Lite) / 1x H20 | tokens/s | LongBench v2 (128k) | 0.63 | 0.05 | lower bound | H20, H200 |
| `infer-qwen3vl-32b` | 1x H200 (Lite) / 1x H20 | tokens/s | MMMU validation MCQ | 0.7273 | 0.05 | two sided | H20, H200 |
| `infer-llada2p1mini-16b` | 1x H200 (Lite) / 1x H20 | tokens/s | LongBench v2 (24k) | 0.389 | 0.05 | lower bound | H20, H200 |
| `infer-wan2p2ti2v-5b` | 1x H200 (Lite) / 1x H20 | videos/hour | Video reference (4 cases) | 1.0 | 0.0 | two sided | H20, H200 |
| `infer-pi0p5libero-3p3b` | 1x H20 | action_chunks/s | Reference action (16 observations) | 1.0 | 0.0 | two sided | none |
| `infer-qwen3ttsbase-1p7b` | 1x H20 | reference-audio-seconds/s | Chinese WER limit (202 cases) | 1 | 0 | two sided | none |
| `infer-minimaxh3-64b` | 2x H20 | videos/hour | Reference text-to-video-audio | 1.0 | 0.0 | two sided | none |
| `infer-lingbotworld2p0-14b` | 8x H20 | frames/s | Reference realtime session (16 chunks) | 1.0 | 0.0 | two sided | none |
| `infer-inkling-975b` | 8x H20 | tokens/s | LongBench v2 (256k) | 0.64 | 0.05 | lower bound | none |
| `infer-nemotron3ultra-550a55b` | 8x H20 | tokens/s | LongBench v2 (256k) | 0.66 | 0.05 | lower bound | none |
| `infer-glm5p3-744b` | 2 nodes x 8 H20 | tokens/s | LongBench v2 (256k) | 0.69 | 0.05 | lower bound | none |
| `infer-kimik3-2p8t` | 4 nodes x 8 H20 | tokens/s | LongBench v2 (256k) | 0.76 | 0.05 | lower bound | none |

Reference gates (`video-reference`, `action-reference`,
`realtime-video-reference`) report accuracy `1.0` only when every reference case
passes, so their frozen center and zero tolerance admit no deviation. The TTS
gate converts a WER limit into the same pass/fail accuracy.

## Reviewing a submission

1. Obtain the complete result directory: `config.json`, `result.json`, per-trial
   `lock.json`, and the verifier's `reward.json`, `verifier-config.json`, and
   `gate-result.json`, plus the `runtime.json` and `benchmark-summary.json` that
   only the inference route records.
2. Confirm the repository checkout matches the submitted commit, then run
   `python -m schemas.build --check tasks/*/` so the generated task snapshots
   agree with the authoritative `task.yaml`.
3. Run `python scripts/analysis/audit_sol.py --result-dir <path>`. Investigate
   every `failed` line; a `skipped` line states which evidence was absent.
4. Confirm `formal_score_eligible` passes for each scored task. Smoke and
   calibration receipts, deployment failures, incomplete request sets, and
   compliance-gated runs cannot be submitted as formal scores.
5. For the Lite tasks, confirm the audited hardware is H200 and that the
   published `sol_score` matches `sol_score_recomputed`.
6. If a trial carries `agent_exit_tolerance` metadata or an
   `agent/exit-tolerance.json` record, confirm the tolerated exit was a
   broken-pipe exit over a complete submission: its `submission.sha256` and
   `submission.size_bytes` must equal the `layer_sha256` digest and
   `layer_size_bytes` the verifier recorded in `patch-metadata.json`. A
   mismatch means the scored layer is not the one measured at exit. See
   [Tolerate a broken-pipe agent exit](running.md#tolerate-a-broken-pipe-agent-exit).
7. Use `--json` to archive the full audit records alongside the submission.

For a submission of several seeds, `scripts/analysis/summarize_results.py`
performs steps 3 to 5 for every recorded trial at once and reports the aggregate.

## Summarizing several runs

A leaderboard submission reports one number per task, but a task is normally run
several times. `scripts/analysis/summarize_results.py` audits every recorded
result below the given run paths with the checks above, then groups them per
task:

```bash
# Three seeds of the Lite set, as one pasteable Markdown table.
python scripts/analysis/summarize_results.py jobs/seed-1 jobs/seed-2 jobs/seed-3 \
  --hardware H200
# The same aggregate as a JSON document, for an archive or a plot.
python scripts/analysis/summarize_results.py jobs/lite-3seeds --json summary.json
```

The per-task row reports the measured throughput, speedup, `reward`, and
`sol_score` as `mean ± deviation` over the scored trials, where the deviation is
the sample deviation and is omitted for a single trial. The aggregate `reward`
and `sol_score` are macro averages over tasks, so a task that was run more often
does not weigh more than the others. Trials are classified as:

| Class | Meaning |
| --- | --- |
| scored | Every check passed, so the trial enters the statistics |
| excluded | The trial claims no formal score — a receipt, a deployment failure, an incomplete request set, a compliance-gated run, or a trial Harbor voided with an exception. It is listed with its reason and counts against the pass rate |
| missing | The trial recorded no `reward.json` at all |
| unreadable | The recorded result could not be audited, for example because `verifier-config.json` is absent or declares no gate. One such trial is listed with its reason, and the other seeds of the submission are still summarized |

The pass rate is the share of all recorded attempts that scored a reward above
zero, so an excluded or missing attempt lowers it. Exit code `1` means the
aggregate cannot be submitted as a formal score: a trial that does claim a formal
score disagrees with the contract, a task scored none of its attempts, or a trial
recorded no result. Pass `--allow-incomplete` while a run is still in progress to
report unrecorded trials without failing on them; an attempt that was recorded
and failed still fails the summary. The tool reads only local files and writes
nothing but the reports `--json` and `--markdown` name. As with the auditor, the
Lite tasks need `--hardware H200` when a run recorded the H20 preset.

Where each report goes:

| Options | Markdown report | JSON document |
| --- | --- | --- |
| none | stdout | not emitted |
| `--json` | not emitted | stdout |
| `--json PATH` | stdout | `PATH` |
| `--markdown PATH` | `PATH` | not emitted |
| `--markdown PATH --json` | `PATH` | stdout |
| `--markdown PATH --json OTHER` | `PATH` | `OTHER` |

A destination is validated before any run path is read: naming a directory, a
parent directory that does not exist, or the same file for both reports is
refused with exit code `2`. Auditing a submission reads every recorded trial, so
a report must not be lost to a mistyped path after that work is already done.

A run path that holds no recorded result at all is refused the same way, as
`error: <description>` on stderr with exit code `2`, so a mistyped path is not
read as an aggregate that cannot be submitted.

## Limitations

The audit reproduces arithmetic and identities from recorded evidence. It does
not re-execute a workload, re-measure throughput, re-run a correctness gate, or
inspect an agent's submitted layer. It cannot detect a result whose recorded
measurement never happened; that assurance comes from running the task in a
verifier-owned environment. SOL values remain analytical references, as
described in [SOL references](sol.md), and the scoring formulas are defined in
the [evaluation guide](evaluation.md).
