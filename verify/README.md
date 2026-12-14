# Trusted evaluation

`inference/runtime_infer_verifier.py` manages Modal smoke, calibration, and formal scoring.
`inference/infer_verifier.py` preserves the correctness and throughput protocol;
`delivery/` handles OCI layers, clean baselines, service startup, and input identity.
`grading/` applies the GRM rubric using explicitly supplied judge credentials.
`training/` provides `TrainVerifier`, curve protocols (`train-curve/1`, `rl-curve/4..6`),
FP8 module auditing (`fp8_module_audit.py`), and trusted SFT/RL evaluation drivers.

`resources.py` publishes an immutable per-process bundle containing only the delivery,
inference, text, vision, video, and training helpers needed by published tasks. Input
identities, workload sizes, quality thresholds, and scoring semantics remain frozen.

## Verifier phases and infrastructure receipts

`grading/grm_verifier.py` is the funnel every published verifier inherits: `InferVerifier` and
`TrainVerifier` implement `_verify_impl`, and the base class owns the deadline, the optional GRM
grading, the veto gate, and the single `reward.json` write. Two of its receipts are worth reading
when a trial ends without a score.

`grm_verifier.SUBCLASS_HOOKS` is the declaration of what a domain verifier may replace -
`_verify_impl`, which it must answer, and `_finalize_rewards`, which derives metrics after every
gate - and therefore of where a scored trial enters one, since the harness calls no method of such a
class by name. Everything else the funnel runs is its own: a subclass that replaced a step between
`verify` and those hooks would keep the funnel's entry point and still skip the judge, the gate, or
the receipt below. Both route guides read their entry points off that declaration, so a hook renamed
without it following is reported rather than leaving a guide owning rows for failures no run can
reach.

The whole run is wrapped in one `verifier` phase whose budget is derived from the task contract and
the Harbor trial configuration, in this order:

| Step | Source | Effect |
| --- | --- | --- |
| 1 | `verifier.timeout_sec` in the task contract | The default budget |
| 2 | `timeout_sec` of the verifier of the step being run | Replaces the default when the step declares one |
| 3 | `verifier.override_timeout_sec` of the trial | Replaces whatever step 1 or 2 resolved |
| 4 | `verifier.max_timeout_sec` of the trial | Truncates the budget, never raises it |
| 5 | `verifier_timeout_multiplier`, else `timeout_multiplier` | Scales the truncated budget |

The resolved budget lands in `<trial>/verifier/phases/<id>.json` as a `verifier-phase/1` record,
written once while the phase is still open and rewritten when it ends:

| Field | Value |
| --- | --- |
| `schema` | `verifier-phase/1` |
| `id` | One file per phase, so the concurrent phases of a run never overwrite each other |
| `phase` | The phase name, such as `verifier`, `clean-artifact`, or `serve-teardown` |
| `cleanup` | `true` for a teardown phase, which carries its own budget instead of inheriting a deadline that may already have passed |
| `budget_sec` | The budget this phase asked for, `null` when it asked for none |
| `started_at_unix` | Wall-clock start, for lining phases up against platform logs |
| `deadline_at_unix` | The wall-clock deadline actually enforced, `null` when the phase is unbounded |
| `effective_budget_sec` | What was left of the inherited deadline when the phase opened, so `0` once that deadline has passed |
| `elapsed_sec` | Time spent in the phase |
| `remaining_sec` | Budget left when the phase ended, `0` once the deadline has passed |
| `overran_sec` | How far past the deadline the phase ended, `0` while it stayed inside it |
| `status` | `COMPLETED`, `TIMED_OUT`, `CANCELLED`, or `FAILED` |
| `error_type` and `error` | The exception class and text, present only when the phase did not complete |

Nested phases, such as the per-profile phases a training run opens, can only shorten the deadline
they inherit. `COMPLETED` says the body returned, not that it respected the budget: a deadline is
enforced at the next point the phase waits, so work that neither waits nor yields runs to its end,
and a child opened after the inherited deadline has passed runs with no budget at all. `overran_sec`
is what separates those cases from a phase that finished early, because `remaining_sec` and
`effective_budget_sec` are both clamped at zero and read the same either way; at most one of
`remaining_sec` and `overran_sec` is ever non-zero. A budget that resolves to zero or to a
non-finite number is refused before the phase is entered, and a step name the task contract does
not declare is named in the error instead of surfacing as an iteration failure: both mean the
contract and the trial configuration disagree, which is not something a verifier may guess past.
Running the verifier outside Harbor, where no trial configuration exists, records an unbounded
phase rather than inventing a deadline.

When `_verify_impl` raises a service endpoint, port probe, or liveness error, the funnel writes
`<trial>/verifier/infrastructure-error.json` and re-raises:

| Field | Value |
| --- | --- |
| `schema` | `verifier-infrastructure-error/1` |
| `status` | `INFRA_ERROR` |
| `error_type` | The concrete exception class, so a foreign port owner and a dead service get different triage |
| `error` | The failure text |
| `responsibility` | `undetermined`, because this receipt alone does not separate the platform from the candidate |
| `automatic_retry` | `false` |

No `reward.json` is written and the judge is never called, so the trial is not recorded as a scored
attempt rather than being published as a zero quality score. A launch wrapper that the candidate
itself broke is not infrastructure: that stays a candidate failure and is scored by the domain
verifier.

`InferVerifier` collects benchmark artifacts in a `clean-artifact` phase of its own, sized before the
phase opens. Every task collects under one floor budget, because what comes back is a handful of
small documents. The exception is a video-only task that also returns its generated MP4 files: that
transfer is large and serial, so the floor is raised from what the platform estimates it will take —
multiplied, because the estimate assumes a conservative transfer rate, and then capped, because one
slow copy may neither outlive the verifier's own deadline nor shorten the floor the rest of the
collection still has to finish inside. Pricing a transfer is an optional platform capability, so a
platform that cannot estimate one collects under the same floor as every other task.

The trusted driver publishes one gate object twice, as `gate-result.json` and as the `gate` key of
`benchmark-summary.json`, and the collection step reconciles the two copies for every gate kind
before a reward is computed: a copy that was tampered with or truncated on the way back ends the
trial instead of being priced. A `gate-result.json` that is not a readable JSON object is refused by
name for the same reason. The video-only mode additionally requires the per-case verdicts inside the
gate to match the `video-evidence.json` manifest. The [SOL audit](../docs/sol-audit.md#checks)
repeats both comparisons on every copy a published result recorded — each copy against the scored
accuracy, and the copies against each other field for field — which is where a receipt edited after
the run is caught.

A nonzero driver exit is the verdict that phase reports. Its message quotes only the tail kept as
`<trial>/verifier/clean-benchmark.tail.log`, so the failing branch also copies the whole
`/logs/verifier/clean-benchmark.log` beside it, under the same `archive_detached_log` rule the
training route follows below. The copy is held to half the phase's floor budget, and only a failure
pays for it: a run that passed is already explained by its tail, and a transfer that stalls must
leave the phase time to raise the exit code it is holding.

`TrainVerifier` holds the exit code of a detached driver as the verdict of a branch, and its failure
message quotes only the last kilobytes of `/logs/verifier/<branch>/<kind>-<branch>-driver.log`.
Teardown deletes the pod holding the rest, so a nonzero exit first copies the whole log into
`<trial>/verifier/<branch>/`, and a failed PPO curve preflight copies its own into
`<trial>/verifier/curve-assets/`. The copy is evidence, not a verdict: `archive_detached_log` bounds
the transfer and records an unavailable archive as a warning when it fails or outlasts that bound,
so neither a pod that was already recycled nor a log too large to move can speak over the exit code
an operator has to triage. Cancellation is the one failure it re-raises, because a verifier that lost
its own deadline has no verdict left to protect.

## Training gate verdicts

`training/rl_gate.py` is the pure decision module both training tasks share: `evaluate_curve`
compares the measured curve against the admitted reference under the semantic families the task
contract declares, and the result is written to `<trial>/verifier/gate-result.json`. The status it
returns decides what the reward record can say.

| Status | Meaning | Effect on the score |
| --- | --- | --- |
| `PASS` | Every active family stayed inside its tolerance | The measured speedup is published |
| `FAIL` | A family drifted, a signal was missing, or an exact invariant broke | `reward` is zeroed and the run stays a scored attempt |
| `INCONCLUSIVE` | Nothing could decide: the family set was empty or fully quarantined, a family rule was unreadable, or a mixed or upper-bound error landed in the gray band between `pass_boundary` and `fail_boundary` | Unscoreable, so `_build_rewards` raises for the harness to retry |
| `INFRA_ERROR` | Scheduling, network, or mount failure, which is never the candidate | Unscoreable in the same way, so no score is published |

The performance branch cannot pass the gate, but it can fail it. When a performance manifest
contradicts the contract, `_verify_impl` records the breaches under `performance_contract_failures`
and clears `passed`, and it rewrites the status as `FAIL` only when the gate reached a scoreable
verdict. A breach never converts `INCONCLUSIVE` or `INFRA_ERROR` into a scored zero: the verdict is
kept, the breaches stay in the result as evidence, and scoring still raises for the harness to
retry. `rl_gate.NON_SCOREABLE_STATUSES` is the one definition of those verdicts, so scoring, this
fold, and the offline receipt audit cannot drift apart on which attempt is owed a retry. Every
breach a performance contract can record is tabulated with its cause in
[Performance contract failures](../docs/training.md#performance-contract-failures), because such a
text reaches an operator through the gate result rather than through a traceback.

`infra_error_result` builds the `INFRA_ERROR` verdict for a caller that can attribute such a
failure. No published path emits it from the gate itself: an infrastructure failure aborts the
training run before the curve is compared, and is reported by the funnel receipt above.

Two boundaries keep the candidate and the contract apart. Measured signals are untrusted, so a
measurement whose schema the curve protocol refuses is reported as a candidate `FAIL` carrying the
reason in `exact_failures`. The policy belongs to the task contract, so a
`gate_policy.assets.frozen.sha256` that is not a 64-character lowercase hex digest raises instead of
blaming a candidate, and a family whose boundaries or tolerance floors are not finite non-negative
numbers is reported `INVALID`, which is inconclusive rather than a verdict.

`gate_failure_count` in `reward.json` counts the failures the gate result names, under either
result schema: the per-layer `failure_counts` of the legacy v1 shape, or the `fail_families`,
`exact_failures`, and `performance_contract_failures` lists of `rl-gate-result/2`. Because the
gate result is recorded beside the reward record, `scripts/analysis/audit_sol.py` recomputes both
that count and the verdict from it offline, and reports a receipt that disagrees with its own gate
result as a failure; see [Auditing speedup and SOL scores](../docs/sol-audit.md).

## Optional network preflight

A multi-node training contract may add a `network_preflight` object to `verifier.scoring`, which
makes `TrainVerifier` run `grading/network_preflight.py` once per experiment profile, after the
training environment starts and before the patched service does. It exists so a misconfigured
interface is attributed to configuration or platform evidence instead of surfacing later as a
collective-communication timeout. No published task declares the block, so the default is no
preflight.

| Key | Default | Meaning |
| --- | --- | --- |
| `candidate_env` | the profile's effective `launch_env` | The environment whose network settings are compared |
| `baseline_env` | `{}` | Settings the candidate must match where both declare one |
| `required` | `[]` | Variables that must be present and non-empty |
| `timeout_sec` | `120` | Budget of the `<profile>-network-preflight` phase |

The whole block is validated while `tests/verifier-config.json` loads, so a defect such as a
misspelled key fails before any environment is built rather than hours into a run. The preflight
itself fails only on proof: a missing required variable, a candidate/baseline mismatch, an
interface that a pod reports as absent, or a declared interface with no pod to probe. A missing
optional variable is valid, and an interface name that is not alphanumeric (plus `-` and `_`) is
rejected before it can reach a remote shell. Each decision is written to
`<trial>/verifier/<profile>-network-preflight.json` as a `network-preflight/1` report, and the same
report is the text of the raised `NetworkPreflightError`.
