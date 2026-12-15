# Evaluation and scoring

The agent submits `/logs/submission/submit_oci.tar.gz`. The verifier applies the
OCI layer to a clean engine environment, starts an isolated service, checks
correctness and compliance, and measures the complete task workload.
`task.yaml` is the authoritative task contract.

## Outputs

Harbor writes run results, logs, and verifier artifacts under `jobs/`.
The verifier's `reward.json` records:

| Field | Meaning |
| --- | --- |
| `performance_score` | Measured throughput divided by the selected baseline, subject to request-success checks |
| `reward` | Performance score after correctness and compliance gates |
| `sol_score` | SOL-normalized reward: Oracle = 0.5, analytical SOL = 1 |
| `sol_score_valid` | Whether the SOL-normalization formula is defined |

For a valid run exactly matching its baseline:

```json
{"performance_score": 1.0, "reward": 1.0, "sol_score": 0.5, "sol_score_valid": 1}
```

With `p = reward` and `r = SOL throughput / baseline throughput`:

```text
sol_score = 1 / (1 + (1/p - 1/r) / (1 - 1/r))
```

Failed correctness/compliance checks or zero performance produce `sol_score = 0`.
A failed gate can leave a positive raw `performance_score` while `reward` and
`sol_score` are zero. Infrastructure failures remain errors. Missing or
unconfigured compliance judging is not a pass.

Finite positive SOL scores above 1 are retained. At the formula's pole or a
nonpositive denominator, `reward.json` records `sol_score: null`,
`sol_score_valid: 0`, and a reason; Harbor omits the undefined numeric reward.
A SOL reference at or below baseline is rejected before dispatch.

Compilation freezes the selected hardware, baseline, SOL reference, and hashes
in each run's task snapshot. Resumed runs use that snapshot. Smoke and
calibration runs do not emit formal score pairs.

To recompute these values from a recorded result and compare them with the
frozen contract, run `scripts/analysis/audit_sol.py` as described in the
[audit guide](sol-audit.md).

## Baselines

The supplied H200 baselines are arithmetic means of three complete Oracle
throughput measurements. For video, this means `mean(3600 × 4 / seconds_i)`.
Each receipt records individual measurements, spread, resource conditions,
correctness outcomes, and evidence hashes. Correctness passed for these
measurements; GRM judging was not configured.

The task's `platforms.modal.baseline` selects the baseline file. The supplied
configurations use `runtime.baseline_policy: reuse_resources`, allowing changes
to CPU/memory allocations while preserving model, image, data, and protocol
identities. Set `baseline_policy: strict` to require matching resource conditions.
Single-GPU local mode records its CPU-driver conditions in `baseline-usage.json`.
Reusing a denominator is not a new calibration.

### Recorded, not scored

A contract also carries measurements and notes that nothing reads. They belong to the record an
author and a reviewer read, not to the run, so editing one changes what the contract says about a
measurement rather than what the next run measures.

`bench_serving_random`, `bench_serving_random_ids`, `performance_baseline_random`, and
`performance_baseline_random_ids` are a benchmark client and the throughput it reached on a
random-prompt or random-token-id workload. `performance_baseline_pre_256k_window` is the throughput
a task reached before its measurement window grew. Each of them names a protocol or a dataset its
scored sibling does not, which is what keeps the two apart: a run is always scored against
`performance_baseline`, selected as described above.

Beside that denominator, performance_baseline.gate_reference records what the reference gate
measured during the same calibration run; a scored run is held to the thresholds of `gate` instead.
gate_gsm8k_reference.source and gate_gpqa_reference.source record where a reference gate's
thresholds came from, and bench_serving.bench_timeout_note explains how the benchmark timeout was
arrived at.

`performance_baseline.extra` keeps the measurement detail behind the timing the baseline schema
reads: the digests of the client, configuration, and launch command that produced the denominator,
the requests that completed, and the latencies of that run. A scored run is compared against the
rate alone, so the detail is there for whoever reproduces or questions the measurement. Every
training contract keeps the same field, which [the training guide](training.md) states as well.

Every other field these contracts declare is read by a module of this repository, which
`tests/test_inference_contract_reads.py` holds in both directions — a declared field no module reads
is reported, and so is a recorded field some module has started reading.

## Register a baseline

Run the complete Oracle workload under the intended measurement conditions:

```bash
bash scripts/run/run_task.sh --config configs/harbor-modal-calibrate.yaml \
  --path "tasks/$TASK" --agent oracle
python scripts/calibration/record_harbor_baseline.py jobs/CALIBRATION_JOB
```

Registration requires a complete run, passing quality checks, and cleanup
evidence. It rejects overwriting an existing baseline. Validate a newly
registered denominator with a fresh complete Oracle score run.

Video references are hardware-specific. `platforms.modal.video_calibration`
binds the reference, quality limits, and calibration receipt. Calibration uses
three independent baseline runs, one graph-mode positive control, and eight
predeclared negative families. The fixed 25% separation rule must accept all
positive cases and reject every negative run; a missing gap prevents admission.
The requested and observed GPU/driver must match the reference identity.

For a new video reference, the registration tool also supports a median-of-three
baseline at a new destination:

```bash
bash scripts/run/run_task.sh --config configs/harbor-modal-calibrate.yaml \
  --path tasks/infer-wan2p2ti2v-5b --agent oracle --n-attempts 3 --n-concurrent 1
python scripts/calibration/record_harbor_baseline.py jobs/CALIBRATION_JOB --video-median
```

That option computes `3600 × 4 / median(full-workset seconds)`, including media
delivery. It is a different aggregation from the supplied arithmetic means.

## Phases of a scored run

The verifier opens each stage of a scored run as a phase, and every one is
recorded under `<trial>/verifier/phases/` as a `verifier-phase/1` record. A
trial that ends without a score can therefore be placed at the deadline that cut
it short, rather than only at the message it happened to raise:

| Phase | Budget | What happens |
| --- | --- | --- |
| `serve-environment` | the enclosing verifier phase | The Serve job is created and started on the platform, with the image, resources, and read-only mounts the compiled contract pins |
| `serve-start` | the enclosing verifier phase | The trusted controller, the compiled contract, and the collected submission are uploaded to the Serve job; `verify/delivery/serve_controller.py` applies the OCI layer to the clean engine tree and starts the submission's own launch script on every rank; the port the service answers on is then confirmed to belong to this trial's launch tree |
| `serve-readiness` | `health_timeout_sec` | Nested in `serve-start`: the host polls the health endpoint while re-reading each rank's exit code, so a rank that exits abandons the remaining budget instead of waiting it out. The one in-place relaunch allowed for a transient graph-capture race opens a second phase under this label |
| `benchmark-and-collection` | the enclosing verifier phase | The Benchmark job is attested as unpatched, then the trusted workloads measure the service while a watch checks that no rank has exited |
| `clean-driver` | `poll_budget` | Nested in `benchmark-and-collection`: `verify/inference/clean_benchmark.py` runs detached in the Benchmark job and is polled for its exit code. The budget is the largest benchmark or gate budget the contract declares, never below 5400 seconds, plus 1800 seconds of polling headroom |
| `clean-artifact` | `artifact_budget` | Nested in `benchmark-and-collection`: the driver's log tail, benchmark summary, gate verdict, and any video evidence are downloaded to the host. The budget is 600 seconds, raised for a video-only task that collects media to 3 times the platform's own transfer estimate and capped at 7200 seconds |
| `serve-teardown` | 180 seconds | Serve logs are collected and the Serve job is stopped and deleted. This is a cleanup phase, so it carries its own budget instead of inheriting a deadline an earlier timeout may already have spent |

A nested phase can only shorten the deadline it inherits from the enclosing
`verifier` phase, which the graded verifier opens around the whole trial from
`verifier.timeout_sec` and the trial's own multipliers; see
[Verifier phases and infrastructure receipts](../verify/README.md#verifier-phases-and-infrastructure-receipts)
for how that budget is resolved and what each field of a phase record holds. The
agentic rollout of a gate-only task is not a phase of its own: it is bounded by
`agentic_rollout.rollout_timeout_sec` inside the enclosing `verifier` phase.

## Troubleshooting

A scored inference run has four stages, and each one has its own named rejections:
Harbor collects the submission onto the host, the verifier starts a clean Serve
job and waits for readiness, trusted workloads measure the service, and the
artifacts come back to be scored. Every message below is raised on the host by
the module named beside it, so a failed trial can be placed in one stage without
reading the sources. A trial that raised none of them ran out of a budget
instead, which [Phases of a scored run](#phases-of-a-scored-run) maps to the
stage it was opened for. The training route has its own table in
[training.md](training.md#troubleshooting).

A failure inside the Serve or the Benchmark job is quoted into one of these host
messages rather than replacing it; its own text is in
[Inside the Serve or Benchmark job](#inside-the-serve-or-benchmark-job). A
diagnostic that could not be fetched never replaces the verdict it explains
either: the note takes the place of the log tail, and the exit code beside it
stays the verdict.

| Message | Raised by | Cause and fix |
| --- | --- | --- |
| `Missing verifier artifact:` | `verify/inference/infer_verifier.py` | Harbor collected no submission onto the host, so there is nothing to apply. The message names the expected path under the trial's `artifacts/` directory: either the agent never wrote `/logs/submission/submit_oci.tar.gz` or collection failed |
| `Patched Serve job failed to start controller:` | `verify/inference/infer_verifier.py` | The trusted controller exited nonzero in the Serve job, before any service existed. The quoted detail is whichever stream the controller wrote; its own rejections are tabulated below |
| `Patched Serve job failed to relaunch controller:` | `verify/inference/infer_verifier.py` | The single in-place relaunch, allowed once for a transient graph-capture startup race, also failed. Two consecutive launch failures are read as the submission's |
| `Patched service launch exited (rc=` | `verify/inference/infer_verifier.py` | `/workspace/deploy/rank-0.rc` appeared with a nonzero code while the host was waiting for readiness, so the remaining readiness budget is abandoned at once. The message carries the rank-0 log tail |
| `Patched service did not become ready within` | `verify/inference/infer_verifier.py` | The health endpoint never answered inside `health_timeout_sec` and no rank had exited. Read `serve-rank-0.log`: a long graph capture or a served model name the engine never registered looks like this |
| `per-pod topology mismatch: serve_node_count=` | `verify/inference/infer_verifier.py` | The platform reported fewer, or duplicate, pods than the task requires. The topology is part of the measured result, so the run is not reduced to what was granted |
| `Unable to confirm per-pod rank-` | `verify/inference/infer_verifier.py` | A rank's `rank-<n>.rc` file could not be read, so that rank's state is unknown. It is reported rather than assumed alive, because head health would otherwise mask a dead worker |
| `Patched per-pod rank-` | `verify/inference/infer_verifier.py` | A rank exited nonzero under the per-pod launcher. That path never relaunches; read `serve-rank-<n>.tail.log` and `oci-layer-rank-<n>.json` for the rank the message names |
| `Job only has` | `verify/delivery/patch_eval.py` | The platform granted fewer pods than `serve_node_count` before any upload happened, so the trusted controller was never shipped to a partial cluster |
| `Failed to create` | `verify/delivery/patch_eval.py` | `/logs/verifier` could not be created on the pod the message names, so no trusted file reached it. The quoted detail is whichever stream the shell wrote, and nothing of the submission has run yet |
| `Ray isolation requires the actual head and exact platform pod set` | `verify/delivery/patch_eval.py` | The platform named no head among the pods it granted, or granted a duplicated or larger set than `serve_node_count`. An isolated Ray cluster is attested against this trial's exact pod set, so a substituted pod is rejected before any launch |
| `Static launch_env must not override trusted Ray port/address` | `verify/delivery/patch_eval.py` | The compiled task declares `RAY_PORT` or `RAY_ADDRESS` in `launch_env`. Both are derived per trial from platform port evidence; a static value would point the ranks at another trial's cluster. Remove them from `task.yaml` and rebuild the task |
| `failed on` | `verify/delivery/patch_eval.py` | `Ray isolation <operation> failed on <pod>: <detail>`: the trusted `ray_isolation.py` probe exited nonzero on that pod. The quoted detail is whichever stream it wrote |
| `missing unique result on` | `verify/delivery/patch_eval.py` | `Ray isolation <operation> missing unique result on <pod>`: the probe ran but left other than exactly one `HARBOR_RAY_ISOLATION=` line on stdout, which is what a truncated or interleaved exec stream looks like. No membership is read out of a reply that did not arrive whole |
| `Ray isolation received invalid platform port evidence` | `verify/delivery/patch_eval.py` | The head's allocation did not come back as a platform port slot under the pinned port contract, or the port it names is not compatible with the service port. The Ray address is built from that evidence, so an unverified port is never used |
| `Patched job rank` | `verify/delivery/patch_eval.py` | The controller exited nonzero on one pod of the per-pod launcher. The quoted detail is that pod's controller output |
| `adapter evidence read failed` | `verify/delivery/patch_eval.py` | The runtime adapter evidence a rank writes could not be read back after its controller started. The message is whichever stream the read wrote, and this text appears only when it wrote nothing at all |
| `runtime adapter evidence frame missing or ambiguous` | `verify/delivery/patch_eval.py` | The read answered without exactly one `HARBOR_RUNTIME_ADAPTER=` line, so the rank's evidence did not arrive whole. The adapter is part of the measured setup and is not accepted on a partial reply |
| `runtime adapter evidence identity mismatch` | `verify/delivery/patch_eval.py` | A rank reported another schema, rank, or adapter SHA-256 than the host uploaded, so the code that ran is not the adapter this trial pinned |
| `Unrecognized Ray startup-not-ready result` | `verify/delivery/patch_eval.py` | A rank answered that it is not ready for a reason other than a known startup state. Only a missing GCS process, a missing GCS listener, and a missing raylet process are waited out; anything else is reported rather than retried until the deadline |
| `Ray isolation timed out before complete pod attestation` | `verify/delivery/patch_eval.py` | Ray membership never covered every pod and its GPUs inside the readiness budget, so the cluster could not be attested as this trial's own |
| `Service port ownership check failed` | `verify/delivery/patch_eval.py` | The process listening on the service port is not this trial's launch tree, or ownership could not be verified. A foreign listener would be measured instead of the submission |
| `service_failed rc=` | `verify/grading/service_liveness.py` | A rank's launch process exited while readiness or a driver was still running, and the watch records `service-failure/1` evidence beside the trial. Both of this check's probes name the rank, the exit code, and the tail of `/workspace/deploy/rank-<n>.log`: the per-pod probe names the pod it read that tail on, while a Ray-namespace deployment names the host instead and quotes the tail the rank's own actor returned, prefixed `Ray rank-`. A tail that is empty, or that could not be fetched, reads as the `<no log output>` or `<log tail unavailable` note tabulated below and never replaces the exit code |
| `status unconfirmed:` | `verify/grading/service_liveness.py` | The liveness probe answered with something other than a rank state. The quoted detail is whichever stream the probe wrote, else its exit code. Unlike a confirmed exit this is unconfirmed, so a running driver keeps a bounded grace window to surface its own failure first |
| `probe failed:` | `verify/grading/service_liveness.py` | The per-pod state probe could not be delivered to the pod the message names, on any attempt. That is infrastructure evidence rather than a candidate defect; repeat the trial. A Ray-namespace deployment reports its own transport failure as `Ray status probe failed:` instead, and names no pod |
| `Ray status probe failed:` | `verify/grading/service_liveness.py` | The Ray-namespace probe could not be run on the Serve job at all, so no rank was queried. The quoted detail is the transport error, not a rank's state. This probe asks every rank's actor from one place, which is why it names no pod: the payload it runs is `verify/delivery/ray_service_probe.py` |
| `Ray status missing:` | `verify/grading/service_liveness.py` | The probe ran but did not leave exactly one `HARBOR_RAY_STATUS=` line on stdout, or it exited nonzero. The quoted detail is whichever stream it wrote: a Ray client that could not attach to the cluster, or a rank actor that did not answer inside the probe's own budget, surfaces here |
| `Malformed Ray status` | `verify/grading/service_liveness.py` | The single `HARBOR_RAY_STATUS=` line did not parse as JSON, which is what a truncated or interleaved exec stream looks like. No rank state is read out of a reply that did not arrive whole |
| `Ray status topology mismatch` | `verify/grading/service_liveness.py` | The per-rank Ray probe answered for a different number of ranks than the task declares, or with an entry that is not a rank record at all. A multi-node service counts as deployed only once every rank is attested |
| `Ray status rank mismatch` | `verify/grading/service_liveness.py` | The reply carries one record per rank, but the records do not name the ranks `0` to `n-1`. A duplicated or absent rank leaves one rank's state unread, which is how a dead worker would pass as attested |
| `Ray status invalid process evidence` | `verify/grading/service_liveness.py` | A record reported a `running` flag that is not a boolean, or a `launch_rc` that is neither an integer nor absent. The exit verdict is read from exactly those two fields, so a reply that does not type them is reported as unconfirmed rather than read as healthy |
| `service_identity check failed (` | `verify/inference/infer_verifier.py` | The service answered the declared `service_identity.endpoint_path` with values other than the expected ones, or did not answer it. The observed and expected maps are in `service-identity.json` |
| `Benchmark job engine base commit mismatch:` | `verify/inference/infer_verifier.py` | The Benchmark job's engine checkout is not the pinned base commit. It hosts the trusted measurement, so it has to stay unpatched |
| `Benchmark job initial engine worktree mismatch:` | `verify/inference/infer_verifier.py` | The Benchmark job's engine tree differs from the frozen pre-agent snapshot, so a file changed outside the submitted layer |
| `Clean Benchmark job failed (rc=` | `verify/inference/infer_verifier.py` | The trusted benchmark driver exited nonzero. The quoted tail is the end of its log, archived as `clean-benchmark.tail.log` before the exit code is judged so a passing run keeps it too, and a failure also copies the whole log beside it as `clean-benchmark.log` while the pod still holds it; the driver's own rejections are tabulated below |
| `Agentic rollout failed:` | `verify/inference/infer_verifier.py` | The host-side rollout exited nonzero or wrote no `verdict.json`. The message carries the tail of its combined output |
| `Agentic rollout did not finish within` | `verify/inference/infer_verifier.py` | The rollout exceeded `agentic_rollout.rollout_timeout_sec`. A gate-only task is scored from the verdict that run never produced, so the attempt has to be repeated |
| `launch failed:` | `verify/delivery/patch_eval.py` | `<tag> launch failed: <detail>`: the launch command of a detached driver exited nonzero, so that driver never started. The quoted detail is whichever stream the launcher wrote |
| `invalid terminal receipt:` | `verify/delivery/patch_eval.py` | `<tag> invalid terminal receipt: <marker>`: the driver's `<tag>.rc` file was published for this run but does not carry one exit code between 0 and 255. A measurement is not scored from a receipt that cannot be read |
| `did not finish within` | `verify/delivery/patch_eval.py` | `<tag> did not finish within <n>s`: a detached driver never published an exit code inside its budget. The driver is stopped, and a retry restarts that measurement from the beginning |
| `aborted:` | `verify/delivery/patch_eval.py` | `<tag> aborted: <reason>`: the Serve or the Benchmark environment reached a terminal platform state while a driver was polling. The reason comes from the platform, not from the submission |
| `benchmark summary missing numeric field:` | `verify/inference/infer_verifier.py` | A field scoring reads is absent from `benchmark-summary.json`; neighbouring messages name a field that is not numeric or not finite. The summary is the only measurement scoring trusts, so a partial one is not scored |
| `gate-result.json is not valid JSON:` | `verify/inference/infer_verifier.py` | The collected gate verdict did not parse, which is what a truncated transfer looks like |
| `gate-result.json / benchmark summary gate mismatch` | `verify/inference/infer_verifier.py` | The two copies of the gate verdict, written by the driver from one object, no longer agree. Scoring is the cheapest place to reject a tampered or truncated copy; the post-hoc audit would catch it only after publication |
| `video evidence has missing, duplicate, or out-of-order cases` | `verify/inference/infer_verifier.py` | `video-evidence.json` does not list exactly the declared `case_ids`, in order. The quality verdict is per case, so an unmatched list cannot be scored |
| `video evidence hash mismatch:` | `verify/inference/infer_verifier.py` | A downloaded MP4 does not match the SHA-256 the job published for that case. The neighbouring messages reject a filename that is not the case ID and a digest that is not 64 hex characters |
| `Lite scoring requires a performance baseline` | `verify/inference/infer_verifier.py` | The compiled task carries no `performance_baseline.output_throughput`, so a measured throughput has no denominator. Register one first, as in [Register a baseline](#register-a-baseline) |
| `<log tail unavailable` | `verify/delivery/patch_eval.py` | The exit code quoted beside this note is the verdict; only the log tail explaining it could not be fetched, because the pod was already gone or the exec channel timed out. Triage the exit code |
| `<no log output>` | `verify/delivery/patch_eval.py` | The log of the driver, or of the rank, named by the verdict beside this note was read and carried nothing - whether the host read it off the pod or a Ray-namespace rank returned it inside its own status. A process that printed nothing usually died before its first write, so read what it was asked to run: a rank runs the submission's own `launch.sh` from the submission collected under the trial's `artifacts/` directory, and the layer that rank applied is recorded in `oci-layer-rank-<n>.json`; a driver runs this repository's trusted code against the contract archived as `verifier-config.json` |
| `, no output` | `verify/delivery/patch_eval.py` | `rc=<n>, no output`: the failing remote command wrote to neither stream, so its exit code is quoted where its output would be |
| `default pod` | `verify/delivery/patch_eval.py` | The rank named this way was probed on the job's only pod, which a single-node topology addresses without naming. No pod is called that; a multi-node message names the pod itself |

## Inside the Serve or Benchmark job

The two jobs run trusted code shipped from this repository, not the submission's
code, and neither raises on the host. The controller's rejections reach an
operator through `Patched Serve job failed to start controller:`, and the
benchmark driver's through `Clean Benchmark job failed (rc=`; both are rows of
[Troubleshooting](#troubleshooting) above. Messages from the launched engine
itself are not here: those are the submission's own output, and they land in
`serve-rank-0.log` on a single-node trial, or in one bounded
`serve-rank-<n>.tail.log` per pod once the task serves on more than one.

| Message | Raised by | Cause and fix |
| --- | --- | --- |
| `Submission metadata missing required fields:` | `verify/delivery/serve_controller.py` | The collected `patch-metadata.json` carries no `base_commit`, no `baseline_tree`, or neither digest. Collection writes all of them, so a missing one means the artifact was rebuilt by hand |
| `Engine base commit mismatch: expected=` | `verify/delivery/serve_controller.py` | The Serve job's engine checkout is not the commit the submission was produced against, so the layer would apply to a different tree |
| `Engine initial worktree mismatch:` | `verify/delivery/serve_controller.py` | The Serve job's engine tree differs from the frozen pre-agent snapshot before anything is applied; the job did not start clean |
| `Submission SHA256 mismatch: expected=` | `verify/delivery/serve_controller.py` | The uploaded artifact is not the one collection hashed. Only the collected bytes are scored |
| `OCI layer applier reported layer_sha256 mismatch:` | `verify/delivery/serve_controller.py` | The applier read a different layer archive than the metadata pins |
| `OCI layer diff_id mismatch: expected=` | `verify/delivery/serve_controller.py` | The applied layer's uncompressed digest is not the submitted one, so the extracted files are not the submitted files |
| `Submission did not provide launch script:` | `verify/delivery/serve_controller.py` | The layer applied but carries no launch script at the declared path. The service is started only through that script |
| `Service process failed to start:` | `verify/delivery/serve_controller.py` | The launch script was executed and the process was gone when the controller checked. The quoted record holds the rank and its evidence paths; the engine's own output is collected beside the trial as `serve-rank-0.log`, or as `serve-rank-<n>.tail.log` for the rank the record names when the task serves on more than one pod |
| `launch_env cannot override trusted dynamic port:` | `verify/delivery/serve_controller.py` | A task declared `HARBOR_SERVICE_PORT`, `HARBOR_DIST_PORT`, or `RAY_PORT` in `launch_env`. Those are allocated per trial; a static value would collide or point at another trial's service |
| `HARBOR_SERVICE_PORT must be injected by head` | `verify/delivery/serve_controller.py` | A worker rank started without the port the head allocated. The neighbouring message rejects a missing `HARBOR_DIST_PORT` the same way, rather than guessing a port |
| `Ray GCS did not become ready within 15 minutes:` | `verify/delivery/serve_controller.py` | The head's Ray GCS never accepted a connection, so no worker could join |
| `Timed out after 15 minutes waiting for` | `verify/delivery/serve_controller.py` | Fewer Ray nodes registered than the topology requires. The multi-node service is launched only on a complete cluster |
| `bench_serving failed with exit code` | `verify/inference/clean_benchmark.py` | The vendored `bench_serving` run exited nonzero; its complete log follows the exit code. A service that stops answering mid-measurement surfaces here first |
| `bench_serving wrote no results:` | `verify/inference/clean_benchmark.py` | The run produced an empty result file, so there is no measurement to summarize |
| `arrival scheduling must be set by bench_serving.arrival_mode, not extra_args` | `verify/inference/clean_benchmark.py` | A task passed `--request-rate` or `--use-trace-timestamps` through `extra_args`. Arrival is part of the measured protocol and is declared, not smuggled |
| `Unknown gate.kind:` | `verify/inference/clean_benchmark.py` | The compiled `gate.kind` names an evaluator this driver does not ship. Rebuild the task with `python -m schemas.build tasks/<task>/` |
| `Fixed window did not end cleanly:` | `verify/inference/clean_benchmark.py` | A C1 fixed window ended in neither `deadline` nor `completed`; the status, error type, and error follow. Only a clean window is a measurement |
| `Fixed window contains failed, cancelled, or unfinished requests` | `verify/inference/clean_benchmark.py` | The window recorded a failure, a cancellation, or a still-running request. Tokens from an incomplete window would inflate the throughput |
| `Fixed window exceeded configured num_prompts limit` | `verify/inference/clean_benchmark.py` | The window selected more requests than the declared `num_prompts`, so it is not the declared workload |
| `Fixed window throughput disagrees with tokens/elapsed recomputation` | `verify/inference/clean_benchmark.py` | The reported `output_tps` is not the received tokens divided by the measured wall time. The driver scores its own recomputation, never a reported rate |
| `Fixed window arrival/protocol disagrees with configuration` | `verify/inference/clean_benchmark.py` | The window recorded a different arrival mode or measurement protocol than the task declares. Two arrival modes are two different workloads |
