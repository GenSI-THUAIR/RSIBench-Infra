# Train on your own H20 cluster

The two H20 training tasks are scored on a cluster you supply. Neither inference route reaches
them: they declare no `platforms` section, so `scripts/release/build_standalone_bundle.py` refuses
to bundle them, and the Modal lite provider is refused by name because it does not implement H20
training environments. Instead a run configuration declares a `runtime.training` section,
`schemas/training_run.py` compiles it into an isolated task snapshot, and
`verify/training/train_verifier.py` grades that snapshot through two isolated experiment branches.

This page is the operator procedure for that route: what your environment provider has to
implement, what the run configuration may and may not set, what the compiler checks before
anything is dispatched, and what the verifier leaves behind. `tasks/<task>/task.yaml` is still the
contract; where this page disagrees with it, this page is the defect.

## Task requirements

| Requirement | `train-mimo-7b-sft-fp8` | `train-qwen3-4b-longctxgrpo` |
| --- | --- | --- |
| Training kind | `sft` | `rl` |
| Curve gate protocol | `train-curve/1` | `rl-curve/5` |
| Nodes per experiment | `1` | `2` |
| GPUs per node | `8` | `8` |
| Gate driver | `train_curve_driver.py` | `rl_curve_driver.py` |
| Performance driver | `sft_perf_driver.py` | `rl_perf_driver.py` |
| Readiness budget, seconds | `1800` | `5400` |
| Driver budget, seconds | `14400` | `43200` |
| Baseline denominator, step/hour | `1788.3229785674812` | `3.2572579510865967` |
| Timed steps behind the denominator | `106` | `3` |
| `parallel_experiments` | `true` (the default) | `false` |

Both tasks allocate `NVIDIA_H20` GPUs, serve the SkyRL Tinker API from an engine tree at
`/skyrl-workspace/SkyRL` inside the container, become ready on `GET /api/v1/healthz` answering HTTP
200, and are handed the candidate's work as the OCI layer `submit_oci.tar.gz` that
`solution/solve.sh` packs. Each branch runs in its own training job: the gate branch replays a
frozen optimizer curve and decides correctness, the performance branch runs the timed workload and
decides throughput, and neither can borrow the other's result. The per-task contracts, pinned
revisions, and asset digests live in `tasks/train-mimo-7b-sft-fp8/README.md` and
`tasks/train-qwen3-4b-longctxgrpo/README.md`.

## 1. Implement a cluster environment provider

`environment.import_path` names a subclass of `MLPlatformEnvironment`
(`harbor_envs/abstract_mlplat/mlplatform_base.py`). This repository ships no provider that can run
these tasks: the cluster request, container image, asset mounts, and credentials are yours, and
none of them belongs in a public contract.

Beyond the ordinary exec channel, `TrainVerifier` asks the provider for exactly one thing — a
second, unstarted environment that hosts the training job of one experiment branch:

```python
def create_evaluation_environment(self, *, task, trial_paths, logger,
                                  profile=None, mode='score', runtime=None, scoring=None):
    """Return an unstarted training environment sized for this experiment profile."""
```

`profile` is the `ExperimentConfig` the task declared, and it carries everything the provider needs
to size and label the job:

| Field | What the provider does with it |
| --- | --- |
| `name` | `gate` or `performance`; label the job with it, because both branches can be alive at once |
| `nodes`, `gpus_per_node` | Size the job; the verifier recounts the topology through `role_pod_names()` and aborts the branch when the platform reports a different one |
| `environment_request_env` | The name of the variable your provider reads its own cluster create request from |
| `readiness_timeout_sec`, `driver_timeout_sec` | Verifier phase budgets; a provider neither shortens nor extends them |
| `overrides` | Already merged into the per-branch verifier configuration; the provider ignores them |

The contract never carries a cluster request — it only names the variable that does. Both published
tasks declare `environment_request_env: HARBOR_TRAIN_CREATE_REQUEST`, and what that variable holds
is entirely your platform's business.

Everything else is the ordinary platform surface: `start(force_build=False)`,
`service_endpoint(port)`, `role_pod_names()` on a multi-node branch, `exec`, `upload_file`,
`download_file`, and `stop(delete=True)`. Teardown also tries to download each branch's rank-0
deployment log; a failure there is logged and never blocks teardown, so it costs evidence rather
than the run.

Mounts are pinned by absolute path, not by volume name. The model path, the dataset path, the
checkpoint root, and the three `gate_policy.assets` paths are hashed into the workload and
candidate configuration fingerprints the gate compares, so your job has to make those exact
absolute paths resolve. Mounting the same bytes elsewhere and rewriting the path changes the
fingerprint, and the gate reports the mismatch instead of the speedup.

## 2. Write the run configuration

```yaml
jobs_dir: jobs
n_attempts: 1
n_concurrent_trials: 1
agents:
- name: oracle
environment:
  import_path: your_cluster_provider:H20TrainingEnvironment
  delete: true
tasks:
- path: tasks/train-mimo-7b-sft-fp8
runtime:
  training:
    driver_env:
      HARBOR_TRAIN_CREATE_REQUEST: '{"image": "your-registry/skyrl-h20:pinned", "mounts": ["your-volume:/mnt/assets"]}'
    task_env:
      NCCL_SOCKET_IFNAME: your-interface
```

Keep this file out of `configs/`. The `configs` group of
`scripts/release/check_repo_health.py` requires every configuration tracked there to name an
environment module that is tracked too, and your provider is not part of this repository. `jobs/`
is ignored by Git and is a good place for it.

| Section | Owner | Contents |
| --- | --- | --- |
| `environment.import_path` | you | The provider module and attribute; a value without `:` is refused, and so is the Modal lite provider |
| `runtime.training.driver_env` | you | Variables merged into `verifier.environment.env` — the trusted verifier environment, which creates the training jobs and runs the drivers |
| `runtime.training.task_env` | you | Variables merged into `environment.env` — the training job's own environment |
| `tasks` | you | Exactly one local task path; a second entry, an extra key such as `name`, or a `datasets` list is refused |
| `verifier` | the task | Only `verify.training.train_verifier:TrainVerifier`, with no `kwargs`; this route has no smoke or calibration mode |
| `environment.override_*` | the task | Refused: training hardware must match `task.yaml` |
| `runtime.resources`, `runtime.baseline_policy`, `runtime.evaluation_mode` | the task | Refused: on this route `runtime` may hold only the `training` section |

Both variable blocks are string-to-string mappings, and neither may replace a variable the contract
already declares: a collision is refused by name instead of quietly changing the graded run. Only
the key names are recorded afterwards, because a value may carry a credential.

## 3. Compile the run offline

```bash
bash scripts/run/run_task.sh --config jobs/h20-training.yaml \
  --path tasks/train-mimo-7b-sft-fp8 --print-config
```

`scripts/run/run_task.sh` passes the Modal inference configuration first and the Harbor CLI applies
the last `--config`, so your file decides the run. `--print-config` resolves everything and
dispatches nothing, which is the cheapest way to see what the compiler produced.

Every rejection is raised before the snapshot directory exists, so a refused configuration leaves
nothing behind. A configuration that compiles writes two things:

| Path | Contents |
| --- | --- |
| `<work>/tasks/<task>/` | The snapshot: `task.yaml` with your variables merged in, copies of `environment/`, `solution/`, and `tests/`, and the artifacts `schemas/build.py` compiles from them |
| `<work>/sources.json` | The provenance record: source path, SHA-256 of the source and of the compiled `task.yaml`, snapshot path, provider import path, training kind, whether verification is disabled, and the injected key names |

`<work>` defaults to `jobs/.compiled-training/training-<random>` under the run root, so the task
tree is only read and hashed, never written to.

Compilation also loads the compiled `tests/verifier-config.json` through the verifier's own strict
loader. A contract defect — a section the loader reads that the contract never declares or declares
as something other than a JSON object, a driver name the protocol does not expect, a readiness block
with no acceptable status, a gate and performance pair whose critical configuration fingerprints
differ, or a recipe still pending real-cluster calibration — is therefore reported here rather than
hours into a cluster run. The first of those names the section an author has to fix and every field
it owes at once, so a block left out of a `verifier.scoring` recipe reads as that block rather than
as whichever read of it the loader happened to reach first. The two gate blocks of a curve recipe,
`verifier.scoring.gate_policy` and `verifier.scoring.gate`, are read for what they owe by the curve
protocol rather than by the loader, so the same naming holds for the per-branch copy of the contract
a trusted driver is started with inside a pod, where no loader runs in front of it. The admission
receipt nested in that policy, `gate_policy.admission`, is read the same way and named under the
policy that carries it: a scored contract owes it the verdict a run is refused on and the
identifier its calibration asset is bound to. A recording run reaches no admission receipt,
no asset, and no threshold, and owes only the fields every route reads: the pinned protocol version,
the identity, and the schedule of the policy, and the replay size and step count of the gate.

A published contract also records facts no reader of it reaches. `recipe` pins the upstream recipe,
revisions, and image state the task was built from. `gate_policy.calibration_source` argues in prose
how the admitted thresholds were calibrated, and `readiness.note` why the service answers when it
does. `dataset.subset` names the upstream dataset configuration a staged file came from,
`dataset.epoch_count` how many epochs it covers, and `dataset.parquet_sha256` the digest of the
Parquet twin of a prompt file a run reads as JSONL and is held to `jsonl_sha256` for.
`performance_baseline.extra` keeps the measurement detail behind the timing its schema reads.
`checkpoints_base` and `record_durable_root` name the directories a run keeps checkpoints under and
an operator records curve assets into; the first reaches a job as the `HARBOR_CHECKPOINTS_BASE` its
branch exports, and the second is handed to the recorder as an argument.
`gate_policy.retry_on_inconclusive` is recorded as zero because no route replays an inconclusive
verdict: one ends the trial, and repeating the attempt is an operator's decision. Editing any of
these changes what the contract says about a run rather than what the run does. Every other field
these contracts declare is read by a module of this repository, which
`tests/test_training_contract_reads.py` holds in both directions — a declared field no module reads
is reported, and so is a recorded field some module has started reading.

## 4. Launch the scored run

Drop `--print-config` to dispatch. Before either branch starts, the verifier collects the
candidate's `submit_oci.tar.gz` and `patch-metadata.json` and verifies the clean baseline of the
engine tree, so a submission that rewrote tracked engine sources is rejected before any GPU is
held. Each branch then opens its own phases, every one of which is recorded under
`<trial>/verifier/phases/` as a `verifier-phase/1` record:

| Phase | Budget | What happens |
| --- | --- | --- |
| `<profile>-environment` | the enclosing verifier phase | The training job is created and started, while the trusted driver bundle is uploaded to `/logs/verifier/<profile>` in parallel |
| `<profile>-network-preflight` | `network_preflight.timeout_sec` | Nested in the `verifier` phase: only when the contract declares the optional block; no published task does |
| `<profile>-readiness` | `readiness_timeout_sec` | Nested in the `verifier` phase: the patched service is started and polled until it answers the readiness path, then port ownership is asserted |
| `<profile>-driver` | `driver_timeout_sec` | Nested in the `verifier` phase: the trusted driver runs detached against the service endpoint |
| `<profile>-artifact` | 600 seconds | Nested in `<profile>-driver`: the driver's output file is downloaded to the host, so these 600 seconds are a ceiling that whatever the driver phase has left cuts down |
| `<profile>-teardown` | 180 seconds | Rank-0 logs are collected and the training job is stopped and deleted. This is a cleanup phase, so it carries its own budget instead of inheriting a deadline an earlier timeout may already have spent |

The gate branch validates the admitted curve assets before its training job starts, so an asset
that is not admitted fails fast. A nested phase can only shorten the deadline it inherits from the
enclosing `verifier` phase; see
[Verifier phases and infrastructure receipts](../verify/README.md#verifier-phases-and-infrastructure-receipts).

## 5. Read what the verifier recorded

| Path | Contents |
| --- | --- |
| `reward.json` | The score record |
| `gate-result.json` | The gate verdict, including `performance_contract_failures` when the performance branch contradicted the contract; see [Performance contract failures](#performance-contract-failures) |
| `gate/gate-signals.json` | The measured curve the gate driver published |
| `performance/performance-summary.json` | The timed-step summary the performance driver published |
| `<profile>-verifier-config.json` | The flat per-branch configuration both the controller and the driver read |
| `<profile>-rank-0.log` | Rank-0 deployment log of each branch |
| `<profile>/<kind>-<profile>-driver.log` | The whole driver log of a branch whose driver exited nonzero, copied off the pod while it still existed; absent after a clean exit |
| `curve-assets/curve-preflight.log` | The same copy for a failed PPO curve preflight |
| `phases/` | One record per phase above |

All of them live in `<trial>/verifier/`. The score record carries the training reward keys:

| Key | Meaning |
| --- | --- |
| `reward` | The measured speedup when the gate passed, `0.0` when it failed |
| `speedup` | `steps_per_hour` divided by `baseline_steps_per_hour`, published whether or not the gate passed |
| `gate_passed`, `gate_status` | The gate verdict as a flag and as its name |
| `gate_failure_count` | How many failures the gate result names |
| `steps_per_hour` | `timed_step_count` times 3600, divided by `timed_steps_sec` |
| `timed_steps_sec`, `timed_step_count` | What the performance driver measured |
| `baseline_steps_per_hour`, `baseline_timed_steps_sec` | The contract denominator, and the seconds it implies for the same step count |
| `deploy_success` | `1`; a branch that never deployed raises instead of being scored |

A gate verdict of `INCONCLUSIVE` or `INFRA_ERROR` is not a score. Scoring raises
`Gate status ... cannot be scored and must be retried by the harness`, the trial ends with no score
record, and the harness retries it instead of publishing a zero. A `FAIL` verdict is a scored
attempt whose `reward` is zero. A performance branch that contradicted the contract turns a verdict
the gate did reach into such a failure, but it cannot settle one the gate never reached: the
breaches are recorded in `gate-result.json` either way, and a retryable verdict stays retryable
instead of being published as a zero.
[Training gate verdicts](../verify/README.md#training-gate-verdicts) describes each status and what
counts as a failure.

`scripts/analysis/audit_sol.py` reprices a recorded training result offline: it divides the recorded
`steps_per_hour` by the `step/hour` denominator of the run's own frozen contract, checks that
denominator against the one `task.yaml` declares, and recomputes `gate_passed` and
`gate_failure_count` from the `gate-result.json` recorded beside the reward record. A curve cannot
be replayed offline, but the verdict and the failure count are derived from that one object, so a
receipt that disagrees with it — or that published a score for an `INCONCLUSIVE` or `INFRA_ERROR`
gate — is reported as a failure. Both checks are skipped when the result carries no gate result.
See [Auditing speedup and SOL scores](sol-audit.md).

## Recording and admitting curve assets

A gate compares the candidate's curve against the frozen, reference, and calibration assets that
`gate_policy.assets` names by path and digest. Producing a new set is a cluster procedure, not a
scoring one:

| Step | Tool |
| --- | --- |
| Record an unadmitted curve on a real cluster, optionally with a negative control | `scripts/calibration/train_record_curve.py` |
| Compare FP8 against BF16 quality before admitting an SFT curve | `scripts/calibration/compare_sft_precision.py` |
| Admit a recorded SFT curve against a task contract and a run manifest | `scripts/calibration/admit_sft_curve.py` |
| Register a measured throughput denominator | `scripts/calibration/record_harbor_baseline.py` |

Recording needs a relaxed admission check, which is why `verifier.disable` exists on this route and
why such a run can never be a result: the compiler records `verifier_disabled` in `sources.json`,
and a run with verification switched off produces no score record at all. Harbor reads the flag
through its own parser, so every spelling it accepts as enabled still refuses an uncalibrated
recipe.

## Performance contract failures

The performance branch cannot pass the gate, so the checks it fails are not raised: each one is a
string a contract **returns**, and `_verify_impl` collects them under
`performance_contract_failures` in `gate-result.json`. The list clears `passed`, is counted by
`gate_failure_count`, and turns a verdict the gate did reach into `FAIL`. A breach therefore leaves
a complete score record behind rather than aborting the trial, which is why its text is in the
result and not in an exception.

Three modules contribute to the list: the SFT manifest contract, the RL manifest comparison
`TrainVerifier` performs itself, and the RL per-step requirements the trusted driver bundle ships.
Every text below names the key, the measured value, or the step it is about, so the quoted fragment
is the stable part.

| Failure | Recorded by | Cause and fix |
| --- | --- | --- |
| `execution_manifest.` | `verify/training/sft/sft_performance_contract.py` | A declared fact of the manifest disagrees with the contract; the message names the key, the measured value, and the expected one. Both training kinds compare their manifests this way, the RL copy in `verify/training/train_verifier.py` |
| `profile config missing workload` | `verify/training/sft/sft_performance_contract.py` | The per-branch configuration lost its `workload` or `dataset` section, so nothing could be compared. That is a contract defect rather than a submission one; recompile the run. The RL comparison records the same text without `/dataset` |
| `is missing the fields this comparison reads` | `verify/training/sft/sft_performance_contract.py` | `<section> is missing the fields this comparison reads: <the ones it missed>`: a section of the per-branch configuration declares none of a field this comparison measures the manifest against, and the section is named because several of these field names belong to more than one of them. The frozen `dataset.input_token_count` and `dataset.supervised_token_count`, and the `dataset.image_count` and `dataset.image_token_count` a processor-rendered dataset adds, are read by no other module, so a contract declaring none of them is one every route of the branch accepts and this comparison reaches once a whole timed window has been paid for. That is a contract defect; declare the counts the freezing step measured and recompile the run |
| `summary.step_seconds must hold` | `verify/training/sft/sft_performance_contract.py` | The driver published no per-step time list, a list of the wrong length, or a time that is negative or not finite. The scored total is only credible beside the step times it sums |
| `summary.timed_steps_sec is not a positive measurement` | `verify/training/sft/sft_performance_contract.py` | The scored total is missing, not a number, not finite, or not positive. It is the denominator of `steps_per_hour` |
| `is smaller than the sum of individual step times` | `verify/training/sft/sft_performance_contract.py` | The scored total is less than the step times published beside it, so some timed work fell outside the measurement. The RL requirements record the same breach without the `summary.` prefix |
| `summary.warmup_step_count` | `verify/training/sft/sft_performance_contract.py` | The branch ran a different number of warmup steps than the workload declares. Warmup is excluded from the measurement, so changing it changes what was timed |
| `SFT dataset_validation does not cover the declared validation range` | `verify/training/sft/sft_performance_contract.py` | `sft_validation_steps`, or `dataset.validation_steps`, is not an integer covering the executed steps, or the driver published a different number of validation batches than it asks for |
| `SFT dataset_validation per-batch Datum/token counts are invalid` | `verify/training/sft/sft_performance_contract.py` | A validation batch holds a Datum count other than `batch_size`, a negative count, or a supervised token count that is zero or larger than its input token count |
| `disagrees with frozen dataset` | `verify/training/sft/sft_performance_contract.py` | The validation batches sum to a different token or image count than the frozen dataset declares; the message names the key. Re-stage the dataset the contract froze |
| `performance summary missing execution_manifest` | `verify/training/train_verifier.py` | The performance driver published no manifest, so not one contract fact could be checked. The SFT contract records the same text |
| `performance summary recorded` | `verify/training/train_verifier.py` | A branch that dropped rollouts published a different number of step records than `warmup_steps` plus `timed_steps`, so the expected optimizer substep count cannot be rebuilt from them |
| `summary.timed_step_count does not match performance workload` | `verify/training/train_verifier.py` | The branch timed a different number of steps than the workload declares. The denominator belongs to that exact step count |
| `Curve Gate/Performance candidate config fingerprint mismatch` | `verify/training/train_verifier.py` | The branches reported different candidate configuration fingerprints, so the correctness verdict and the measurement describe different submissions |
| `Gate and Performance did not use the same verified patch SHA256` | `verify/training/train_verifier.py` | The branches did not run the same submission; a stale layer was left on a node |
| `FP8 coverage result missing` | `verify/training/train_verifier.py` | A branch of an FP8 task published no coverage result; any coverage failure it does publish is recorded here too, prefixed with the branch name. Only `train-mimo-7b-sft-fp8` declares the `fp8_coverage` block the audit needs |
| `performance requirements: missing complete timed step records` | `verify/training/rl/rl_performance_contract.py` | `summary.timed_steps` is absent or holds a different number of records than `workload.timed_steps` |
| `nonconsecutive step index` | `verify/training/rl/rl_performance_contract.py` | A record's `step` is not `warmup_steps` plus its position in the list. The records must be the consecutive timed steps |
| `missing finite positive elapsed_sec` | `verify/training/rl/rl_performance_contract.py` | A timed record published no usable duration |
| `elapsed_sec=` | `verify/training/rl/rl_performance_contract.py` | `timed_steps[<i>]: elapsed_sec=<seconds> exceeds <limit>`: a timed step took longer than `performance_requirements.max_step_seconds`, which is `1800` on the published task. A step that slow is a different workload |
| `: expected` | `verify/training/rl/rl_performance_contract.py` | `timed_steps[<i>].<key>: expected <n>, got <m>`: one of `rollout_count`, `datum_count`, `dropped_rollout_count`, or `substep_count` disagrees with the workload, which is what a shrunk batch or a dropped rollout looks like here |
| `missing or invalid actual prompt/response lengths` | `verify/training/rl/rl_performance_contract.py` | A step published no unpadded prompt and response length pairs, the wrong number of them, or a pair over the prompt or response cap |
| `long sequence coverage` | `verify/training/rl/rl_performance_contract.py` | Fewer sequences reached `min_sequence_tokens` than `min_long_sequences` requires. The long-context workload is what is being measured, so a shorter one is not a faster run of the same task |
| `median actual length below` | `verify/training/rl/rl_performance_contract.py` | The median unpadded length fell under the optional `min_median_sequence_tokens` floor |
| `response token accounting mismatch` | `verify/training/rl/rl_performance_contract.py` | The step's `response_token_count` disagrees with the lengths it published beside it |

A defect in the `performance_requirements` block itself blames the contract rather than the branch,
so it is raised instead of recorded; those rejections are in [Troubleshooting](#troubleshooting).
`require_frozen_coverage` applies the same length requirements to the frozen correctness batches, so
a frozen asset that no longer meets them fails the gate driver instead of the performance branch.

## Troubleshooting

Each message below is raised before or during a run by the module named next to it. A breach the
performance branch records instead of raising is in
[Performance contract failures](#performance-contract-failures).

Two of these modules also serve the inference route, and the rows below cover the branches a
training run reaches in them. A failure of a branch only the inference verifier starts - the Ray
namespace probe that asks every rank at once, for one - is tabulated in
[evaluation.md](evaluation.md#troubleshooting) instead.

Every refusal the offline compiler can produce has a row here, because each one is a verdict on the
run configuration or the task path you wrote: nothing is launched and nothing is written until the
configuration resolves, so a row is the whole fix. The rows quoting `schemas/training_run.py` are
the refusals of [step 3](#3-compile-the-run-offline).

Every rejection of the shared baseline schema has a row here as well. Both routes validate the
`performance_baseline` block of a contract through it, and this route reaches all of them, because
the host verifier imports both of its entry points: each one is a verdict on the block a task author
wrote, reported by the compiler while it reads `task.yaml` and again by the verifier while it loads
the compiled contract of the trial. Nothing is scored against a denominator that was not measured,
which is why an uncalibrated draft is refused rather than defaulted, and why a rate and the seconds
recorded beside it have to agree. The rows naming `gate.kind` and an inference `timed_step_count`
are the branch that reads an inference baseline, which a training contract reaches only while its
scoring block does not declare `verify.training.train_verifier:TrainVerifier`.

Every failure of a run the host verifier reports has a row here as well. That module rejects two
different things, and the exception each `raise` builds says which: a `RuntimeError` or a
`FileNotFoundError` ends the trial over the run itself - an artifact the trial never collected, a
topology the platform did not grant, a remote command that failed, a driver that exited nonzero, or
a gate verdict the harness still owes a retry - and each one leaves evidence beside the trial, so a
row can say where to read it. A `ValueError` or a `TypeError` from the same module is a verdict on
the compiled `tests/verifier-config.json` a task author wrote, which step 3 already reports before
any cluster is held; one of those has a row anyway, because two experiment blocks that each look
right on their own can still produce it.

The multimodal SFT renderer the processor-rendered branch drives is split the same way, by the
exception each `raise` builds. `UntrainableSample`, the class that module defines, says the record
itself cannot be supervised: it renders longer than `dataset.max_length`, or it carries no assistant
target tokens. Whoever freezes a dataset catches that class to drop the record, so a scored run
meeting it means the frozen asset still holds one the freezing step should have dropped - a fix on
the dataset, which is what a row can say, and every one of them has a row here. A plain `ValueError`
from the same module is a verdict on the staged asset or on the trusted caller instead: two
descriptions of one sample disagree - the processor the model directory holds against the one
`dataset.processor_files` pins, the frozen pixels against the tokens they expand into, a rebuilt
request against the targets beside it - or a record carries nothing the renderer can read where its
frozen pixels belong. Three of those have rows below because re-staging is the fix; this table does
not claim that side completely.

The shape every turn is read by is held one step earlier, in the loader, which is the last step that
still knows the row a turn came from: the rows quoting a conversation turn or a content part are
raised against both renderers' records and name the dataset row, the turn, and the part. The content
of a turn is held there to the two shapes the renderers read - a string for the text renderer, a
list of parts for the processor one - for the same reason: the processor renderer walks only the
turns it can index, so a turn of any other shape would reach an operator as a record carrying no
images, which names neither the turn nor what is wrong with it.

Every refusal the SFT gate driver builds has a row here as well. That driver is shipped into the
Train job and started as a command: it replays a schedule frozen before the submission existed and
recomputes every objective in float64 on trusted CPU out of the engine's own per-datum logprobs, so
each refusal says either that the admitted asset is not the one the configuration asks for, or that
the forward output the engine handed back cannot be scored. Both end a replay that is already
holding the cluster, and the receipt for either is the driver log archived beside the trial, which
is why each one is tabulated rather than left to a traceback. The rows naming an `opd` or `swe`
replay, and the one naming the agent protocol digest, are reachable only on those training kinds,
which neither published contract declares. The RL gate driver recomputes the same
importance-sampling objective and refuses in the same words, so those rows read for either driver.

Every refusal the trusted SFT driver builds has a row here as well. It is the trusted side of every
SFT run, imported by its flat payload name from everything that touches one: the performance driver
the Train job starts, the curve driver that records a replay, the host contract that reads the
summary back, and the calibration recorder that froze the replay window in the first place. It reads
the frozen records, renders and masks each one itself, and recomputes every loss and learning rate
rather than reading what the engine reports, so each refusal says either that a staged asset is not
the one the configuration pins, that a frozen record cannot be rendered, or that the engine's answer
cannot be scored. It builds `TypeError` beside `ValueError`, but the class names the shape of the
defect rather than the reader - a value of the wrong type against a value outside the contract - and
either one ends the same replay and lands in the same driver log, so this table claims the module
whole. The rows naming a line of a JSONL dataset read only for a dataset frozen in that layout, and
the ones naming a column or a row only for the Parquet layout both published contracts declare; the
chat-template rows read only for the `hf_chat_template` renderer both of them select. The five rows
quoting the learning-rate schedule read on the host as well, where the performance contract
recomputes every rate through the same function before comparing it with the one the branch
published.

Both published contracts set `ray_isolation: true`, so starting a branch also means attesting an
isolated Ray cluster against that branch's exact pod set, on one node as well as on two; the rows
quoting `Ray isolation` are that stage. The three rows about runtime adapter evidence arise only
while a contract pins a `runtime_adapter`, which neither published training contract does.

| Message | Raised by | Cause and fix |
| --- | --- | --- |
| `Training requires an explicit environment provider import_path` | `schemas/training_run.py` | `environment.import_path` is missing or is not a `module:attribute` pair. There is no default provider for this route |
| `The Modal lite provider does not implement H20 training environments` | `schemas/training_run.py` | The configuration selected the inference adapter, usually by passing `--env modal`. Select your own provider instead |
| `Training runtime only accepts the training section` | `schemas/training_run.py` | `runtime` also carries `resources`, `baseline_policy`, or `evaluation_mode`. Those belong to the inference route |
| `runtime.training only accepts task_env/driver_env` | `schemas/training_run.py` | A key such as `launch_env` was written under `runtime.training`. Launch variables are owned by `task.yaml` |
| `Training environment variables must be string mappings` | `schemas/training_run.py` | A value is a number or a boolean. Quote it; the environment of a process is strings |
| `may not replace variables task.yaml declares` | `schemas/training_run.py` | A caller variable collides with one the contract declares. Rename yours: the contract's value is part of what is graded |
| `Training hardware must match task.yaml; resource overrides are forbidden` | `schemas/training_run.py` | An `override_gpus` or `override_cpus` field was set. The topology is part of the measured result |
| `Training runs require exactly one explicit task path` | `schemas/training_run.py` | The configuration lists two tasks, a `datasets` entry, or an extra key beside `path`. Launch one task per run |
| `Unknown training run fields:` | `schemas/training_run.py` | A top-level key of the run configuration is not a Harbor `JobConfig` field; the message lists the keys. A setting this route owns belongs under `runtime.training`, and one the contract owns belongs in `task.yaml` |
| `Training runs require TrainVerifier without inference mode overrides` | `schemas/training_run.py` | A `verifier.import_path` or `verifier.kwargs` from an inference configuration survived. Remove them; there is no mode to choose |
| `No task.yaml under the configured training task path:` | `schemas/training_run.py` | The directory `tasks[0].path` names holds no contract; the message prints the path it resolved to. A task path is read relative to the repository root, not to the directory the runner was invoked from |
| `runtime.training cannot compile it` | `schemas/training_run.py` | The task path names an inference task. Launch it through the inference route |
| `Training compilation only supports` | `schemas/training_run.py` | The contract declares a `training_kind` this route cannot grade; the message prints the kinds it can and the one it read. Only `sft` and `rl` curves are scored |
| `Training recipe is pending real-cluster calibration and cannot be scored` | `schemas/performance_baseline.py` | The contract has no measured denominator yet. Record one before asking for a score |
| `performance_baseline must use unit='step/hour' and higher_is_better=true` | `schemas/performance_baseline.py` | A calibrated training baseline states another unit or another direction. A wall-time denominator is a step rate on which more is better; convert the measurement instead of relabelling it |
| `performance_baseline.steps_per_hour must be a finite positive number` | `schemas/performance_baseline.py` | The recorded rate is absent, not a number, not finite, or not positive, so the seconds behind it cannot be derived. This is the rate read while the training denominator is converted, without the `verifier.scoring.` prefix the row below prints |
| `performance_baseline.timed_step_count must be a positive integer` | `schemas/performance_baseline.py` | `timed_step_count` is missing, a float, a boolean, or not positive. The denominator is the seconds that exact number of timed steps took, so the count is part of it |
| `performance_baseline converted total seconds must be finite and positive` | `schemas/performance_baseline.py` | The rate and the step count are each valid alone but convert to zero seconds or to a total no float can hold. Re-record both from one calibration run |
| `performance_baseline.extra.timed_steps_sec disagrees with steps_per_hour` | `schemas/performance_baseline.py` | The seconds recorded beside the rate are not the seconds that rate converts to. The two describe one measurement, so a hand-edited rate is caught here rather than scoring a run against a denominator nobody timed |
| `must be a mapping` | `schemas/performance_baseline.py` | `verifier.scoring.performance_baseline` is absent or is not a block of keys. Every task declares a baseline, an uncalibrated draft included |
| `performance workload.timed_steps must be a positive integer` | `schemas/performance_baseline.py` | The performance branch of a training contract declares no timed step count, neither in `workload.timed_steps` nor in that experiment's `overrides`. The denominator is per that number of steps |
| `Uncalibrated training draft must keep an empty denominator without stale fields` | `schemas/performance_baseline.py` | A draft marked `pending_real_cluster_calibration` still carries a `steps_per_hour`, another unit or direction, or a key beside `status`, `unit`, `higher_is_better`, and `source`. A draft compiles but cannot score, so it may not look measured |
| `has no defined metric/unit for gate.kind=` | `schemas/performance_baseline.py` | The block was read as an inference baseline and the `gate.kind` it names has no declared unit; the message prints the kind it read. On this route it means the scoring block no longer declares `verify.training.train_verifier:TrainVerifier`, so recompile the task |
| `and cannot contain` | `schemas/performance_baseline.py` | `<path> must use <metric> and cannot contain <other>`: the baseline carries the metric key of the other route beside its own - `output_throughput` or `timed_steps_sec` in a training baseline, `steps_per_hour` in an inference one. One baseline declares one metric |
| `must be a finite positive number` | `schemas/performance_baseline.py` | `<path>.<metric> must be a finite positive number`: the metric a route scores against - `steps_per_hour` on this one, `output_throughput` on the inference one - is absent, not a number, not finite, or not positive. The message leads with the full `verifier.scoring.performance_baseline` path |
| `.unit must be` | `schemas/performance_baseline.py` | `<path>.unit must be <expected>, got <found>`: the baseline declares a unit other than the one its route measures in, which is `step/hour` here and whatever the inference `gate.kind` defines otherwise. A published denominator carries its unit rather than having one inferred from the number |
| `.higher_is_better must be boolean` | `schemas/performance_baseline.py` | `higher_is_better` is absent, a string, or false. Every baseline in this repository is a rate on which more is better, and the flag is read as a boolean rather than for truthiness |
| `.extra.unit differs from top-level unit` | `schemas/performance_baseline.py` | The `extra` block restates a different unit than the baseline itself. Those are two descriptions of one measurement: keep them equal, or drop the one in `extra` |
| `.timed_step_count applies only to training wall-time baselines` | `schemas/performance_baseline.py` | An inference baseline carries `timed_step_count`, which only means something where the denominator is the seconds a fixed number of steps took. Remove it, or compile the task as a training one |
| `Missing evaluation artifact:` | `verify/training/train_verifier.py` | A top-level artifact of the trial is not under `<trial>/artifacts/`; the message prints the path it looked for. The verifier reads two of them before either branch starts - the submission the contract names through `layer_artifact` or `patch_artifact`, and `patch-metadata.json` - so a trial that reaches this has nothing to grade: the agent left no submission behind, or collection never ran. No cluster has been held yet |
| `topology mismatch` | `verify/training/train_verifier.py` | The platform reported fewer or duplicate pods than the branch requires. The job was scheduled smaller than it was requested |
| `Gate and Performance critical configuration fingerprints must match` | `verify/training/train_verifier.py` | The two branches would train different workloads. Compare the `overrides` of both experiments in `task.yaml` |
| `driver failed (rc=` | `verify/training/train_verifier.py` | The trusted driver of that branch exited nonzero. The message names the branch, the exit code, and the tail of `/logs/verifier/<branch>/<kind>-<branch>-driver.log`; the whole log is copied to `<trial>/verifier/<branch>/<kind>-<branch>-driver.log` before teardown deletes the pod, so read it when the tail cut off the cause |
| `PPO curve preflight failed (rc=` | `verify/training/train_verifier.py` | The remote preflight over the frozen `rl-curve/5` or `rl-curve/6` assets exited nonzero, before any Gate job started. Read the quoted tail, or the whole log copied to `<trial>/verifier/curve-assets/curve-preflight.log`: nothing has been trained yet |
| `Gate reference assets were not loaded` | `verify/training/train_verifier.py` | The gate branch finished, but the curve protocol that `gate_policy.version` selects handed back no reference, so the gate signals have nothing to be graded against. A gate is never scored against an absent reference and no `gate-result.json` is written; report the trial with `<trial>/verifier/curve-assets/`, which holds whatever the preflight did fetch |
| `service_failed rc=` | `verify/grading/service_liveness.py` | The launch process of a rank exited while the branch's driver was still running, so the driver is abandoned at once. The message names the branch, the rank, the pod it was probed on, the exit code, and the tail of `/workspace/deploy/rank-<n>.log` read on that rank's own pod, and the watch records `service-failure/1` evidence beside the trial. A tail that is empty, or that could not be fetched, reads as the note of one of the two rows below and never replaces the exit code |
| `status unconfirmed:` | `verify/grading/service_liveness.py` | The liveness probe of a rank answered with something other than a rank state; the quoted detail is whichever stream it wrote, else its exit code. A running driver keeps a bounded grace window to surface its own failure first, because an unconfirmed state is not an exit |
| `probe failed:` | `verify/grading/service_liveness.py` | The probe could not reach the named pod of that rank on any attempt. That is infrastructure evidence rather than a defect of the submission; repeat the branch |
| `default pod` | `verify/delivery/patch_eval.py` | The rank named this way was probed on the job's only pod, which a single-node branch addresses without naming. No pod is called that; a two-node branch names the pod itself |
| `<log tail unavailable` | `verify/delivery/patch_eval.py` | The exit code quoted beside this note is the real verdict; only its log tail could not be fetched, because the pod was already gone or the exec channel timed out. Triage the exit code |
| `<no log output>` | `verify/delivery/patch_eval.py` | The log of the driver, or of the rank, named by the verdict beside this note was fetched and was empty. A process that printed nothing usually died before its first write, so the copy beside the trial is empty too; read the enclosing phase record under `<trial>/verifier/phases/` for how far the branch got |
| `Failed to create` | `verify/training/train_verifier.py` | A staging directory under `/logs/verifier` could not be created, so no trusted source reached the pod. The message carries the shell's own output, or its exit code when the shell printed nothing |
| `Trusted bundle extraction/hash check failed:` | `verify/delivery/patch_eval.py` | The archive of trusted driver sources did not extract on the pod with matching SHA-256 digests. The quoted detail is whichever stream `tar` or `sha256sum` wrote; no branch trains until the code that will run is the code this repository shipped |
| `Scoring job engine base commit mismatch:` | `verify/delivery/patch_eval.py` | The engine checkout at `engine_repo` in the verifier job is not the `base_commit` frozen before the agent ran. That job hosts the trusted drivers of both branches, so it is checked once, before either Train job starts; the message prints the expected and the observed commit |
| `Scoring job initial engine worktree mismatch:` | `verify/delivery/patch_eval.py` | The same checkout carries a file the frozen pre-agent snapshot does not, so trusted code would run against an engine tree nobody recorded. Compare `engine_repo` with `baseline_tree` in the run metadata |
| `Job only has` | `verify/delivery/patch_eval.py` | `Job only has <n> pods, fewer than serve_node_count=<m>`: the platform granted the branch fewer pods than the `nodes` its experiment declares, which is compiled into the per-branch configuration as `serve_node_count`. Nothing is uploaded to a partial cluster, because the topology is part of the measured result |
| `on pod` | `verify/delivery/patch_eval.py` | `Failed to create /logs/verifier on pod <pod>: <detail>`: the trusted controller's staging directory could not be created on the Train pod the message names, so no trusted file reached it. The quoted detail is whichever stream the shell wrote. The same failure in the verifier job, where the driver sources go, is reported as `Failed to create` above |
| `Ray isolation requires the actual head and exact platform pod set` | `verify/delivery/patch_eval.py` | The platform named no head among the pods it granted the branch, or granted a duplicated or larger set than the branch's `nodes`. An isolated cluster is attested against this trial's exact pod set, so a substituted pod is rejected before any launch |
| `Static launch_env must not override trusted Ray port/address` | `verify/delivery/patch_eval.py` | The compiled task declares `RAY_PORT` or `RAY_ADDRESS` in `launch_env`. Both are derived per branch from platform port evidence; a static value would point the ranks at another trial's cluster. Remove them from `task.yaml` and rebuild the task |
| `Ray isolation received invalid platform port evidence` | `verify/delivery/patch_eval.py` | The head's allocation did not come back as a platform port slot under the pinned Ray port contract, or the port it names is not compatible with the service port. The branch's Ray address is built from that evidence, so an unverified port is never used |
| `Patched job rank` | `verify/delivery/patch_eval.py` | `Patched job rank <n> failed to start controller: <detail>`: the trusted controller exited nonzero on one pod of the branch, before any training service existed. The quoted detail is that pod's controller output; teardown also archives rank 0's deployment log as `<profile>-rank-0.log` while it can still reach the pod, whichever rank failed |
| `adapter evidence read failed` | `verify/delivery/patch_eval.py` | The runtime adapter evidence a rank writes could not be read back after its controller started, and the read wrote nothing at all - otherwise the message is whichever stream it wrote. Reachable only while a contract pins a `runtime_adapter` |
| `runtime adapter evidence frame missing or ambiguous` | `verify/delivery/patch_eval.py` | That same read answered without exactly one `HARBOR_RUNTIME_ADAPTER=` line, so the rank's evidence did not arrive whole. The adapter is part of the measured setup and is not accepted on a partial reply |
| `runtime adapter evidence identity mismatch` | `verify/delivery/patch_eval.py` | A rank reported another schema, rank, or adapter SHA-256 than the host uploaded, so the code that ran is not the adapter the contract pinned |
| `failed on` | `verify/delivery/patch_eval.py` | `Ray isolation <operation> failed on <pod>: <detail>`: the trusted `ray_isolation.py` probe exited nonzero on that pod while the branch's cluster was being allocated or attested. The quoted detail is whichever stream it wrote |
| `missing unique result on` | `verify/delivery/patch_eval.py` | `Ray isolation <operation> missing unique result on <pod>`: the probe ran but left other than exactly one `HARBOR_RAY_ISOLATION=` line on stdout, which is what a truncated or interleaved exec stream looks like. No membership is read out of a reply that did not arrive whole |
| `Unrecognized Ray startup-not-ready result` | `verify/delivery/patch_eval.py` | A rank answered that it is not ready for a reason other than a known startup state. Only a missing GCS process, a missing GCS listener, and a missing raylet process are waited out; anything else is reported rather than retried until the deadline |
| `Ray isolation timed out before complete pod attestation` | `verify/delivery/patch_eval.py` | Ray membership never covered every pod of the branch and its `gpus_per_node` inside the launch budget, so the cluster could not be attested as this trial's own. That budget is the delivery helper's own 1200 seconds, which this route does not override: it is not the branch's `readiness_timeout_sec`, which only starts once the service is being polled |
| `Patched service did not become ready within` | `verify/delivery/patch_eval.py` | The branch's service never answered the contract's `readiness.path` with an accepted status inside `readiness_timeout_sec`, and no rank exited while it was polled. Read `<profile>-rank-0.log` beside the trial: a training server still loading, or one bound to another path, looks like this |
| `Service port ownership check failed` | `verify/delivery/patch_eval.py` | The process listening on the branch's service port is not this trial's launch tree, or ownership could not be verified after the probe's own retries. A foreign listener would be trained against instead of the submission |
| `launch failed:` | `verify/delivery/patch_eval.py` | `<tag> launch failed: <detail>`: the launch command of a detached driver - `<kind>-<branch>-driver`, or `curve-preflight` on a PPO curve task - exited nonzero, so that driver never started. The quoted detail is whichever stream the launcher wrote |
| `invalid terminal receipt:` | `verify/delivery/patch_eval.py` | `<tag> invalid terminal receipt: <marker>`: the driver's `<tag>.rc` file was published for this run but does not carry one exit code between 0 and 255. A branch is not graded from a receipt that cannot be read |
| `did not finish within` | `verify/delivery/patch_eval.py` | `<tag> did not finish within <n>s`: a detached driver never published an exit code inside `driver_timeout_sec`. The driver is stopped, and the branch has to be repeated from the beginning |
| `aborted:` | `verify/delivery/patch_eval.py` | `<tag> aborted: <reason>`: the branch's Train job, or the verifier job the driver is polled from, reached a terminal platform state while that driver was still running. The reason comes from the platform, not from the submission |
| `curve driver frozen/config identity mismatch` | `verify/training/train_curve_driver.py` | The admitted frozen asset was recorded for a different identity or schedule than the configuration asks for |
| `SWE agent protocol SHA mismatch` | `verify/training/train_curve_driver.py` | The file `workload.agent_config` names does not hash to the `agent_config_sha256` the admitted identity froze, so the replay would drive a protocol the asset was never recorded under. Ship the file the identity pins, or re-record the asset. Raised only on a `swe` training kind |
| `multimodal SFT frozen asset missing images; cannot fall back to text replay` | `verify/training/train_curve_driver.py` | The frozen asset lost its pixels, so the replay would score a different workload. Re-record it |
| `optimizer loop deviated from frozen schedule` | `verify/training/train_curve_driver.py` | The candidate changed the minibatch order or count. The schedule is part of the gate |
| `current-forward per-datum output count or alignment missing` | `verify/training/train_curve_driver.py` | The patched engine answered a minibatch with something other than one `loss_fn_outputs` entry per submitted datum. Every objective is recomputed from those per-datum logprobs and none is read off the loss the engine reports, so a reply that cannot be aligned with the targets is not scored |
| `all supervised token logprobs are zero; missing real forward output` | `verify/training/train_curve_driver.py` | Every logprob on a supervised token came back as exactly zero, which is a forward path returning a zero-filled tensor rather than a trained one. The curve is recomputed from these values, so the step is refused instead of published as a zero loss |
| `non-finite value in cross_entropy objective` | `verify/training/train_curve_driver.py` | One supervised token of an `sft` replay has a non-finite term, so the engine reported an infinite or NaN logprob or weight for it. Read the gate driver log beside the trial: the replay ends at that step |
| `non-finite cross_entropy weighted sum` | `verify/training/train_curve_driver.py` | Every per-token term of that objective was finite, but their float64 sum is not a representable float, so the step has no loss to publish. Check the scale the engine reports logprobs on |
| `non-finite value in IS objective` | `verify/training/train_curve_driver.py` | A token of an `opd` or `swe` replay has a non-finite importance-sampling term: the ratio between the current logprob and the frozen sampling one overflowed, or either of them, or the frozen advantage, is not finite |
| `non-finite IS masked sum` | `verify/training/train_curve_driver.py` | Each term of that same objective was finite, but their masked sum overflows a float, so the step has no loss to publish |
| `invalid performance requirements` | `verify/training/rl/rl_performance_contract.py` | `performance_requirements.max_step_seconds` is not a positive finite number, so no step could be judged against it |
| `invalid performance length requirements` | `verify/training/rl/rl_performance_contract.py` | `min_sequence_tokens` or `min_long_sequences` is not a positive integer, asks for more tokens than the prompt and response caps allow, or asks for more long sequences than a batch holds |
| `performance requirements require complete optimizer minibatches` | `verify/training/rl/rl_performance_contract.py` | `groups_per_batch` times `group_size` is not a multiple of `minibatch_size`, so the expected optimizer substep count of a step is not an integer |
| `frozen length coverage: incomplete batch count` | `verify/training/rl/rl_performance_contract.py` | The frozen correctness asset holds a different number of batches than `gate_policy.schedule.batch_count`. The gate branch applies the length requirements to that asset, so re-record it |
| `frozen length coverage unmet:` | `verify/training/rl/rl_performance_contract.py` | A batch of the frozen correctness asset misses the length requirements. The message joins every shortfall behind this stem, each naming its batch as `frozen_batches[<i>]` and quoting the same text the performance branch would record for a timed step; the texts themselves are in [Performance contract failures](#performance-contract-failures). The gate driver raises before its first optimizer step, so read the driver log and re-record the asset against the declared caps |
| `length observations require nonempty rollouts` | `verify/training/rl/rl_performance_contract.py` | A step was measured although its groups hold no rollout at all, so there was no unpadded length to record. The trusted RL driver observes a step it has generated, so an empty one means the generation loop published nothing rather than something short |
| `must be a JSON object, not a` | `verify/training/sft/sft_train_driver.py` | A block of the per-branch configuration is a list or a scalar where an object belongs, and the message names it and prints the shape it arrived as. The whole file is the outermost of them, printed as the path the driver was started with - the host writes it per branch, so recompile the run - and inside it the `dataset` and `workload` sections, the `workload.adam` block, a declared `workload.lr_schedule`, and the `dataset.tokenizer_files` digests. Each is read key by key, so one of another shape would otherwise report every field it owes as missing, or raise an unnamed `TypeError` after the engine has already loaded the model weights |
| `is missing fields` | `verify/training/sft/sft_train_driver.py` | A block of the per-branch configuration declares none of a field it owes; the message names the block and lists the ones it missed. The document itself owes the top-level names every SFT run is driven from - the base model name, the model path, its config digest, `dataset`, `workload`, and `gate`. The `dataset` section owes the path, the file digest, the Datum digest, the renderer, the supervision target, the reduction, and `max_length`, by which the replay window is selected and hashed. The `workload` section owes the batch size, the warmup and timed step counts, the LoRA rank, the Adam block, the loss function, and the precision the performance manifest reports the run under. None of them has a default |
| `declares no` | `verify/training/sft/sft_train_driver.py` | `<block> declares no <field>: <the keys it carries>`: a block of the per-branch configuration carries none of a field read out of it. The block is named because the same field name belongs to more than one of them - `warmup_steps` is declared by both `workload` and `workload.lr_schedule` - and because the curve recorder builds a driver out of a configuration none of the required-field checks above ever read, so a top-level name every SFT contract declares is not by itself a promise this route was handed it |
| `workload.loss_fn must be cross_entropy` | `verify/training/sft/sft_train_driver.py` | The workload asks for another objective. The trusted side recomputes the loss itself, in float64 on CPU, and cross-entropy is the one it recomputes for an SFT run |
| `is not valid JSON` | `verify/training/sft/sft_train_driver.py` | A line of a JSONL frozen dataset does not parse; the message names the file, the line number, and what the decoder read. Re-stage the dataset the contract froze |
| `must contain a messages list` | `verify/training/sft/sft_train_driver.py` | A line of a JSONL frozen dataset parses but is not an object carrying a `messages` list; the message names the line |
| `must contain a messages column` | `verify/training/sft/sft_train_driver.py` | A row of the frozen Parquet dataset carries no messages; the message names the row. Re-stage the dataset the contract froze |
| `messages is not valid JSON` | `verify/training/sft/sft_train_driver.py` | The `messages` column of a Parquet row holds a string that does not parse as JSON; the message names the row. A column of mixed content types is commonly frozen as JSON text, which is why a string is decoded rather than refused |
| `messages must be a list or JSON-encoded list` | `verify/training/sft/sft_train_driver.py` | The `messages` column of a Parquet row is neither a list nor a JSON-encoded one; the message names the row |
| `must be a conversation turn, not a` | `verify/training/sft/sft_train_driver.py` | A record of the frozen dataset holds a string or a list where a chat turn belongs; the message names the row and the turn. Re-stage the dataset the contract froze |
| `is missing conversation fields` | `verify/training/sft/sft_train_driver.py` | A turn of a frozen record carries no `role` or no `content`, the keys both renderers read every turn by; the message names the row, the turn, and what it lacks. Repair the record while freezing the dataset |
| `content must be text or a list of content parts, not a` | `verify/training/sft/sft_train_driver.py` | A turn carries something neither renderer reads where its content belongs: a mapping left by a dataset converted from a layout that nests its content, the null content of a tool call, a number. The processor renderer skips a turn it cannot index, so this record would otherwise be refused only for carrying no images; the message names the row, the turn, and the shape |
| `must be a content part, not a` | `verify/training/sft/sft_train_driver.py` | A turn whose content is a list holds something other than an object where a content part belongs; the message names the row, the turn, and the part |
| `is missing content fields` | `verify/training/sft/sft_train_driver.py` | A content part carries no `type`, or an image part none of the frozen `image` the processor renderer reads it by; the message names the row, the turn, and the part |
| `dataset SHA256 mismatch` | `verify/training/sft/sft_train_driver.py` | The file at `dataset.path` does not hash to the `dataset.sha256` the contract pins; the message prints the digest it measured. The whole file is hashed before a record is read, so mount the bytes the contract froze |
| `dataset.start_index must be a non-negative integer` | `verify/training/sft/sft_train_driver.py` | `dataset.start_index` is a float, a boolean, or negative. The replayed window starts at a record, and any other value would select a different one |
| `sft_validation_steps must be a positive integer covering all executed steps` | `verify/training/sft/sft_train_driver.py` | `sft_validation_steps`, or `dataset.validation_steps`, is not an integer covering the warmup and timed steps the workload declares. The driver validates that whole window and executes its prefix, so a shorter declaration would validate less of the dataset than the branch was scored on |
| `frozen SFT dataset does not have enough records for warmup/timed steps` | `verify/training/sft/sft_train_driver.py` | The dataset holds fewer records after `dataset.start_index` than `batch_size` times the validated step count. The window is a fixed slice rather than a wrap-around: re-stage the dataset, or correct the index |
| `Datum SHA256 mismatch` | `verify/training/sft/sft_train_driver.py` | The Datums built out of the frozen records do not hash to the `dataset.datum_sha256` the contract pins; the message prints the digest it measured. The tokenizer or processor in the model directory renders those records differently than the one the contract was frozen against |
| `hf_chat_template requires all_assistant_messages/batch_token_mean` | `verify/training/sft/sft_train_driver.py` | The `hf_chat_template` renderer was selected beside another supervision target or reduction. It builds all-assistant masks and mean-reduces per batch, and implements no second pair |
| `tokenizer file SHA mismatch` | `verify/training/sft/sft_train_driver.py` | A file of `dataset.tokenizer_files` in the model directory does not hash to the digest the contract pins; the message names the file. Every supervision mask is built with that tokenizer, so another one is another workload |
| `chat template does not support turn-by-turn concatenation` | `verify/training/sft/sft_train_driver.py` | Rendering two turns produced no more tokens than rendering one, so the template cannot be applied turn by turn and no per-turn mask could be built. That is a verdict on the chat template the model directory ships |
| `generation prompt altered existing user tokens` | `verify/training/sft/sft_train_driver.py` | Asking the template for an assistant generation header rewrote the tokens of the turns before it, so the header cannot be excluded from supervision by its length |
| `chat template is missing assistant generation header` | `verify/training/sft/sft_train_driver.py` | The template adds no tokens of its own for an assistant turn, so there is no header to exclude from the supervised span |
| `text renderer accepts string content only` | `verify/training/sft/sft_train_driver.py` | A turn reached the text renderer carrying a list of content parts; the message names the turn. Both published contracts declare `hf_chat_template`, which tokenizes one string per turn - a record carrying content parts belongs to an `hf_processor` dataset |
| `chat template system prefix mismatch` | `verify/training/sft/sft_train_driver.py` | A turn rendered on its own does not begin with the system prefix every turn carries, so the per-turn tokens could not be concatenated into the conversation |
| `assistant header disagrees with generation prefix` | `verify/training/sft/sft_train_driver.py` | An assistant turn does not begin with the generation header the template produces, so the tokens excluded from supervision would not be that header |
| `turn-by-turn tokenization disagrees with full chat template` | `verify/training/sft/sft_train_driver.py` | The turns tokenized one by one are not the tokens the template produces for the whole conversation, so the mask built per turn would not line up with what is trained. Both are recomputed for every record, which is what makes the mask checkable at all |
| `exceeds max_length (truncation=error)` | `verify/training/sft/sft_train_driver.py` | `sample length <n> exceeds max_length (truncation=error)`: a rendered record is longer than `dataset.max_length`. Truncating it at runtime would score a shorter workload than the contract declares, so drop the record while freezing the dataset |
| `conversation has no assistant supervised tokens` | `verify/training/sft/sft_train_driver.py` | A rendered record carries no supervised token once the targets are shifted, so it would be weighted as a record that was trained on. Drop it while freezing the dataset |
| `Datum.loss_fn_inputs must be a mapping` | `verify/training/sft/sft_train_driver.py` | A Datum handed back by a renderer carries no mapping of loss inputs, so the targets and weights hashed into the Datum digest could not be read. That is a defect of the trusted renderer, or of the cookbook release in the image, rather than of the submission |
| `expected 1D tensor` | `verify/training/sft/sft_train_driver.py` | A value read as a token, target, weight, or logprob list is neither a sequence nor a tensor that converts to one; the message prints the type it got. On the engine's side of a run that is a `logprobs` field answered in some other shape |
| `Datum input/target/weight length mismatch` | `verify/training/sft/sft_train_driver.py` | A Datum's inputs, shifted targets, and weights are not all the same length, so the mask could not be applied to the targets it belongs to |
| `Datum weights contain negative or non-finite values` | `verify/training/sft/sft_train_driver.py` | A Datum carries a loss weight that is negative, infinite, or NaN. The weights are the mask the trusted loss is reduced by, so a run is not scored against one that cannot be summed |
| `Datum has no assistant supervised tokens` | `verify/training/sft/sft_train_driver.py` | A Datum carries no positive weight at all, so that record supervises nothing. The text renderer refuses such a record while it renders; a cookbook-rendered dataset reaches the check here |
| `forward returned datum count disagrees with request` | `verify/training/sft/sft_train_driver.py` | The patched engine answered a batch without a `loss_fn_outputs` list, or with a different number of entries than the Datums submitted. Every objective is recomputed per datum, so a reply that cannot be aligned with the request is not scored |
| `forward output missing logprobs` | `verify/training/sft/sft_train_driver.py` | An entry of the engine's reply is not a mapping, or carries no `logprobs`. The trusted loss is recomputed out of those per-datum logprobs and never read off the loss the engine reports |
| `forward datum[` | `verify/training/sft/sft_train_driver.py` | `forward datum[<i>] logprobs: expected_length=<n>, actual_length=<m>, nonfinite_count=<k>`: one datum's logprobs are of the wrong length, or hold an infinite or NaN value. The message names the datum and all three measurements, so a truncated reply and a diverged step can be told apart in the driver log |
| `forward batch has no positive loss weights` | `verify/training/sft/sft_train_driver.py` | The weights of a whole batch sum to zero or less, so the mean the step would be scored by has no denominator |
| `forward logprobs overflow the trusted loss` | `verify/training/sft/sft_train_driver.py` | Every logprob the engine returned is finite, but their weighted sum is not a representable float, so the batch cannot be scored. Check the scale the engine reports logprobs on |
| `compute_mean_nll returned non-finite value` | `verify/training/sft/sft_train_driver.py` | The weighted mean of a batch is infinite or NaN although every logprob and weight was finite on its own. The recorded curve is built out of these means, so the step is refused rather than published |
| `optim_step.metrics must be a mapping` | `verify/training/sft/sft_train_driver.py` | The engine answered an optimizer update with metrics that are neither absent nor a mapping, so the learning rate it reports could not be read back |
| `optim_step.metrics contains non-finite values` | `verify/training/sft/sft_train_driver.py` | A numeric metric the engine published beside an optimizer update is infinite or NaN. An update reporting an unusable metric is not accepted as a completed one |
| `optimizer returned learning_rate disagrees with trusted scheduler` | `verify/training/sft/sft_train_driver.py` | The engine applied another learning rate than the schedule declares for that update. Only a workload declaring `lr_schedule` is held to it, and the trusted side resolves every rate before the first step |
| `only cosine scheduler warming up from 0 is supported` | `verify/training/sft/sft_train_driver.py` | `workload.lr_schedule` declares another style, or a warmup that does not start at zero. The trusted side reproduces the schedule rather than trusting the engine's, and it implements the one the published contract declares |
| `invalid cosine scheduler parameters` | `verify/training/sft/sft_train_driver.py` | The step counts and rates of `workload.lr_schedule` are not a schedule that can be evaluated: a count that is not an integer, a warmup that is not shorter than the total, a floor above the peak, or a peak that is not positive |
| `optimizer step exceeds fixed schedule length` | `verify/training/sft/sft_train_driver.py` | The branch would run more optimizer updates than `lr_schedule.total_steps` covers. Every step of the schedule is resolved before the first one, so this ends the branch in seconds instead of after the timed window |
| `learning rate must be finite and non-negative` | `verify/training/sft/sft_train_driver.py` | The peak rate of `workload.adam`, or the scale a calibration negative control passed beside it, is infinite, NaN, or negative |
| `optimizer step must be a non-negative integer` | `verify/training/sft/sft_train_driver.py` | A trusted caller asked the schedule for a step that is not a non-negative integer. The step counter belongs to the driver, and to the host contract that recomputes the same rates, so this is a defect of this repository rather than of the submission: report the trial |
| `frozen images must use JPEG/PNG data URIs` | `verify/training/sft/sft_multimodal.py` | A record of an `hf_processor` dataset carries a path, a URL, or another media type where the frozen pixels belong. Freeze the bytes into the record: the renderer never fetches an image |
| `frozen image data is not valid base64 at` | `verify/training/sft/sft_multimodal.py` | The data URI of a frozen image carries characters base64 cannot decode, so the pixels the record was frozen with cannot be recovered; the message names the turn and the part. Re-freeze that record |
| `VLM sample exceeds max_length` | `verify/training/sft/sft_multimodal.py` | A processor-rendered sample is longer than `dataset.max_length`. Drop it while freezing the dataset; truncating it at runtime would score a shorter workload than the contract declares |
| `VLM sample has no assistant target tokens` | `verify/training/sft/sft_multimodal.py` | The record's last assistant turn rendered no tokens of its own, so the processor's prompt rendering is already as long as its full one and the sample supervises nothing. Drop it while freezing the dataset; an empty answer left in would be weighted as a record that was trained on |
| `processor image grid disagrees with token count` | `verify/training/sft/sft_multimodal.py` | The processor expanded the placeholder to a different number of tokens than its own image grid implies. The model directory and the pinned `dataset.processor_files` are not the same processor |
| `cannot be scored and must be retried by the harness` | `verify/training/train_verifier.py` | The gate ended `INCONCLUSIVE` or `INFRA_ERROR`. Nothing is wrong with the submission; the attempt has to be repeated |
