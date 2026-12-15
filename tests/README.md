# Test suite

Every check in this directory runs offline on a CPU: no GPU, no cloud credentials, no model or
dataset download, and no network traffic beyond the loopback interface. A check that needs an
inference service starts a local stub, and a check that needs a platform job starts a local double.
The suite is the first gate of the [contributor checklist](../CONTRIBUTING.md#local-validation-checklist).

```bash
python -m pytest tests -q                       # the whole suite
python -m pytest tests/test_repo_health.py -q   # one module
python -m pytest tests -q -k "window or serve"  # one topic
python -m pytest tests -q -rs                   # also report what this environment skipped
python -m unittest tests.test_upstream_dependencies  # one unittest module without pytest
```

`conftest.py` compiles every `tasks/*/task.yaml` before collection, so the modules that read
`task.toml`, `instruction.md`, or `tests/verifier-config.json` see fresh artifacts and a plain
`python -m pytest tests` needs no preceding build step. It also creates `.agents/workdir`, the
scratch directory the launcher doubles expect. Everything else a check writes goes to a temporary
directory.

Both frameworks are in use: pytest functions and `unittest.TestCase` or
`unittest.IsolatedAsyncioTestCase` classes, several of which report per-case `subTest` results. Both
run under `python -m pytest`.

## Areas

| Area | What the checks hold in place | Modules |
| --- | --- | --- |
| Task contracts and compilation | `task.yaml` loads strictly, every generated artifact reads back as the contract declared it and `--check` refuses both drift and a path that compiles nothing, the Lite and extended task selections compile, the agent-facing instruction renders the topology, gate, and benchmark facts the contract declared and refuses a protocol or an argument shape it cannot read, a run configuration merges without widening resources and compiles a snapshot for scoring exactly when Harbor reads its verifier flag as enabled, every published task resolves each read-only asset group to a verified volume that reaches the sandbox at an absolute mount path no other group claims and installs a nested engine overlay in order, one deterministic image recipe builds both the sandbox and the trusted verifier image and refuses a base reference, engine path, or mount it cannot interpolate, the source runner derives the environment, verifier, and model override a run asked for and refuses an ambiguous one, every field a published inference contract declares read once in the other direction - against what the modules of this checkout reach by name, including the fields a list of injected events carries once per row, so a key an author can edit and nothing reads is reported rather than silently ignored by a scored run, with the three ledgers that stand in front of that walk held to shrinking: a field recorded for whoever reads the contract is still declared by a published contract, still explained path by path by the evaluation guide, and still read by nothing, a block read whole is still a block some contract declares, a secondary baseline or benchmark client still names a workload its scored sibling does not, and no entry of either ledger has stopped standing in front of a field the walk would report, that same reading taken once more over everything the fifteen published contracts declare outside that block — the image and model pins, the asset groups and mount paths those arrive through, the resource profile, the trial timeouts, and the display metadata the agent-facing instruction is rendered from — against the modules of this checkout and against the instruction templates parsed as contract readers, because a field only a template spells is read by this repository while a field neither reads is a key an author can edit for nothing, with the pointers a contract records for its reader held to still being read by nothing and explained unquoted by the task guide, the platform block merged into the scoring contract before anything reads it re-asked at the paths its fields arrive under and against the walk that reads the section it lands in for the family the contract belongs to, with a merged block left without such a walk refused rather than exempted against the ledgers of a family it never reaches, each template held to answering for a field nothing else reads, and the three walks held together to visiting every field a published contract declares so no section is left read by none of them, that same direction taken once more over every Harbor run configuration this repository publishes — the other YAML an operator edits — where each key is read back against the modules that compile it, against the Harbor job model it is validated against, and, for the keywords a section hands over, against the signature of the class the import path beside it names, because a keyword the initializer chain of that class rejects is spelled by no module and declared by no field of the model and would surface only once a job is under way, with every tracked file under `configs/` held to being one the reading reaches, and a baseline is registered or voided on its recorded conditions — every refusal of the hand-run recorder driven by a case named for the unsound evidence it plants, asserted to publish nothing, and read back against the module so a reworded or newly added refusal cannot ship undriven | `test_schemas_build.py`, `test_instruction_template.py`, `test_open_lite_tasks.py`, `test_h20_open_tasks.py`, `test_run_config.py`, `test_run_config_inputs.py`, `test_modal_recipe.py`, `test_run_task_model_derivation.py`, `test_modal_local_mode.py`, `test_performance_baseline_schema.py`, `test_baseline_conditions.py`, `test_harbor_baseline.py`, `test_modal_video_calibration.py`, `test_inference_contract_reads.py`, `test_contract_section_reads.py`, `test_run_config_reads.py` |
| SOL references and scoring | Analytical references stay bound to their evidence, hardware, and baseline; speedup, reward, and `sol_score` recompute from a recorded result; a training receipt is reconciled against the gate result it was derived from, and an inference receipt against the accuracy its gate document published and against every other copy of that document, field for field; a non-finite throughput is rejected; every verdict the audit writes into its report for a reviewer to act on is driven from a minimal contract or recorded result, covering the hardware a contract leaves unstated, a published preset this checkout cannot resolve, a denominator that is not positive or not `higher_is_better`, a SOL estimate that does not exceed it, a rollout or curve verdict recorded without the counts that would reproduce it, and a request set that was not completed; every failure that report can file is driven by a case named for the defect it plants and told apart from the other branches filing its name by the sentence it renders, while the Checks table of the audit guide is held to the checks the module files in both directions, down to which of them can fail at all; several runs aggregate into one submission summary; the shared fixture every one of these checks reads a result back from records the documents each scoring route publishes, written through the production writer wherever the route has one; the audit and summary entry points keep their argument combinations, exit codes, and written reports when run as commands, naming an input they cannot audit at all as one `error:` line under its own exit code, every refusal either tool raises driven by a case named for the input it plants, while a result that was audited and did fail still reports through the report alone; and the four-task analytical recost is held to the calculator bytes, hardware models, baseline denominators, and workload captures its published receipt records having read, and to every republication of a row downstream, while the recost itself — the per-shape pricing behind each total, the protocol branches a published row takes, the gates it refuses to publish through, and the receipt its command writes beside the rows — is driven over the committed captures and a synthetic evidence directory against a stand-in forward-pass build, since the external one is not vendored here; and the LLaDA routing recost, which publishes without that build because it prices every phase outside its retained operator budgets from a formula written into the calculator, is held to the same receipt chain, to the model geometry those formulas are written against, and to each formula in turn, driven over stand-in captures on hardware models whose rates are powers of two so a term can be recomputed from the quantity it charges for and so the one phase priced at the FP32 peak is the one that moves when only that peak changes, together with the native audit directory its extractor is pointed at — the declared digests it re-reads, the shapes, counts, and expert totals it refuses, and the per-shape capture rows, per-layer routing histograms, and reproducible bytes it writes for the recost to read back, and whose independent operator check restates the two H200 rates it holds a retained budget to rather than reading them, so those are read back out of the calculator and a stand-in build is asked to answer at the rates the committed hardware model declares | `test_sol_presets.py`, `test_sol_score.py`, `test_llada_routing_sol.py`, `test_reprice_lite_sol.py`, `test_audit_sol.py`, `test_infer_reward_values.py`, `test_summarize_results.py`, `test_verifier_artifacts.py`, `test_analysis_cli.py` |
| Layer delivery and service deployment | The agent OCI layer is packed, collected, applied, and audited; evaluation inputs stay bound to their frozen manifest; the trusted controller starts, probes, and fails fast on an exited service; Ray stays inside its boundaries and attests every pod before a service counts as deployed, takes its GCS port only from a platform allocation the frozen Ray port contract allows, and trusts only the launch wrapper this trial started; readiness, attestation, and the detached scoring drivers end on their own deadlines; a port-ownership verdict separates a foreign listener from a probe that never reached the pod; every failure diagnostic — a serve or benchmark log tail, or the output of the command that failed — annotates the verdict it explains and never replaces it, so a silent shell is still named by its exit code and a rank is named by the pod it was probed on, or as the job's only pod when a single-node topology addresses none; the shared pod double these checks drive a verifier against serves every published artifact by its own remote path and refuses one nobody published the way the real transport refuses it, and what it owes a run is read off the collection step itself — required or optional by the guard around each fetch, attributed to a gate kind by the branch that selects it, and followed into the helper a fetch is delegated to — so one collection is driven for every kind that records evidence of its own and has to ask for exactly the artifacts named for that kind; the clean engine tree is frozen and published where every reader of it looks before any task file arrives; phase budgets and terminal states abort the evaluation, so the budget that collects a finished benchmark is sized before its phase opens — one shared floor for every task, raised only for a video run that returns its media on a platform able to price that transfer, against exactly the files such a run moves, and then capped so one slow copy can neither outlive the verifier's own deadline nor shorten the floor the rest of the collection needs | `test_oci_layer.py`, `test_solve_oci_packing.py`, `test_collect_oci_layer.py`, `test_modal_sandbox_bootstrap.py`, `test_modal_input_identity.py`, `test_evaluation_baseline.py`, `test_trusted_bundle.py`, `test_patch_eval.py`, `test_serve_controller_oci.py`, `test_serve_controller_oracle.py`, `test_serve_controller_env.py`, `test_serve_port_probe.py`, `test_serve_liveness.py`, `test_serve_failfast.py`, `test_infer_failure_diagnostics.py`, `test_clean_artifact_budget.py`, `test_verifier_pod.py`, `test_collection_artifacts.py`, `test_ray_isolation_boundaries.py`, `test_ray_isolation_contract.py`, `test_verifier_phases.py`, `test_service_liveness_diagnostics.py`, `test_infer_service_terminal.py`, `test_infer_benchmark_launch.py`, `test_runtime_payload_paths.py` |
| Measurement protocol | The fixed measurement window, token and request accounting, the success-rate denominator, and the retry behaviour that together decide a reported throughput | `test_fixed_window_benchmark.py`, `test_clean_benchmark_e2e.py`, `test_clean_benchmark_window.py`, `test_bench_generation_accounting.py`, `test_bench_multimodal_protocol.py`, `test_success_rate_denominator.py`, `test_infer_window_config.py`, `test_runtime_infer_modes.py`, `test_retry.py` |
| Correctness gates and grading | The text, multiple-choice, video, action, speech, service-identity, and GRM gates, including the rubric contract, the judge runtime, the answer-extraction rule and accuracy band the multiple-choice gates publish, the pinned scorer the speech gate is allowed to execute, the frozen case manifest and binary word-error-rate verdict its protocol holds the contract to, the reference pairing an action chunk is compared against, the real-time session trace a streaming video gate replays, the multipart request, container probe, and audio-video thresholds the video gate scores one generated video with, the evidence a gate transfers back, the reconciliation of the two gate copies a scored run publishes, and the step verifier budget and infrastructure receipt the grading funnel writes, whose field tables are held to the union over every way the work each receipt describes can end | `test_gsm8k_eval.py`, `test_gsm8k_smoke_questions.py`, `test_longbench_gate_eval.py`, `test_gpqa_eval.py`, `test_mmmu_eval.py`, `test_grm_gate.py`, `test_grm_layer_summary.py`, `test_grm_model_metadata.py`, `test_grm_verifier_wiring.py`, `test_rewardkit_runtime.py`, `test_video_eval.py`, `test_video_eval_media.py`, `test_video_evidence_transfer.py`, `test_gate_copy_reconciliation.py`, `test_realtime_video_eval.py`, `test_action_eval.py`, `test_tts_c1_eval.py`, `test_tts_c1_protocol.py`, `test_service_identity.py` |
| Execution environment and trajectories | The platform lifecycle and read-only mounts, including the links that complete a data mount Modal could only stage elsewhere — driven by running the linker the adapter builds against a temporary tree, because the command string reads the same whichever direction its pairs are unpacked in — the exec-channel readiness and cluster-topology waits, exclusive ownership of a shared pod workdir, the chunked and checksum-verified file and directory transfer both ways, agent trajectory collection and conversion to ATIF, the broken-pipe exit tolerance and how a run selects it, the adapter rejections, service network convention, and launcher modes the lifecycle suite does not reach, and the integrity of the pinned upstream distributions | `test_mlplatform_base.py`, `test_modal_mlplatform.py`, `test_modal_platform_branches.py`, `test_mlplatform_trajectory_scope.py`, `test_trajectory_collectors.py`, `test_agent_trajectory_collectors.py`, `test_trajectory_chunked_transfer.py`, `test_trajectory_archive_race.py`, `test_agent_exit_tolerance.py`, `test_upstream_dependencies.py` |
| Standalone evaluation, packaging, and task tooling | The standalone bundle — every refusal of its hand-run builder driven by a case named for the defect it plants, asserted to leave no bundle behind, and read back against the module so a reworded or newly added refusal cannot ship undriven — and its per-pod multi-node evaluator, the optional compliance-judging step and the veto gate it shares with the Harbor verifier, how a first run fetches and reports pinned weights, how a manifest is frozen from a public repository listing, stream-verified against the staged bytes, and published to a volume whose readiness marker must attest that same manifest — those three hand-run tools and the stream verifier they publish behind held to the same reading, every refusal driven by a case named for the listing, contract, marker, or input defect it plants — the context tiers and prompt caps of the frozen accuracy-gate subsets, whose builder is held to it as well, the Harbor Hub dataset packager — held to the same reading, every refusal driven by a case named for the operator flag, contract, or manifest defect it plants — the released verifier sources, and the per-task preparation and profiling tools | `test_standalone_bundle.py`, `test_standalone_multinode.py`, `test_standalone_boundaries.py`, `test_standalone_grm.py`, `test_prepare_assets_download.py`, `test_prepare_asset_volumes.py`, `test_prepare_gate_data.py`, `test_harbor_dataset.py`, `test_verify_resources.py`, `test_task_prepare_tooling.py` |
| Training verification and curve gates | Training run compilation, including the rejections that keep an inference task, an unimplemented training kind, a caller variable replacing one the contract declares, and a mis-shaped run section out of a training snapshot, training baseline schemas, curve protocols (`train-curve/1`, `rl-curve/4..6`), FP8 module coverage auditing, SFT multimodal/schedule/driver/calibration checks, the processor-rendered multimodal branch driven end to end against a processor stand-in — the placeholder runs it expands in place, the image grid it is cross-checked against, the per-batch image accounting the host contract reads back and the frozen image counts only a processor-rendered dataset owes it, and the frozen records it refuses to render, the fields the frozen schema requires of every image before a replay reads one by subscript, the SFT performance driver held to the shipping task shape — the chat-template supervision mask and the templates it refuses, the learning rates it publishes against the trusted schedule, an epoch workload that must be declared whole, and the summary the host contract reads back, including the scored wall-clock total it reconciles against the per-step times published beside it and the section of a per-branch configuration it names when that section declares none of a field the comparison measures the summary against — read back against the module in both directions, so a field required by no route the branch itself takes cannot reach a scored trial as a bare key error — the inputs that same driver accepts and the rejections it names for a malformed profile config, a Parquet or JSONL dataset row it cannot read, a conversation turn or content part neither renderer could read, an unusable replay window, and a forward or optimizer response it refuses to score, the trusted CPU recomputation each curve driver publishes instead of the loss the engine reports, together with the frozen-schedule replay, float32 recovery, and refusals that keep a measurement the driver cannot reproduce — or a replay of anything but the frozen pixels and agent protocol — out of the signal file, the host-side gate decision that turns a measured curve into a PASS, FAIL, INCONCLUSIVE, or INFRA_ERROR status and the failure count a reward publishes, RL performance contracts, the reward kind, decoding, and overlong-buffer shaping that live training and frozen replay must agree on, the host join that cross-checks both branches on the submission layer, the candidate configuration fingerprint, and the timed step count, measures an RL execution manifest against the published workload, and folds a performance-contract breach only into a verdict that can be scored, every verdict that host passes on a compiled contract — each driven by a case named for the defect it plants and held to the sentence the refusal leads with, including the contract path every count a branch is sized or timed by is refused under and the timing value a published summary is rejected by, and the section of that contract it names when the contract never declares one the loader reads or declares it as something other than a JSON object — held in both directions as well, so a published contract cannot be stripped of a section the loader reads without the refusal naming it, and no field required of an author is one no read really needs — and read back against the module so a reworded, merged, or newly added verdict cannot pass undriven — the handoff that puts one trusted driver beside a booting Train job on either published route and turns its exit code into a verdict naming the profile, the code, and a log tail that may annotate but never replace it, the host-side recorder that freezes the replay window its dataset pins — resolved through the same start-index rule the trusted driver replays it with — publishes an unadmitted reference beside the asset it just wrote, and names a dataset, a window, or a negative control it cannot record before it asks for a training client or creates the output directory — read back against the module as well, with the three refusals it names about its own invocation left to the argparse errors they are and driven through the command instead, the hand-run tool that admits those recordings as reference assets — every refusal it names driven by a case named for the unsound evidence that case plants, each asserted to leave nothing published behind it, and read back against the module so a reworded or newly added refusal cannot ship undriven, the identity comparison no evidence reaches held instead by the record every run is read against, the hand-run comparison that reads one FP8 and one BF16 recording into the quality report an admission is argued from, held to the same reading — each refusal driven by a case named for the unsound evidence it plants and asserted to publish no report, the two MTP comparisons no evidence reaches held instead by the grid each side is already settled to while it is read, and the verdict itself driven through the command, which returns the status a published comparison outside tolerance exits under rather than raising it — the loader that hands one of three blocks of a contract — a reward, a batch order, or an image transform — the callable a pinned asset defines, held to identifying that asset by the bytes it hashes rather than by the name it is mounted under, to executing the read it hashed rather than whatever a second read of the same path would return, and to refusing a block, a path, a digest, or a function name the contract left unusable before any of the asset runs, every refusal driven by a case named for the contract or asset defect it plants and read back against the module so a reworded or newly added refusal cannot ship undriven, the contract both routes into the RL training driver enter it with — the blocks it is read key by key, named by the constructor as well as by the check only one route runs, the reward kind it names, the rollout arithmetic, the prompt file its digests pin, and the order and parallel width a workload owes once it switches batch balancing on — each refusal reached before a rollout is sampled driven by a case named for the contract defect it plants and read back against the refusals those two entry points reach, so a reworded or newly added one cannot ship undriven, the two gate blocks every curve protocol reads a compiled contract for — refused under the path an author edits them at by the one check the offline compiler and the pod-side driver of a branch both reach them through, read field by field over each published contract on both the scored and the recording route, so neither a block a contract never declares nor a field it leaves out reaches either reader as a bare key error, and held in both directions against what those protocol modules read off the blocks with no default, so a field a protocol starts reading cannot ship unrequired and a required one cannot outlive its read, the admission receipt nested one level further inside that policy — refused under the policy that carries it rather than under the contract root, read on both routes over each published contract so a receipt a calibration tool stopped halfway through writing cannot reach a scored trial as a message about Python indices, and held in both directions as well, while a recording run is held to owing none of it, the name each of those three blocks is read under held to the one constant every refusal raised under that block is built from (`rl_curve_protocol.POLICY_BLOCK` and the two beside it), so a block renamed at its read cannot leave a scored run refused under a path its contract no longer declares, every field a published training contract declares read once in the other direction - against what the modules of this checkout reach by name, so a key an author can edit and nothing reads is reported rather than silently ignored by a scored run, with the two ledgers that stand in front of that walk held to shrinking: a field recorded for whoever reads the contract is still declared by a published contract, still explained field by field by the training guide, and still read by nothing, and a block read whole is still a block some contract declares, the gate policy that walk answers for field by field held to being spelled by the one module binding the constant that names it and named through that constant by every other module reaching it, counted and re-read with no constant resolved so the whole block goes unanswered at once while nothing outside it is lost, the one trusted RL script a job runs with nothing but a per-branch copy of that contract - the PPO curve preflight tool, which selects the branch the gate policy pins through the selection the gate driver beside it reads through, each reader stating the protocols it acts on, and which is run here as a command out of exactly the script set the host uploads beside it, so a version this tool builds no manifest for reaches an operator's log tail naming the block it was pinned in and the versions that would have been answered rather than as a bare key error, and a module the upload set stopped carrying is reported offline - the optional multi-node network preflight, and training payload integrity | `test_training_run.py`, `test_training_baseline.py`, `test_training_payload.py`, `test_training_contract_reads.py`, `test_fp8_coverage.py`, `test_fp8_train_identity.py`, `test_sft_schedule.py`, `test_sft_multimodal.py`, `test_sft_multimodal_driver.py`, `test_sft_train_driver.py`, `test_sft_driver_inputs.py`, `test_sft_perf_driver.py`, `test_sft_calibration.py`, `test_sft_verifier.py`, `test_train_verifier_host.py`, `test_train_detached_driver.py`, `test_train_curve_objectives.py`, `test_train_curve_driver.py`, `test_train_record_curve.py`, `test_rl_gate.py`, `test_rl_curve_driver.py`, `test_rl_curve_transport.py`, `test_rl_performance_contract.py`, `test_rl_reward_path.py`, `test_rl_driver_inputs.py`, `test_trusted_source.py`, `test_curve_contract_blocks.py`, `test_rl_curve_preflight.py`, `test_network_preflight.py` |
| Repository hygiene | The public source scan - every refusal of the hand-run export driven by a case named for the defect it plants in the index it reads, asserted to leave no archive behind, and read back against the module so a reworded or newly added refusal cannot ship undriven - the offline health check - every group its table registers driven to report at least one problem by a named case, every check it defines selected or reached by one of those groups, and every refusal its input layer raises over an index it cannot judge as published driven by a case named for the tree it plants - the directory guides, the community metadata, the training route guide held against the contracts, compiler, reward keys, and messages it documents, and the inference route's failure tables held against the host modules that raise each message and the trusted payload modules that raise the rest inside the job - and, for the offline compiler the training route is selected through, for the trusted gate driver a Train job starts that route's SFT replay as, for the trusted driver every command of an SFT run reads the frozen dataset and recomputes each step through, for the training host verifier and the multimodal renderer its processor-rendered SFT branch drives, and for the liveness check, the delivery helpers, and the baseline schema both routes drive, the other direction too: every refusal the compiler can produce has a row, so does every refusal the gate driver builds - read through the command that starts it and the table it selects an objective out of, because the replay it measures is the only thing it rejects, and in the one wording the other route's driver repeats - so does every refusal the trusted SFT driver builds, read through who imports it by the flat name the payload ships it under, because its refusals are raised inside the two classes it defines where no call-graph walk can see them - so does every failure of a run the host verifier reports - while the verdicts it passes on the contract it was handed are the compiler's rows to carry - so does every record the renderer refuses to train on, while the disagreements it finds between two descriptions of one sample are verdicts on the staged asset that guide documents in part, and so does every rejection a shared module reports about a watched service, about the run it was driving, or about the baseline a contract declares, in the guide of each route that can reach it - the names that route's verifier imports, and whatever those call - while what the liveness check and the delivery helpers reject about their own call has none, each one credited to the row that quotes the longest piece of its message - and the classifier both guides read a module through, held against every shape a module can hand a failure text back in, against the exception each rejection builds, against the entry points a module a job starts as a command is read through - the name its own guard calls, and the helpers a table selects instead of calling - and against the three readings that attribution leaves: a row standing for two differently worded rejections, a row a more specific one already explains, and a quote so short that rejections the row does not stand for build it too, and - for a table that documents the fields of a receipt instead of its failures - the record read off every statement that writes it and the table keyed by the schema its own rows state, and - for a table that documents the phases a run opens instead - the labels and budgets read off the `phase(...)` calls that open them, each label rendered from the branch its route builds it out of, and the one phase whose label a caller hands in read through the call sites of the helper that opens it, so a route owes a row for every label it can reach, together with the phase each row states it is nested in, read back out of the chain of `async with` blocks a route opens from where it is entered, because the deadline above a phase is what really bounds it, and - for a row explaining how a budget is arrived at rather than stating one - the figures that derivation reaches, resolved through the names, arithmetic, and same-module helpers a budget is built out of and stopping at whatever a module takes from elsewhere, so a retuned floor, ceiling, or multiplier turns the column that explains it red, and - for a phase a guide names in a sentence rather than in a row - the labels every module of the tree opens, read back out of what the prose calls a phase, so a renamed phase turns the sentence red where no table would go stale, and - for a helper a page explains by the call it is, a reading of a guide or the surface a cluster provider owes - a definition in the module the quote names or in one of those the page quotes elsewhere, so a renamed helper turns that sentence red too instead of outliving it, and - for the message a failure row spells out in full beside the piece it quotes - the shape of the statement that builds it, so a guide may stand a placeholder or the concrete value an operator will be holding where the module interpolates one but may not reword the text around it, while a piece the sentence marks instead - the prefix a rank's tail arrives under, the line a probe is expected to leave on stdout - is held only to the module still writing it, which is all an operator greps for, and - for the file a fix sends a reader to rather than a message it explains - the names that route still writes, read segment by segment off its literals and f-strings with the rank or the tag standing where the code interpolates one, so a renamed receipt is reported instead of leaving someone unable to tell a file the run never produced from one they looked for in the wrong place, and - for the key a fix names rather than the file it ends with - the words the module beside it still spells, read over that module whole because such a sentence claims the code still works in terms of the key rather than that any one statement writes it, with a family of keys answered by the prefix a module refuses them all at once by, and the few keys one route's rows credit the refusing module for while another module of the route owns them registered by hand with the owner and the reason, held in both directions so a key that has come home to its own row is reported rather than left exempt, and - for a file a sentence of a guide names rather than a row - those same writers again, read only where the token places the name in a run's own tree, because prose quotes the image, the checkout, and the task a submission was packed from beside the receipts a run leaves, so a sentence naming a file nothing writes is reported where no row exists to go stale, and the same reading applied page by page to every other tracked document whose sentences name one, each page against the modules of the route it documents, with a name standing alone left unread where the checkout publishes a file of that name, since no route owes a writer for a file this repository ships, and with a job file the harness itself leaves beside a trial declared on the page that quotes it and held to being written by nothing in the checkout, so a page cannot start quoting a receipt with nothing bound to the quote, and - for a module a page names by its file name alone rather than by the path to it - the modules this checkout still carries, answered by any tail of a tracked module's path, read for every tracked document at once because a name with no directory in front of it resolves as neither a link nor a repository path, with a full repository path left to the check that reads one and an absolute path naming a file inside a running job rather than a module of the checkout left unread, so a module renamed or retired is reported wherever a sentence sends a reader to open it, while one that moved between trees goes on answering for the name that sentence states, and - for a versioned record or protocol name any page quotes rather than a path - the declarations this repository's own code makes, the `schema` key a module stamps into a record or the constant a protocol module binds, read for every tracked document at once because nothing in the checkout is named `service-failure/1` for a link or a path check to resolve, with a span of versions read version by version, a module that only compares a value against a name read as a reader rather than its author, and the test suite declaring nothing, so a fixture cannot keep a retired schema documented, and - for a contract field a page quotes rather than a record name - the reads the code still makes, the key a module reaches by subscript, by an attribute it reads rather than a method it calls, as a `get` argument, as a key of a mapping it builds or of a record it prints as text, or as the member of the literal collection a validator enumerates its section with, under every section that module names or binds, read for every tracked document at once because a field an optional section declares is in no shipped contract for the task check to resolve, and stopping short of proving the chain resolves, which is what leaves a module handling both halves of a path answering for it, and - for a module constant a page quotes rather than a field - the assignment the module named by the quote still makes, read for every tracked document at once because a single name has an answer only as one module's top-level assignment, with the test suite read here since a quote states its own module, while a bare upper-case name is left unread because nearly every one these guides quote is bound nowhere - they are environment variables, the statuses a receipt carries, and keywords of upstream tools - and the few words some module happens to reuse belong to an assignment the sentence has nothing to do with -, and - for a callable this repository's own modules define rather than a name some page quotes - the references the checkout still makes, an attribute, a bare name, or an import, read out of every tracked module with the task recipes and the suite answering though their own definitions are left unread, since an upstream framework and pytest call those from outside, and with a callable a decorator hands to pydantic, a function nested in another body, a dunder, and a vendored module its own command line enters left unread as well, an exemption covering no tracked module reported in that module's place, and the readings that leave the group answerable by a reference to a callable of the same name, by a call a function makes to itself, and never by a string - together with the group list of that check, held to the groups it runs, and - for the gate a pull request is judged by rather than a page a reader opens - the checks the contributor checklist publishes and those a workflow runs, compared as commands in both directions so neither side can gain or drop one in silence, with the same checklist held to the pull request template that restates it, and - for a route guide whose table documents a module completely - a third direction over every module either route's tables do - the offline compiler and the training host verifier, the liveness check both routes drive, and the delivery helpers on the subset the inference route reaches: every failure of one of them is driven by a case the suite names, read at the expectation each case drives the refusal through, in what it asserts about a message it caught, or off the helper a suite catching a family of refusals in one place hands each one back from, in both dialects the suite is written in, and credited under the id a table of defects declares for the row carrying the sentence, so a failure a tightened guard stopped reaching, one reached only from a row pytest numbers by position, and a sentence short enough to name two of them are each reported by the row an operator is sent to | `test_public_release.py`, `test_repo_health.py`, `test_directory_readmes.py`, `test_community_metadata.py`, `test_training_guide.py`, `test_evaluation_guide.py`, `test_prose_artifacts.py`, `test_guide_tables.py` |

`tests/test_directory_readmes.py` compares this table with the tracked modules, so a new module
needs a row entry and a removed one must leave the table.

## Fixtures

Committed fixtures are small, public-safe, and read-only. Larger inputs — OCI layers, traces, job
directories — are synthesized per test into a temporary directory.

| Fixture | Contents | Read by |
| --- | --- | --- |
| `tests/fixtures/longbench-mini.jsonl` | A reduced LongBench sample for the gate replay | `tests/test_clean_benchmark_e2e.py` |
| `tests/fixtures/mmmu-mini.jsonl` | A reduced multimodal sample with inline images | `tests/test_clean_benchmark_e2e.py`, `tests/test_mmmu_eval.py` |
| `tests/fixtures/oci/buildah-whiteout-layer.tar.gz` | A real buildah layer that deletes a file, so whiteout handling is checked against a produced archive rather than a hand-written one | `tests/test_oci_layer.py` |
| `tests/fixtures/oci/buildah-whiteout-layer.json` | The recorded media type, descriptor digest, diff ID, and size of that layer | `tests/test_oci_layer.py` |
| `tests/fixtures/oci/hub-sglang-pi05-demo-layer.tar.gz` | A frozen delivery layer of a served demo image | `tests/test_oci_layer.py` |
| `tests/fixtures/oci/hub-sglang-pi05-demo-layer.json` | The recorded identity of that layer | `tests/test_oci_layer.py` |
| `tests/fixtures/training/mimo-bf16-identity.json` | Frozen BF16 MiMo-7B-RL identity fixture used to verify backward-compatible identity serialization | `tests/test_fp8_train_identity.py` |
| `tests/fixtures/training/mimo-bf16-signals.json` | Frozen BF16 MiMo-7B-RL signal fixture used by SFT precision comparison and identity tests | `tests/test_fp8_train_identity.py` |

## Optional requirements

No module fails because an optional dependency is absent; the affected cases skip with a reason that
`-rs` prints. The default development environment (`uv sync --frozen --extra modal`) satisfies every
import below except PyAV.

| Module | Optional requirement | Effect when absent |
| --- | --- | --- |
| `tests/test_mlplatform_base.py` | `bash`, `base64`, `sha256sum`, `gzip`, `dd`, `tar`, `stat`, `wc`, and `find` | The lock, lifecycle, and transfer cases skip, because the platform double answers them from a real shell inside a temporary pod tree; the helper and readiness cases still run against scripted replies |
| `tests/test_modal_mlplatform.py` | The `modal` extra | The whole module skips |
| `tests/test_modal_input_identity.py` | The `modal` extra | The case comparing the stub against the real volume surface skips; the identity logic still runs against the stub |
| `tests/test_modal_platform_branches.py` | The `modal` extra | The read-only mount plan, the staged-link, and the adapter cases skip, because all three import the adapter; the network convention, video calibration, and launcher cases still run |
| `tests/test_run_config_inputs.py` | The `modal` extra | The cases that feed resolved runtime inputs to the read-only Volume plan skip; the resolution, compilation, and rejection cases still run |
| `tests/test_run_config_reads.py` | The `modal` extra | The case holding each published keyword to the class that accepts it skips, because the environment a configuration names imports the extra; the walk over the configurations still runs, and a keyword handed to a class it cannot import is answered rather than reported |
| `tests/test_runtime_infer_modes.py` | `python_socks`, from the `modal` extra | The proxied-mode cases skip |
| `tests/test_video_eval.py` | `numpy` and PyAV | The array and container cases skip separately |
| `tests/test_video_eval_media.py` | `curl` and `numpy` | The transport and end-to-end cases skip without `curl`; the audio decode and frame array cases skip without `numpy`. The container cases need neither, because they drive the decoder through a stub module |
| `tests/test_action_eval.py` | `numpy` | The whole module skips, because the evaluator under test loads its reference pool with it |
| `tests/test_realtime_video_eval.py` | `numpy`, `websockets`, and `cbor2` | The whole module skips; the evaluator under test compares frames with `numpy` and streams over `websockets`, and `cbor2` stands in for the msgpack codec of the task image |
| `tests/test_grm_gate.py` | `rewardkit` | The rubric-parser case skips; the gate logic still runs |
| `tests/test_grm_model_metadata.py` | A non-empty ATIF file in `GRM_TEST_ATIF_PATH` | The extra trimming case skips; the committed fixture case always runs |
| `tests/test_solve_oci_packing.py` | Passwordless `sudo` | The real packing and collect case skips |
| `tests/test_fixed_window_benchmark.py` | `FIXED_WINDOW_GOLDEN_MANIFEST`, `FIXED_WINDOW_GOLDEN_VOCAB`, and `FIXED_WINDOW_GOLDEN_TRACE` | The offline golden export case skips; providing only some of the three is an error |
| `tests/test_clean_benchmark_window.py`, `tests/test_h20_open_tasks.py` | A usable IPv4 or IPv6 loopback | The affected probe cases skip |
| `tests/test_ray_isolation_contract.py` | A host that runs no Ray process of its own | The cases that read the real Ray process table skip, because a live `raylet` or `gcs_server` is indistinguishable from the local double |
| `tests/test_prepare_assets_download.py` | `huggingface_hub` | The case that checks the fetch argument names against the real package skips; every behavioural case drives a stub module instead, so nothing downloads |
| `tests/test_prepare_asset_volumes.py` | `huggingface_hub` and the `modal` extra | The two cases that compare a stub against the real repository-listing and volume surfaces skip; every behavioural case drives stub modules instead, so nothing downloads or publishes |
| `tests/test_prepare_gate_data.py` | `tokenizers` | The four token-counting cases skip; the conversion, selection, and freezing cases supply their own counts. The case that measures across worker processes also skips unless the start method is `fork`, which is what lets a pool worker inherit the tokenizer paths the case substituted |

## Contract boundaries

- A check stays offline. No cloud API call, no registry pull, no model or dataset download, and no
  outbound socket: services and platform jobs are replaced by local stubs bound to the loopback
  interface.
- A check never mutates tracked task sources. The generated per-task artifacts that `conftest.py`
  compiles are the only writes inside `tasks/`, and they are ignored by Git.
- New or changed executable logic arrives with a targeted check in the matching area, and the
  reverse direction is verified too: a deliberately broken input must fail the new check.
- A suite may open its docstring with a count of what it covers, and a suite that does writes the
  figure as a number word — `Twelve properties are covered:` — above one property per dash, each
  indented two spaces, continued at that indent, closed with a semicolon, and the last closed with
  a full stop. Nothing derives that figure, so `tests/test_directory_readmes.py:counted_coverage()`
  reads the header and the list together and the figure is held three ways: to the number of
  properties the list enumerates, so neither half can be edited alone; to that punctuation, which
  is where one property ends and the count is read off; and to the number of checks the suite
  defines, since a list may group several checks under one property but cannot claim properties the
  suite has nothing left to cover them with. That bound holds in one direction only, so each
  property also opens with the checks it answers for, backticked ahead of its colon —
  `` - `test_the_launcher`: the best-effort launcher … ``, the last property free to put its
  conjunction first — and `tests/test_directory_readmes.py:answered()` resolves every check the
  suite defines against those names. A name answers for the check it equals and, when it is a case
  class or a shared stem, for every check whose name continues beneath it at a segment boundary,
  which is how one property keeps standing for a group; where a group and a longer name both reach
  a check, the longer name wins, so a specific name carves one check out of the group beside it.
  Three shapes are reported: a check no property names, which is the check added without a
  property; a check two names of equal reach both claim; and a name left with no check of its own,
  which `tests/test_directory_readmes.py:idle_claims()` reports once the carving is resolved. Only
  the opening is read as a claim, so a backticked token the prose of a property reaches for stays
  prose. A header counting something other than properties — `Both routes are covered:` — states no
  figure and opens no list. The list is the only shape the figure is held in, so a count that runs
  on from its colon into a sentence — `Three units are covered: run_grm.py, …` — is reported by
  `tests/test_directory_readmes.py:inline_counted_claims()` and rewritten as a list rather than
  split on its commas, which in this corpus separate appositives and clauses as often as items.
- Workload identity, model precision, calibrated thresholds, and baseline denominators are asserted,
  not relaxed. A check that needs a cheaper workload builds its own fixture instead of weakening a
  task contract.
- An artifact a scored run records is downloaded with a literal remote path from
  `InferVerifier._collect_clean_benchmark`, or from a helper that step awaits on `self`.
  `tests/collection_artifacts.py` reads those fetches off the source and sorts them the way the
  step selects them: outside every `try` is required, so its absence voids a run and a fixture has
  to publish it; inside one is optional, and only logged; inside a branch on `config.gate_kind`
  belongs to that kind alone. Both the result fixture and the pod double are measured against that
  scan, and because a source reading can go stale in either direction,
  `tests/test_verifier_pod.py` drives one collection per gate kind and requires the artifacts the
  run asked for to be exactly the ones named for its kind. Two fetches stay outside the scan by
  design, each driven where it is priced: the per-case media of a video-only run, whose remote
  path is built from a case ID, and the fixed-window evidence, which is named from a module
  constant and selected by a contract field rather than by a gate kind.
- A failure table of a route guide quotes a piece of a message long enough to belong to one
  rejection. Where a table covers a module completely, `tests/guide_tables.py` credits every
  rejection to the row quoting the longest piece of it, so a row may stand for several rejections
  only while they spell the message the same way — one failure raised from two branches, which an
  operator reads one fix for. A row left standing for two different wordings is covering a
  rejection that has no row of its own, and a row standing for none is a second fix for a failure
  another row already explains, unless it is the row naming a note the module hands a caller to
  raise most specifically. The notes are credited the same way and kept grouped by the statement
  that builds each one, because an exemption held by bare containment would cover any row that
  happens to sit inside a piece of a note — its joiner, or a second piece of a note another row
  already stands for — including a quote cut down from the message of a rejection until it landed
  in one, which is the row this reading exists to report. The quote is read against the texts of
  the whole module as well, because attribution alone cannot judge it: a quote cut down to a piece
  other rejections build too — the rank label a liveness message leads with, the joiner before the
  pod — keeps whichever rejection no longer row claimed, so it is neither conflated nor shadowed
  and the piece is still raised by the module the row names, while an operator reading one of the
  other messages finds that same piece in it and is sent to this fix. Quote the stem of the one
  message a row explains; a stem two branches raising one text share is fine, since no third
  rejection builds it.
  Coverage of a module both routes share is measured per route, not per module: the rejections a
  guide owes rows for are the ones its own verifier reaches, which `imported_names()` and
  `reachable_rejections()` read off the names that verifier imports and whatever those call. Read
  whole instead, a guide would owe rows for failures its route cannot produce, and a row quoting
  the fixed part of a message would be reported as conflated over a branch the other route's
  guide documents. A module one route owns is read whole, which one further check holds equal to
  the per-route reading: the names the shared entry point imports have to reach every rejection it
  builds, so a helper nothing calls cannot leave the guide owing a row for a refusal no caller can
  meet. A verifier a harness runs is entered through no name at all — the harness holds an instance
  of the class a contract names and runs the base class's own entry point — so the entry points of
  the host verifier are read as the hooks that base declares, in `grm_verifier.SUBCLASS_HOOKS`
  (`tests/guide_tables.py:declared_hooks()`, which `hook_entry_points()` keeps the holder's own
  methods out of), and `reached()` follows the class from there the
  same way: a call on `self` resolves to the method the calling class declares, and any other call
  to the module-level function of the name it states. Read off the calls the base makes on `self`
  (`self_calls()`) instead, a step of the base's own would be offered as a hook, and a subclass
  declaring a method under that name would be read as a route entering there; the declaration is
  refused where a name it holds is not one the base both declares and dispatches to, and the funnel
  is held to declaring every method a subclass must answer
  (`tests/test_grm_gate.py:test_the_funnel_declares_the_hooks_a_published_verifier_overrides`,
  reading `abstractmethod` through `abstract_methods()`). A method reached only through an instance a
  caller holds is left unread, which under-reports rather than over-reports what the route produces.
  Where such a module rejects two different kinds of thing, the split is read off the
  exception each `raise` builds rather than off an entry point, because every caller reaches both:
  the training host verifier owes a row for each `RuntimeError`, `FileNotFoundError`, and failed
  remote command, which end a trial already holding a cluster and leave a receipt behind, and none
  for a `ValueError` or `TypeError` verdict on the contract it was handed, which the compiler
  reports first. Completeness is measured over the kind that owes rows; the three readings above
  are measured over everything the module rejects, so the one contract verdict the table does
  document is credited with it instead of being reported as a second fix.
- A verdict a route's host verifier passes on a compiled contract owes that guide no row, but it
  still owes a case. `tests/test_train_verifier_host.py` plants one defect per case in a published
  contract and holds the loader to the sentence its refusal has to lead with, naming each case for
  the defect it stands for rather than for its position in the table, so a case that stops reaching
  its refusal is reported by what it was driving. Those sentences are read back against the `raise`
  statements of the module through the same `tests/guide_tables.py:coverage()` a route guide is
  measured with, because line coverage cannot hold this: a blanket assertion that something was
  refused runs every one of those lines while leaving the wording free to be merged, reworded, or
  swapped for a different refusal entirely. The reading reports a verdict no case names, a case that
  no longer reaches one, a case short enough to cover two differently worded refusals at once, and a
  case named by a piece other verdicts of the module build too. Two kinds of verdict are driven by
  the path they name instead of by a stem of their own: every count a branch is sized or timed by is
  refused under its own contract path, read off the call that builds each label and expanded over
  the branches the contract declares, so a count added beside them has to be driven too, and an
  unusable measurement is quoted back by the value the trusted driver published. The refusals of
  the optional `network_preflight` section stay outside that completeness reading, because no
  published contract declares the section and the cases reaching them build one by hand in
  `tests/test_network_preflight.py`; the exemption is held by reading the sentences that file
  matches on and by requiring each exempted refusal to be spelled nowhere else in the module, so
  exempting by value cannot drop a verdict nobody is left driving along with it.
- A failure row is held in a third direction as well: the failure it sends an operator to has to
  still be reached. The two readings above hold each row to a statement that builds its message and
  each statement to a row, which leaves a failure free to stop being raised at all - a guard
  tightened upstream, a branch that returns early now, a mutation the loader rejects a step sooner
  - while the table goes on promising a sentence nothing arrives at.
  `tests/guide_tables.py:named_cases()` reads what each case of a suite holds a refusal to, under
  the name pytest runs that case as: the id a table of defects declares for the row carrying the
  sentence, or the function itself where no table parameterizes it. Both dialects of this suite are
  read, because a case holds its sentence wherever its dialect puts it — at the `match=` keyword a
  pytest expectation names its pattern at, beside the class `assertRaisesRegex` expects, or, where
  the expectation carries no pattern, in an `assertEqual` or `assertIn` about the message of the
  exception it caught. A refusal that never reaches a case as an exception is read the same way,
  off the assertion holding the output of the command against it: a tool entered through a
  command-line framework hands its own refusal to that framework, which prints it and exits the
  process, and a tool driven as a child reports every refusal on that child's streams. The case is
  still what holds the sentence and still what has a name, so both streams are read — a tool may
  announce a refusal on the one it reports progress on — through whatever the suite hands the stream
  back on: an attribute of the completed process, that process out of a mapping a helper returns, or
  a call of the suite that flattens a framed panel to one line before the comparison. A
  suite driving a family of refusals through one call may also catch in a helper of its own and
  hand the exception, or its message, back for each case to assert about; such a helper is read by
  what it returns, so the sentence still lands on the case that called it. `driven()` credits each
  failure to the cases naming it, and reports a failure no case reaches, a failure reached only
  from a row pytest numbers by position - no row, reviewer, or later reader can cite such a case,
  so a sentence carried under no name counts as none - and a sentence short enough to name two of
  these failures, which goes on passing while the one it was written for is reworded into the
  other. Nothing else in a suite is read: a fixture key or a planted value that happens to read as
  a piece of a message would stand in for a sentence no case ever asserted, which is why a bare
  `.value` is read only off a name an expectation of that case bound, a sentence a case states the
  message or the output must *not* carry is read as held by nobody — such a case passes precisely
  while the refusal it names reaches nobody — and a table assembled in a way this reading
  cannot resolve to rows is read as no rows rather than as an empty one. Declare `ids=` naming the
  defect each row of such a table plants. Both route guides hold the modules their troubleshooting
  tables document completely to this reading: `tests/test_training_guide.py` the offline compiler,
  from the suite of its own, and the host verifier, from the three suites its contract verdicts,
  its detached driver delivery, and its liveness preflight are each driven in;
  `tests/test_evaluation_guide.py` the liveness check both routes drive, and the delivery helpers,
  across every suite that drives one of the rejections this route can reach. A tool run by hand is
  held to the same reading without a table in front of it: `tests/test_sft_calibration.py` holds
  every refusal of the curve admission tool, which is what turns measured runs into the reference
  assets a training gate is scored against, so the sentence a refusal leads with is all its operator
  has. One comparison of that tool is exempt because no evidence reaches it - every run is read
  against the frozen record admission has already held to the canonical task identity, so a run
  recorded under another one is refused while it is being read - and the exemption is held by a case
  recording which frozen record each run was read against, which withdraws it the moment a run is
  read against a record of its own. `tests/test_harbor_baseline.py` holds every refusal of the
  baseline recorder the same way, with no exemption: it publishes the denominator every later
  speedup divides by, so the evidence refusals are each driven by a case named for the unsound
  measurement it plants and asserted to leave the destination empty, and the two publication
  refusals - a job carrying several runs of one task, and a task that already publishes a
  denominator - are driven through the command entry point, which is where that policy is decided.
  The calibration suite holds the precision comparison the same way. It is the other tool run by
  hand over those recordings, and what it publishes is the report an FP8 admission is argued from,
  so each refusal is driven by a case named for the unsound evidence it plants and asserted to
  leave no report beside the recording, and the verdict itself - a comparison that was published
  and did exceed a tolerance - is driven through the command, which returns that status rather
  than raising it. Two of its comparisons are exempt because no evidence reaches them: the MTP
  observations of either precision are counted off a grid each side has already been settled to
  while it was read, by the coverage check on the FP8 side and by the observer rank and step sets
  on the BF16 side, and the exemption is held by a case planting a duplicated receipt on one side
  at a time and reading back the earlier refusal that speaks for it.
  `tests/test_train_record_curve.py` holds the recorder those recordings come from with no
  exemption. The three refusals it names about its own invocation are argparse errors rather than
  exceptions, which this reading does not see, and they are driven by the two cases that run the
  command and read them off stderr. `tests/test_standalone_bundle.py` holds the standalone bundle
  builder with no exemption either: the bundle is the only artifact an outside reproducer runs, and
  it carries the evaluator sources, the compiled scoring contract, the frozen manifests, and the
  denominator every speedup divides by, so a defect the builder admits does not fail a run but
  scores one against the wrong data and reports a reward that looks sound. Each refusal is driven by
  a case named for the defect it plants - a manifest edited entry by entry, staged bytes that drifted
  from the manifest, a calibration a bundle cannot score with, a hardware no SOL key covers - and
  asserted to leave no bundle behind, since `--force` has already deleted whatever was at the output
  path. A refusal of this tool therefore leads with the clause naming what is wrong and interpolates
  the path after it: a sentence whose distinguishing clause sits behind an interpolated value is a
  shorter literal than the stem, which no case can name, and the reading reports it.
  `tests/test_harbor_dataset.py` holds the Harbor Hub dataset packager with no exemption as well: a
  published package is immutable once the dataset manifest names its digest, and an operator reads
  only the sentence the packager refused with, so each refusal is driven by a case named for what it
  plants - an organization or prefix no Harbor name can be composed from, a task contract the
  package cannot represent, a manifest that drifted from the digest it is pinned to, a prebuilt base
  that would not survive interpolation into `FROM`, a manifest file that does not load at all - and
  the name rejections are asserted to leave no package directory behind, inside `--output` or beside
  it. Two kinds of sentence are readable here only because the case spells the message whole and
  escapes it into its pattern: `matched_sentence()` reads the argument of an `re.escape` as text
  rather than cutting it at the parentheses a rendered message carries itself, and a table supplying
  such sentences is resolved through that escape too, so its rows are read as text. The statement
  this packager re-raises a staging failure under builds the task id and a separator and nothing
  else, so no case can name it; `driven()` leaves a statement spelling no name at all out of the
  reading, for the reason it leaves a bare re-raise out - what such a statement prefixes is held by
  whichever case names the refusal it wraps.
  `tests/test_public_release.py` holds the source export with no exemption either: a release cannot
  be recalled once it is downloaded, and what the export refuses is the last chance to keep a
  credential, a private path, or a file nobody can review out of one. Each refusal is driven by a
  case named for the defect it plants in the index the export reads - a credential file or a run
  directory someone staged, a symlink the index records or one left where a tracked file was, a
  named pipe reading it would block on, an index with nothing left to scan, a credential in a file
  that is staged, an entry a merge left in conflict, an archive already at the output path - and
  each is asserted to leave no archive behind, or to leave the one already there as it was. The
  cases stage their defect through `tests/test_public_release.py:indexed()` rather than writing it
  into the checkout, because the export resolves every source through the index and an unstaged
  file is a different case altogether; the two symlink rows read
  `scripts/release/export_source.py:index_entries()` back to show they plant the two halves the
  refusal is spelled with. The refusal that would overwrite an archive is in the reading at all
  only because it now spells a sentence: raising the path by itself told a publisher nothing about
  what the tool would not do, and a statement spelling no name is one `driven()` leaves out.
  `tests/test_prepare_asset_volumes.py` holds the whole asset path the same way, each module with no
  exemption: the freezer writes the SHA-256 manifest a task contract pins, the data and model
  publishers are the only writers of the readiness marker every later run trusts to mean that a
  volume holds exactly those bytes, and `harbor_envs/modal/asset_verify.py` is the stream
  verification that earns that marker - the model publisher copies that one file into a sandbox and
  runs it there, so its refusals reach the same operator as one line of a captured receipt. Each
  refusal is driven by a case named for the defect it plants - a listing with no file, no usable
  size, or one path twice, a small Git file whose bytes contradict it, a contract pinning another
  digest, repository, or revision, a local input short, long, or of the frozen size with other
  bytes, a marker truncated, published as a list, or attesting another manifest, a staged asset
  substituted by a directory or by a symlink pointing inside or outside the root - and asserted
  beside the absence of the marker a later run would have read. The four readings are one case
  parameterized by module, since the suite drives all four and `named_cases()` reads the whole suite
  either way; a row of a table matching on a clause two of them build is held to the whole sentence
  its own module spells, because `unspecific()` is read per module and would not report it. The
  verifier's rows are held to whole sentences for a second reason as well: `Asset SHA-256 mismatch:`
  and `Asset SHA-256 must contain 64 lowercase hex digits` share a stem that a shorter pattern would
  leave standing for either.
  `tests/test_prepare_gate_data.py` holds the accuracy-gate subset builder with no exemption too:
  the subsets it writes are pinned by digest in every long-context mount manifest, so a source
  defect it admits scores a calibrated gate against questions nobody selected. Its two refusals are
  driven by cases named for a source file that is not the official question set and a tier no
  question fits. The cases that plant a missing official column assert the field off the caught
  `KeyError` rather than matching on its name, because a bare column name reads as a piece of both
  those sentences and would otherwise stand in for one of them.
  The last two tools of this checkout that spell refusals of their own are held through the output
  of the command they are entered as. `tests/test_run_task_model_derivation.py` holds the launcher
  every scored run is started through, because a run it derives wrongly costs the GPU hours it takes
  to find that out: each ambiguous call it refuses is driven by a case named for what about the call
  cannot be resolved, and those cases read the refusal off the error panel the command-line framework
  prints rather than off an exception, since the framework is what turns the launcher's refusal into
  an exit status. `tests/test_reprice_lite_sol.py` holds the SOL recost the same way, split across
  both arrivals: the refusal of an unusable forward cost is raised at the caller that priced a batch,
  while the two that stop a capture from being republished reach an operator on the error stream of
  the command. Keeping that reading complete is what makes a reworded refusal part of the recost it
  belongs to - the calculator is frozen by the digest its receipt records, so a change to it is
  republished with the evidence or not made at all. Neither tool owes a case for the statement
  handing a child's exit status back: such a statement spells no sentence of its own, as the words of
  the command line it starts are that call's arguments rather than a message, so `rejections()`
  reports no text for it and `driven()` leaves it out for the reason it leaves a bare re-raise out.
  Reading one module at a time is what both halves of that crediting leave open: a sentence names a
  refusal by containment, so a case naming one tool's refusal names an identically worded refusal of
  any other tool just as readily, and a message interpolating a value at both ends leaves a joiner
  for a stem that a longer sentence of some other tool carries as a piece of its own.
  `tests/guide_tables.py:held_refusals()` reads which modules a suite holds and which suites each of
  those readings is handed, off the calls the suites make rather than off a list kept beside the
  readings; `held_across()` collects the suites credited to one module wherever they are written;
  and `shared_drivers()` reports a sentence naming the refusals of several modules credited from the
  suite holding it. That sentence is where the hazard becomes a wrong credit: the reading of either
  module passes on a case that may have driven the other, and the tool nothing drove reads as
  covered. Two tools sharing a sentence that no shared suite reaches are left alone, since neither
  reading is handed the other's cases — the two SOL analysis tools refuse an unusable run path in
  the same words and are each read from a suite of their own, which is what a reading pointed at a
  suite driving both tools would take away. Which argument of such a call carries the module and
  which the cases is bound by the names `driven()` declares them under, read off its own signature
  by `crediting_arguments()`, because position is how the suites of this checkout write the call
  today rather than what it says: a suite reworded into keyword arguments holds the same module,
  and a ledger reading position alone would let that rewording take it out with every other reading
  still green. A name in either position that these readings cannot resolve to a module, a
  call handed cases they cannot follow, and a call handing the rejections of a module through
  arguments nothing binds to a parameter — unpacked from a sequence or a mapping, left out, spelled
  twice, or named as a parameter `driven()` does not declare — are refused rather than passed over:
  a reading that stopped early would report the modules it did reach as the whole of what the suites
  hold, and nothing would say otherwise. A call handed what a table attributes instead, as the
  readings of the two guides make it, holds no module of this checkout and is left alone however the
  rows reach it.
  A tool that hands a reviewer a report instead of raising refuses the same way, and
  `tests/guide_tables.py:verdicts()` reads those refusals where `rejections()` finds none: the
  offline SOL audit files one verdict per check — a name, a status, and the sentence a reviewer
  reads beside it — and the failing status is the one asking for something to be done, so it is both
  the row a guide sends a reviewer to and the row a case owes.
  `tests/guide_tables.py:filings()` reads what each case of `tests/test_audit_sol.py` reads back off
  that report — a name among the failures, a status held to the failing one, the whole list of names
  a result failed, or the detail filed under one name — and `filed()` credits each failure to the
  cases that named it, reporting the same three gaps: a failure no case reaches, one reached only
  from a helper or a row pytest numbers by position, and, since one name is often filed by several
  branches, a branch whose sentence no case tells apart from the sentences its siblings file. A name
  composed out of the quantity being reconciled is read through the values its loop carries, because
  a reviewer meets each of them as a row of its own, while a name spelled in a way this reading
  cannot follow is reported as undriven rather than exempted — no case and no row of a guide could
  cite such a name either. The guide behind that report is held both ways as well: every check the
  module files has a row of the Checks table in `docs/sol-audit.md`, every row names a check it
  still files, and a row stating a failure condition for a check that only ever reports is reported,
  because that is a finding a reviewer would act on and never see.
  What those two tools raise rather than file is read as its own answer, where the reading by filed
  failure finds nothing: an input neither can price leaves no record to file a verdict into — a path
  holding no recorded result, a reward record that is not an object, a receipt claiming a deployment
  and recording no measurement, a frozen contract naming neither a denominator quantity nor a gate,
  and a report destination nothing could be written to — so `rejections()` and `driven()` hold those
  refusals to cases named for the input they plant, the same way they hold the refusals of the
  hand-run recorders. Nothing there is exempted for being an input error: every case that audits a
  readable result passes without reaching one, which is how a refusal added beside them ships driven
  by nothing. A case spelling such a sentence into a pattern escapes it, because each `.` of a file
  name would otherwise stand for any character and leave the names it separates unasserted. The two
  refusals the summary raises before it reads anything are driven from the command-line suite, where
  the entry point renders them as a usage error, so both suites are read for its cases.
  A tool too large for one pass over a checkout reports in groups, and neither of those readings
  reaches it. The offline repository health check appends its findings to a list: there is no
  statement for a case to name, no row filed at a status, and each sentence is assembled out of a
  path, a line, and a fragment of the defect — pieces no case is held to one by one. The unit there
  is the group an operator runs by name, so `tests/guide_tables.py:groups()` reads the entries
  `check_repo_health.CHECKS` registers, `reports()` reads what each case of
  `tests/test_repo_health.py` asserts the report of one of them carries — a report compared against
  a non-empty list, a length the comparison requires to be at least one, a sentence among the
  problems, a row read back by index, or a fragment matched over the report — and `exercised()`
  reports the two gaps a rejection has: a group no case drives to report a problem, and one driven
  only from a shared helper, which is a group nothing can cite. A helper the case plants its defect
  through is followed either way the suite writes one — a function it calls by name, or, where the
  suite is a class, a method it reaches on `self`, resolved against the methods that class declares
  — so the group lands on the case rather than on the helper. Only what a case asserts is read,
  and only at the `assert`: the case running every group against this checkout proves it is clean,
  which is the opposite claim and the one thing a clean checkout can say, while a report an
  assertion prints beside its claim states nothing about what the group found. A group driven only
  through the command line is reported as undriven, since a run of the whole tool says which group
  found something only in the count it prints. `unregistered()` reads the same table the other way:
  a check it neither selects nor reaches through a registered group runs in no checklist and no
  workflow, while the cases driving it pass and the `callables` group goes on seeing it referenced.
  What that tool raises rather than reports is a different answer and is read as one. A tree whose
  index cannot be judged as published is turned down before any group runs - every group reads its
  paths and modes out of that index - and the command line prints the sentence and exits 2 instead of
  counting it among the findings, so `rejections()` and `driven()` hold those refusals to a case
  named for the tree it plants, the same way they hold the refusals of the hand-run export. Nothing
  there is exempted for being an input error: the reading by group would leave a refusal added beside
  them driven by nothing, since a readable checkout never reaches one. The pages that summarise what
  that tool covers are held to the same table: `tests/test_repo_health.py:summarised_groups()` reads
  the bare backticked words of one block — the paragraph of [CONTRIBUTING.md](../CONTRIBUTING.md)
  and the row of [scripts/README.md](../scripts/README.md) — and each has to name every registered
  group once, in the order a run reports them, so registering a group is not finished until a
  contributor reading either page can see it. The sentence of [README.md](../README.md), the item
  of the pull request template, and the opening line of the development guide abbreviate on
  purpose and are left unread.
- What a failure row writes beside its quote is held too, because the piece it quotes goes on
  matching whatever the rest of the message becomes. A row usually spells the whole message out in
  its fix, with a placeholder where the message interpolates a value, and that spelling is the form
  an operator matches a log line against: `tests/guide_tables.py:shapes()` reads the texts of the
  named module as the pieces it spells with a gap at each interpolation, and `Shape.spells()` holds
  the spelling to one of them. A guide may be more concrete than a shape inside a gap - a message
  rendering a module constant is more use to an operator spelled out, and the value is what they
  will be holding - but may not differ from the text around it. The row's own quote has to sit in a
  piece the module spells, so a shape whose fixed text is a joiner answers for no row, and
  `tests/guide_tables.py:Guide.spelled_messages()` reads only a token containing that quote and
  longer than it, because every other token of a fix names a field, a path, or a constant, which
  this reading says nothing about. A sentence marking a piece of some other text instead - the
  prefix a rank's tail arrives under, the line a probe is expected to leave on stdout - claims only
  that the module writes that piece, which is all an operator greps a job directory for, so
  `tests/guide_tables.py:Guide.marked_pieces()` reads what the sentence marks as one and holds it to
  the literals of that module. Both are read off the column a row explains itself in, and a table
  with no such column is refused rather than read as a table with nothing to say; a section whose
  rows all quote their message whole is read as empty instead, so each guide is held over its
  failure tables together rather than section by section.
- A fix also says which file to open, and that name is the part of the sentence an operator has to
  be able to find: a receipt renamed in the code leaves the row sending them to a file nothing
  writes, which reads exactly like an artifact the run failed to produce, so a stale name is worse
  than no name at all. `tests/guide_tables.py:Guide.named_artifacts()` reads the files and
  directories the fixes of a failure table quote, and `artifact_names()` reads the names a set of
  modules can put in a run's tree off their literals and f-strings. A path is held segment by
  segment, because a run assembles one a directory at a time while a guide writes the whole of it,
  and `Segment.names()` matches a segment the way a shape matches a message: the text the module
  spells is the guide's to get right, and a rank or an attempt stands in each gap, so a segment that
  spells only separators answers for nothing and a name led by a gap cannot answer for every file of
  a run. Two modules often name one file between them - a driver chooses a tag, the helper shipping
  its log appends the extension - so `ArtifactNames.names()` also reads a name as a stem one module
  spells plus text another appends, and what may be appended is an extension and nothing else,
  or the tail of a message would compose a name. What may be extended is narrower still: a module
  spells the keys of the records it writes and the labels a status takes as readily as a path, and
  each such word dressed in an extension some helper appends would answer for a file nothing writes,
  so `Segment.compound()` admits as a stem only a name assembled out of parts - through a gap the
  run fills in, or the separator a tag is joined with - while a bare word goes on answering for the
  directory it is written as. Which modules may answer is passed in by the guide
  being held, since a name resolved against the whole repository would let a tool or a fixture stand
  in for the run; `names_artifact()` states what is read as such a name at all, so the fields, flags
  and constants quoted beside it carry no claim here, and a path of the repository itself is left to
  the link check that already holds it.
- A file a guide names in a sentence instead of a row is held to the same writers, because a sentence
  is where such a name rots unseen: no row states it, so a renamed receipt leaves prose sending an
  operator to a file no trial has and nothing anywhere goes stale.
  `tests/guide_tables.py:Guide.prose_artifacts()` reads those names over the whole guide, since a
  sentence owes the same thing wherever the guide puts it, and reads them out of `Guide.prose()` —
  the guide with its fenced blocks and its table rows removed, because a fence quotes text the guide
  is not speaking in its own voice and a row is answered for by the readings of its own columns. What
  is read there is narrower than what a fix names: a sentence also quotes the engine tree inside an
  image, the run root the harness creates and the task a submission was packed from, so
  `names_run_artifact()` reads a file of a documented kind, or a directory, only where the token
  places it in a run's own tree — absolute, spelling a segment only the run can fill in, or, for a
  file, standing alone under the name its receipt carries. A relative path of two segments or more is
  therefore the tree the guide is describing rather than a place in a run, and a directory of the
  repository stays out even where the guide writes a placeholder for the task inside it. A name
  standing alone is read only while `published_file_names()` finds no file of that name in the
  index: a page quotes the `launch.sh` a task ships exactly as it quotes a receipt, and asking a
  route for a writer of a file this repository publishes would report a sentence that is right. The
  index is matched by name alone and read instead of the worktree, so the contracts the compiler
  generates stay on the artifact side, while a record the harness leaves whose name some asset of
  the tree carries goes unread with them — a name left unheld rather than a correct page reported.
  Each guide passes its own writers: `docs/training.md` passes the compiler beside them, because the
  provenance of a run's sources is recorded next to the compiled task rather than by the route, and
  `tests/test_grm_verifier_wiring.py` holds `verify/README.md` to the records of the whole
  verification tree, the guide being the one the tree shares.
- The pages that carry no table at all name those files too — the job directory a reviewer attaches,
  the manifests a self-hosted run unpacks — and there nothing else holds the name either.
  `tests/test_prose_artifacts.py` applies the same reading to each of them, against the modules of
  the route that page documents, and sweeps the tracked documents so a page whose sentences name a
  run's file is held either there or by the guide module that already reads it. A file the harness
  leaves beside a trial, such as the per-trial record a submission is asked for, is declared on the
  page quoting it and held to being written by nothing in the checkout, so the declaration is what
  goes red if this repository ever starts writing one.
- Before a fix names a file it names a key: the runtime section a contract was refused over, the
  budget a branch ran out of, the kind of replay a step went non-finite in. A bare word like that is
  the last quote of the sentence nothing else holds — it carries no path, no case and no extension
  to tell it apart — so a renamed key leaves the row explaining a failure by a setting the route no
  longer has while every other reading of the guide stays green.
  `tests/guide_tables.py:Guide.named_keys()` reads those words out of the fixes of a failure table,
  with `A_WORD` stating what is read at all, so the field paths, constants, records and artifacts
  quoted beside one are left to the readings that own them. `word_spellings()` reads what a module
  spells back: every literal that is nothing but such a word, the keys it subscripts with, the
  attributes it reads, the names it binds, the parameters and keywords it takes. The whole module is
  read rather than any one statement, because the claim a fix makes is that the module still works in
  terms of the word — the same stance `written_segments()` takes to a name — which means a key renamed
  everywhere but one local is under-reported, the direction these readings are written to fail in. A
  literal is read whole for the opposite reason: a word cut out of a sentence the module renders or
  out of a line it runs is not the module working in terms of that word, and crediting one would let
  a module's own prose answer for a key nothing of it reads.
  A module that refuses a whole family of keys by their shared prefix answers for every member,
  since that is what it really spells, and only a literal that is nothing but a prefix opens such a
  family: a prefix cut out of a longer literal would let any key answer for every key sharing its
  first word. Every fix of `docs/evaluation.md` explains a message by keys the module raising it
  reads, so that guide needs no exemption; `docs/training.md` credits the module whose traceback an
  operator meets even where another module of the route owns the key — the compiler refuses a
  section of the inference run configuration without reading it, the shared delivery helpers poll
  against budgets the training verifier opened — and `tests/test_training_guide.py:KEY_OWNERS`
  registers those with the owner and the reason, held in both directions so an entry whose key has
  come home to its own row, or whose owner has stopped spelling it, is reported rather than left
  standing.
- Not every bare word a fix quotes is a key. One row of `docs/training.md` explains a bundle that
  would not extract by whichever stream `tar` or `sha256sum` wrote, because what failed is a command
  a pod ran rather than anything a contract set, and the two kinds of word are spelled alike, so
  which one a quote is cannot be read off the cell. Such a word is held to what the credited module
  really runs: `tests/guide_tables.py:commands_run()` reads the line each call of `RUNS_A_LINE` is
  handed — followed through the name a branch assembled it under, and through the first element of an
  argument vector — and credits the word a shell would take as the program, which is the first of the
  line and the first after each operator ending the command before it. A word spelled anywhere else
  in the line names an argument, a flag, a variable being assigned or a program the line interpolates,
  and a word a conditional introduces directly is read as none, which under-reports in the usual
  direction; the words `SHELL_CONTROL` names run nothing at all. Registering these quotes as keys
  owned elsewhere would state the opposite of what they are, so
  `tests/test_training_guide.py:test_every_program_a_fix_names_is_one_the_module_it_credits_really_runs()`
  holds every quote the key reading leaves to it, and keeps a floor under how many there are so that
  neither a rewritten row nor a wider reading of a module's literals can leave this one answering
  nothing.
- A table that documents the fields of a receipt is read in both directions: a field no row lists
  is undocumented, and a row listing a field nothing writes is stale. Neither direction can be
  measured against one record, because a receipt rewritten when the work it describes ends carries
  the fields of whichever way that happened — the exception fields only on an unfinished phase, the
  deadline only on a bounded one. `tests/guide_tables.py:receipt()` therefore reads the record off
  the statements that build it, inside the scope that builds it, and refuses a splat rather than
  reading past keys the source does not name; `Guide.field_tables()` reads the tables of a section
  by the schema each one states in its own `schema` row, so a section describing two receipts
  cannot have one table answer for the other. `tests/test_grm_verifier_wiring.py` holds the two
  receipts of the verifier funnel to that reading three ways at once: the table, the writer, and
  the union over every way a phase can end — completed, unbounded, cleanup, failed, timed out,
  cancelled, and still open — so a field written on a path nobody drives is reported instead of
  passing as documented. A status is read the same way, against the paths rather than against a
  name held in the test: the statuses a table lists are the ones a finished receipt reports, and
  one a record only carries while it is open is named nowhere in the section, because publishing it
  beside the terminal ones would offer a verdict for a trial that has not reached one. Which of
  those two a status is comes from the statements that write it — `Receipt.updated_to()` holds what
  a key is rewritten with, `Receipt.only_declared()` what it is only first written with — so the
  prose of a section answers to the same writer its tables do, rather than to every all-caps
  constant the module happens to carry, which would demand a row for an environment variable. The
  halves are named after those statements and not after a stage of the work, because a receipt
  written once states its whole verdict in the first of them; a case reading the first half as an
  unfinished run therefore holds the split against the paths it drives before relying on it.
- A table that documents the phases a run opens is read in both directions too, off the
  `phase(...)` calls that open them: a phase with no row leaves an operator whose run was cut short
  with no budget to read, and a row naming a phase nothing opens, or the wrong deadline for one,
  sends that operator looking for a receipt the trial has none of.
  `tests/guide_tables.py:phases()` renders each label from its own call rather than matching a
  literal, because a route opening one phase per branch builds the label out of the branch it is
  running, and keeps the budget as the tokens a table could state — a count of seconds, or the last
  name of the field the call reads one off, so the contract field a guide names answers for the
  local block the code reads it through. A budget handed over by keyword, or assembled out of
  anything else, is refused rather than read past: a missed budget would report an unbounded phase
  and let a row claiming a deadline pass as current. `tests/test_training_guide.py` holds the
  training route's six branch phases to that reading, along with the directory each receipt lands
  in and, for the one row that states no budget of its own, the name of the trial-wide phase whose
  deadline it inherits. A helper that takes its label as a parameter names no phase of its own —
  the receipt carries whatever a caller passed — so `phases()` reports it as a phase its module
  cannot name rather than refusing the module, and the guide of a route is owed a row by the call
  sites instead. `tests/guide_tables.py:calls_to()` finds those calls, bare or through a holder, so
  the omission is proven rather than assumed: `tests/test_evaluation_guide.py` holds the inference
  route's seven phases to the reading above and then reads every module under `verify/` for a call
  reaching such a helper, which turns the binding red the moment one is driven under a label only
  its caller knows.
  Which phase each one is nested in is stated by the same table and read off the same calls, because
  what a phase really has is its own budget cut down by every deadline above it: a nested phase
  inherits the deadline of the phase around it and can only shorten it, so the budget a row states
  is a ceiling and not what that phase got. `tests/guide_tables.py:nesting()` reads the chain
  enclosing each label by walking the calls one entry point makes and carrying the phases open at
  each one, because a route opens a phase around a call and the phase inside it two functions
  deeper, which syntax alone would place under neither. The chain a route hangs from is read off the
  call the base verifier makes into the route it grades, so the trial-wide phase around every other
  one is proven rather than spelled out by a check, while a call into another module is not
  followed: a guide is held at the phases of its own route. A label reached under two different
  chains is refused rather than reported as either, since no row could state which deadline bounds
  it, and so is a phase opened outside a `with` statement, which leaves no body to place under it.
  `tests/guide_tables.py:Guide.phase_nesting()` reads what a row states in either spelling — the
  phase it takes its deadline from, or the phase it is nested in — and in whichever column the row
  puts it; a row naming none is read as a phase nested in nothing, which is what a cleanup phase is,
  since it carries a budget of its own precisely because it takes none from above. Both route guides
  are held to that reading and each has to keep one such row, so a call moved out of one phase into
  another turns its table red instead of leaving an operator reading a deadline that no longer
  bounds the phase the row describes.
  Where such a row explains how a budget is arrived at instead of stating one outright, the figures
  of that explanation are held too, because a row walking an operator through a floor, a ceiling, or
  a multiplier the code stopped using reads as current while the reading above it stays green: the
  budget is a computed expression either way. `tests/guide_tables.py:budget_figures()` resolves the
  numbers each `phase(...)` budget really reaches the way the interpreter does — through the name it
  is bound to in the innermost scope binding it, through both sides of an arithmetic expression,
  through the branches of a conditional and the elements of a list, and through what a helper of the
  same module returns — and stops wherever a figure is not the module's own to state: a contract
  field, a platform estimate, and a call that decides a number for itself contribute none, since a
  guide explaining those would be explaining someone else's arithmetic. Only the calls that combine
  numbers handed to them are read through their arguments, so a budget built by taking the larger of
  a floor and an estimate still owes that floor a figure, while the estimate inside it owes nothing.
  `tests/guide_tables.py:Guide.phase_figures()` reads every run of digits a row states outside its
  backticks, together with a quoted token that is nothing but digits, and keeps the figures of a
  whole row as one set: which column states a number is a matter of how the row reads, and a
  derivation repeating the budget beside it still states every figure its phase reaches. A digit
  glued into a name — the rank of `Rank-0`, the width of `FP8` — is part of that name, and a count
  written as a word is left unread, so a sentence counting something other than seconds is not taken
  for a deadline; a figure a guide means to be held has to be written as one. Both route guides are
  held to that reading, each required to keep a derivation of more than one figure so the check
  cannot pass by finding nothing, which turns a retuned ceiling or a dropped multiplier red in the
  column that exists to explain it.
- A phase a guide names in a sentence instead of a row is held to the same calls, because a sentence
  is where a renamed phase rots unseen: no table states that label, so nothing goes stale.
  `tests/guide_tables.py:Guide.phase_names()` reads what the prose of one section calls a phase, and
  only that — every other quoted token of such a section names a field, a status, or a file, and
  holding those to the phases a route opens would bind the sentence to nothing it says. The labels
  it is held against come from `opened_phases()`, which groups the phases of several modules by
  label, since a guide the whole verification tree shares names a phase of whichever route writes
  it. `tests/test_grm_verifier_wiring.py` holds `verify/README.md` to that reading in both of its
  sections that name a phase, and requires the trial-wide phase the funnel opens — read off that
  module, not spelled out — to be one of them. The field holding that label is read more strictly
  than the prose: its examples have to be labels a call writes literally, recorded in the directory
  the section sends an operator to, and to include the teardown shape the `cleanup` field beside
  them is explained in terms of, because a family spelling such as `<profile>-driver` is how a table
  names the phases a branch opens and not a value any receipt carries.
- A reading named in this section is spelled as the call it is, qualified by the module defining it
  — `tests/guide_tables.py:nesting()` — or bare where the reader it belongs to is already named, and
  `tests/test_directory_readmes.py` holds every such name to a definition of that module. A reading
  renamed or withdrawn then turns this section red, instead of sending the next contributor looking
  for a reader that no longer exists and writing a second one beside it. Any page is held the same
  way where it explains a surface by the calls it offers - the cluster provider the training guide
  asks a contributor to write owes `verify/delivery/patch_eval.py:role_pod_names()`, which that
  guide quotes bare - because a name spelled that way is stated by no table and goes on reading as
  current long after the helper is gone. Where such a quote names no module, the modules the page
  quotes elsewhere are the search space, since those are what its reader has to look through; a
  page-to-module table kept in a check would go stale the same silent way the sentence does. A
  method is held to the class a quote states where it states one.
- A page that writes a member's parameters beside its name — the provider surface the training
  guide hands over includes `harbor_envs/abstract_mlplat/mlplatform_base.py:start(force_build=False)`,
  which that guide quotes bare — is held to those parameters too, by
  `tests/test_directory_readmes.py:takes()` against the same resolved definition, since a renamed
  parameter rots in a sentence exactly the way a renamed helper does.
  What makes such a token a name handed over rather than a call the prose is explaining is the
  shape of its argument list, read by `tests/test_directory_readmes.py:argument_names(arguments)`:
  keywords and bare names are the member's own parameters, while a value (`bind(0)`), an elision
  (`phase(...)`), a splat, a formula, and a signature written with a keyword-only marker or an
  annotation are all left unread rather than reported, so a page explaining one call is never held
  to a definition of it. The value a keyword carries is not read either — `force_build=False` and
  `force_build=True` name the same parameter of the same definition, and which one a sentence
  chooses is its own business.
- A curve protocol is identified by the version a gate policy pins it under, so no two of them may
  bind the same one: selecting a protocol matches that version against the candidates a reader hands
  over and answers with the first that carries it, which makes a shared version a contract read by
  the wrong protocol rather than an error anybody sees.
  `tests/test_curve_contract_blocks.py:identities()` reads the version every training-route payload
  binds off the manifest shipping it, so a fifth protocol is registered by shipping it on that route
  and loading it in that module — until it is loaded there, the reading reports it rather than
  holding it to anything. Two lists of those versions are kept by hand and read back against the
  protocols: the candidate set each reader states, since a module binding no identity reaches a pod
  as an attribute error, and `CURVE_PROTOCOLS` in the legacy checkpoint driver, which cannot derive
  it — the modules ship from two directories and are imported flat on a pod — and which decides the
  gate keys a configuration owes and whether that driver refuses a curve task at all.
- A check that must keep a TCP port to itself either holds the socket for as long as it needs the
  port, or reserves one outside the window `/proc/sys/net/ipv4/ip_local_port_range` names. A port
  read back from a `bind(0)` that was then closed is not reserved: on a busy host the kernel hands
  it to an unrelated process moments later, which makes the check fail for a reason the change under
  review did not cause. `tests/test_ray_isolation_contract.py` reserves ports this way.
- A check of a command-line entry point runs it as a real child process of `sys.executable` with a
  pruned environment and no `PYTHONPATH`, so the script has to resolve its own imports and exit
  code the way a reviewer invokes it. `tests/test_schemas_build.py`, `tests/test_standalone_grm.py`,
  and `tests/test_analysis_cli.py` drive their entry points this way.
- Everything here is English, including comments and skip reasons; the `language` group of
  `scripts/release/check_repo_health.py` enforces it.

See [Development](../docs/development.md) and [CONTRIBUTING.md](../CONTRIBUTING.md) for the
surrounding workflow, and [verify/README.md](../verify/README.md) for the verifier most of these
checks cover.
