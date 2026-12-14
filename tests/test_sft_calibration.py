"""Verify SFT curve admission end-to-end with synthetic receipts (not GPU evidence)."""
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest
import yaml

from schemas.build import _materialize, emit_verifier_config, load_yaml
from scripts.calibration import admit_sft_curve
from scripts.calibration.admit_sft_curve import admit
from scripts.calibration.compare_sft_precision import compare, digest, main, protocol
from tests.guide_tables import driven, named_cases, rejections, stem
from verify.training.fp8_coverage import RECIPE_SETTINGS, ROLES, SCHEMA
from verify.training.train_verifier import build_profile_payload

ROOT = Path(__file__).resolve().parents[1]
ADMISSION = "scripts/calibration/admit_sft_curve.py"
COMPARISON = "scripts/calibration/compare_sft_precision.py"
SUITE = "tests/test_sft_calibration.py"
# The one comparison of the admission tool no case drives, because no evidence reaches it: the
# reader of the anchor's frozen record refuses a run recorded under another identity first.
GUARDED = ": configuration identity differs from the canonical task"
# The two readings of the comparison no evidence reaches, for the reason held below: the MTP
# observations of either precision are counted off a receipt set already settled to the grid.
SETTLED = ["Duplicate MTP rank/step", "Missing MTP rank/step"]
RUNS = {"b1", "b2", "kg", "nu", "wl", "nm"}
REPORT = "bf16-quality-comparison.json"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")
    return path


def archive(path, records, member="rank-0.jsonl"):
    data = ("\n".join(json.dumps(row) for row in records) + "\n").encode()
    with tarfile.open(path, "w:gz") as stream:
        entry = tarfile.TarInfo(member)
        entry.size = len(data)
        stream.addfile(entry, io.BytesIO(data))


def records_of(path, member="rank-0.jsonl"):
    with tarfile.open(path) as stream:
        with stream.extractfile(member) as entry:
            return [json.loads(line) for line in entry]


def resign(run):
    """Rebind a run receipt to the signals the run now carries, so only the planted defect is read."""
    summary_path = run / "run-summary.json"
    summary = protocol.read_json(summary_path)
    summary["signals_sha256"] = digest(run / "record/curve-signals.json")
    write(summary_path, summary)


def rebind_candidate(run, patch):
    """Rewrite every receipt binding of one run to another candidate artifact digest.

    The signals, the run receipt, and the observer config and archive all name the patch, so a run
    that reuses another candidate's artifact has to be rebuilt on all four sides; otherwise the
    recording guards reject the mismatch before admission reads which artifact was measured.
    """
    signal_path = run / "record/curve-signals.json"
    signals = protocol.read_json(signal_path)
    signals["patch_sha256"] = patch
    write(signal_path, signals)
    summary_path = run / "run-summary.json"
    summary = protocol.read_json(summary_path)
    summary.update(patch_sha256=patch, signals_sha256=digest(signal_path))
    write(summary_path, summary)
    audit = run / "gate-fp8-audit"
    config = protocol.read_json(audit / "config.json")
    config["patch_sha256"] = patch
    write(audit / "config.json", config)
    records = records_of(audit / "receipts.tar.gz")
    records[0]["patch_sha256"] = patch
    archive(audit / "receipts.tar.gz", records)


def rebind_configuration(run, config):
    """Record one run under a changed launch configuration, as a run measured under it would be.

    The measured configuration identity is named by the signals, the observer config, and the
    observer receipts alike, so a run that was actually measured under another configuration names
    the same fingerprint on all three sides; rewriting only the config would plant the recording
    guard that reads them against each other instead of the difference between the two controls.
    """
    write(run / "gate-verifier-config.json", config)
    candidate = protocol.candidate_config_fingerprint(config)
    signal_path = run / "record/curve-signals.json"
    signals = protocol.read_json(signal_path)
    signals["candidate_config_sha256"] = candidate
    write(signal_path, signals)
    resign(run)
    audit = run / "gate-fp8-audit"
    audit_config = protocol.read_json(audit / "config.json")
    audit_config["candidate_config_sha256"] = candidate
    write(audit / "config.json", audit_config)
    records = records_of(audit / "receipts.tar.gz")
    records[0]["candidate_config_sha256"] = candidate
    archive(audit / "receipts.tar.gz", records)


def rerecord(run, frozen):
    """Replay one run over a changed frozen asset, keeping its measurements where they were.

    The signals carry the digest of the frozen file and one contract row per optimizer step, both
    read back by the recording guards, so a run replaying other inputs is rebuilt from the asset it
    replayed rather than left naming the previous one.
    """
    frozen_path = write(run / "record/curve-frozen.json", frozen.model_dump())
    signal_path = run / "record/curve-signals.json"
    signals = protocol.read_json(signal_path)
    signals["frozen_sha256"] = digest(frozen_path)
    signals["steps"] = [{**step.model_dump(), "loss": measured["loss"],
                         "global_grad_norm": measured["global_grad_norm"], "completed": True}
                        for step, measured in zip(protocol.step_inputs(frozen), signals["steps"], strict=True)]
    write(signal_path, signals)
    resign(run)


@pytest.fixture
def calibration_runs(tmp_path):
    cfg = load_yaml(ROOT / "tasks/train-mimo-7b-sft-fp8/task.yaml")
    cfg["environment"]["gpus"] = 1
    scoring = cfg["verifier"]["scoring"]
    scoring["workload"]["batch_size"] = 1
    scoring["gate_policy"]["schedule"].update(batch_count=2, datums_per_batch=1, minibatch_size=1)
    scoring["gate"].update(replay_steps=2, replay_batch_size=1)
    for profile in scoring["experiments"].values():
        profile["gpus_per_node"] = 1
    scoring["gate_policy"]["identity"]["workload_sha256"] = protocol.workload_fingerprint(scoring)
    inventory = {"schema": "train-fp8-modules/1", "model_config_sha256": scoring["model_config_sha256"],
                 "modules": ["trunk.linear", "mtp.linear"]}
    inventory_bytes = (json.dumps(inventory) + "\n").encode()
    scoring["fp8_coverage"]["modules_sha256"] = hashlib.sha256(inventory_bytes).hexdigest()
    task = tmp_path / "task"
    task.mkdir()
    (task / "task.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    config = json.loads(emit_verifier_config(_materialize(cfg)))
    profile = SimpleNamespace(name="gate", **config["experiments"]["gate"])
    payload = build_profile_payload(config, profile)
    manifest = {"calibration_id": "synthetic-test-only", "mount_prefix": "/mnt/assets/test-only",
                "baseline": ["b1", "b2"], "known_good": ["kg"], "no_update": ["nu"],
                "wrong_lr": ["wl"], "no_mtp": ["nm"], "bf16_control": "bf16"}
    for name, mode in (("b1", "baseline"), ("b2", "replay"), ("kg", "known_good"),
                       ("nu", "no_update"), ("wl", "wrong_lr"), ("nm", "replay"), ("bf16", "baseline")):
        run = tmp_path / name
        precision = "bf16" if name == "bf16" else "fp8"
        current = copy.deepcopy(payload)
        if precision == "bf16":
            current["workload"]["precision"] = "bf16"
            current["workload"].pop("fp8")
            current["gate_policy"]["identity"]["precision"] = "bf16"
            current["gate_policy"]["identity"].pop("fp8")
            current["gate_policy"]["identity"]["workload_sha256"] = protocol.workload_fingerprint(current)
        identity, schedule = protocol.validate_config(current, admitted=False)
        frozen = protocol.Frozen.model_validate({"schema": "train-curve-frozen/1",
            "identity": identity.model_dump(), "schedule": schedule.model_dump(),
            "batches": [[{"id": f"datum-{step}", "model_input": [1, 2], "target_tokens": [2, 3],
                          "weights": [0.0, 1.0]}] for step in range(2)]})
        frozen_path = write(run / "record/curve-frozen.json", frozen.model_dump())
        patch = hashlib.sha256(name.encode()).hexdigest()
        signals = {"schema": "train-curve-signals/1", "identity_sha256": frozen.identity_sha256,
                   "frozen_sha256": digest(frozen_path), "patch_sha256": patch,
                   "candidate_config_sha256": protocol.candidate_config_fingerprint(current),
                   "loss_source": protocol.KIND_LOSS["sft"][1],
                   "grad_norm_source": protocol.grad_norm_contract(identity.backend)[1], "completed": True,
                   "steps": [{**step.model_dump(), "loss": 120.0 if name in {"nu", "wl", "nm"} else 100.0,
                              "global_grad_norm": 100.0, "completed": True} for step in protocol.step_inputs(frozen)]}
        signal_path = write(run / "record/curve-signals.json", signals)
        write(run / "record/curve-reference.json", {"schema": "train-curve-reference/1", "admission": "unadmitted", "signals": signals})
        write(run / "run-summary.json", {"status": "CAPTURED", "mode": mode,
              "signals_sha256": digest(signal_path), "patch_sha256": patch,
              "jobs": {"driver": f"driver-{name}", "gate-train": f"train-{name}"}})
        write(run / "gate-verifier-config.json", current)
        path = run / "task/synthetic/tests/fp8-modules.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(inventory_bytes)
        binding = {"nonce": name, "patch_sha256": patch, "candidate_config_sha256": signals["candidate_config_sha256"],
                   "audit_sha256": "c" * 64, "recipe": "bf16" if precision == "bf16" else "tensorwise"}
        write(run / "gate-fp8-audit/config.json", {**binding, "steps": 2, "ranks": 1})
        records = [{"kind": "header", "schema": SCHEMA, **binding, "rank": 0, "modules": inventory["modules"]}]
        for step in range(2):
            calls = [{"module": module, "role": role, "count": 1,
                      "a_dtype": "torch.bfloat16" if precision == "bf16" else "DType.kFloat8E4M3",
                      "b_dtype": "torch.bfloat16" if precision == "bf16" else
                          ("DType.kFloat8E4M3" if role == "forward" else "DType.kFloat8E5M2")}
                     for module in inventory["modules"] for role in ROLES]
            records.append({"kind": "step", "step": step, "gemms": calls, "frozen_parameters": [],
                            "recipes": [] if precision == "bf16" else
                                [{"family": "tensorwise", "format": "HYBRID", "settings": RECIPE_SETTINGS["tensorwise"]}],
                            "auxiliary_metrics": {"mtp_microbatch_losses": [100.0]}})
        archive(run / "gate-fp8-audit/receipts.tar.gz", records)
    manifest_path = write(tmp_path / "runs.json", manifest)
    return task, manifest_path, tmp_path / "admitted"


def test_synthetic_receipts_roundtrip_through_production_asset_reader(calibration_runs):
    task, manifest, destination = calibration_runs
    updates = admit(task, manifest, destination)
    assert updates["gate_policy"]["admission"]["status"] == "admitted"
    record = protocol.Calibration.model_validate(protocol.read_json(destination / "calibration.json"))
    assert len(record.baseline_runs) == 2 and len(record.no_mtp_runs) == 1
    assert len(record.run_jobs) == 5


def test_cross_precision_difference_is_diagnostic_only(calibration_runs):
    task, manifest, destination = calibration_runs
    root = manifest.parent
    path = root / "bf16/record/curve-signals.json"
    signals = protocol.read_json(path)
    for step in signals["steps"]:
        step["loss"] = 200.0
        step["global_grad_norm"] = 200.0
    write(path, signals)
    resign(root / "bf16")

    updates = admit(task, manifest, destination)
    assert updates["gate_policy"]["admission"]["status"] == "admitted"
    verdicts = protocol.read_json(destination / "verdicts.json")
    assert verdicts["bf16_diagnostic"]["all_observed_within_tolerance"] is False
    assert all(row["status"] == "PASS" for row in verdicts["controls"]["baseline"])


@pytest.mark.parametrize("run,refusal", [
    ("b2", "baseline: expected PASS, observed FAIL"),
    ("kg", "known_good: expected PASS, observed FAIL"),
], ids=[
    "a_second_baseline_run_that_drifts_from_the_anchor",
    "a_known_good_candidate_that_drifts_from_the_reference",
])
def test_fp8_positive_must_pass_its_own_reference(calibration_runs, run, refusal):
    """A positive control is refused under the group it was offered as, not as an unnamed run.

    The group is what the operator has to act on: a second baseline that drifts from the anchor
    means the anchor is not reproducible, while a known-good candidate that drifts means the
    candidate is not the improvement it was recorded as, and the two are fixed in different places.
    """
    task, manifest, destination = calibration_runs
    path = manifest.parent / run / "record/curve-signals.json"
    signals = protocol.read_json(path)
    signals["steps"][0]["loss"] = 120.0
    write(path, signals)
    resign(manifest.parent / run)
    with pytest.raises(ValueError, match=refusal):
        admit(task, manifest, destination)
    assert not destination.exists()


@pytest.mark.parametrize("fault,message", [
    ("missing_control", "Calibration manifest fields differ from the documented contract"),
    ("duplicate_job", "calibration must use independent Train/Driver jobs and run summaries"),
    ("passing_negative", "no_mtp: expected FAIL, observed PASS"),
    ("stale_summary", "fp8: successful run receipt does not bind the signals"),
], ids=[
    "a_manifest_that_declares_no_negative_control",
    "two_runs_published_under_one_pair_of_jobs",
    "a_negative_control_that_passes_the_reference",
    "a_run_receipt_that_binds_other_signals",
])
def test_invalid_admission_does_not_publish_assets(calibration_runs, fault, message):
    """Each of these is refused by a different reader, and each must say which one refused it.

    The manifest contract and the group verdict are the admission tool's own, while the independent
    jobs are the calibration record's and the receipt binding is the run reader's; an expectation
    that only asked for a refusal would pass whichever of them spoke.
    """
    task, manifest_path, destination = calibration_runs
    root = manifest_path.parent
    if fault == "missing_control":
        manifest = protocol.read_json(manifest_path)
        manifest.pop("no_mtp")
        write(manifest_path, manifest)
    elif fault == "duplicate_job":
        path = root / "b2/run-summary.json"
        summary = protocol.read_json(path)
        summary["jobs"]["driver"] = "driver-b1"
        write(path, summary)
    else:
        path = root / "nm/record/curve-signals.json"
        signals = protocol.read_json(path)
        signals["steps"][0]["loss"] = signals["steps"][1]["loss"] = 100.0
        write(path, signals)
        if fault == "passing_negative":
            resign(root / "nm")
    with pytest.raises(ValueError, match=message):
        admit(task, manifest_path, destination)
    assert not destination.exists()


def plant(fault, task, manifest_path):
    """Plant one defect of an admission attempt, under the name of the case driving its refusal."""
    root = manifest_path.parent
    manifest = protocol.read_json(manifest_path)
    if fault in {"task_without_mtp", "task_under_another_identity"}:
        cfg = load_yaml(task / "task.yaml")
        scoring = cfg["verifier"]["scoring"]
        if fault == "task_without_mtp":
            scoring["gate_policy"]["identity"]["auxiliary_losses"] = "disabled"
            scoring["workload"].pop("mtp")
            scoring["gate_policy"]["identity"]["workload_sha256"] = protocol.workload_fingerprint(scoring)
        else:
            scoring["gate_policy"]["identity"]["training_seed"] += 1
        (task / "task.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    elif fault == "extra_manifest_field":
        write(manifest_path, {**manifest, "notes": "a field outside the contract"})
    elif fault == "relative_mount_prefix":
        write(manifest_path, {**manifest, "mount_prefix": "mnt/assets/test-only"})
    elif fault == "single_baseline":
        write(manifest_path, {**manifest, "baseline": ["b1"]})
    elif fault == "control_is_not_a_list":
        write(manifest_path, {**manifest, "no_mtp": "nm"})
    elif fault == "empty_run_path":
        write(manifest_path, {**manifest, "no_mtp": [""]})
    elif fault == "reused_run":
        write(manifest_path, {**manifest, "no_mtp": ["b2"]})
    elif fault == "reference_is_not_the_anchor":
        path = root / "b1/record/curve-reference.json"
        reference = protocol.read_json(path)
        reference["signals"]["steps"][0]["loss"] = 100.5
        write(path, reference)
    elif fault == "control_from_another_configuration":
        path = root / "nm/gate-verifier-config.json"
        config = protocol.read_json(path)
        config["gate_policy"]["identity"]["training_seed"] += 1
        write(path, config)
    elif fault == "control_in_another_mode":
        path = root / "nm/run-summary.json"
        summary = protocol.read_json(path)
        summary["mode"] = "baseline"
        write(path, summary)
    else:
        rebind_candidate(root / "kg", hashlib.sha256(b"b1").hexdigest())


@pytest.mark.parametrize("fault,message", [
    ("task_without_mtp", "requires FP8 MTP SFT"),
    ("extra_manifest_field", "Calibration manifest fields differ from the documented contract"),
    ("relative_mount_prefix", "Asset mount prefix must be absolute"),
    ("single_baseline", "Missing independent baseline runs"),
    ("control_is_not_a_list", "Missing independent no_mtp runs"),
    ("empty_run_path", "Invalid no_mtp run path"),
    ("reused_run", "A run cannot be reused as an independent control"),
    ("task_under_another_identity",
     "Reference inputs were recorded with a different task identity or schedule"),
    ("reference_is_not_the_anchor", "Reference differs from the anchor run's actual measurements"),
    ("control_from_another_configuration",
     "frozen input identity differs from the actual configuration"),
    ("control_in_another_mode", "run mode does not match the requested control"),
    ("reused_candidate_artifact", "requires a genuinely different candidate artifact"),
], ids=[
    "a_task_that_declares_no_auxiliary_loss",
    "a_manifest_field_outside_the_contract",
    "a_relative_asset_mount_prefix",
    "a_baseline_with_no_independent_second_run",
    "a_control_group_that_is_not_a_list",
    "an_empty_run_path",
    "a_run_reused_as_an_independent_control",
    "an_anchor_recorded_against_another_task_identity",
    "a_reference_that_is_not_the_anchor_measurement",
    "a_control_recorded_against_another_configuration",
    "a_control_run_in_another_mode",
    "a_positive_control_reusing_the_reference_artifact",
])
def test_unsound_calibration_evidence_is_refused_before_any_asset_is_written(
        calibration_runs, fault, message):
    """Each refusal of the admission tool keeps one unsound calibration out of a published asset.

    The destination is asserted empty for all of them: admission writes the reference assets a
    training gate is later scored against, so a run that is refused must leave nothing behind for
    an operator to mistake for an admitted curve.
    """
    task, manifest_path, destination = calibration_runs
    plant(fault, task, manifest_path)
    with pytest.raises(ValueError, match=message):
        admit(task, manifest_path, destination)
    assert not destination.exists()


def test_every_refusal_of_the_admission_tool_is_driven_by_a_named_case():
    """A refusal no case names cannot be cited, so a reworded or newly added one cannot ship undriven.

    The admission tool is what turns measured runs into the reference assets a training gate scores
    against, and it is run by hand rather than by the suite, so the sentence each refusal leads with
    is the only thing an operator has to act on.

    One comparison is left out, and only that one: no evidence reaches it, because every run is read
    against the frozen record admission has already held to the canonical task identity, so a run
    recorded under another identity is refused while it is being read. The case naming that earlier
    refusal is `a_control_recorded_against_another_configuration`, and the premise making this one
    unreachable is held by `test_every_run_is_read_against_the_record_held_to_the_task`.
    """
    found = driven(rejections(ADMISSION), named_cases(SUITE))
    assert [stem(built) for built in found.undriven()] == [GUARDED]
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_every_run_is_read_against_the_record_held_to_the_task(calibration_runs, monkeypatch):
    """Hold the premise that leaves one comparison of the admission tool out of the reading above.

    Admission refuses the anchor unless its frozen record carries the canonical task identity, and
    then reads every run of every group against that same record, which is why the identity a run
    was recorded under cannot differ from the task by the time admission compares the two. Should a
    run ever be read against a record of its own instead, this fails and that comparison becomes a
    refusal an operator can meet, so the exemption above has to be withdrawn rather than reasserted.
    """
    task, manifest_path, destination = calibration_runs
    anchor = (manifest_path.parent / "b1/record/curve-frozen.json").resolve()
    reader, reads = admit_sft_curve.load_run, []

    def record(run, precision, *, frozen_path=None):
        reads.append((run.name, frozen_path))
        return reader(run, precision, frozen_path=frozen_path)

    monkeypatch.setattr(admit_sft_curve, "load_run", record)
    admit(task, manifest_path, destination)
    assert {name for name, frozen in reads if frozen is not None} == RUNS
    assert {frozen for _, frozen in reads if frozen is not None} == {anchor}


def test_the_documented_admission_command_prints_the_task_updates_it_wrote(calibration_runs):
    """The tool is invoked as a command, so the documented argument order is held to it."""
    task, manifest_path, destination = calibration_runs
    result = subprocess.run([sys.executable, ADMISSION, str(task), str(manifest_path), str(destination)],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == protocol.read_json(destination / "task-updates.json")


def test_quality_rejects_exact_two_percent_boundary(calibration_runs):
    _, manifest_path, _ = calibration_runs
    root = manifest_path.parent
    path = root / "b1/record/curve-signals.json"
    signals = protocol.read_json(path)
    signals["steps"][0]["loss"] = 102.0
    write(path, signals)
    summary_path = root / "b1/run-summary.json"
    summary = protocol.read_json(summary_path)
    summary["signals_sha256"] = digest(path)
    write(summary_path, summary)
    report = compare(root / "b1", root / "bf16")
    assert report["all_observed_within_tolerance"] is False
    assert report["steps"][0]["loss"]["relative_error"] == .02


def plant_comparison(defect, root):
    """Plant one defect of a recorded FP8/BF16 pair, under the name of the case driving its refusal.

    The pair is handed back in the order the comparison takes it - the FP8 recording first - so a
    case can plant the pairing itself rather than a defect inside one of the two recordings.
    """
    fp8, bf16 = root / "b1", root / "bf16"
    if defect == "bf16_offered_as_the_fp8_side":
        return bf16, bf16
    if defect == "another_launch_environment":
        config = protocol.read_json(fp8 / "gate-verifier-config.json")
        config["launch_env"]["HARBOR_FP8_AUDIT_CONFIG"] = "/logs/verifier/another-audit/config.json"
        write(fp8 / "gate-verifier-config.json", config)
    elif defect == "second_task_snapshot":
        (fp8 / "task/second-snapshot/tests").mkdir(parents=True)
    elif defect in {"observer_recipe", "observer_step_count", "observer_candidate"}:
        path = fp8 / "gate-fp8-audit/config.json"
        config = protocol.read_json(path)
        if defect == "observer_recipe":
            config["recipe"] = "delayed"
        elif defect == "observer_step_count":
            config["steps"] = 3
        else:
            config["patch_sha256"] = hashlib.sha256(b"another-candidate").hexdigest()
        write(path, config)
    elif defect in {"bf16_operands_in_fp8", "no_mtp_observations"}:
        path = fp8 / "gate-fp8-audit/receipts.tar.gz"
        records = records_of(path)
        if defect == "no_mtp_observations":
            records[1]["auxiliary_metrics"]["mtp_microbatch_losses"] = []
        else:
            for record in records[1:]:
                for call in record["gemms"]:
                    call["a_dtype"] = call["b_dtype"] = "torch.bfloat16"
        archive(path, records)
    elif defect == "reference_measurement_of_zero":
        path = bf16 / "record/curve-signals.json"
        signals = protocol.read_json(path)
        for step in signals["steps"]:
            step["loss"] = 0.0
        write(path, signals)
        resign(bf16)
    elif defect == "bf16_observer_rank":
        path = bf16 / "gate-fp8-audit/receipts.tar.gz"
        records = records_of(path)
        records[0]["rank"] = 1
        archive(path, records, member="rank-1.jsonl")
    elif defect in {"bf16_observer_nonce", "another_observer"}:
        audit = bf16 / "gate-fp8-audit"
        config = protocol.read_json(audit / "config.json")
        records = records_of(audit / "receipts.tar.gz")
        if defect == "another_observer":
            config["audit_sha256"] = records[0]["audit_sha256"] = "d" * 64
        else:
            records[0]["nonce"] = "another-observer-nonce"
        write(audit / "config.json", config)
        archive(audit / "receipts.tar.gz", records)
    elif defect in {"bf16_observer_steps", "bf16_frozen_module", "bf16_idle_operands",
                    "another_mtp_schedule"}:
        path = bf16 / "gate-fp8-audit/receipts.tar.gz"
        records = records_of(path)
        if defect == "bf16_observer_steps":
            records.pop()
        elif defect == "bf16_frozen_module":
            records[1]["frozen_parameters"] = ["trunk.linear"]
        elif defect == "bf16_idle_operands":
            records[1]["gemms"][0]["count"] = 0
        else:
            records[1]["auxiliary_metrics"]["mtp_microbatch_losses"] = [100.0, 100.0]
        archive(path, records)
    elif defect == "another_module_inventory":
        config = protocol.read_json(bf16 / "gate-verifier-config.json")
        inventory = {"schema": "train-fp8-modules/1",
                     "model_config_sha256": config["model_config_sha256"],
                     "modules": ["trunk.linear"]}
        raw = (json.dumps(inventory) + "\n").encode()
        (bf16 / "task/synthetic/tests/fp8-modules.json").write_bytes(raw)
        config["fp8_coverage"]["modules_sha256"] = hashlib.sha256(raw).hexdigest()
        write(bf16 / "gate-verifier-config.json", config)
        audit = bf16 / "gate-fp8-audit"
        records = records_of(audit / "receipts.tar.gz")
        records[0]["modules"] = inventory["modules"]
        for record in records[1:]:
            record["gemms"] = [call for call in record["gemms"]
                               if call["module"] in set(inventory["modules"])]
        archive(audit / "receipts.tar.gz", records)
    elif defect == "another_workload_window":
        config = protocol.read_json(bf16 / "gate-verifier-config.json")
        config["workload"]["timed_steps"] += 1
        write(bf16 / "gate-verifier-config.json", config)
    elif defect == "another_model_path":
        config = protocol.read_json(bf16 / "gate-verifier-config.json")
        config["model_path"] = f"{config['model_path']}-another-checkpoint"
        rebind_configuration(bf16, config)
    else:
        frozen = protocol.read_json(bf16 / "record/curve-frozen.json")
        for index, batch in enumerate(frozen["batches"]):
            batch[0]["id"] = f"another-datum-{index}"
        rerecord(bf16, protocol.Frozen.model_validate(frozen))
    return fp8, bf16


@pytest.mark.parametrize("defect,refusal", [
    ("bf16_offered_as_the_fp8_side", "fp8: incorrect precision or missing MTP identity"),
    ("another_launch_environment", "fp8: measured configuration identity differs"),
    ("second_task_snapshot", "Expected exactly one frozen task snapshot"),
    ("observer_recipe", "fp8: observer recipe differs from the declared precision"),
    ("observer_step_count", "fp8: observer topology or step count differs"),
    ("observer_candidate", "fp8: observer is bound to another candidate"),
    ("bf16_operands_in_fp8", "FP8 actual-operand coverage failed: "),
    ("no_mtp_observations", "Invalid fp8 MTP observations"),
    ("reference_measurement_of_zero", "Invalid quality measurement"),
    ("bf16_observer_rank", "BF16 observer rank set differs"),
    ("bf16_observer_nonce", "BF16 observer binding or module inventory differs"),
    ("bf16_observer_steps", "BF16 observer step set differs"),
    ("bf16_frozen_module", "BF16 run froze parameters or omitted linear training operations"),
    ("bf16_idle_operands", "BF16 run did not execute BF16 training operands"),
    ("another_module_inventory", "Precision controls use different topologies or linear modules"),
    ("another_observer", "Precision controls use different observers"),
    ("another_workload_window",
     "Precision controls differ in model initialization, optimizer, MTP or workload"),
    ("another_model_path", "Precision controls changed model_path"),
    ("another_frozen_input", "Input mismatch: step 0/input_sha256"),
    ("another_mtp_schedule", "Different MTP microbatch schedules: 0/0"),
], ids=[
    "a_bf16_recording_offered_as_the_fp8_side",
    "a_recording_naming_another_launch_environment",
    "a_recording_carrying_a_second_frozen_task_snapshot",
    "an_observer_recording_another_fp8_recipe",
    "an_observer_counting_more_steps_than_were_measured",
    "an_observer_bound_to_another_candidate_artifact",
    "an_fp8_run_whose_actual_operands_were_bf16",
    "an_fp8_step_without_mtp_observations",
    "a_bf16_reference_measurement_of_zero",
    "a_bf16_observer_recording_another_rank",
    "a_bf16_observer_bound_to_another_run",
    "a_bf16_observer_missing_a_measured_step",
    "a_bf16_control_that_froze_a_linear_module",
    "a_bf16_control_recording_no_executed_operands",
    "controls_recording_different_linear_modules",
    "controls_audited_by_different_observers",
    "controls_measured_over_different_workload_windows",
    "controls_measured_against_different_model_weights",
    "controls_replaying_different_frozen_inputs",
    "controls_recording_different_mtp_microbatch_counts",
])
def test_unsound_precision_evidence_is_refused_before_a_comparison_is_published(
        calibration_runs, defect, refusal):
    """Each refusal of the comparison keeps one unsound FP8/BF16 pair out of a published report.

    The comparison is what an operator shows for "FP8 did not cost quality", and admission reads the
    same report before it publishes a curve, so a pair that is not the controlled experiment it is
    offered as must be named for what is wrong with it rather than compared anyway. Every case drives
    the documented command, and all of them assert the report file is absent afterwards: a refused
    pair must leave nothing behind that a later reader could mistake for a completed comparison.
    """
    _, manifest_path, _ = calibration_runs
    fp8, bf16 = plant_comparison(defect, manifest_path.parent)
    with pytest.raises(ValueError, match=refusal):
        main([str(fp8), str(bf16)])
    assert not (fp8 / REPORT).exists()


def test_every_refusal_of_the_precision_comparison_is_driven_by_a_named_case():
    """A refusal no case names cannot be cited, so a reworded or newly added one cannot ship undriven.

    The comparison is run by hand on a pair of recordings, and the sentence each refusal leads with
    is all its operator has to act on; the reading holds every one of them to a case named for the
    unsound evidence that reaches it.

    Two readings are left out, and only those two: the MTP observations of either precision are
    counted off a receipt set that has already been settled to one row per rank and one record per
    step, so neither a duplicated nor a missing rank/step pair survives to be counted twice or
    missed there. That premise is held by the case below rather than asserted here.
    """
    found = driven(rejections(COMPARISON), named_cases(SUITE))
    assert sorted(stem(built) for built in found.undriven()) == SETTLED
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_the_rank_and_step_grid_is_settled_before_mtp_observations_are_counted(calibration_runs):
    """Hold the premise that leaves two readings of the comparison out of the reading above.

    Both precisions reach the MTP observations through a receipt set the step above has already held
    to the grid - FP8 through the trusted coverage validator, BF16 through the rank and step
    comparisons written beside it - so a receipt set carrying a rank/step pair twice is refused
    before anything is counted off it. Should either side stop settling the grid first, this fails
    and the two readings become refusals an operator can meet, so the exemption above has to be
    withdrawn rather than reasserted.
    """
    _, manifest_path, _ = calibration_runs
    root = manifest_path.parent
    for run, refusal in ((root / "b1", "FP8 actual-operand coverage failed: "),
                         (root / "bf16", "BF16 observer step set differs")):
        path = run / "gate-fp8-audit/receipts.tar.gz"
        records = records_of(path)
        archive(path, [*records, records[-1]])
        with pytest.raises(ValueError, match=refusal):
            compare(root / "b1", root / "bf16")
        # Only the side under test carries the duplicate, so the other side is read as recorded.
        archive(path, records)


def test_the_documented_comparison_command_publishes_a_report_and_reports_the_verdict(
        calibration_runs, capsys):
    """The comparison is invoked as a command, so its documented argument order and status are held.

    A pair that was compared and failed its tolerances is not a refusal: the report is published and
    the status says it did not hold, which is what an operator admitting a curve acts on.
    """
    _, manifest_path, _ = calibration_runs
    root = manifest_path.parent
    assert main([str(root / "b1"), str(root / "bf16")]) == 0
    report = protocol.read_json(root / "b1" / REPORT)
    assert report["all_observed_within_tolerance"] is True
    assert report["formal_admission"] is False
    assert json.loads(capsys.readouterr().out)["max_relative_errors"] == report["max_relative_errors"]

    path = root / "bf16/record/curve-signals.json"
    signals = protocol.read_json(path)
    signals["steps"][0]["global_grad_norm"] = 200.0
    write(path, signals)
    resign(root / "bf16")
    assert main([str(root / "b1"), str(root / "bf16")]) == 1
    assert protocol.read_json(root / "b1" / REPORT)["all_observed_within_tolerance"] is False
