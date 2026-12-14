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
from scripts.calibration.compare_sft_precision import compare, digest, protocol
from tests.guide_tables import driven, named_cases, rejections, stem
from verify.training.fp8_coverage import RECIPE_SETTINGS, ROLES, SCHEMA
from verify.training.train_verifier import build_profile_payload

ROOT = Path(__file__).resolve().parents[1]
ADMISSION = "scripts/calibration/admit_sft_curve.py"
SUITE = "tests/test_sft_calibration.py"
# The one comparison of the admission tool no case drives, because no evidence reaches it: the
# reader of the anchor's frozen record refuses a run recorded under another identity first.
GUARDED = ": configuration identity differs from the canonical task"
RUNS = {"b1", "b2", "kg", "nu", "wl", "nm"}


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")
    return path


def archive(path, records):
    data = ("\n".join(json.dumps(row) for row in records) + "\n").encode()
    with tarfile.open(path, "w:gz") as stream:
        member = tarfile.TarInfo("rank-0.jsonl")
        member.size = len(data)
        stream.addfile(member, io.BytesIO(data))


def records_of(path):
    with tarfile.open(path) as stream:
        with stream.extractfile("rank-0.jsonl") as member:
            return [json.loads(line) for line in member]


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


@pytest.mark.parametrize("fault", ["missing_mtp", "wrong_recipe", "bf16_operands_in_fp8"])
def test_quality_requires_actual_precision_and_complete_mtp(calibration_runs, fault):
    _, manifest_path, _ = calibration_runs
    root = manifest_path.parent
    audit = root / "b1/gate-fp8-audit"
    if fault == "wrong_recipe":
        config = protocol.read_json(audit / "config.json")
        config["recipe"] = "delayed"
        write(audit / "config.json", config)
    else:
        path = audit / "receipts.tar.gz"
        with tarfile.open(path) as stream:
            with stream.extractfile("rank-0.jsonl") as member:
                records = [json.loads(line) for line in member]
        if fault == "missing_mtp":
            records[1]["auxiliary_metrics"]["mtp_microbatch_losses"] = []
        else:
            for record in records[1:]:
                for call in record["gemms"]:
                    call["a_dtype"] = call["b_dtype"] = "torch.bfloat16"
        archive(path, records)
    with pytest.raises(ValueError):
        compare(root / "b1", root / "bf16")
