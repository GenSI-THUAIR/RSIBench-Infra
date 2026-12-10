"""Verify SFT curve admission end-to-end with synthetic receipts (not GPU evidence)."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import pytest
import yaml

from schemas.build import _materialize, emit_verifier_config, load_yaml
from scripts.calibration.admit_sft_curve import admit
from scripts.calibration.compare_sft_precision import compare, digest, protocol
from verify.training.fp8_coverage import RECIPE_SETTINGS, ROLES, SCHEMA
from verify.training.train_verifier import build_profile_payload

ROOT = Path(__file__).resolve().parents[1]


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
    summary_path = root / "bf16/run-summary.json"
    summary = protocol.read_json(summary_path)
    summary["signals_sha256"] = digest(path)
    write(summary_path, summary)

    updates = admit(task, manifest, destination)
    assert updates["gate_policy"]["admission"]["status"] == "admitted"
    verdicts = protocol.read_json(destination / "verdicts.json")
    assert verdicts["bf16_diagnostic"]["all_observed_within_tolerance"] is False
    assert all(row["status"] == "PASS" for row in verdicts["controls"]["baseline"])


@pytest.mark.parametrize("run", ["b2", "kg"])
def test_fp8_positive_must_pass_its_own_reference(calibration_runs, run):
    task, manifest, destination = calibration_runs
    path = manifest.parent / run / "record/curve-signals.json"
    signals = protocol.read_json(path)
    signals["steps"][0]["loss"] = 120.0
    write(path, signals)
    summary_path = path.parents[1] / "run-summary.json"
    summary = protocol.read_json(summary_path)
    summary["signals_sha256"] = digest(path)
    write(summary_path, summary)
    with pytest.raises(ValueError, match="expected PASS, observed FAIL"):
        admit(task, manifest, destination)
    assert not destination.exists()


@pytest.mark.parametrize("fault", ["missing_control", "duplicate_job", "passing_negative", "stale_summary"])
def test_invalid_admission_does_not_publish_assets(calibration_runs, fault):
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
            summary_path = root / "nm/run-summary.json"
            summary = protocol.read_json(summary_path)
            summary["signals_sha256"] = digest(path)
            write(summary_path, summary)
    with pytest.raises(ValueError):
        admit(task, manifest_path, destination)
    assert not destination.exists()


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
