"""Verify FP8 identity rules and legacy BF16 asset compatibility (offline, no GPU).

Fixtures come from the historical MiMo BF16 identity and 16-step curve for migration regression only.
"""

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from verify.resources import payload_dir, payload_module
from verify.training.rl_gate import evaluate_semantic_families
from schemas.build import load_yaml

protocol = payload_module("train_curve_protocol.py")
FIXTURES = Path(__file__).parent / "fixtures/training"
FP8 = {
    "format": "hybrid", "recipe": "delayed", "margin": 0,
    "amax_history_len": 1024, "amax_compute_algo": "max", "weight_gradient": True,
    "coverage": "transformer-linear-forward-backward",
    "high_precision": "embedding-output-head-norm-softmax-loss-optimizer",
    "parameter_dtype": "bf16",
}
FP8_CURRENT = {key: value for key, value in FP8.items()
               if key not in {"recipe", "margin", "amax_history_len", "amax_compute_algo"}}
FP8_CURRENT.update({"recipe": "tensorwise", "use_power_2_scales": False,
                    "fprop_split_accumulator": False, "dgrad_split_accumulator": True,
                    "wgrad_split_accumulator": True})


def fixture(name):
    return json.loads((FIXTURES / name).read_text())


def test_public_task_source_identity_matches_delivered_files():
    task = Path(__file__).resolve().parents[1] / "tasks/train-mimo-7b-sft-fp8"
    config = load_yaml(task / "task.yaml")["verifier"]["scoring"]
    environment = task / "environment"
    files = {path.relative_to(environment).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in environment.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"}
    expected = {**config["evaluation_baseline"], "launch.sh": files["launch.sh"]}
    assert files == expected
    assert protocol.fingerprint(files) == config["gate_policy"]["identity"]["source_sha256"]


def fp8_identity():
    return {**fixture("mimo-bf16-identity.json")["identity"], "precision": "fp8", "fp8": dict(FP8)}


def curve_config():
    original = fixture("mimo-bf16-identity.json")
    identity = fp8_identity()
    config = {
        "training_kind": "sft", "base_model_name": identity["base_model_name"],
        "model_config_sha256": identity["model_config_sha256"],
        "dataset": {"path": "fixture.jsonl"},
        "workload": {"loss_fn": "cross_entropy", "lora_rank": 0, "batch_size": 64,
                     "adam": dict(identity["optimizer"]), "precision": "fp8", "fp8": dict(FP8),
                     "mtp": {"num_layers": 1, "loss_scaling_factor": 0.1,
                             "loss": "hard_cross_entropy", "detach_encoder": False,
                             "detach_output_head": False, "reduction": "microbatch_token_mean",
                             "global_grad_clip": True}},
        "gate_policy": {"version": "train-curve/1", "identity": identity,
                        "schedule": original["schedule"]},
        "gate": {"replay_steps": 16, "replay_batch_size": 64},
    }
    identity["workload_sha256"] = protocol.workload_fingerprint(config)
    return config


@pytest.mark.parametrize("change", ["bf16_workload", "missing_recipe", "recipe_mismatch", "no_mtp"])
def test_fp8_identity_bound_to_workload(change):
    config = curve_config()
    assert protocol.validate_config(config, admitted=False)[0].precision == "fp8"
    workload = config["workload"]
    if change == "bf16_workload":
        workload["precision"] = "bf16"
    elif change == "missing_recipe":
        workload.pop("fp8")
    elif change == "recipe_mismatch":
        workload["fp8"]["weight_gradient"] = False
    else:
        workload.pop("mtp")
    # Even a self-consistent workload hash cannot replace recipe/MTP identity checks.
    config["gate_policy"]["identity"]["workload_sha256"] = protocol.workload_fingerprint(config)
    with pytest.raises(ValueError, match="identity"):
        protocol.validate_config(config, admitted=False)


def test_legacy_bf16_workload_without_new_precision_fields():
    config = curve_config()
    config["workload"].pop("precision")
    config["workload"].pop("fp8")
    identity = config["gate_policy"]["identity"]
    identity["precision"] = "bf16"
    identity.pop("fp8")
    identity["workload_sha256"] = protocol.workload_fingerprint(config)
    assert protocol.validate_config(config, admitted=False)[0].fp8 is None


def test_original_bf16_identity_hash_and_wire_fields():
    original = fixture("mimo-bf16-identity.json")
    identity = protocol.Identity.model_validate(original["identity"])
    wire = identity.model_dump()
    assert "fp8" not in wire
    assert protocol.fingerprint({"identity": wire, "schedule": original["schedule"]}) == original["identity_sha256"]
    assert protocol.Identity.model_validate(wire).model_dump() == wire
    fp8 = protocol.Identity.model_validate(fp8_identity())
    assert protocol.fingerprint({"identity": fp8.model_dump(), "schedule": original["schedule"]}) != original["identity_sha256"]


def test_current_scaling_identity_is_explicit_and_distinct():
    config = curve_config()
    delayed = protocol.validate_config(config, admitted=False)[0]
    assert delayed.fp8.model_dump() == FP8
    config["workload"]["fp8"] = dict(FP8_CURRENT)
    config["gate_policy"]["identity"]["fp8"] = dict(FP8_CURRENT)
    config["gate_policy"]["identity"]["workload_sha256"] = protocol.workload_fingerprint(config)
    current = protocol.validate_config(config, admitted=False)[0]
    assert current.fp8.model_dump() == FP8_CURRENT
    assert protocol.fingerprint(current.model_dump()) != protocol.fingerprint(delayed.model_dump())


@pytest.mark.parametrize("change", ["history", "missing_scaling", "integer_bool", "mixed_recipe"])
def test_current_scaling_rejects_implicit_or_mixed_parameters(change):
    candidate = fp8_identity()
    candidate["fp8"] = dict(FP8_CURRENT)
    if change == "history":
        candidate["fp8"]["amax_history_len"] = 1024
    elif change == "missing_scaling":
        candidate["fp8"].pop("use_power_2_scales")
    elif change == "integer_bool":
        candidate["fp8"]["use_power_2_scales"] = 0
    else:
        candidate["fp8"]["recipe"] = "delayed"
    with pytest.raises(ValueError):
        protocol.Identity.model_validate(candidate)


@pytest.mark.parametrize("key,value", [
    ("recipe", "mxfp8"), ("weight_gradient", False), ("weight_gradient", 1),
    ("margin", False), ("amax_history_len", 1024.0),
    ("coverage", "forward-only"), ("parameter_dtype", "fp8"),
])
def test_invalid_fp8_recipes_rejected(key, value):
    candidate = fp8_identity()
    candidate["fp8"][key] = value
    with pytest.raises(ValueError):
        protocol.Identity.model_validate(candidate)


@pytest.mark.parametrize("changes", [
    {"fp8": None}, {"precision": "bf16"}, {"backend": "other"},
])
def test_fp8_requires_matching_precision_and_backend(changes):
    with pytest.raises(ValueError):
        protocol.Identity.model_validate({**fp8_identity(), **changes})


def test_bf16_reference_asset_roundtrip_and_corruption(tmp_path):
    signals = fixture("mimo-bf16-signals.json")
    assert protocol.Signals.model_validate(signals).model_dump() == signals
    reference = {"schema": "train-curve-reference/1", "admission": "unadmitted", "signals": signals}
    raw = json.dumps(reference, sort_keys=True).encode()
    path = tmp_path / "reference.json"
    path.write_bytes(raw)
    asset = protocol.Asset(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    parsed = protocol.Reference.model_validate(protocol.checked_asset(asset))
    assert parsed.model_dump() == reference
    path.write_bytes(raw.replace(b'"unadmitted"', b'"unadmittex"'))
    with pytest.raises(ValueError):
        protocol.checked_asset(asset)


@pytest.mark.parametrize("field,tolerance", [("loss", 0.02), ("global_grad_norm", 0.15)])
def test_existing_bf16_gate_tolerances_preserved(field, tolerance):
    reference = fixture("mimo-bf16-signals.json")
    rules = {
        name: {"comparison": "strict-relative", "paths": [f"steps[].{key}"],
               "abs_floor": 0.0, "rel_tol": tol, "scale_floor": 0.0,
               "pass_boundary": 1.0, "fail_boundary": 1.0}
        for name, key, tol in [("loss_curve", "loss", 0.02),
                               ("grad_norm_curve", "global_grad_norm", 0.15)]
    }
    assert evaluate_semantic_families(reference, reference, rules)["passed"]
    measured = copy.deepcopy(reference)
    measured["steps"][0][field] *= 1 + tolerance * 0.99
    assert evaluate_semantic_families(measured, reference, rules)["passed"]
    measured["steps"][0][field] = reference["steps"][0][field] * (1 + tolerance * 1.01)
    assert not evaluate_semantic_families(measured, reference, rules)["passed"]


def test_flat_protocol_import_without_host_repository(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", "import train_curve_protocol as p; print(p.PROTOCOL)"],
        cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(payload_dir())},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "train-curve/1"
