"""Regressions for training config admission, isolated branch teardown, and unified scoring."""
import asyncio
import copy
import hashlib
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from schemas.build import load_yaml
from schemas.instruction_template import render_from_config
from verify.delivery.evaluation_baseline import build
from verify.resources import payload_module
from verify.training.train_verifier import (
    _build_rewards, _load_train_config, build_profile_payload, run_isolated_experiments,
)
from verify.training import train_verifier

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/train-mimo-7b-sft-fp8"


def config():
    return load_yaml(TASK / "task.yaml")


def write_config(tmp_path, scoring):
    (tmp_path / "verifier-config.json").write_text(json.dumps(scoring))
    if scoring.get("fp8_coverage"):
        name = scoring["fp8_coverage"]["modules_asset"]
        (tmp_path / name).write_bytes((TASK / "tests" / name).read_bytes())
    return tmp_path


def test_draft_is_calibration_only_and_keeps_workload(tmp_path):
    cfg = config()
    scoring = cfg["verifier"]["scoring"]
    scoring["performance_baseline"] = {
        "status": "pending_real_cluster_calibration", "steps_per_hour": None,
        "unit": "step/hour", "higher_is_better": True,
    }
    root = write_config(tmp_path, scoring)
    loaded = _load_train_config(root, for_calibration=True)
    with pytest.raises(ValueError, match="cannot be scored"):
        _load_train_config(root)
    assert loaded.training_kind == "sft"
    assert cfg["environment"]["gpus"] == 8
    assert cfg["environment"]["gpu_types"] == ["NVIDIA_H20"]
    assert scoring["workload"]["warmup_steps"] == 10
    assert scoring["workload"]["timed_steps"] == 106
    assert scoring["workload"]["batch_size"] == 64
    protocol = loaded.curve_protocol
    gate = build_profile_payload(scoring, loaded.experiments["gate"])
    perf = build_profile_payload(scoring, loaded.experiments["performance"])
    assert protocol.candidate_config_fingerprint(gate) == protocol.candidate_config_fingerprint(perf)
    text = render_from_config(cfg)
    assert "MiMo-7B-RL" in text and "NVIDIA H20" in text
    assert "formal scoring is disabled" in text
    assert "BF16-only implementation is invalid" in text


def test_baseline_files_and_source_identity_match():
    scoring = config()["verifier"]["scoring"]
    assert len(build(TASK / "environment", scoring["evaluation_baseline"])["files"]) == 7
    files = {str(p.relative_to(TASK / "environment")): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in (TASK / "environment").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    protocol = payload_module("train_curve_protocol.py")
    assert protocol.fingerprint(files) == scoring["gate_policy"]["identity"]["source_sha256"]


def test_bf16_instruction_does_not_require_fp8_recipe():
    cfg = config()
    cfg["metadata"]["display"]["method"] = "BF16 SFT"
    workload = cfg["verifier"]["scoring"]["workload"]
    workload["precision"] = "bf16"
    workload.pop("fp8")
    scoring = cfg["verifier"]["scoring"]
    identity = scoring["gate_policy"]["identity"]
    identity["precision"] = "bf16"
    identity.pop("fp8")
    identity["workload_sha256"] = payload_module("train_curve_protocol.py").workload_fingerprint(scoring)
    text = render_from_config(cfg)
    assert "Training precision is BF16" in text
    assert "FP8 recipe" not in text and "BF16-only implementation is invalid" not in text


@pytest.mark.parametrize("for_calibration", [False, True])
@pytest.mark.parametrize("change", ["runtime_adapter", "git_patch"])
def test_incompatible_baseline_delivery_rejected_locally(tmp_path, for_calibration, change):
    scoring = config()["verifier"]["scoring"]
    if change == "runtime_adapter":
        scoring["runtime_adapter"] = "observer.py"
    else:
        scoring["patch_artifact"] = "submit.patch"
        scoring.pop("layer_artifact")
    with pytest.raises(ValueError, match="Evaluation baseline requires OCI without runtime adapter"):
        _load_train_config(write_config(tmp_path, scoring), for_calibration=for_calibration)


@pytest.mark.parametrize(
    "name,value,match",
    [
        ("driver", "sft_perf_driver.py",
         "gate driver must be train_curve_driver.py, got 'sft_perf_driver.py'"),
        ("nodes", True, "gate.nodes must be a positive integer"),
        ("gpus_per_node", 0, "gate.gpus_per_node must be a positive integer"),
    ],
)
def test_invalid_gate_profile_rejected(tmp_path, name, value, match):
    """A calibration load reads the gate profile of this task under the names it declares them by.

    The sentence is pinned here because calibration admits a contract this task's author is still
    writing: the driver refusal has to name both the file the gate route runs and the one that was
    declared instead, and a size refusal has to name the path rather than the kind it failed.
    """
    scoring = config()["verifier"]["scoring"]
    scoring["experiments"]["gate"][name] = value
    with pytest.raises(ValueError, match=re.escape(match)):
        _load_train_config(write_config(tmp_path, scoring), for_calibration=True)


def test_gate_cannot_change_optimizer_independently(tmp_path):
    scoring = config()["verifier"]["scoring"]
    altered = copy.deepcopy(scoring["workload"]["adam"])
    altered["learning_rate"] *= 10
    scoring["experiments"]["gate"]["overrides"]["workload"]["adam"] = altered
    with pytest.raises(ValueError, match="fingerprints must match"):
        _load_train_config(write_config(tmp_path, scoring), for_calibration=True)


def test_isolated_failure_does_not_cancel_other_branch():
    finished = []

    async def runner(name):
        try:
            if name == "gate":
                raise RuntimeError("asset validation failed")
            await asyncio.sleep(0.01)
            return {"completed": True}
        finally:
            finished.append(name)

    outputs = asyncio.run(run_isolated_experiments(runner))
    assert isinstance(outputs["gate"], RuntimeError)
    assert outputs["performance"] == {"completed": True}
    assert set(finished) == {"gate", "performance"}


def test_rate_scoring_preserves_quality_and_infrastructure_semantics():
    summary = {"timed_steps_sec": 180, "timed_step_count": 100}
    assert _build_rewards(summary, {"status": "PASS"}, 1000)["reward"] == 2
    assert _build_rewards(summary, {"status": "FAIL"}, 1000)["reward"] == 0
    for status in ("INFRA_ERROR", "INCONCLUSIVE"):
        with pytest.raises(RuntimeError, match="cannot be scored"):
            _build_rewards(summary, {"status": status}, 1000)
    for value in (0, True, float("nan")):
        with pytest.raises(ValueError, match=f"Invalid train summary timed_steps_sec: {value!r}"):
            _build_rewards({**summary, "timed_steps_sec": value}, {"status": "PASS"}, 1000)


@pytest.mark.parametrize("failed_profile", [None, "gate", "performance", "missing", "unknown_field", "loss"])
def test_fp8_coverage_gates_final_reward_even_when_quality_passes(tmp_path, monkeypatch, failed_profile):
    scoring = config()["verifier"]["scoring"]
    loaded = _load_train_config(write_config(tmp_path, scoring), for_calibration=True)
    loaded.raw["performance_baseline"]["steps_per_hour"] = 1000
    patch = tmp_path / "submit_oci.tar.gz"
    patch.write_bytes(b"test candidate")
    patch_sha = hashlib.sha256(patch.read_bytes()).hexdigest()
    metadata = tmp_path / "patch-metadata.json"
    metadata.write_text("{}")
    fingerprint = loaded.curve_protocol.candidate_config_fingerprint(
        build_profile_payload(loaded.raw, loaded.experiments["performance"]))
    protocol = loaded.curve_protocol
    identity, schedule = protocol.validate_config(loaded.raw, admitted=False)
    frozen = protocol.Frozen.model_validate({
        "schema": "train-curve-frozen/1", "identity": identity.model_dump(),
        "schedule": schedule.model_dump(),
        "batches": [[{"id": f"{batch}-{datum}", "model_input": [1, 2],
                     "target_tokens": [2, 3], "weights": [0.0, 1.0]}
                    for datum in range(schedule.datums_per_batch)]
                   for batch in range(schedule.batch_count)],
    })
    frozen_sha = hashlib.sha256(frozen.model_dump_json().encode()).hexdigest()
    loaded.raw["gate_policy"]["assets"]["frozen"]["sha256"] = frozen_sha
    signals = {
        "schema": "train-curve-signals/1", "identity_sha256": frozen.identity_sha256,
        "frozen_sha256": frozen_sha, "patch_sha256": patch_sha,
        "candidate_config_sha256": fingerprint, "completed": True,
        "loss_source": protocol.KIND_LOSS["sft"][1],
        "grad_norm_source": protocol.grad_norm_contract(identity.backend)[1],
        "steps": [{**step.model_dump(), "loss": 1.0, "global_grad_norm": 1.0,
                   "completed": True} for step in protocol.step_inputs(frozen)],
    }
    reference = protocol.Reference.model_validate({
        "schema": "train-curve-reference/1", "admission": "unadmitted", "signals": signals,
    })

    async def run_experiment(profile, *args):
        result = copy.deepcopy(signals) if profile.name == "gate" else {}
        result["fp8_coverage_failures"] = []
        if profile.name == "performance":
            result.update(timed_step_count=106, timed_steps_sec=180,
                          execution_manifest={"patch_sha256": patch_sha,
                                              "candidate_config_sha256": fingerprint})
        if profile.name == failed_profile:
            result["fp8_coverage_failures"] = ["actual operands are BF16"]
        elif failed_profile == "missing":
            result.pop("fp8_coverage_failures")
        if profile.name == "gate" and failed_profile == "unknown_field":
            result["unexpected_annotation"] = []
        if profile.name == "gate" and failed_profile == "loss":
            result["steps"][0]["loss"] = 2.0
        return result

    def profile_path(cfg, profile):
        path = tmp_path / f"{profile.name}-config.json"
        path.write_text(json.dumps(build_profile_payload(cfg.raw, profile)))
        return path

    verifier = SimpleNamespace(
        task=SimpleNamespace(paths=SimpleNamespace(tests_dir=tmp_path)),
        trial_paths=SimpleNamespace(verifier_dir=tmp_path),
        environment=object(), logger=logging.getLogger(__name__),
        _artifact=lambda name: tmp_path / name,
        _preflight_curve_assets=AsyncMock(return_value=(frozen, reference)),
        _run_experiment=run_experiment, _profile_config_path=profile_path,
    )
    monkeypatch.setattr(train_verifier, "_load_train_config", lambda path: loaded)
    monkeypatch.setattr(train_verifier, "verify_clean_baseline", AsyncMock())
    monkeypatch.setattr(train_verifier, "validate_sft_performance_manifest", lambda *args: [])
    outcome = asyncio.run(train_verifier.TrainVerifier._verify_impl(verifier))
    assert (outcome.rewards["reward"] > 0) == (failed_profile is None)
    assert outcome.rewards["gate_passed"] == int(failed_profile is None)
