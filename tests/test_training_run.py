"""Compile Harbor training snapshots and verify pending rejection and environment isolation."""
from pathlib import Path
import shutil

import pytest
import yaml

from harbor.models.task.task import Task
from schemas.build import load_yaml
from schemas.run_config import prepare_run

ROOT = Path(__file__).resolve().parents[1]


def run_config():
    return {
        "agents": [{"name": "oracle"}],
        "environment": {"import_path": "external_provider:TrainingEnvironment"},
        "tasks": [{"path": "tasks/train-mimo-7b-sft-fp8"}],
        "runtime": {"training": {
            "task_env": {"EXAMPLE_TRAIN_RUNTIME": "caller-provided"},
            "driver_env": {"EXAMPLE_DRIVER_RUNTIME": "caller-provided"},
        }},
    }


def test_pending_scoring_rejected_before_runtime(tmp_path):
    root = tmp_path / "source"
    source = root / "tasks/train-mimo-7b-sft-fp8"
    shutil.copytree(ROOT / "tasks/train-mimo-7b-sft-fp8", source,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    task = load_yaml(source / "task.yaml")
    task["verifier"]["scoring"]["performance_baseline"] = {
        "status": "pending_real_cluster_calibration", "steps_per_hour": None,
        "unit": "step/hour", "higher_is_better": True,
    }
    (source / "task.yaml").write_text(yaml.safe_dump(task, sort_keys=False, allow_unicode=True))
    with pytest.raises(ValueError, match="cannot be scored"):
        prepare_run(run_config(), root=root, directory=tmp_path / "compiled")


def test_development_snapshot_is_independent_and_preserves_hardware(tmp_path):
    config = run_config()
    config["verifier"] = {"disable": True}
    source = ROOT / config["tasks"][0]["path"]
    before = (source / "task.yaml").read_bytes()
    result = prepare_run(config, directory=tmp_path)
    assert config["tasks"][0]["path"] == "tasks/train-mimo-7b-sft-fp8"
    assert "runtime" not in result
    assert result["verifier"]["import_path"] == "verify.training.train_verifier:TrainVerifier"
    destination = Path(result["tasks"][0]["path"])
    task = Task(destination, disable_verification=True)
    assert task.config.environment.gpus == 8
    assert task.config.environment.env["EXAMPLE_TRAIN_RUNTIME"] == "caller-provided"
    assert task.config.verifier.environment.env["EXAMPLE_DRIVER_RUNTIME"] == "caller-provided"
    assert "EXAMPLE_TRAIN_RUNTIME" not in task.config.verifier.environment.env
    assert (destination / "environment/launch.sh").read_bytes() == (source / "environment/launch.sh").read_bytes()
    assert (source / "task.yaml").read_bytes() == before
    assert load_yaml(destination / "task.yaml")["verifier"]["scoring"] == load_yaml(source / "task.yaml")["verifier"]["scoring"]


@pytest.mark.parametrize("field,value", [("override_gpus", 1), ("override_cpus", 2)])
def test_hardware_override_rejected(tmp_path, field, value):
    config = run_config()
    config["environment"][field] = value
    with pytest.raises(ValueError, match="hardware"):
        prepare_run(config, directory=tmp_path)


def test_modal_lite_provider_cannot_silently_run_training(tmp_path):
    config = run_config()
    config["environment"]["import_path"] = "harbor_envs.modal:ModalEnvironment"
    with pytest.raises(ValueError, match="does not implement H20"):
        prepare_run(config, directory=tmp_path)
