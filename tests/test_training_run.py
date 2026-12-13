"""Compile Harbor training snapshots and verify pending rejection and environment isolation."""
import json
from pathlib import Path
import re
import shutil

import pytest
import yaml

from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task
from schemas.build import load_yaml
from schemas.run_config import prepare_run

ROOT = Path(__file__).resolve().parents[1]
TASK = "tasks/train-mimo-7b-sft-fp8"


def run_config():
    return {
        "agents": [{"name": "oracle"}],
        "environment": {"import_path": "external_provider:TrainingEnvironment"},
        "tasks": [{"path": TASK}],
        "runtime": {"training": {
            "task_env": {"EXAMPLE_TRAIN_RUNTIME": "caller-provided"},
            "driver_env": {"EXAMPLE_DRIVER_RUNTIME": "caller-provided"},
        }},
    }


def stage_task(tmp_path, edit=None):
    """Copy the training task into a private root so a test may edit its contract."""
    root = tmp_path / "source"
    source = root / TASK
    shutil.copytree(ROOT / TASK, source, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if edit is not None:
        task = load_yaml(source / "task.yaml")
        edit(task)
        (source / "task.yaml").write_text(yaml.safe_dump(task, sort_keys=False, allow_unicode=True))
    return root


def test_pending_scoring_rejected_before_runtime(tmp_path):
    def pending(task):
        task["verifier"]["scoring"]["performance_baseline"] = {
            "status": "pending_real_cluster_calibration", "steps_per_hour": None,
            "unit": "step/hour", "higher_is_better": True,
        }

    root = stage_task(tmp_path, pending)
    with pytest.raises(ValueError, match="cannot be scored"):
        prepare_run(run_config(), root=root, directory=tmp_path / "compiled")


@pytest.mark.parametrize("disable", [False, "false", "no", "0", "off"])
def test_enabled_verifier_spelled_as_a_string_still_blocks_a_pending_recipe(tmp_path, disable):
    """A run Harbor will score must not compile through the relaxed calibration contract.

    Harbor reads verifier.disable through VerifierConfig, so each of these spellings leaves the
    verifier enabled; a plain truthy test would have admitted an uncalibrated recipe as scoreable.
    """
    def pending(task):
        task["verifier"]["scoring"]["performance_baseline"] = {
            "status": "pending_real_cluster_calibration", "steps_per_hour": None,
            "unit": "step/hour", "higher_is_better": True,
        }

    root = stage_task(tmp_path, pending)
    config = run_config()
    config["verifier"] = {"disable": disable}
    assert JobConfig.model_validate({"verifier": {"disable": disable}}).verifier.disable is False
    with pytest.raises(ValueError, match="cannot be scored"):
        prepare_run(config, root=root, directory=tmp_path / "compiled")


def test_unparseable_verifier_disable_is_refused(tmp_path):
    config = run_config()
    config["verifier"] = {"disable": "maybe"}
    with pytest.raises(ValueError, match="must be a boolean"):
        prepare_run(config, directory=tmp_path)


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
    recorded = json.loads((tmp_path / "sources.json").read_text())
    assert recorded["source"] == str(source)
    assert recorded["compiled"] == str(destination)
    assert recorded["training_kind"] == "sft"
    assert recorded["verifier_disabled"] is True
    # Key names identify what the caller supplied; a value may be a credential and is never recorded.
    assert recorded["injected_env_keys"] == {"task_env": ["EXAMPLE_TRAIN_RUNTIME"],
                                             "driver_env": ["EXAMPLE_DRIVER_RUNTIME"]}
    assert "caller-provided" not in (tmp_path / "sources.json").read_text()
    assert recorded["compiled_task_yaml_sha256"] != recorded["task_yaml_sha256"]


def test_default_work_directory_stays_under_the_run_root(tmp_path):
    """Without an explicit directory the snapshot lands beside the run, never in the task tree."""
    root = stage_task(tmp_path)
    source = root / TASK
    before = sorted(path.relative_to(source) for path in source.rglob("*"))
    result = prepare_run(run_config(), root=root)
    destination = Path(result["tasks"][0]["path"])
    work = root / "jobs/.compiled-training"
    assert destination.parent.parent.parent == work
    assert destination.parent.name == "tasks" and destination.name == source.name
    assert destination.parent.parent.name.startswith("training-")
    assert json.loads((destination.parent.parent / "sources.json").read_text())["verifier_disabled"] is False
    assert sorted(path.relative_to(source) for path in source.rglob("*")) == before


@pytest.mark.parametrize("section,key", [("environment", "task_env"),
                                         ("verifier", "driver_env")])
def test_caller_environment_cannot_replace_a_contract_variable(tmp_path, section, key):
    """task.yaml owns every variable the verifier grades, so a collision is refused, not merged."""
    def declare(task):
        target = task["environment"] if section == "environment" else task["verifier"]["environment"]
        target["env"] = {"EXAMPLE_CONTRACT_SETTING": "fixed-by-task"}

    root = stage_task(tmp_path, declare)
    config = run_config()
    config["runtime"]["training"][key]["EXAMPLE_CONTRACT_SETTING"] = "caller-provided"
    with pytest.raises(ValueError, match="may not replace variables task.yaml declares"):
        prepare_run(config, root=root, directory=tmp_path / "compiled")
    assert not (tmp_path / "compiled").exists()


def test_inference_task_is_refused_by_the_training_route(tmp_path):
    """The training route grades a curve, so an inference task is named instead of half-compiled."""
    config = run_config()
    config["tasks"] = [{"path": "tasks/infer-qwen3vl-32b"}]
    with pytest.raises(ValueError, match="not a training.*curve"):
        prepare_run(config, directory=tmp_path / "compiled")
    assert not (tmp_path / "compiled").exists()


def test_unsupported_training_kind_is_refused(tmp_path):
    root = stage_task(tmp_path, lambda task: task["verifier"]["scoring"].update(training_kind="distillation"))
    with pytest.raises(ValueError, match="only supports"):
        prepare_run(run_config(), root=root, directory=tmp_path / "compiled")
    assert not (tmp_path / "compiled").exists()


# One defect per row: the part of a run configuration it breaks, the mutation that writes it, and
# the sentence the refusal has to carry. The name is the case id, so a row that stops reaching its
# refusal is reported by the defect it stands for rather than by its position in this table, and a
# row the troubleshooting guide sends an operator to can be cited by name.
CONFIGURATION_DEFECTS = (
    ("runtime-resources", lambda c: c["runtime"].update(resources={}),
     "only accepts the training section"),
    ("training-runtime-scalar",
     lambda c: c["runtime"].update(training="EXAMPLE_TRAIN_RUNTIME=caller-provided"),
     "task_env/driver_env"),
    ("training-runtime-unknown-block", lambda c: c["runtime"]["training"].update(launch_env={}),
     "task_env/driver_env"),
    ("task-env-not-a-string",
     lambda c: c["runtime"]["training"].update(task_env={"EXAMPLE_TRAIN_PORT": 8000}),
     "string mappings"),
    ("environment-scalar", lambda c: c.update(environment="external_provider:TrainingEnvironment"),
     "environment must be a mapping"),
    ("environment-import-path", lambda c: c["environment"].update(import_path="TrainingEnvironment"),
     "provider import_path"),
    ("tasks-not-a-list", lambda c: c.update(tasks={"path": TASK}),
     "exactly one explicit task path"),
    ("tasks-second-entry", lambda c: c["tasks"].append({"path": TASK}),
     "exactly one explicit task path"),
    ("task-named-rather-than-pathed", lambda c: c["tasks"][0].update(name="training"),
     "exactly one explicit task path"),
    ("dataset-instead-of-task", lambda c: c.update(datasets=["rsibench-infra"]),
     "exactly one explicit task path"),
    ("unknown-run-field", lambda c: c.update(concurrent_trials=2),
     "Unknown training run fields"),
    ("verifier-scalar", lambda c: c.update(verifier="disable"), "must be a mapping"),
    ("verifier-from-inference",
     lambda c: c.update(verifier={"import_path": "verify.inference.verifier:Verifier"}),
     "without inference mode"),
    ("verifier-inference-kwargs", lambda c: c.update(verifier={"kwargs": {"mode": "smoke"}}),
     "without inference mode"),
    ("task-path-absent", lambda c: c["tasks"][0].update(path=None), "only a local path"),
    ("task-path-without-a-contract", lambda c: c["tasks"][0].update(path="docs"), "No task.yaml"),
)


@pytest.mark.parametrize(
    "mutate,message",
    [(mutate, message) for _, mutate, message in CONFIGURATION_DEFECTS],
    ids=[name for name, _, _ in CONFIGURATION_DEFECTS],
)
def test_malformed_training_configuration_is_refused_by_name(tmp_path, mutate, message):
    """Every rejected run configuration reports what is wrong and materializes nothing."""
    config = run_config()
    mutate(config)
    with pytest.raises(ValueError, match=message):
        prepare_run(config, directory=tmp_path / "compiled")
    assert not (tmp_path / "compiled").exists()


@pytest.mark.parametrize("section,value,shape", [
    ("runtime.training", "task_env=caller-provided", "a str"),
    ("runtime.training", ["task_env"], "a list"),
    ("runtime.training", None, "an empty section"),
    ("runtime.training.task_env", "EXAMPLE_TRAIN_RUNTIME=caller-provided", "a str"),
    ("runtime.training.task_env", None, "an empty section"),
    ("runtime.training.driver_env", ["EXAMPLE_DRIVER_RUNTIME"], "a list"),
    ("environment", "external_provider:TrainingEnvironment", "a str"),
    ("environment", None, "an empty section"),
    ("verifier", "disable", "a str"),
    ("verifier", ["disable"], "a list"),
])
def test_a_mis_shaped_training_section_is_named_rather_than_read_blindly(tmp_path, section, value, shape):
    """Each section the training compiler reads names itself, its contents, and the shape written.

    These sections used to carry three inline checks of their own, which named neither the shape
    the author wrote nor, for the variable mappings, which of the two blocks was at fault.
    """
    config = run_config()
    parent = config
    *path, leaf = section.split(".")
    for key in path:
        parent = parent[key]
    parent[leaf] = value
    with pytest.raises(ValueError, match=rf"^{re.escape(section)} must be a mapping of .+, not {shape}$"):
        prepare_run(config, directory=tmp_path / "compiled")
    assert not (tmp_path / "compiled").exists()


def test_both_routes_refuse_a_mis_shaped_section_with_the_same_words(tmp_path):
    """One run YAML syntax, one refusal: the verifier section reads the same on either route.

    The two compilers are selected by runtime.training, which an author does not think of as
    choosing a dialect, so a section written as a scalar must not produce two different sentences
    depending on which compiler happened to read it.
    """
    inference = yaml.safe_load((ROOT / "configs/harbor-modal-smoke.yaml").read_text())
    inference["tasks"] = [{"path": "tasks/infer-qwen3vl-32b"}]
    messages = set()
    for config in (run_config(), inference):
        config["verifier"] = "disable"
        with pytest.raises(ValueError) as refusal:
            prepare_run(config, directory=tmp_path / "compiled")
        messages.add(str(refusal.value))
    assert messages == {"verifier must be a mapping of Harbor verifier fields, not a str"}
    assert not (tmp_path / "compiled").exists()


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
