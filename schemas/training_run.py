"""Compile a training task contract and caller environment variables into an isolated Harbor snapshot.

Called by scripts/run/run_task_model.py when the run YAML declares runtime.training.
Only task_env and driver_env are accepted; provider, image, mounts, and credentials stay
caller-owned, while task hardware and training protocol remain fixed by task.yaml. Every run
configuration is resolved before the snapshot directory is created, so a configuration this route
cannot grade is refused instead of leaving a half-built snapshot behind.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from harbor.models.job.config import JobConfig
from harbor.models.task.task import Task
import yaml

from schemas.build import build_task, is_training_scoring, load_yaml
from schemas.run_config import mapping_section, task_sources, verifier_disabled
from verify.training.train_verifier import _load_train_config

SUPPORTED_TRAINING_KINDS = {"sft", "rl"}


def load_training_contract(source: Path) -> tuple[dict, str]:
    """Read one training task contract and refuse a task this route cannot grade.

    The training route always reaches TrainVerifier, which scores a training curve. An inference
    task carries no training contract, so compiling one here would copy it into a snapshot and
    fail much later inside baseline parsing, with a message about a unit the task never declared.
    Deciding the kind from the contract keeps that mistake a named rejection before any file is
    written.
    """
    contract = source / "task.yaml"
    if not contract.is_file():
        raise ValueError(f"No task.yaml under the configured training task path: {source}")
    cfg = load_yaml(contract)
    scoring = cfg["verifier"]["scoring"]
    if not is_training_scoring(scoring):
        raise ValueError(
            f"{source.name}: this task is graded as a served inference endpoint, not a training "
            "curve, so runtime.training cannot compile it; launch an inference task through the "
            "inference route (configs/harbor-modal.yaml) instead"
        )
    kind = scoring.get("training_kind", "rl")
    if kind not in SUPPORTED_TRAINING_KINDS:
        raise ValueError(f"Training compilation only supports {sorted(SUPPORTED_TRAINING_KINDS)} tasks, got {kind!r}")
    return cfg, kind


def inject_caller_env(cfg: dict, settings: dict) -> dict[str, list[str]]:
    """Merge the caller environment variables into one contract and report the injected key names.

    A caller owns the cluster-specific image, mount, and credential variables, while task.yaml
    owns everything the verifier grades. Overwriting a variable the contract already declares
    would change the graded run without leaving a trace, so a collision is refused instead of
    resolved. Only key names are returned, because a value may carry a credential and is recorded
    nowhere.
    """
    injected = {}
    for environment, name in ((cfg["environment"], "task_env"), (cfg["verifier"]["environment"], "driver_env")):
        caller = settings.get(name, {})
        declared = environment.get("env") or {}
        collisions = sorted(set(declared) & set(caller))
        if collisions:
            raise ValueError(f"runtime.training.{name} may not replace variables task.yaml declares: {collisions}")
        environment["env"] = {**declared, **caller}
        injected[name] = sorted(caller)
    return injected


def prepare_training_run(config: dict, *, root: Path, directory: Path | None = None) -> dict:
    """Compile one training run configuration into an isolated snapshot and return a Harbor JobConfig."""
    config = deepcopy(config)
    runtime = config.pop("runtime")
    if set(runtime) != {"training"}:
        raise ValueError("Training runtime only accepts the training section")
    # Both routes read a run YAML of the same syntax, so a mis-shaped section is named the one way.
    settings = mapping_section(runtime["training"], "runtime.training", "task_env/driver_env settings")
    if set(settings) - {"task_env", "driver_env"}:
        raise ValueError("runtime.training only accepts task_env/driver_env")
    for name, env in settings.items():
        env = mapping_section(env, f"runtime.training.{name}", "environment variables")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
            raise ValueError("Training environment variables must be string mappings")
    environment = mapping_section(config.get("environment"), "environment",
                                  "Harbor environment fields selecting a cluster provider")
    provider = environment.get("import_path")
    if not isinstance(provider, str) or ":" not in provider:
        raise ValueError("Training requires an explicit environment provider import_path")
    if provider == "harbor_envs.modal:ModalEnvironment":
        raise ValueError("The Modal lite provider does not implement H20 training environments")
    if any(key.startswith("override_") and value is not None
           for key, value in environment.items()):
        raise ValueError("Training hardware must match task.yaml; resource overrides are forbidden")
    tasks = config.get("tasks")
    if (config.get("datasets") or not isinstance(tasks, list) or len(tasks) != 1
            or not isinstance(tasks[0], dict) or set(tasks[0]) != {"path"}):
        raise ValueError("Training runs require exactly one explicit task path")
    unknown = set(config) - set(JobConfig.model_fields)
    if unknown:
        raise ValueError(f"Unknown training run fields: {sorted(unknown)}")
    verifier = mapping_section(config.get("verifier", {}), "verifier", "Harbor verifier fields")
    config["verifier"] = verifier
    verifier_path = "verify.training.train_verifier:TrainVerifier"
    if verifier.get("import_path", verifier_path) != verifier_path or verifier.get("kwargs"):
        raise ValueError("Training runs require TrainVerifier without inference mode overrides")
    verifier["import_path"] = verifier_path
    disabled = verifier_disabled(verifier)
    # Shared with the inference route, so a path that is not a string is named rather than
    # surfacing as a TypeError raised while resolving the task directory.
    source = task_sources(tasks, root=root)[0]
    cfg, kind = load_training_contract(source)
    injected = inject_caller_env(cfg, settings)
    if directory is None:
        work = root / "jobs/.compiled-training"
        work.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="training-", dir=work))
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "tasks" / source.name
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("environment", "solution", "tests"):
        if (source / name).is_dir():
            shutil.copytree(source / name, destination / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "verifier-config.json"))
    (destination / "task.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    build_task(destination, check=False)
    _load_train_config(destination / "tests", for_calibration=disabled)
    Task(destination, disable_verification=disabled)
    tasks[0]["path"] = str(destination)
    JobConfig.model_validate(config)
    (directory / "sources.json").write_text(json.dumps({
        "source": str(source),
        "task_yaml_sha256": hashlib.sha256((source / "task.yaml").read_bytes()).hexdigest(),
        "compiled": str(destination), "provider": provider,
        "compiled_task_yaml_sha256": hashlib.sha256((destination / "task.yaml").read_bytes()).hexdigest(),
        "training_kind": kind, "verifier_disabled": disabled,
        "injected_env_keys": injected,
    }, indent=2) + "\n")
    return config
