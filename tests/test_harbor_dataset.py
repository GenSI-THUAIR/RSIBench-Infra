"""Offline checks for the Harbor Hub Lite packager: selection, derived numbers, layout, and mounts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import stat
import tomllib

import pytest
import yaml
from harbor.models.task.config import TaskConfig
from schemas.build import _materialize, load_yaml
from schemas.modal_recipe import DEFAULT_DATA_MOUNT, input_mounts
from schemas.sol_presets import sol_reference
from scripts.release import build_harbor_dataset
from scripts.release.build_harbor_dataset import (
    CANARY,
    DEFAULT_TASKS,
    HARDWARE,
    LITE_RELEASE,
    _write_task_toml,
    build_task_package,
    check_hub_support,
    dataset_readme,
    stage_task_data,
    task_release_summary,
)
from scripts.release.build_standalone_bundle import REWARDKIT_REQUIREMENT, build_bundle
from verify.resources import PAYLOADS

ROOT = Path(__file__).resolve().parents[1]
ORG, DATASET, PREFIX = "demo-org", "demo-lite", "demo-"
PACKAGE_FILES = (
    "task.toml",
    "instruction.md",
    "README.md",
    "environment/Dockerfile",
    "environment/prepare_assets.py",
    "environment/model-manifest.json",
    "environment/rsibench-prepare-model",
    "steps/optimize/instruction.md",
    "steps/optimize/workdir/launch.sh",
    "steps/optimize/workdir/setup.sh",
    "tests/Dockerfile",
    "tests/run_eval.py",
    "tests/run_grm.py",
    "tests/sol_score.py",
    "tests/prepare_assets.py",
    "tests/model-manifest.json",
    "tests/data-manifest.json",
    "tests/verifier-config.json",
    "tests/sol-reference.json",
    "tests/task-meta.json",
    "tests/test.sh",
    "tests/verify/grading/grm.py",
)


def stage_placeholder_data(task_id: str, tmp_path: Path, monkeypatch) -> tuple[Path, dict]:
    """Materialize evaluation data of the pinned sizes and trust the pinned digests.

    The frozen evaluation data is not part of the repository, so the test writes one file per
    manifest entry at its exact size and resolves each digest from the manifest instead of hashing
    content it cannot have. Size, path, and layout checks therefore stay real.
    """
    source = ROOT / "tasks" / task_id
    platform = load_yaml(source / "task.yaml")["platforms"]["modal"]
    manifest = json.loads((source / platform["data"]["manifest"]).read_text())
    data_root = tmp_path / "data-root"
    digests = {}
    for item in manifest["files"]:
        path = data_root / task_id / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(int(item["bytes"]))
        digests[path.resolve()] = item["sha256"]
    monkeypatch.setattr(build_harbor_dataset, "_sha256_file", lambda path: digests[Path(path).resolve()])
    return data_root, manifest


def test_published_selection_matches_the_run_configuration_and_the_frozen_protocol():
    selection = yaml.safe_load((ROOT / "configs/harbor-modal.yaml").read_text())["tasks"]
    assert [Path(entry["path"]).name for entry in selection] == list(DEFAULT_TASKS)

    frozen = json.loads((ROOT / "assets/lite-protocol-sha256.json").read_text())
    assert set(frozen) == set(DEFAULT_TASKS)

    for task_id, prose in LITE_RELEASE.items():
        assert set(prose) == {"stack", "workload", "description"}
        assert (ROOT / "tasks" / task_id / "task.yaml").is_file()
        # Throughput numbers are derived at build time; published prose must not restate them.
        assert not re.search(r"\d+\.\d{3}", " ".join(prose.values()))


@pytest.mark.parametrize("task_id", DEFAULT_TASKS)
def test_release_summary_derives_every_number_from_the_task_contract(task_id):
    source = ROOT / "tasks" / task_id
    platform = load_yaml(source / "task.yaml")["platforms"]["modal"]
    baseline = json.loads((source / platform["baseline"]).read_text())["performance_baseline"]
    reference = sol_reference(task_id, HARDWARE, root=ROOT)
    summary = task_release_summary(task_id)

    assert summary["task_id"] == task_id
    assert summary["baseline"] == baseline["output_throughput"]
    assert summary["sol"] == reference["sol_throughput_estimate"]
    assert summary["unit"] == baseline["unit"] == reference["unit"]
    assert reference["hardware"] == HARDWARE and reference["gpu_count"] == 1
    assert summary["sol"] > summary["baseline"] > 0


def test_release_summary_rejects_a_task_outside_the_lite_dataset():
    with pytest.raises(ValueError, match="not part of the Lite dataset release"):
        task_release_summary("infer-pi0p5libero-3p3b")


@pytest.mark.parametrize(
    "task_id,message",
    [
        ("infer-glm5p3-744b", r"single-GPU single-node tasks only \(task declares 2 node\(s\) x 8 GPU\(s\)\)"),
        ("infer-inkling-975b", r"single-GPU single-node tasks only \(task declares 1 node\(s\) x 8 GPU\(s\)\)"),
        ("infer-qwen3ttsbase-1p7b", "cannot carry extra model mounts"),
    ],
)
def test_hub_support_rejects_contracts_the_package_cannot_represent(task_id, message):
    cfg = load_yaml(ROOT / "tasks" / task_id / "task.yaml")
    with pytest.raises(ValueError, match=message):
        check_hub_support(task_id, cfg)


@pytest.mark.parametrize("task_id", DEFAULT_TASKS + ("infer-pi0p5libero-3p3b",))
def test_hub_support_accepts_every_single_gpu_single_model_contract(task_id):
    # The packaging guard is about the resource shape only; dataset membership is checked separately.
    assert check_hub_support(task_id, load_yaml(ROOT / "tasks" / task_id / "task.yaml")) is None


def test_dataset_readme_is_rendered_from_the_built_packages():
    summaries = [task_release_summary(task_id) for task_id in DEFAULT_TASKS]
    readme = dataset_readme(summaries, org=ORG, dataset=DATASET, prefix=PREFIX)

    assert CANARY in readme
    assert f"harbor run -d {ORG}/{DATASET}" in readme
    assert re.search(r"\{\w+\}", readme) is None, "the dataset README must leave no format placeholder"
    assert f"| {HARDWARE} Baseline | {HARDWARE} SOL | Unit |" in readme

    rows = [line for line in readme.splitlines() if line.startswith(f"| `{ORG}/{PREFIX}")]
    assert len(rows) == len(DEFAULT_TASKS)
    for summary in summaries:
        assert (
            f"| `{ORG}/{PREFIX}{summary['task_id']}` | {summary['stack']} | {summary['workload']} "
            f"| {summary['baseline']:.6f} | {summary['sol']:.6f} | {summary['unit']} |"
        ) in rows
    # Exactly two published numbers per task, all of them inside the derived table.
    assert len(re.findall(r"\d+\.\d{6}", readme)) == 2 * len(DEFAULT_TASKS)


def test_task_toml_pins_one_h200_per_environment_and_keeps_the_wire_contract():
    task_id = "infer-qwen3p8-27b"
    cfg = load_yaml(ROOT / "tasks" / task_id / "task.yaml")
    wire = _materialize(cfg)
    payload = tomllib.loads(
        _write_task_toml(
            pkg_name=f"{ORG}/{PREFIX}{task_id}",
            task_id=task_id,
            description="Published description.",
            cfg=cfg,
            wire=wire,
            env_vars={"RSIBENCH_TEST_ENV": "1"},
        )
    )
    config = TaskConfig.model_validate(payload)

    assert config.task.name == f"{ORG}/{PREFIX}{task_id}"
    assert config.task.description == "Published description."
    assert {"h200", "rsibench", "inference-optimization"} <= set(config.task.keywords)
    assert "h20" not in config.task.keywords, "the published keywords must not advertise H20"
    assert payload["metadata"] == {
        "category": cfg["metadata"].get("category", "systems-engineering"),
        "difficulty": cfg["metadata"].get("difficulty", "hard"),
        "source_task": task_id,
        "hardware": "NVIDIA H200",
    }
    assert config.verifier.environment_mode == "separate"
    for environment in (config.environment, config.verifier.environment):
        assert (environment.gpus, environment.gpu_types) == (1, ["H200"])
        assert environment.env["RSIBENCH_TEST_ENV"] == "1"
    # Harbor fills its own defaults; every field the task declares must survive unchanged.
    for key, declared_entries in (("artifacts", wire["artifacts"]), ("collect", wire["verifier"]["collect"])):
        published_entries = payload["artifacts"] if key == "artifacts" else payload["verifier"]["collect"]
        for published, declared in zip(published_entries, declared_entries, strict=True):
            assert declared.items() <= published.items(), f"{key} lost a declared field"


def test_stage_task_data_verifies_every_staged_file(tmp_path):
    payloads = {"gate/questions.jsonl": b"{}\n", "trace.jsonl": b"abc"}
    source = tmp_path / "frozen"
    manifest = {"files": []}
    for name, data in payloads.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        manifest["files"].append(
            {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )

    staged = tmp_path / "staged"
    staged.mkdir()
    assert stage_task_data(manifest, source, staged) == {"files": 2, "bytes": 6}
    assert (staged / "gate/questions.jsonl").read_bytes() == b"{}\n"

    (source / "trace.jsonl").write_bytes(b"xyz")
    with pytest.raises(ValueError, match="failed SHA-256 check"):
        stage_task_data(manifest, source, tmp_path / "corrupt")

    (source / "trace.jsonl").write_bytes(b"abcd")
    with pytest.raises(ValueError, match="failed SHA-256 check"):
        stage_task_data(manifest, source, tmp_path / "resized")

    (source / "trace.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="missing staged data file"):
        stage_task_data(manifest, source, tmp_path / "missing")

    with pytest.raises(ValueError, match="no files"):
        stage_task_data({"files": []}, source, tmp_path / "empty")


@pytest.mark.parametrize("unsafe", ["/etc/passwd", "../outside.jsonl", "gate/../../outside.jsonl", ""])
def test_stage_task_data_rejects_paths_that_escape_the_package(tmp_path, unsafe):
    manifest = {"files": [{"path": unsafe, "bytes": 1, "sha256": "0" * 64}]}
    with pytest.raises(ValueError, match="safe and relative"):
        stage_task_data(manifest, tmp_path, tmp_path / "out")


def test_lite_package_is_self_contained_and_reproducible(tmp_path, monkeypatch):
    task_id = "infer-llada2p1mini-16b"
    source = ROOT / "tasks" / task_id
    data_root, data_manifest = stage_placeholder_data(task_id, tmp_path, monkeypatch)
    receipt = build_task_package(
        task_id, data_root=data_root, dest_dir=tmp_path / "out", org=ORG, dataset=DATASET, prefix=PREFIX
    )
    package = tmp_path / "out" / f"{PREFIX}{task_id}"

    assert receipt["package"] == f"{ORG}/{PREFIX}{task_id}"
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", receipt["digest"])
    assert receipt["data"] == {
        "files": len(data_manifest["files"]),
        "bytes": sum(int(item["bytes"]) for item in data_manifest["files"]),
    }
    assert receipt["summary"] == task_release_summary(task_id)

    for name in PACKAGE_FILES:
        assert (package / name).is_file(), f"missing package file: {name}"
    assert (package / "tests/verify/grading/grm_rubric").is_dir()
    assert (package / "solution/solve.sh").is_file()
    for flat_name in PAYLOADS:
        assert (package / "tests/payloads" / flat_name).is_file()
    for item in data_manifest["files"]:
        assert (package / "tests/data" / item["path"]).stat().st_size == int(item["bytes"])
    for name in ("tests/test.sh", "environment/rsibench-prepare-model"):
        assert stat.S_IMODE((package / name).stat().st_mode) & stat.S_IXUSR

    platform = load_yaml(source / "task.yaml")["platforms"]["modal"]
    for name, descriptor in (("model", platform["model"]), ("data", platform["data"])):
        staged = (package / f"tests/{name}-manifest.json").read_bytes()
        assert staged == (source / descriptor["manifest"]).read_bytes()
        assert hashlib.sha256(staged).hexdigest() == descriptor["manifest_sha256"]
    assert (package / "environment/model-manifest.json").read_bytes() == (
        source / platform["model"]["manifest"]
    ).read_bytes()

    scoring = json.loads((package / "tests/verifier-config.json").read_text())
    assert (scoring["serve_node_count"], scoring["serve_gpus_per_node"]) == (1, 1)
    assert scoring["performance_baseline"] == json.loads(
        (source / platform["baseline"]).read_text()
    )["performance_baseline"]
    assert scoring["performance_baseline_reference"] == json.loads(
        (source / "tests/verifier-config.json").read_text()
    )["performance_baseline"]
    assert json.loads((package / "tests/sol-reference.json").read_text()) == sol_reference(
        task_id, HARDWARE, root=ROOT
    )

    instruction = (package / "instruction.md").read_text()
    assert CANARY in instruction
    assert f"harbor run -d {ORG}/{DATASET}" in instruction
    assert f"{platform['model']['repository']}@{platform['model']['revision']}" in instruction
    package_readme = (package / "README.md").read_text()
    assert f"{HARDWARE} Baseline: `{receipt['summary']['baseline']:.6f}" in package_readme
    assert f"{HARDWARE} SOL Reference: `{receipt['summary']['sol']:.6f}" in package_readme

    # Agent and verifier containers must start from one identical engine baseline layer.
    agent_dockerfile = (package / "environment/Dockerfile").read_text()
    verifier_dockerfile = (package / "tests/Dockerfile").read_text()
    shared = agent_dockerfile.split("RUN mkdir -p /opt/rsibench")[0]
    assert shared.startswith(f"FROM {platform['image']}")
    assert verifier_dockerfile.startswith(shared)
    assert REWARDKIT_REQUIREMENT in shared

    rebuilt = build_task_package(
        task_id, data_root=data_root, dest_dir=tmp_path / "again", org=ORG, dataset=DATASET, prefix=PREFIX
    )
    assert rebuilt["digest"] == receipt["digest"]


def test_prebuilt_base_replaces_the_bootstrap_layers(tmp_path, monkeypatch):
    task_id = "infer-llada2p1mini-16b"
    data_root, _ = stage_placeholder_data(task_id, tmp_path, monkeypatch)
    base = "ghcr.io/gensi-thuair/rsibench-infra-llada2p1mini-16b:v1.0.0"
    receipt = build_task_package(
        task_id,
        data_root=data_root,
        dest_dir=tmp_path / "out",
        org=ORG,
        dataset=DATASET,
        prefix=PREFIX,
        prebuilt_base=base,
    )
    package = tmp_path / "out" / f"{PREFIX}{task_id}"

    assert (package / "environment/Dockerfile").read_text().startswith(f"FROM {base}\nUSER root\n")
    assert (package / "tests/Dockerfile").read_text().startswith(f"FROM {base}\nUSER root\n")
    assert not (package / "environment/sandbox_bootstrap.py").exists()
    assert not (package / "tests/sandbox_bootstrap.py").exists()
    assert receipt["digest"] != build_task_package(
        task_id, data_root=data_root, dest_dir=tmp_path / "plain", org=ORG, dataset=DATASET, prefix=PREFIX
    )["digest"]


@pytest.mark.parametrize(
    "task_id,data_mount",
    [("infer-llada2p1mini-16b", DEFAULT_DATA_MOUNT), ("infer-wan2p2ti2v-5b", "/mnt/rsibench")],
)
def test_every_packager_resolves_the_same_input_mounts(tmp_path, monkeypatch, task_id, data_mount):
    cfg = load_yaml(ROOT / "tasks" / task_id / "task.yaml")
    mounts = input_mounts(cfg["platforms"]["modal"], cfg["verifier"]["scoring"])
    assert mounts["data"] == data_mount

    data_root, _ = stage_placeholder_data(task_id, tmp_path, monkeypatch)
    build_task_package(
        task_id, data_root=data_root, dest_dir=tmp_path / "out", org=ORG, dataset=DATASET, prefix=PREFIX
    )
    package = tmp_path / "out" / f"{PREFIX}{task_id}"
    meta = json.loads((package / "tests/task-meta.json").read_text())
    bundle = Path(build_bundle(ROOT / "tasks" / task_id, output_dir=tmp_path / "bundle")["output"])
    bundle_meta = json.loads((bundle / "task-meta.json").read_text())

    assert (meta["data_mount"], meta["model_mount"]) == (mounts["data"], mounts["model"])
    assert (bundle_meta["data_mount"], bundle_meta["model_mount"]) == (mounts["data"], mounts["model"])
    # The published instruction and the weight helper must address those same paths.
    assert mounts["data"] in (package / "instruction.md").read_text()
    assert mounts["model"] in (package / "environment/rsibench-prepare-model").read_text()


def test_input_mounts_prefer_a_declared_mount_over_the_service_default():
    scoring = {"model_path": "/mnt/rsibench/model"}
    assert input_mounts({"model": {}, "data": {}}, scoring) == {
        "model": "/mnt/rsibench/model",
        "data": DEFAULT_DATA_MOUNT,
    }
    declared = {"model": {"mount": "/mnt/rsibench/weights"}, "data": {"mount": "/mnt/rsibench"}}
    assert input_mounts(declared, scoring) == {
        "model": "/mnt/rsibench/weights",
        "data": "/mnt/rsibench",
    }


@pytest.mark.parametrize(
    "task_id",
    sorted(
        path.name
        for path in (ROOT / "tasks").iterdir()
        if (path / "task.yaml").is_file()
        and "modal" in (load_yaml(path / "task.yaml").get("platforms") or {})
    ),
)
def test_every_task_mounts_its_inputs_under_the_public_root(task_id):
    cfg = load_yaml(ROOT / "tasks" / task_id / "task.yaml")
    mounts = input_mounts(cfg["platforms"]["modal"], cfg["verifier"]["scoring"])
    assert set(mounts) == {"model", "data"}
    for mount in mounts.values():
        assert mount.startswith("/mnt/rsibench/") or mount == "/mnt/rsibench"
