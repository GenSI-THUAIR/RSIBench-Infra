"""Offline checks for the standalone verifier bundle builder: layout, identities, and guard rails."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import stat

import pytest

from schemas.build import is_training_scoring, load_yaml
from scripts.release.build_standalone_bundle import (
    BUNDLE_SCHEMA,
    EVALUATOR_FILES,
    build_bundle,
    bundle_digest,
    bundle_files,
    main,
    stage_data,
)
from verify.resources import PAYLOADS, source_file

ROOT = Path(__file__).resolve().parents[1]
GENERATED_FILES = (
    "verifier-config.json",
    "model-manifest.json",
    "data-manifest.json",
    "task-meta.json",
    "test.sh",
    "container-prepare.sh",
    "README.md",
    "bundle-manifest.json",
)


def test_multi_node_bundle_reproduces_the_trusted_tests_layout(tmp_path):
    task_dir = ROOT / "tasks/infer-glm5p3-744b"
    receipt = build_bundle(task_dir, output_dir=tmp_path / "glm")
    bundle = Path(receipt["output"])

    for name, relative in EVALUATOR_FILES.items():
        assert (bundle / name).read_bytes() == (ROOT / relative).read_bytes()
    for flat_name in PAYLOADS:
        assert (bundle / "payloads" / flat_name).read_bytes() == source_file(flat_name).read_bytes()
    for name in GENERATED_FILES:
        assert (bundle / name).is_file()
    assert (bundle / "verify/grading/grm.py").is_file()
    assert (bundle / "verify/grading/grm_rubric").is_dir()
    assert not (bundle / "sol-reference.json").exists()
    assert receipt["sol_reference"] is False

    # task.toml and instruction.md are generated artifacts; the bundle must not depend on them.
    assert json.loads((bundle / "verifier-config.json").read_text()) == json.loads(
        (task_dir / "tests/verifier-config.json").read_text()
    )
    platform = load_yaml(task_dir / "task.yaml")["platforms"]["modal"]
    assert (
        hashlib.sha256((bundle / "model-manifest.json").read_bytes()).hexdigest()
        == platform["model"]["manifest_sha256"]
    )

    meta = json.loads((bundle / "task-meta.json").read_text())
    assert meta["schema"] == BUNDLE_SCHEMA
    assert (meta["serve_node_count"], meta["serve_gpus_per_node"]) == (2, 8)
    assert meta["serve_launch_mode"] == "per-pod"
    assert meta["hardware"] == "H20"
    assert meta["mounts"] == sorted(set(meta["mounts"]))
    assert meta["data_mount"] in meta["mounts"] and meta["model_mount"] in meta["mounts"]

    for name in ("test.sh", "container-prepare.sh", "run_eval.py"):
        assert stat.S_IMODE((bundle / name).stat().st_mode) & stat.S_IXUSR

    readme = (bundle / "README.md").read_text()
    assert "HARBOR_SERVE_RANK" in readme and "serve-worker.json" in readme
    assert "/tests/collect_oci_layer.py" in readme
    assert meta["service_python"] in readme
    assert "\\n" not in readme


def test_bundle_manifest_fingerprints_every_evaluator_file(tmp_path):
    receipt = build_bundle(ROOT / "tasks/infer-glm5p3-744b", output_dir=tmp_path / "glm")
    bundle = Path(receipt["output"])
    manifest = json.loads((bundle / "bundle-manifest.json").read_text())

    listed = {entry["path"] for entry in manifest["files"]}
    assert "bundle-manifest.json" not in listed
    assert {"run_eval.py", "collect_oci_layer.py", "payloads/serve_controller.py"} <= listed
    assert manifest["bundle_sha256"] == receipt["bundle_sha256"] == bundle_digest(bundle_files(bundle))
    for entry in manifest["files"]:
        payload = (bundle / entry["path"]).read_bytes()
        assert (len(payload), hashlib.sha256(payload).hexdigest()) == (entry["bytes"], entry["sha256"])


def test_single_node_bundle_carries_the_h20_sol_reference(tmp_path):
    receipt = build_bundle(ROOT / "tasks/infer-qwen3p8-27b", output_dir=tmp_path / "q27")
    bundle = Path(receipt["output"])
    reference = json.loads((bundle / "sol-reference.json").read_text())

    assert reference["hardware"] == "H20" and reference["gpu_count"] == 1
    assert reference["baseline_throughput"] == receipt["performance_baseline"]["output_throughput"]
    assert reference["sol_throughput_estimate"] > reference["baseline_throughput"]

    readme = (bundle / "README.md").read_text()
    assert "docker run --rm --gpus all" in readme
    assert "HARBOR_SERVE_RANK" not in readme
    assert "sol_score" in readme


def test_h200_scoring_requires_the_matching_calibration(tmp_path):
    task_dir = ROOT / "tasks/infer-qwen3p8-27b"
    with pytest.raises(ValueError, match="SOL reference does not match the selected baseline"):
        build_bundle(task_dir, output_dir=tmp_path / "mixed", hardware="H200")

    receipt = build_bundle(
        task_dir,
        output_dir=tmp_path / "h200",
        hardware="H200",
        baseline_file=task_dir / "runtimes/modal-baseline.json",
    )
    bundle = Path(receipt["output"])
    scoring = json.loads((bundle / "verifier-config.json").read_text())
    calibrated = json.loads((task_dir / "runtimes/modal-baseline.json").read_text())

    assert scoring["performance_baseline"] == calibrated["performance_baseline"]
    assert scoring["performance_baseline_reference"] == json.loads(
        (task_dir / "tests/verifier-config.json").read_text()
    )["performance_baseline"]
    assert json.loads((bundle / "sol-reference.json").read_text())["hardware"] == "H200"

    # Without a SOL reference the same hardware override stays available for custom calibrations.
    plain = build_bundle(task_dir, output_dir=tmp_path / "nosol", hardware="H200", include_sol=False)
    assert plain["sol_reference"] is False


def test_extra_pinned_models_are_bundled_and_reported(tmp_path):
    task_dir = ROOT / "tasks/infer-qwen3ttsbase-1p7b"
    receipt = build_bundle(task_dir, output_dir=tmp_path / "tts")
    bundle = Path(receipt["output"])
    meta = json.loads((bundle / "task-meta.json").read_text())
    platform = load_yaml(task_dir / "task.yaml")["platforms"]["modal"]

    assert len(meta["extra_models"]) == len(platform["extra_models"]) == 1
    for entry, descriptor in zip(meta["extra_models"], platform["extra_models"]):
        raw = (bundle / entry["manifest"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == descriptor["manifest_sha256"]
        assert entry["mount"] == str(descriptor["mount"])

    # environment.mounts declares only the model volume for this task; the standalone run also
    # needs the data mount and the extra ASR mount, so the bundle reports their union.
    declared = {str(mount) for mount in load_yaml(task_dir / "task.yaml")["environment"]["mounts"]}
    assert declared < set(meta["mounts"])
    assert meta["data_mount"] in meta["mounts"]
    assert meta["extra_models"][0]["mount"] in meta["mounts"]

    assert meta["setup_script"] == "runtime-setup.sh"
    assert (bundle / "runtime-setup.sh").read_bytes() == (task_dir / platform["setup"]).read_bytes()
    readme = (bundle / "README.md").read_text()
    assert "Additional pinned models:" in readme
    assert f"-e PYTHONPATH={meta['engine_repo']}" in readme


def test_video_calibration_task_refuses_a_hardware_it_cannot_reproduce(tmp_path):
    with pytest.raises(ValueError, match="video_calibration"):
        build_bundle(ROOT / "tasks/infer-wan2p2ti2v-5b", output_dir=tmp_path / "wan", hardware="H200")
    assert build_bundle(ROOT / "tasks/infer-wan2p2ti2v-5b", output_dir=tmp_path / "h20")["hardware"] == "H20"


def test_manifest_drift_from_task_yaml_is_rejected(tmp_path):
    task_dir = tmp_path / "infer-glm5p3-744b"
    shutil.copytree(ROOT / "tasks/infer-glm5p3-744b", task_dir)
    descriptor = load_yaml(task_dir / "task.yaml")["platforms"]["modal"]["data"]
    manifest = json.loads((task_dir / descriptor["manifest"]).read_text())
    manifest["files"][0]["bytes"] = int(manifest["files"][0]["bytes"]) + 1
    (task_dir / descriptor["manifest"]).write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="manifest SHA-256 differs from task.yaml"):
        build_bundle(task_dir, output_dir=tmp_path / "out")


def test_rebuild_only_overwrites_a_bundle_this_tool_built(tmp_path):
    task_dir = ROOT / "tasks/infer-glm5p3-744b"
    output = tmp_path / "out"
    output.mkdir()
    (output / "engine-checkout").write_text("unrelated operator data\n")

    with pytest.raises(FileExistsError, match="--force"):
        build_bundle(task_dir, output_dir=output)
    with pytest.raises(FileExistsError, match="not built by this tool"):
        build_bundle(task_dir, output_dir=output, force=True)
    assert (output / "engine-checkout").is_file()

    shutil.rmtree(output)
    first = build_bundle(task_dir, output_dir=output)
    assert build_bundle(task_dir, output_dir=output, force=True)["bundle_sha256"] == first["bundle_sha256"]


def test_baseline_unit_mismatch_is_rejected(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"performance_baseline": {"unit": "videos/hour", "output_throughput": 1.0}}))
    with pytest.raises(ValueError, match="differs from the task unit"):
        build_bundle(
            ROOT / "tasks/infer-glm5p3-744b", output_dir=tmp_path / "out", baseline_file=baseline
        )


def data_fixture(tmp_path: Path, contents: dict[str, bytes]) -> tuple[dict, Path]:
    """Build a synthetic frozen-data manifest and its source tree."""
    source = tmp_path / "frozen"
    manifest = {"files": []}
    for name, payload in contents.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        manifest["files"].append(
            {
                "path": name,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return manifest, source


def bundle_dir(tmp_path: Path, name: str) -> Path:
    """Stand in for the bundle directory that build_bundle has already created."""
    target = tmp_path / name
    target.mkdir()
    return target


def test_stage_data_pre_flights_paths_and_sizes(tmp_path):
    manifest, source = data_fixture(tmp_path, {"gate/questions.jsonl": b"{}\n", "audio/ref.wav": b"RIFF"})

    receipt = stage_data(manifest, source, bundle_dir(tmp_path, "copied"), copy=True)
    assert receipt == {"mode": "copied", "source": str(source), "files": 2, "bytes": 7}
    assert (tmp_path / "copied/data/gate/questions.jsonl").read_bytes() == b"{}\n"
    assert not (tmp_path / "copied/data").is_symlink()

    linked = stage_data(manifest, source, bundle_dir(tmp_path, "linked"), copy=False)
    assert linked["mode"] == "linked"
    assert (tmp_path / "linked/data").is_symlink()
    assert (tmp_path / "linked/data/audio/ref.wav").read_bytes() == b"RIFF"

    (source / "audio/ref.wav").write_bytes(b"RIFFRIFF")
    with pytest.raises(ValueError, match=r"size: audio/ref\.wav \(8 bytes, expected 4\)"):
        stage_data(manifest, source, bundle_dir(tmp_path, "resized"), copy=True)

    (source / "gate/questions.jsonl").unlink()
    with pytest.raises(ValueError, match=r"missing: gate/questions\.jsonl"):
        stage_data(manifest, source, bundle_dir(tmp_path, "missing"), copy=True)

    with pytest.raises(ValueError, match="no files"):
        stage_data({"files": []}, source, bundle_dir(tmp_path, "empty"), copy=True)


@pytest.mark.parametrize("unsafe", ["/etc/passwd", "../outside.jsonl", ""])
def test_stage_data_rejects_unsafe_manifest_paths(tmp_path, unsafe):
    manifest = {"files": [{"path": unsafe, "bytes": 1, "sha256": "0" * 64}]}
    with pytest.raises(ValueError, match="safe and relative"):
        stage_data(manifest, tmp_path, tmp_path / "out", copy=True)


def training_tasks() -> list[Path]:
    """Return every task directory whose contract is graded by TrainVerifier."""
    return [path.parent for path in sorted((ROOT / "tasks").glob("*/task.yaml"))
            if is_training_scoring(load_yaml(path).get("verifier", {}).get("scoring") or {})]


def test_build_bundle_rejects_every_training_task(tmp_path):
    """A training curve has no served endpoint, so a bundle would promise a run it cannot score."""
    tasks = training_tasks()
    assert tasks, "the repository must publish the training tasks this guard covers"
    for task_dir in tasks:
        output = tmp_path / task_dir.name
        with pytest.raises(ValueError, match="training task graded by TrainVerifier"):
            build_bundle(task_dir, output_dir=output)
        assert not output.exists(), "a rejected task must leave no partial bundle behind"


def test_cli_rejects_a_training_task_without_a_traceback(tmp_path, capsys):
    task_dir = training_tasks()[0]
    assert main([str(task_dir), "--output", str(tmp_path / "training")]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith(f"error: {task_dir.name}: ")
    assert "schemas/training_run.py" in captured.err
    assert "Traceback" not in captured.err and captured.out == ""


def test_cli_reports_contract_violations_without_a_traceback(tmp_path, capsys):
    code = main(
        [
            str(ROOT / "tasks/infer-qwen3p8-27b"),
            "--output",
            str(tmp_path / "mixed"),
            "--hardware",
            "H200",
        ]
    )
    assert code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error: infer-qwen3p8-27b:")
    assert "Traceback" not in captured.err and captured.out == ""

    assert main([str(ROOT / "tasks/infer-glm5p3-744b"), "--output", str(tmp_path / "glm")]) == 0
    assert json.loads(capsys.readouterr().out)["task_id"] == "infer-glm5p3-744b"
