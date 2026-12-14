"""Offline checks for the standalone verifier bundle builder: layout, identities, and guard rails.

The bundle is the only artifact an outside reproducer runs: it carries the evaluator sources, the
compiled scoring contract, the frozen manifests, and the denominator every speedup divides by, and
it is assembled by hand before anyone mounts it in a container. Nothing downstream re-derives what
went into it, so a defect this tool admits does not fail a run - it scores one, against the wrong
data or the wrong denominator, and reports a reward that looks exactly like a sound one.

The refusals below are therefore each driven by a case named for the defect it plants, asserted to
leave no bundle behind, and read back against the module so a reworded or newly added refusal
cannot ship undriven.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import stat

import pytest
import yaml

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
from tests.guide_tables import driven, named_cases, rejections, stem
from verify.resources import PAYLOADS, source_file

ROOT = Path(__file__).resolve().parents[1]
BUILDER = "scripts/release/build_standalone_bundle.py"
SUITE = "tests/test_standalone_bundle.py"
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
    with pytest.raises(
        ValueError, match="pass --baseline for the matching calibration or --no-sol"
    ) as raised:
        build_bundle(task_dir, output_dir=tmp_path / "mixed", hardware="H200")
    assert "SOL reference does not match the selected baseline" in str(raised.value)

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

    output = tmp_path / "out"
    with pytest.raises(ValueError, match="manifest SHA-256 differs from task.yaml"):
        build_bundle(task_dir, output_dir=output)
    assert not output.exists(), "drifted manifests must leave no partial bundle behind"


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


def test_stage_data_copies_or_links_the_frozen_tree_and_receipts_what_it_staged(tmp_path):
    manifest, source = data_fixture(tmp_path, {"gate/questions.jsonl": b"{}\n", "audio/ref.wav": b"RIFF"})

    receipt = stage_data(manifest, source, bundle_dir(tmp_path, "copied"), copy=True)
    assert receipt == {"mode": "copied", "source": str(source), "files": 2, "bytes": 7}
    assert (tmp_path / "copied/data/gate/questions.jsonl").read_bytes() == b"{}\n"
    assert not (tmp_path / "copied/data").is_symlink()

    linked = stage_data(manifest, source, bundle_dir(tmp_path, "linked"), copy=False)
    assert linked["mode"] == "linked"
    assert (tmp_path / "linked/data").is_symlink()
    assert (tmp_path / "linked/data/audio/ref.wav").read_bytes() == b"RIFF"


@pytest.mark.parametrize(
    ("files", "refusal"),
    [
        ([], "Evaluation data manifest has no files"),
        ({"gate/questions.jsonl": 3}, "Evaluation data manifest has no files"),
        (["gate/questions.jsonl"], "is not an object"),
        ([{"bytes": 3}], "needs both 'path' and 'bytes'"),
        ([{"path": "gate/questions.jsonl"}], "needs both 'path' and 'bytes'"),
        ([{"path": "gate/questions.jsonl", "bytes": "many"}], "declares a non-integer size"),
        ([{"path": "gate/questions.jsonl", "bytes": None}], "declares a non-integer size"),
        ([{"path": "gate/questions.jsonl", "bytes": -1}], "declares a negative size"),
        ([{"path": "/etc/passwd", "bytes": 3}], "Manifest entry path must be safe and relative"),
        ([{"path": "../outside.jsonl", "bytes": 3}], "Manifest entry path must be safe and relative"),
        ([{"path": "", "bytes": 3}], "Manifest entry path must be safe and relative"),
    ],
    ids=[
        "a_manifest_listing_no_files",
        "a_files_block_that_is_not_a_list",
        "an_entry_that_is_not_an_object",
        "an_entry_declaring_no_path",
        "an_entry_declaring_no_size",
        "a_size_recorded_as_text",
        "a_size_recorded_as_null",
        "a_size_recorded_as_negative",
        "an_entry_path_rooted_outside_the_data_tree",
        "an_entry_path_escaping_the_data_tree",
        "an_entry_path_naming_nothing",
    ],
)
def test_a_hand_edited_data_manifest_is_refused_entry_by_entry(tmp_path, files, refusal):
    """A manifest edited by hand must be reported by name, never as a bare KeyError or TypeError.

    The manifest is what `run_eval.py` later re-reads to check the staged bytes against, so an
    entry this pre-flight lets through is an entry nothing else in the bundle can hold the data to:
    an unreadable size reaches the run as a crash, and an entry path leaving the data tree reaches
    it as a file copied somewhere the manifest never claimed.
    """
    output = tmp_path / "out"
    with pytest.raises(ValueError, match=refusal):
        stage_data({"files": files}, tmp_path, output, copy=True)
    assert not output.exists()


@pytest.mark.parametrize(
    ("defect", "detail"),
    [
        ("absent", "missing: gate/questions.jsonl"),
        ("resized", "size: audio/ref.wav (8 bytes, expected 4)"),
    ],
    ids=[
        "a_file_the_manifest_lists_that_the_source_does_not_hold",
        "a_file_whose_size_drifted_from_the_manifest",
    ],
)
def test_staged_data_that_drifts_from_the_frozen_manifest_is_refused(tmp_path, defect, detail):
    """Staging reports the drift by file, because that is what tells an operator which copy is wrong.

    Only presence and size are read here; the digests are checked at run time. What a wrong copy
    would otherwise produce is not an error but a measurement over other inputs.
    """
    manifest, source = data_fixture(tmp_path, {"gate/questions.jsonl": b"{}\n", "audio/ref.wav": b"RIFF"})
    if defect == "absent":
        (source / "gate/questions.jsonl").unlink()
    else:
        (source / "audio/ref.wav").write_bytes(b"RIFFRIFF")

    output = tmp_path / "out"
    with pytest.raises(ValueError, match="does not match the frozen manifest") as raised:
        stage_data(manifest, source, output, copy=True)
    assert detail in str(raised.value)
    assert not output.exists()


def frozen_data_source(root: Path, task_dir: Path, *, size_delta: int = 0) -> tuple[Path, dict]:
    """Create a stand-in for a task's frozen evaluation data; staging only reads path and size."""
    descriptor = load_yaml(task_dir / "task.yaml")["platforms"]["modal"]["data"]
    manifest = json.loads((task_dir / str(descriptor["manifest"])).read_text())
    source = root / "frozen"
    for entry in manifest["files"]:
        path = source / str(entry["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(int(entry["bytes"]) + size_delta)
    return source, manifest


@pytest.mark.parametrize("copy_data", [False, True])
def test_a_data_source_is_staged_into_the_bundle_and_reported(tmp_path, copy_data):
    task_dir = ROOT / "tasks/infer-minimaxh3-64b"
    source, manifest = frozen_data_source(tmp_path, task_dir)
    expected_bytes = sum(int(entry["bytes"]) for entry in manifest["files"])

    receipt = build_bundle(
        task_dir, output_dir=tmp_path / "bundle", data_source=source, copy_data=copy_data
    )
    bundle = Path(receipt["output"])
    mode = "copied" if copy_data else "linked"
    assert receipt["data"] == {
        "mode": mode,
        "source": str(source),
        "files": len(manifest["files"]),
        "bytes": expected_bytes,
    }
    assert (bundle / "data").is_symlink() is not copy_data
    for entry in manifest["files"]:
        staged = bundle / "data" / str(entry["path"])
        assert staged.is_file() and staged.stat().st_size == int(entry["bytes"])

    # Evaluation data is staged, not fingerprinted: data-manifest.json already pins its digests.
    assert all(not entry["path"].startswith("data/") for entry in bundle_files(bundle))
    readme = (bundle / "README.md").read_text()
    assert f"Evaluation data is {mode} into `data/`" in readme
    assert f"({len(manifest['files'])} files, {expected_bytes} bytes)" in readme


def test_a_rejected_data_source_leaves_every_bundle_as_it_was(tmp_path):
    """--force deletes the previous bundle, so staged data must be pre-flighted before that."""
    task_dir = ROOT / "tasks/infer-minimaxh3-64b"
    output = tmp_path / "bundle"
    source, _ = frozen_data_source(tmp_path / "good", task_dir)
    first = build_bundle(task_dir, output_dir=output, data_source=source)

    drifted, _ = frozen_data_source(tmp_path / "drifted", task_dir, size_delta=1)
    with pytest.raises(ValueError, match="does not match the frozen manifest") as raised:
        build_bundle(task_dir, output_dir=output, data_source=drifted, force=True)
    assert "size:" in str(raised.value)
    manifest = json.loads((output / "bundle-manifest.json").read_text())
    assert manifest["bundle_sha256"] == first["bundle_sha256"]
    assert (output / "data").is_symlink()

    fresh = tmp_path / "fresh"
    with pytest.raises(ValueError, match="does not match the frozen manifest") as raised:
        build_bundle(task_dir, output_dir=fresh, data_source=tmp_path / "absent")
    assert "missing:" in str(raised.value)
    assert not fresh.exists()


def test_a_task_declaring_no_scoring_contract_cannot_be_bundled(tmp_path):
    """The compiled contract is what a bundle scores with, so a task without one must not ship."""
    task_dir = tmp_path / "infer-minimaxh3-64b"
    shutil.copytree(ROOT / "tasks/infer-minimaxh3-64b", task_dir)
    cfg = load_yaml(task_dir / "task.yaml")
    cfg["verifier"].pop("scoring")
    (task_dir / "task.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    output = tmp_path / "out"
    with pytest.raises(ValueError, match=": task.yaml declares no verifier scoring contract"):
        build_bundle(task_dir, output_dir=output)
    assert not output.exists()


def test_a_gpu_type_without_a_sol_hardware_key_is_rejected(tmp_path):
    """Bundles carry an SOL hardware key, so an unmapped accelerator must not produce one."""
    task_dir = tmp_path / "infer-minimaxh3-64b"
    shutil.copytree(ROOT / "tasks/infer-minimaxh3-64b", task_dir)
    yaml_path = task_dir / "task.yaml"
    yaml_path.write_text(yaml_path.read_text().replace("NVIDIA_H20", "NVIDIA_B200"))

    output = tmp_path / "out"
    with pytest.raises(ValueError, match=": unsupported GPU type 'NVIDIA_B200'"):
        build_bundle(task_dir, output_dir=output)
    assert not output.exists()


def test_a_missing_runtime_setup_script_is_rejected_before_the_bundle_is_created(tmp_path):
    task_dir = tmp_path / "infer-minimaxh3-64b"
    shutil.copytree(ROOT / "tasks/infer-minimaxh3-64b", task_dir)
    setup = str(load_yaml(task_dir / "task.yaml")["platforms"]["modal"]["setup"])
    (task_dir / setup).unlink()

    output = tmp_path / "out"
    with pytest.raises(
        ValueError, match=f"setup names {setup}, which this task directory does not contain"
    ):
        build_bundle(task_dir, output_dir=output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("payload", "refusal"),
    [
        (None, "baseline file does not exist"),
        ("{", "is not valid JSON"),
        ({}, "declares no performance_baseline object"),
        ([], "declares no performance_baseline object"),
        ({"performance_baseline": 3}, "declares no performance_baseline object"),
        (
            {"performance_baseline": {"output_throughput": 1.0}},
            "the performance_baseline declares no",
        ),
        (
            {"performance_baseline": {"unit": "videos/hour"}},
            "the performance_baseline declares no",
        ),
        (
            {"performance_baseline": {"unit": "videos/hour", "output_throughput": "fast"}},
            "declares a non-numeric output_throughput",
        ),
        (
            {"performance_baseline": {"unit": "videos/hour", "output_throughput": 0}},
            "declares a non-positive output_throughput",
        ),
        (
            {"performance_baseline": {"unit": "tokens/s", "output_throughput": 1.0}},
            "differs from the task unit",
        ),
    ],
    ids=[
        "a_baseline_file_that_was_never_written",
        "a_baseline_file_that_is_not_json",
        "a_calibration_carrying_no_baseline_block",
        "a_calibration_that_is_not_an_object",
        "a_baseline_block_that_is_not_an_object",
        "a_baseline_block_declaring_no_unit",
        "a_baseline_block_declaring_no_throughput",
        "a_throughput_recorded_as_text",
        "a_throughput_recorded_as_zero",
        "a_throughput_measured_in_another_unit",
    ],
)
def test_an_unusable_baseline_is_refused_before_the_bundle_is_created(tmp_path, payload, refusal):
    """The baseline is the denominator every speedup in the bundle divides by.

    None of these is visible in a score: a bundle built over an unusable or mismatched denominator
    still measures the submission and still reports a reward, so the refusal here is the only
    record that the number it would have divided by was not a calibration of this task.
    """
    baseline = tmp_path / "baseline.json"
    if isinstance(payload, str):
        baseline.write_text(payload)
    elif payload is not None:
        baseline.write_text(json.dumps(payload))

    output = tmp_path / "out"
    with pytest.raises(ValueError, match=refusal) as raised:
        build_bundle(ROOT / "tasks/infer-minimaxh3-64b", output_dir=output, baseline_file=baseline)
    assert str(raised.value).startswith("infer-minimaxh3-64b: ")
    assert not output.exists()


def test_bundle_manifest_skips_operator_symlinks(tmp_path):
    """The manifest fingerprints the bytes this tool wrote, so a symlink is listed by neither."""
    receipt = build_bundle(ROOT / "tasks/infer-minimaxh3-64b", output_dir=tmp_path / "bundle")
    bundle = Path(receipt["output"])
    (bundle / "engine-notes.md").symlink_to(bundle / "README.md")

    listed = {entry["path"] for entry in bundle_files(bundle)}
    assert "README.md" in listed and "engine-notes.md" not in listed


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


def test_cli_stages_data_and_reports_a_rejected_source_without_a_traceback(tmp_path, capsys):
    task_dir = ROOT / "tasks/infer-minimaxh3-64b"
    source, _ = frozen_data_source(tmp_path, task_dir)
    arguments = [str(task_dir), "--output", str(tmp_path / "ok"), "--data-source", str(source)]
    assert main([*arguments, "--copy-data"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["mode"] == "copied"

    output = tmp_path / "rejected"
    code = main([str(task_dir), "--output", str(output), "--data-source", str(tmp_path / "absent")])
    assert code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error: Staged evaluation data in")
    assert "Traceback" not in captured.err and captured.out == ""
    assert not output.exists()


def test_cli_requires_a_task_directory_that_holds_a_contract(tmp_path, capsys):
    with pytest.raises(SystemExit) as raised:
        main([str(tmp_path), "--output", str(tmp_path / "out")])
    assert raised.value.code == 2
    assert "does not contain task.yaml" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_every_refusal_of_the_bundle_builder_is_driven_by_a_named_case():
    """A refusal no case names cannot be cited, so a reworded or newly added one cannot ship undriven.

    The builder is run by hand, once, by whoever publishes the bundle an outside reproducer scores
    against, and nothing downstream re-derives what went into it. The sentence a refusal leads with
    is therefore the whole of what its operator is given, and reading the module back is what holds
    the cases above to it: a branch added here, or a message reworded so its distinguishing clause
    moves behind an interpolated value, is reported rather than quietly left to no case at all.
    """
    found = driven(rejections(BUILDER), named_cases(SUITE))
    assert found.read, f"{BUILDER} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}
