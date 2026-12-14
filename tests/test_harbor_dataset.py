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
from harbor.models.task.config import PackageInfo, TaskConfig
from pydantic import ValidationError
from schemas.build import _materialize, load_yaml
from schemas.modal_recipe import DEFAULT_DATA_MOUNT, input_mounts
from schemas.sol_presets import sol_reference
from scripts.release import build_harbor_dataset
from scripts.release.build_harbor_dataset import (
    CANARY,
    DEFAULT_TASKS,
    HARDWARE,
    LITE_RELEASE,
    _agent_dockerfile,
    _verifier_dockerfile,
    _write_task_toml,
    build_dataset,
    build_task_package,
    check_hub_support,
    dataset_readme,
    main,
    package_name,
    prebuilt_bases,
    prebuilt_images,
    release_name,
    release_version,
    stage_task_data,
    task_release_summary,
)
from scripts.release.build_standalone_bundle import REWARDKIT_REQUIREMENT, build_bundle
from tests.guide_tables import driven, named_cases, rejections, stem
from verify.resources import PAYLOADS

ROOT = Path(__file__).resolve().parents[1]
PACKAGER = "scripts/release/build_harbor_dataset.py"
SUITE = "tests/test_harbor_dataset.py"
ORG, DATASET, PREFIX = "demo-org", "demo-lite", "demo-"
LITE_TASK = "infer-llada2p1mini-16b"
# The task a whole-dataset build names first, so a case rejecting an operator flag can spell the
# package name that build composes before anything is written.
FIRST_TASK = DEFAULT_TASKS[0]
PREBUILT_BASE = f"ghcr.io/gensi-thuair/rsibench-infra-{LITE_TASK}:v1.0.0"
# The rule a published name is held to, spelled as the packager renders it, so a case asserting a
# rejected name asserts the whole sentence an operator reads rather than the flag in front of it.
NAME_RULE = (
    " must be a Harbor 'org/name' reference of alphanumeric characters, hyphens, "
    "underscores, and dots, and may neither start with a dot nor contain '..': "
)
PACKAGE_RULE = "package name (--org with --prefix)" + NAME_RULE
DATASET_RULE = "dataset name (--org with --dataset)" + NAME_RULE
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
    with pytest.raises(
        ValueError, match=re.escape("infer-pi0p5libero-3p3b: not part of the Lite dataset release")
    ):
        task_release_summary("infer-pi0p5libero-3p3b")


@pytest.mark.parametrize(
    ("task_id", "refusal"),
    [
        (
            "infer-glm5p3-744b",
            "infer-glm5p3-744b: Harbor Hub packaging covers single-GPU single-node tasks only "
            "(task declares 2 node(s) x 8 GPU(s))",
        ),
        (
            "infer-inkling-975b",
            "infer-inkling-975b: Harbor Hub packaging covers single-GPU single-node tasks only "
            "(task declares 1 node(s) x 8 GPU(s))",
        ),
        (
            "infer-qwen3ttsbase-1p7b",
            "infer-qwen3ttsbase-1p7b: Harbor Hub packaging cannot carry extra model mounts",
        ),
    ],
    ids=[
        "a_task_served_across_two_nodes",
        "a_task_served_on_eight_gpus_of_one_node",
        "a_task_mounting_a_second_model",
    ],
)
def test_hub_support_rejects_contracts_the_package_cannot_represent(task_id, refusal):
    """The package pins one H200 and one model manifest, so a contract it cannot represent faithfully
    must be named with the shape it declares rather than published under a contract it cannot run."""
    cfg = load_yaml(ROOT / "tasks" / task_id / "task.yaml")
    with pytest.raises(ValueError, match=re.escape(refusal)):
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


def frozen_data(tmp_path: Path) -> tuple[dict, Path]:
    """Write one small frozen evaluation tree and the manifest pinning every byte of it."""
    payloads = {"gate/questions.jsonl": b"{}\n", "trace.jsonl": b"abc"}
    source = tmp_path / "frozen"
    manifest: dict = {"files": []}
    for name, data in payloads.items():
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        manifest["files"].append(
            {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        )
    return manifest, source


def test_stage_task_data_copies_every_file_its_manifest_pins(tmp_path):
    manifest, source = frozen_data(tmp_path)
    staged = tmp_path / "staged"
    staged.mkdir()

    assert stage_task_data(manifest, source, staged) == {"files": 2, "bytes": 6}
    assert (staged / "gate/questions.jsonl").read_bytes() == b"{}\n"
    assert (staged / "trace.jsonl").read_bytes() == b"abc"


@pytest.mark.parametrize(
    ("defect", "error", "refusal"),
    [
        ("rewritten", ValueError, "staged data file failed SHA-256 check: "),
        ("resized", ValueError, "staged data file failed SHA-256 check: "),
        ("absent", FileNotFoundError, "missing staged data file "),
    ],
    ids=[
        "a_staged_file_whose_bytes_drifted_from_the_manifest",
        "a_staged_file_whose_size_drifted_from_the_manifest",
        "a_staged_file_the_frozen_tree_no_longer_carries",
    ],
)
def test_staged_data_that_drifts_from_the_frozen_manifest_is_refused(tmp_path, defect, error, refusal):
    """A published package is immutable and its own verifier re-reads this manifest, so data that
    drifted from it must stop the release here rather than ship as a package nothing can score."""
    manifest, source = frozen_data(tmp_path)
    drifted = source / "trace.jsonl"
    if defect == "rewritten":
        drifted.write_bytes(b"xyz")
    elif defect == "resized":
        drifted.write_bytes(b"abcd")
    else:
        drifted.unlink()

    with pytest.raises(error, match=re.escape(refusal)) as refused:
        stage_task_data(manifest, source, tmp_path / defect)
    assert str(refused.value) == f"{refusal}{drifted}"


@pytest.mark.parametrize(
    "manifest",
    [{"files": []}, {"files": {}}, {"files": "gate/questions.jsonl"}, {"files": None}, {}],
    ids=[
        "a_manifest_listing_no_file_at_all",
        "a_file_list_written_as_a_mapping",
        "a_file_list_written_as_one_path",
        "a_file_list_written_as_null",
        "a_manifest_declaring_no_file_list",
    ],
)
def test_a_data_manifest_with_nothing_to_stage_is_refused(tmp_path, manifest):
    """An empty or mis-shaped list would stage no data and receipt zero files as a complete package."""
    staged = tmp_path / "staged"
    with pytest.raises(ValueError, match=re.escape("evaluation data manifest has no files")):
        stage_task_data(manifest, tmp_path, staged)
    assert not staged.exists()


@pytest.mark.parametrize(
    "unsafe",
    ["/etc/passwd", "../outside.jsonl", "gate/../../outside.jsonl", ""],
    ids=[
        "an_entry_path_rooted_outside_the_package",
        "an_entry_path_escaping_the_package",
        "an_entry_path_escaping_the_package_through_a_subdirectory",
        "an_entry_path_naming_nothing",
    ],
)
def test_stage_task_data_rejects_paths_that_escape_the_package(tmp_path, unsafe):
    staged = tmp_path / "out"
    with pytest.raises(ValueError, match=re.escape(f"data manifest path must be safe and relative: {unsafe!r}")):
        stage_task_data({"files": [{"path": unsafe, "bytes": 1, "sha256": "0" * 64}]}, tmp_path, staged)
    assert not staged.exists()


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


def test_prebuilt_bases_accepts_every_published_manifest_shape():
    digest = f"ghcr.io/gensi-thuair/rsibench-infra-{LITE_TASK}@sha256:{'a' * 64}"
    assert prebuilt_bases({}) == {}
    assert prebuilt_bases({LITE_TASK: PREBUILT_BASE}) == {LITE_TASK: PREBUILT_BASE}
    assert prebuilt_bases({"images": {LITE_TASK: PREBUILT_BASE}}) == {LITE_TASK: PREBUILT_BASE}
    assert prebuilt_bases({"images": {LITE_TASK: {"image_digest": digest, "pushed": "release"}}}) == {
        LITE_TASK: digest
    }


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({f"{LITE_TASK}-typo": PREBUILT_BASE},
         f"prebuilt images name tasks outside this dataset: {LITE_TASK}-typo"),
        ({"images": {"infer-absent-task": PREBUILT_BASE}},
         "prebuilt images name tasks outside this dataset: infer-absent-task"),
        ({LITE_TASK: {"tag": "v1.0.0"}}, f"{LITE_TASK}: prebuilt image entry declares no image_digest"),
        ({LITE_TASK: {"image_digest": None}}, f"{LITE_TASK} prebuilt base must be a registry reference"),
        ({LITE_TASK: ""}, f"{LITE_TASK} prebuilt base must be a registry reference"),
        ({LITE_TASK: 7}, f"{LITE_TASK} prebuilt base must be a registry reference"),
        ({LITE_TASK: "ghcr.io/base:v1 --extra-arg"},
         f"{LITE_TASK} prebuilt base must be a registry reference"),
        ({LITE_TASK: "ghcr.io/base:v1\nRUN touch /tmp/extra-directive"},
         f"{LITE_TASK} prebuilt base must be a registry reference"),
        ({LITE_TASK: "$RSIBENCH_BASE_IMAGE"},
         f"{LITE_TASK} prebuilt base must be a registry reference"),
        ([PREBUILT_BASE], "prebuilt images must be a JSON object, got list"),
        ({"images": [PREBUILT_BASE]}, "prebuilt images.images must be a JSON object, got list"),
    ],
    ids=[
        "a_task_id_the_release_does_not_publish",
        "a_reported_image_for_a_task_outside_the_release",
        "an_entry_mapping_declaring_no_image_digest",
        "an_entry_whose_image_digest_is_null",
        "an_entry_naming_no_image_at_all",
        "an_entry_written_as_a_number",
        "a_reference_carrying_an_extra_build_argument",
        "a_reference_carrying_a_second_dockerfile_directive",
        "a_reference_left_as_a_shell_variable",
        "a_manifest_written_as_a_list_of_references",
        "a_reported_image_map_written_as_a_list",
    ],
)
def test_prebuilt_bases_names_every_entry_it_cannot_publish(raw, message):
    """An ignored entry would publish a source build under a digest promised as prebuilt."""
    with pytest.raises(ValueError, match=re.escape(message)):
        prebuilt_bases(raw)


def test_prebuilt_images_resolves_the_manifest_a_publishing_run_writes(tmp_path):
    images = tmp_path / "prebuilt.json"
    images.write_text(json.dumps({"images": {LITE_TASK: {"image_digest": PREBUILT_BASE}}}))

    assert prebuilt_images(images) == {LITE_TASK: PREBUILT_BASE}


@pytest.mark.parametrize(
    "payload",
    [b"{not json", b'{"images": {"task\xff": 1}}', b""],
    ids=[
        "a_manifest_that_is_not_json",
        "a_manifest_that_is_not_utf_8",
        "a_manifest_file_holding_nothing",
    ],
)
def test_an_unreadable_prebuilt_manifest_names_the_file_it_came_from(tmp_path, payload):
    """A publishing run may pass a manifest per build, and the decode error alone reports a byte offset
    in a file it does not identify, so the refusal names the file an operator has to repair."""
    images = tmp_path / "prebuilt.json"
    images.write_bytes(payload)

    with pytest.raises(ValueError, match=re.escape(f"{images}: not a valid JSON document (")):
        prebuilt_images(images)


@pytest.mark.parametrize("render", [_agent_dockerfile, _verifier_dockerfile])
def test_a_base_reference_reaches_the_from_line_only_intact(render):
    assert render("task-image:v1", "/opt/engine", False, prebuilt_base=PREBUILT_BASE).startswith(
        f"FROM {PREBUILT_BASE}\nUSER root\n"
    )
    with pytest.raises(ValueError, match="prebuilt base image must be a registry reference"):
        render("task-image:v1", "/opt/engine", False, prebuilt_base="ghcr.io/base:v1\nUSER agent")


def test_release_names_resolve_the_published_dataset_and_its_packages():
    assert release_name("dataset name", "rsibench-infra/rsibench-infra-lite") == (
        "rsibench-infra/rsibench-infra-lite"
    )
    for task_id in DEFAULT_TASKS:
        published = f"rsibench-infra/lite-{task_id}"
        assert package_name(org="rsibench-infra", prefix="lite-", task_id=task_id) == published
        # The published names are also what the release guide documents as the Harbor packages.
        assert f"`{published}`" in (ROOT / "datasets/rsibench-open-lite/README.md").read_text()
    assert release_version("1.1.0") == "1.1.0"


@pytest.mark.parametrize(
    ("org", "prefix"),
    [
        (ORG, "../escaped-"),
        (ORG, "lite/sub-"),
        (ORG, "demo -"),
        (ORG, ".hidden-"),
        (ORG, "demo..-"),
        ("", PREFIX),
        ("../escaped", PREFIX),
        ("demo org", PREFIX),
        (".demo", PREFIX),
    ],
    ids=[
        "a_prefix_escaping_the_output_directory",
        "a_prefix_nesting_the_package_in_a_subdirectory",
        "a_prefix_carrying_whitespace",
        "a_prefix_hiding_the_package_directory",
        "a_prefix_carrying_a_parent_reference",
        "an_organization_naming_nothing",
        "an_organization_escaping_the_output_directory",
        "an_organization_carrying_whitespace",
        "an_organization_hiding_the_package_directory",
    ],
)
def test_a_package_name_harbor_could_not_publish_is_rejected(org, prefix):
    published = f"{org}/{prefix}{LITE_TASK}"
    with pytest.raises(ValueError, match=re.escape(PACKAGE_RULE + repr(published))):
        package_name(org=org, prefix=prefix, task_id=LITE_TASK)


@pytest.mark.parametrize(
    "name",
    [
        f"{ORG}/{PREFIX}{LITE_TASK}",
        "rsibench-infra/rsibench-infra-lite",
        "a/b",
        f"{ORG}/../escaped-{LITE_TASK}",
        f"{ORG}/lite/sub-{LITE_TASK}",
        f"{ORG}/demo -{LITE_TASK}",
        f"{ORG}/.hidden-{LITE_TASK}",
        f"{ORG}/demo..-{LITE_TASK}",
        f"/{PREFIX}{LITE_TASK}",
        f"demo org/{PREFIX}{LITE_TASK}",
        f".demo/{PREFIX}{LITE_TASK}",
        f"{ORG}/{PREFIX}{LITE_TASK}\nname = 'other/package'",
        ORG,
        "",
    ],
)
def test_an_early_name_rejection_matches_what_the_task_toml_validator_would_refuse(name):
    """The pre-flight must not drift from the rule Harbor applies when task.toml is written."""
    try:
        release_name("package name", name)
    except ValueError:
        rejected_early = True
    else:
        rejected_early = False
    try:
        PackageInfo(name=name)
    except ValidationError:
        rejected_by_harbor = True
    else:
        rejected_by_harbor = False
    assert rejected_early == rejected_by_harbor


def test_an_escaping_prefix_is_rejected_before_any_package_directory_exists(tmp_path, monkeypatch):
    """`dest_dir / f"{prefix}{task_id}"` left a staged package outside --output on a bad prefix."""
    data_root, _ = stage_placeholder_data(LITE_TASK, tmp_path, monkeypatch)
    dest = tmp_path / "out"
    escaping = f"{ORG}/../escaped-{LITE_TASK}"

    with pytest.raises(ValueError, match=re.escape(PACKAGE_RULE + repr(escaping))):
        build_task_package(
            LITE_TASK,
            data_root=data_root,
            dest_dir=dest,
            org=ORG,
            dataset=DATASET,
            prefix="../escaped-",
        )

    assert not dest.exists(), "a rejected name must leave no package directory behind"
    assert [path.name for path in tmp_path.iterdir()] == ["data-root"], (
        "a rejected name must write nothing beside --output either"
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"prefix": "../escaped-"}, PACKAGE_RULE + f"'{ORG}/../escaped-{FIRST_TASK}'"),
        ({"prefix": "demo lite-"}, PACKAGE_RULE + f"'{ORG}/demo lite-{FIRST_TASK}'"),
        ({"dataset": "demo/lite"}, DATASET_RULE + f"'{ORG}/demo/lite'"),
        ({"dataset": ""}, DATASET_RULE + f"'{ORG}/'"),
        ({"org": "demo org"}, DATASET_RULE + f"'demo org/{DATASET}'"),
        ({"version": ""}, "dataset version (--version) must be a nonempty string"),
    ],
    ids=[
        "a_prefix_escaping_the_output_directory",
        "a_prefix_carrying_whitespace",
        "a_dataset_nesting_the_published_name",
        "a_dataset_naming_nothing",
        "an_organization_carrying_whitespace",
        "a_version_naming_nothing",
    ],
)
def test_a_release_name_is_rejected_before_the_dataset_directory_exists(tmp_path, overrides, message):
    """Both names were validated by the models that write them, after the packages were staged."""
    output = tmp_path / "dataset"
    arguments = dict(
        data_root=tmp_path / "data-root",
        output_dir=output,
        org=ORG,
        dataset=DATASET,
        prefix=PREFIX,
        version="9.9.9",
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        build_dataset(**{**arguments, **overrides})
    assert not output.exists()


def test_cli_builds_one_dataset_directory_from_the_validated_bases(tmp_path, monkeypatch, capsys):
    # One published task keeps the staged data small; the route is the same for the full selection.
    monkeypatch.setattr(build_harbor_dataset, "DEFAULT_TASKS", (LITE_TASK,))
    data_root, _ = stage_placeholder_data(LITE_TASK, tmp_path, monkeypatch)
    images = tmp_path / "prebuilt.json"
    images.write_text(json.dumps({"images": {LITE_TASK: {"image_digest": PREBUILT_BASE}}}))
    output = tmp_path / "dataset"

    assert main(
        [
            "--data-root", str(data_root),
            "--output", str(output),
            "--org", ORG,
            "--dataset", DATASET,
            "--prefix", PREFIX,
            "--version", "9.9.9",
            "--prebuilt-images-json", str(images),
        ]
    ) == 0

    payload = tomllib.loads((output / "dataset.toml").read_text())
    assert payload["dataset"]["name"] == f"{ORG}/{DATASET}"
    assert payload["dataset"]["version"] == "9.9.9"
    assert [ref["name"] for ref in payload["tasks"]] == [f"{ORG}/{PREFIX}{LITE_TASK}"]
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", payload["tasks"][0]["digest"])

    readme = (output / "README.md").read_text()
    assert CANARY in readme and f"harbor run -d {ORG}/{DATASET}" in readme
    package = output / f"{PREFIX}{LITE_TASK}"
    for name in ("environment/Dockerfile", "tests/Dockerfile"):
        assert (package / name).read_text().startswith(f"FROM {PREBUILT_BASE}\nUSER root\n")
    assert f"{ORG}/{DATASET} (1 tasks)" in capsys.readouterr().out


def test_cli_rejects_a_prebuilt_manifest_before_writing_a_package(tmp_path, capsys):
    output = tmp_path / "dataset"
    images = tmp_path / "prebuilt.json"
    images.write_text(json.dumps({"infer-absent-task": PREBUILT_BASE}))
    argv = ["--data-root", str(tmp_path / "data-root"), "--output", str(output)]

    assert main([*argv, "--prebuilt-images-json", str(images)]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error: prebuilt images name tasks outside this dataset")
    assert "Traceback" not in captured.err and captured.out == ""
    assert not output.exists(), "a rejected manifest must leave no dataset directory behind"

    for payload in (b"{not json", b'{"images": {"task\xff": 1}}'):
        images.write_bytes(payload)
        assert main([*argv, "--prebuilt-images-json", str(images)]) == 2
        captured = capsys.readouterr()
        assert captured.err.startswith(f"error: {images}: not a valid JSON document")
        assert "Traceback" not in captured.err

    absent = tmp_path / "absent.json"
    assert main([*argv, "--prebuilt-images-json", str(absent)]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error: ") and str(absent) in captured.err
    assert not output.exists()


def test_cli_rejects_an_escaping_prefix_before_it_writes_anything(tmp_path, capsys):
    output = tmp_path / "nested" / "dataset"
    argv = ["--data-root", str(tmp_path / "data-root"), "--output", str(output)]

    assert main([*argv, "--prefix", "../escaped-"]) == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("error: package name (--org with --prefix) must be")
    assert "Traceback" not in captured.err and captured.out == ""
    assert not output.parent.exists(), "a rejected prefix must leave no dataset directory behind"
    assert list(tmp_path.iterdir()) == [], "and nothing outside --output either"

    assert main([*argv, "--dataset", "demo/lite"]) == 2
    assert capsys.readouterr().err.startswith("error: dataset name (--org with --dataset) must be")
    assert list(tmp_path.iterdir()) == []

    assert main([*argv, "--version", ""]) == 2
    assert capsys.readouterr().err.startswith("error: dataset version (--version) must be")
    assert list(tmp_path.iterdir()) == []


def test_a_missing_staged_data_file_names_the_task_it_came_from(tmp_path, monkeypatch):
    """A whole-dataset build stages five trees, so the failure names which task it came from; the file
    is missing only once the package directory exists, so the package is left incomplete, never whole."""
    data_root, manifest = stage_placeholder_data(LITE_TASK, tmp_path, monkeypatch)
    absent = data_root / LITE_TASK / manifest["files"][0]["path"]
    absent.unlink()
    dest = tmp_path / "out"

    with pytest.raises(
        FileNotFoundError, match=re.escape(f"{LITE_TASK}: missing staged data file {absent}")
    ):
        build_task_package(
            LITE_TASK, data_root=data_root, dest_dir=dest, org=ORG, dataset=DATASET, prefix=PREFIX
        )

    assert not (dest / f"{PREFIX}{LITE_TASK}" / "task.toml").exists()


@pytest.mark.parametrize(
    ("group", "refusal"),
    [
        ("model", f"{LITE_TASK}: model manifest SHA mismatch"),
        ("data", f"{LITE_TASK}: data manifest SHA mismatch"),
    ],
    ids=[
        "a_model_manifest_that_no_longer_matches_its_pinned_digest",
        "a_data_manifest_that_no_longer_matches_its_pinned_digest",
    ],
)
def test_a_manifest_digest_mismatch_stops_the_release_before_a_package_exists(
    tmp_path, monkeypatch, group, refusal
):
    """A package carries its manifests verbatim, so an unpinned manifest must never reach one."""
    data_root, _ = stage_placeholder_data(LITE_TASK, tmp_path, monkeypatch)
    cfg = load_yaml(ROOT / "tasks" / LITE_TASK / "task.yaml")
    cfg["platforms"]["modal"][group]["manifest_sha256"] = "0" * 64
    monkeypatch.setattr(build_harbor_dataset, "load_yaml", lambda path: cfg)
    dest = tmp_path / "out"

    with pytest.raises(ValueError, match=re.escape(refusal)):
        build_task_package(
            LITE_TASK, data_root=data_root, dest_dir=dest, org=ORG, dataset=DATASET, prefix=PREFIX
        )
    assert not dest.exists(), "a rejected task must leave no half-written package behind"


def test_rebuilding_a_package_in_place_replaces_the_one_it_found(tmp_path, monkeypatch):
    """Recalibrating a task only requires rebuilding, so a stale file must not survive into the digest."""
    data_root, _ = stage_placeholder_data(LITE_TASK, tmp_path, monkeypatch)
    build = dict(data_root=data_root, dest_dir=tmp_path / "out", org=ORG, dataset=DATASET, prefix=PREFIX)
    first = build_task_package(LITE_TASK, **build)
    package = tmp_path / "out" / f"{PREFIX}{LITE_TASK}"
    stale = (package / "tests/stale_helper.py", package / "environment/stale_asset.json")
    for path in stale:
        path.write_text("left over from an earlier build")

    rebuilt = build_task_package(LITE_TASK, **build)

    assert rebuilt["digest"] == first["digest"]
    assert not [path for path in stale if path.exists()]
    assert (package / "task.toml").is_file()


def test_rebundling_the_grm_rubric_replaces_the_tree_it_found(tmp_path):
    """The rubric is bundled by copy, so a re-bundle must drop a rubric deleted upstream.

    The packager always re-bundles into a freshly created package directory; the helper is exercised
    directly so its own contract stays pinned if a caller ever reuses a populated tests directory.
    """
    tests_dir = tmp_path / "tests"
    build_harbor_dataset._copy_grm_bundle(tests_dir)
    rubric = tests_dir / "verify/grading/grm_rubric"
    bundled = sorted(path.name for path in rubric.iterdir())
    (rubric / "withdrawn_rubric.md").write_text("a rubric removed upstream")

    build_harbor_dataset._copy_grm_bundle(tests_dir)

    assert sorted(path.name for path in rubric.iterdir()) == bundled
    assert (tests_dir / "verify/grading/grm.py").is_file()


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


def test_every_refusal_of_the_dataset_packager_is_driven_by_a_named_case():
    """Every published package is immutable once the dataset manifest names its digest, so each refusal
    the packager spells must be driven here by a case whose name states the evidence it plants."""
    found = driven(rejections(PACKAGER), named_cases(SUITE))

    assert found.read, f"{PACKAGER} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}
