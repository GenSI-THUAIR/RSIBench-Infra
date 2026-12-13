"""Hold the task compiler to task.yaml: strict loading, TOML emission, and what --check gates.

`python -m schemas.build` is the only writer of `task.toml`, `tests/verifier-config.json`, and
`instruction.md`, and `--check` is the gate the contributor checklist and CI run before anything
else. These checks drive the compiler directly on synthetic task directories and on copies of the
published `task.yaml` files, so nothing here touches a tracked task, a cloud account, or a GPU.

Example: python -m pytest tests/test_schemas_build.py -q
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest
import yaml

from schemas import build
from schemas.build import (
    StrictYamlError,
    _diff_paths,
    _materialize,
    _oci_collect_command,
    _toml_value,
    build_task,
    clean_task,
    emit_task_toml,
    emit_verifier_config,
    load_yaml,
    main,
)

ROOT = Path(__file__).resolve().parents[1]
LITE_TASK = ROOT / "tasks/infer-qwen3p8-27b"
TRAINING_TASK = ROOT / "tasks/train-mimo-7b-sft-fp8"
COLLECTOR = ROOT / "verify/delivery/collect_oci_layer.py"
GENERATED = ("task.toml", "tests/verifier-config.json", "instruction.md")


def yaml_task(directory: Path, text: str) -> Path:
    """Write a raw task.yaml so the strict loader sees the exact source text."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "task.yaml").write_text(text)
    return directory


def load_text(text: str, tmp_path: Path) -> dict:
    return load_yaml(yaml_task(tmp_path / "strict", text) / "task.yaml")


def minimal_config(**overrides) -> dict:
    """The smallest configuration `emit_task_toml` accepts: no verifier, no instruction."""
    config = {
        "schema_version": 1,
        "task": {"name": "synthetic", "timeout_sec": 600},
        "environment": {
            "import_path": "harbor_envs.modal:ModalEnvironment",
            "workdir": "/workspace",
            "gpus": 1,
            "gpu_types": ["NVIDIA_H20"],
        },
    }
    config.update(copy.deepcopy(overrides))
    return config


def scoring_config(**overrides) -> dict:
    """A configuration whose verifier contract carries a gate and a baseline denominator."""
    scoring = {
        "verifier": "verify.inference.infer_verifier:InferVerifier",
        "service_label": "synthetic-serve",
        "engine_repo": "/workspace/sglang",
        "python": "/usr/bin/python3",
        "model_path": "/mnt/rsibench/model",
        "served_model_name": "synthetic",
        "layer_artifact": "submit_oci.tar.gz",
        "gate": {
            "kind": "gsm8k-openai-chat",
            "center": 0.9,
            "tolerance": 0.05,
            "stop_tokens": [],
        },
        "performance_baseline": {
            "output_throughput": 100.0,
            "unit": "tokens/s",
            "higher_is_better": True,
        },
    }
    scoring.update(copy.deepcopy(overrides.pop("scoring", {})))
    config = minimal_config(**overrides)
    config["verifier"] = {"import_path": "verify.inference:Verifier", "timeout_sec": 3600,
                          "scoring": scoring}
    return config


def write_config(directory: Path, config: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "task.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return directory


def copy_task(source: Path, directory: Path) -> Path:
    """Copy only task.yaml: compilation reads the contract and nothing else from a task."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "task.yaml").write_bytes((source / "task.yaml").read_bytes())
    return directory


# ---------------------------------------------------------------------------
# Strict YAML loading
# ---------------------------------------------------------------------------


def test_only_true_and_false_are_read_as_booleans(tmp_path):
    data = load_text(
        "enabled: true\n"
        "disabled: false\n"
        "answer: yes\n"
        "refusal: no\n"
        "switch: on\n"
        "released: 2026-01-02\n",
        tmp_path,
    )
    assert data == {
        "enabled": True,
        "disabled": False,
        "answer": "yes",
        "refusal": "no",
        "switch": "on",
        "released": "2026-01-02",
    }


def test_an_anchor_is_rejected_with_its_line(tmp_path):
    with pytest.raises(StrictYamlError) as error:
        load_text("first: &shared\n  gpus: 1\n", tmp_path)
    assert "anchor '&shared'" in str(error.value)
    assert "line 1" in str(error.value)


def test_an_alias_is_rejected_with_its_line(tmp_path):
    with pytest.raises(StrictYamlError) as error:
        load_text("environment:\n  gpus: 1\nverifier: *environment\n", tmp_path)
    assert "alias '*environment'" in str(error.value)
    assert "line 3" in str(error.value)


def test_a_merge_key_is_rejected(tmp_path):
    with pytest.raises(StrictYamlError) as error:
        load_text("base:\n  gpus: 1\nverifier:\n  <<: {gpus: 2}\n", tmp_path)
    assert "merge key '<<'" in str(error.value)


def test_a_duplicate_key_is_rejected(tmp_path):
    with pytest.raises(StrictYamlError) as error:
        load_text("task:\n  name: a\n  name: b\n", tmp_path)
    assert "Duplicate key 'name'" in str(error.value)
    assert "line 3" in str(error.value)


def test_a_non_string_key_is_rejected(tmp_path):
    with pytest.raises(StrictYamlError) as error:
        load_text("task:\n  1: one\n", tmp_path)
    assert "Non-string mapping key 1" in str(error.value)


@pytest.mark.parametrize("text", ["- one\n- two\n", "just a string\n", "7\n"])
def test_a_document_that_is_not_a_mapping_is_rejected(tmp_path, text):
    with pytest.raises(StrictYamlError, match="top level must be a mapping"):
        load_text(text, tmp_path)


def test_unparsable_yaml_is_reported_as_a_strict_error(tmp_path):
    with pytest.raises(StrictYamlError, match="invalid YAML"):
        load_text("task: [unterminated\n", tmp_path)


@pytest.mark.parametrize("text, detail", [
    ("task:\n  name: demo\n   extra: 1\n", "mapping values are not allowed here (line 3, column 9)"),
    ("task: [unterminated\n",
     "expected ',' or ']', but got '<stream end>' (line 2, column 1), "
     "while parsing a flow sequence from line 1"),
])
def test_a_parser_error_names_its_position_on_one_line(tmp_path, text, detail):
    """A rejection stays one line, so a per-line problem report can carry it unchanged."""
    with pytest.raises(StrictYamlError) as error:
        load_text(text, tmp_path)
    message = str(error.value)
    assert message.endswith(f": invalid YAML: {detail}")
    assert "\n" not in message


def test_a_parser_error_without_a_mark_is_folded_onto_one_line():
    """A YAMLError the parser raises without a position is folded rather than left wrapped."""
    assert build.yaml_error_detail(yaml.YAMLError("could not determine\na constructor")) == (
        "could not determine a constructor")


def test_a_character_yaml_refuses_to_read_is_reported_with_its_offset(tmp_path):
    """The reader rejects before any mark exists, which is the unmarked branch in production use.

    A control character is valid UTF-8, so a file carrying one decodes and reaches the parser. The
    reader names a byte offset rather than a line, and names the stream rather than the file because
    the text was handed over already read; the report prefixes the path itself.
    """
    with pytest.raises(StrictYamlError) as error:
        load_text("task: \x01\n", tmp_path)
    assert str(error.value).endswith(
        ': invalid YAML: unacceptable character #x0001: special characters are not allowed in '
        '"<unicode string>", position 6')


def test_loading_text_names_the_source_it_was_handed(tmp_path):
    """The health check parses bytes it already read, so the label replaces the path in rejections."""
    directory = yaml_task(tmp_path / "labelled", "- one\n- two\n")
    text = (directory / "task.yaml").read_text()
    with pytest.raises(StrictYamlError) as by_path:
        load_yaml(directory / "task.yaml")
    with pytest.raises(StrictYamlError) as by_text:
        build.load_yaml_text(text, "tasks/demo/task.yaml")
    assert str(by_path.value) == f"{directory / 'task.yaml'}: top level must be a mapping, got list."
    assert str(by_text.value) == "tasks/demo/task.yaml: top level must be a mapping, got list."
    # A rejection the strict loader raises while composing carries its own line instead of a label,
    # which is why the health check prefixes the file itself rather than relying on this one.
    with pytest.raises(StrictYamlError, match=r"^Duplicate key 'name' \(line 3\)\.$"):
        build.load_yaml_text("task:\n  name: a\n  name: b\n", "tasks/demo/task.yaml")
    assert build.load_yaml_text("task:\n  name: a\n", "tasks/demo/task.yaml") == (
        load_yaml(yaml_task(tmp_path / "accepted", "task:\n  name: a\n") / "task.yaml"))


def test_a_reference_resolves_a_dotted_path_and_a_list_index(tmp_path):
    data = load_text(
        "environment:\n"
        "  gpu_types: [NVIDIA_H20]\n"
        "  workdir: /workspace\n"
        "verifier:\n"
        "  workdir: !ref environment.workdir\n"
        "  accelerator: !ref environment.gpu_types.0\n",
        tmp_path,
    )
    assert data["verifier"] == {"workdir": "/workspace", "accelerator": "NVIDIA_H20"}


def test_a_resolved_reference_is_an_independent_copy(tmp_path):
    data = load_text(
        "environment:\n  env:\n    RANK: \"0\"\nverifier:\n  env: !ref environment.env\n",
        tmp_path,
    )
    data["verifier"]["env"]["RANK"] = "1"
    assert data["environment"]["env"]["RANK"] == "0"


def test_a_reference_to_a_reference_resolves(tmp_path):
    data = load_text(
        "a:\n  value: 3\nb: !ref a\nc: !ref b.value\n",
        tmp_path,
    )
    assert data == {"a": {"value": 3}, "b": {"value": 3}, "c": 3}


def test_an_unknown_reference_path_is_rejected(tmp_path):
    with pytest.raises(StrictYamlError, match=r"!ref unknown path: environment.missing"):
        load_text("environment:\n  gpus: 1\nverifier: !ref environment.missing\n", tmp_path)


def test_a_cyclic_reference_is_rejected(tmp_path):
    with pytest.raises(StrictYamlError, match="!ref cyclic reference"):
        load_text("a: !ref b\nb: !ref a\n", tmp_path)


# ---------------------------------------------------------------------------
# TOML value and key emission
# ---------------------------------------------------------------------------


def test_a_boolean_does_not_degrade_into_an_integer():
    assert _toml_value(True) == "true"
    assert _toml_value(False) == "false"
    assert _toml_value(1) == "1"


def test_a_multiline_string_becomes_a_literal_block():
    assert _toml_value("one\ntwo\n") == "'''\none\ntwo\n'''"


@pytest.mark.parametrize("value", ["no trailing newline\nhere", "quoted '''\n"])
def test_a_multiline_string_the_literal_cannot_hold_is_rejected(value):
    with pytest.raises(ValueError, match="Multiline string"):
        _toml_value(value)


@pytest.mark.parametrize("value", [None, object(), {1, 2}])
def test_an_unsupported_value_type_is_rejected(value):
    with pytest.raises(TypeError, match="Unsupported TOML value type"):
        _toml_value(value)


def test_a_dotted_key_is_rejected_instead_of_becoming_a_nested_table():
    config = minimal_config()
    config["environment"]["env"] = {"PORT.RANGE": "1-2"}
    with pytest.raises(ValueError) as error:
        emit_task_toml(config)
    assert "'PORT.RANGE'" in str(error.value)
    assert "bare key" in str(error.value)


@pytest.mark.parametrize("key", ["A B", 'A"B', "A.B", "", "A$B", "A\nB", "[A]"])
def test_a_key_that_is_not_a_bare_key_is_rejected(key):
    config = minimal_config()
    config["environment"]["env"] = {key: "1"}
    with pytest.raises(ValueError, match="cannot be emitted into task.toml"):
        emit_task_toml(config)


def test_a_non_string_key_cannot_be_emitted():
    config = minimal_config()
    config["metadata"] = {7: "seven"}
    with pytest.raises(ValueError, match="cannot be emitted into task.toml"):
        emit_task_toml(config)


def test_an_inline_table_key_is_validated_too():
    config = minimal_config()
    config["metadata"] = {"display": {"model.name": "Qwen"}}
    with pytest.raises(ValueError, match="'model.name'"):
        emit_task_toml(config)


def test_the_scoring_contract_keeps_path_like_keys_the_toml_table_cannot_hold(tmp_path):
    """Path-shaped keys are legal in the JSON verifier contract and only barred from task.toml."""
    task_dir = copy_task(TRAINING_TASK, tmp_path / "train")
    assert build_task(task_dir, check=False) == []
    scoring = json.loads((task_dir / "tests/verifier-config.json").read_text())
    baseline = scoring["evaluation_baseline"]
    assert any("/" in key or "." in key for key in baseline)
    assert "skyrl/backends/skyrl_train/workers/megatron/megatron_worker.py" in baseline
    emitted = tomllib.loads((task_dir / "task.toml").read_text())
    assert "scoring" not in emitted["verifier"]


def test_the_emitted_table_reads_back_as_the_configuration_declared_it():
    config = minimal_config()
    config["environment"]["env"] = {"RANK": "0", "LOG_LEVEL": "info"}
    config["metadata"] = {
        "display": {"model": "Qwen3.8-27B", "variant": "chat"},
        "resources": ["https://example.org/model"],
        "limits": {"max_context": 32768, "strict": True, "ratio": 0.25},
    }
    parsed = tomllib.loads(emit_task_toml(config))
    assert parsed["schema_version"] == 1
    assert parsed["task"] == {"name": "synthetic", "timeout_sec": 600}
    assert parsed["environment"]["env"] == {"RANK": "0", "LOG_LEVEL": "info"}
    assert parsed["metadata"]["limits"] == {"max_context": 32768, "strict": True, "ratio": 0.25}
    assert parsed["metadata"]["resources"] == ["https://example.org/model"]


def test_an_empty_runtime_environment_emits_no_table():
    config = minimal_config()
    config["environment"]["env"] = {}
    assert "[environment.env]" not in emit_task_toml(config)


def test_mounts_and_nodes_stay_out_of_the_harbor_table():
    config = minimal_config()
    config["environment"].update(nodes=2, mounts=["/mnt/rsibench/rsibench"])
    parsed = tomllib.loads(emit_task_toml(_materialize(config)))
    assert "nodes" not in parsed["environment"]
    assert "mounts" not in parsed["environment"]
    assert parsed["environment"]["gpus"] == 1


def test_each_submission_artifact_is_emitted_on_its_own_line():
    config = minimal_config()
    config["artifacts"] = [
        {"source": "/logs/submission/submit_oci.tar.gz", "destination": "submit_oci.tar.gz"},
        {"source": "/logs/submission/patch-metadata.json", "destination": "patch-metadata.json"},
    ]
    text = emit_task_toml(config)
    assert text.count("\n  { source = ") == 2
    assert tomllib.loads(text)["artifacts"] == config["artifacts"]


def test_each_collect_hook_becomes_an_array_table():
    config = scoring_config()
    config["verifier"]["collect"] = [
        {"timeout_sec": 30.0, "user": "root", "command": "echo one\n"},
        {"timeout_sec": 60.0, "user": "root", "command": "echo two\n"},
    ]
    parsed = tomllib.loads(emit_task_toml(config))
    assert [hook["command"] for hook in parsed["verifier"]["collect"]] == [
        "echo one\n",
        "echo two\n",
    ]
    assert "scoring" not in parsed["verifier"]


def test_the_verifier_environment_becomes_its_own_table():
    config = scoring_config()
    config["verifier"]["environment"] = {
        "import_path": "harbor_envs.modal:ModalEnvironment",
        "workdir": "/workspace",
        "gpus": 0,
        "gpu_types": [],
        "nodes": 1,
        "env": {"HARBOR_MODE": "score"},
    }
    parsed = tomllib.loads(emit_task_toml(_materialize(config)))
    assert parsed["verifier"]["environment"]["gpus"] == 0
    assert "nodes" not in parsed["verifier"]["environment"]
    assert parsed["verifier"]["environment"]["env"] == {"HARBOR_MODE": "score"}


def test_a_configuration_without_a_scoring_contract_emits_no_verifier_config():
    assert emit_verifier_config(minimal_config()) is None
    assert emit_verifier_config({"verifier": {"timeout_sec": 10}}) is None


def test_the_verifier_config_is_pretty_printed_json_with_a_trailing_newline():
    text = emit_verifier_config(scoring_config())
    assert text.endswith("\n")
    assert text.startswith("{\n  ")
    assert json.loads(text)["service_label"] == "synthetic-serve"


# ---------------------------------------------------------------------------
# Artifact and topology derivation
# ---------------------------------------------------------------------------


def test_prose_is_no_longer_supported():
    with pytest.raises(ValueError, match="prose is no longer supported"):
        _materialize(minimal_config(prose="a hand-written statement"))


def test_a_layer_and_a_patch_artifact_cannot_both_be_declared():
    config = scoring_config(scoring={"patch_artifact": "submit.patch"})
    with pytest.raises(ValueError, match="only one of layer_artifact or patch_artifact"):
        _materialize(config)


def test_the_layer_artifact_derives_the_submission_artifacts_and_the_collect_hook():
    wire = _materialize(scoring_config())
    assert wire["artifacts"] == [
        {"source": "/logs/submission/submit_oci.tar.gz", "destination": "submit_oci.tar.gz"},
        {"source": "/logs/submission/patch-metadata.json", "destination": "patch-metadata.json"},
    ]
    hook = wire["verifier"]["collect"][0]
    assert (hook["timeout_sec"], hook["user"]) == (300.0, "root")
    assert COLLECTOR.read_text() in hook["command"]


def test_a_legacy_patch_artifact_derives_artifacts_without_a_collect_hook():
    config = scoring_config()
    config["verifier"]["scoring"].pop("layer_artifact")
    config["verifier"]["scoring"]["patch_artifact"] = "submit.patch"
    wire = _materialize(config)
    assert wire["artifacts"][0]["destination"] == "submit.patch"
    assert "collect" not in wire["verifier"]


def test_declared_artifacts_and_collect_hooks_are_left_alone():
    config = scoring_config()
    config["artifacts"] = [{"source": "/logs/other.json", "destination": "other.json"}]
    config["verifier"]["collect"] = [{"timeout_sec": 5.0, "user": "root", "command": "true\n"}]
    wire = _materialize(config)
    assert wire["artifacts"] == config["artifacts"]
    assert wire["verifier"]["collect"] == config["verifier"]["collect"]


def test_the_collect_hook_defers_to_the_runtime_overrides():
    command = _oci_collect_command(scoring_config()["verifier"]["scoring"])
    assert 'REPO="${HARBOR_ENGINE_REPO:-/workspace/sglang}"' in command
    assert 'OUT="${HARBOR_PATCH_OUTPUT_DIR:-/logs/submission}"' in command
    assert 'PYTHON_BIN="${HARBOR_PATCH_PYTHON:-/usr/bin/python3}"' in command
    assert 'BASELINE_TREE_FILE="${HARBOR_BASELINE_TREE_FILE:-/tmp/.harbor-git-baseline-tree}"' in command
    assert command.startswith("set -euo pipefail\n")
    assert command.endswith("PY\n")
    assert "submit_oci.tar.gz <<'PY'\n" in command


def test_a_collector_holding_the_heredoc_terminator_is_rejected(tmp_path, monkeypatch):
    collector = tmp_path / "collector.py"
    collector.write_text("print('start')\nPY\nprint('end')\n")
    monkeypatch.setattr(build, "_OCI_COLLECTOR", collector)
    with pytest.raises(ValueError, match="contains heredoc terminator PY"):
        _oci_collect_command(scoring_config()["verifier"]["scoring"])


def test_the_serve_topology_follows_the_declared_nodes_and_gpus():
    config = scoring_config()
    config["environment"].update(nodes=2, gpus=8)
    scoring = _materialize(config)["verifier"]["scoring"]
    assert scoring["serve_node_count"] == 2
    assert scoring["serve_gpus_per_node"] == 8
    keys = list(scoring)
    assert keys[keys.index("service_label") + 1] == "serve_node_count"
    assert keys[keys.index("service_label") + 2] == "serve_gpus_per_node"


def test_a_declared_serve_topology_is_not_rewritten():
    config = scoring_config(scoring={"serve_node_count": 4, "serve_gpus_per_node": 2})
    scoring = _materialize(config)["verifier"]["scoring"]
    assert (scoring["serve_node_count"], scoring["serve_gpus_per_node"]) == (4, 2)


def test_materialization_leaves_the_loaded_configuration_untouched():
    config = scoring_config()
    config["environment"]["nodes"] = 2
    before = copy.deepcopy(config)
    _materialize(config)
    assert config == before


# ---------------------------------------------------------------------------
# Semantic diffing
# ---------------------------------------------------------------------------


def test_identical_trees_have_no_differences():
    tree = {"a": [1, {"b": "c"}], "d": True}
    assert _diff_paths(tree, copy.deepcopy(tree)) == []


@pytest.mark.parametrize(
    "old, new, expected",
    [
        ({"a": 1}, {"a": "1"}, "a: int → str"),
        ({"a": 1}, {}, "a: only in existing file"),
        ({}, {"a": 1}, "a: only in generated output"),
        ({"a": [1, 2]}, {"a": [1]}, "a: length 2 -> 1"),
        ({"a": {"b": 1}}, {"a": {"b": 2}}, "a.b: 1 → 2"),
        ({"a": [{"b": 1}]}, {"a": [{"b": 2}]}, "a[0].b: 1 → 2"),
    ],
)
def test_a_difference_is_reported_at_its_path(old, new, expected):
    assert _diff_paths(old, new) == [expected]


def test_a_changed_root_type_is_reported_as_root():
    assert _diff_paths({"a": 1}, [1]) == ["<root>: dict → list"]


# ---------------------------------------------------------------------------
# build_task: write mode, check mode, and clean
# ---------------------------------------------------------------------------


def test_a_published_task_compiles_and_then_passes_its_own_check(tmp_path):
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    assert build_task(task_dir, check=False) == []
    for relative in GENERATED:
        assert (task_dir / relative).is_file()
    assert build_task(task_dir, check=True) == []
    assert tomllib.loads((task_dir / "task.toml").read_text())["task"]["name"]
    assert "9e4c7f1a-3b8d-4e20-9a61-5c0f8d2b4e73" in (task_dir / "instruction.md").read_text()


def test_a_configuration_without_display_metadata_renders_no_instruction(tmp_path):
    task_dir = write_config(tmp_path / "plain", scoring_config())
    assert build_task(task_dir, check=False) == []
    assert (task_dir / "task.toml").is_file()
    assert (task_dir / "tests/verifier-config.json").is_file()
    assert not (task_dir / "instruction.md").exists()


def test_check_mode_reports_every_missing_artifact_and_writes_nothing(tmp_path):
    """A fresh checkout tracks none of these, so the absence names the command that ends it.

    Check mode runs before the first compile on a clone - the generated files are untracked by
    design - so reporting the absence alone sends a contributor looking for drift that is not
    there. The directory in the hint is the one the caller handed in, which is the argument that
    compiles exactly these artifacts.
    """
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    problems = build_task(task_dir, check=True)
    assert len(problems) == 3
    for problem in problems:
        assert problem.endswith(f"missing, cannot compare under --check; run "
                                f"'python -m schemas.build {task_dir}' to compile it"), problem
    for relative in GENERATED:
        assert not (task_dir / relative).exists()


def test_check_mode_reports_a_hand_edited_instruction(tmp_path):
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    build_task(task_dir, check=False)
    instruction = task_dir / "instruction.md"
    rendered = instruction.read_text()
    instruction.write_text("An added sentence.\n" + rendered)
    problems = build_task(task_dir, check=True)
    assert problems == [f"{instruction}: differs from the instruction rendered from task.yaml"]
    assert instruction.read_text() != rendered


def test_check_mode_reports_a_truncated_instruction(tmp_path):
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    build_task(task_dir, check=False)
    instruction = task_dir / "instruction.md"
    instruction.write_text(instruction.read_text()[:-200])
    assert build_task(task_dir, check=True) == [
        f"{instruction}: differs from the instruction rendered from task.yaml"
    ]


def test_write_mode_restores_a_hand_edited_instruction(tmp_path):
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    build_task(task_dir, check=False)
    instruction = task_dir / "instruction.md"
    rendered = instruction.read_text()
    instruction.write_text("hand written\n")
    assert build_task(task_dir, check=False) == []
    assert instruction.read_text() == rendered


def test_check_mode_reports_semantic_drift_in_the_harbor_table(tmp_path):
    task_dir = write_config(tmp_path / "plain", scoring_config())
    build_task(task_dir, check=False)
    table = task_dir / "task.toml"
    table.write_text(table.read_text().replace('workdir = "/workspace"', 'workdir = "/tmp"'))
    problems = build_task(task_dir, check=True)
    assert problems == [
        f"{table}: semantic drift environment.workdir: '/tmp' → '/workspace'"
    ]


def test_check_mode_reports_semantic_drift_in_the_scoring_contract(tmp_path):
    task_dir = write_config(tmp_path / "plain", scoring_config())
    build_task(task_dir, check=False)
    contract = task_dir / "tests/verifier-config.json"
    scoring = json.loads(contract.read_text())
    scoring["gate"]["tolerance"] = 0.5
    contract.write_text(json.dumps(scoring, indent=2) + "\n")
    problems = build_task(task_dir, check=True)
    assert problems == [f"{contract}: semantic drift gate.tolerance: 0.5 → 0.05"]


def test_check_mode_accepts_a_formatting_difference_and_says_so(tmp_path, capsys):
    task_dir = write_config(tmp_path / "plain", scoring_config())
    build_task(task_dir, check=False)
    contract = task_dir / "tests/verifier-config.json"
    reformatted = json.dumps(json.loads(contract.read_text())) + "\n"
    contract.write_text(reformatted)
    capsys.readouterr()
    assert build_task(task_dir, check=True) == []
    assert "semantically identical, formatting differs" in capsys.readouterr().out
    assert contract.read_text() == reformatted


def test_an_invalid_baseline_is_rejected_before_any_artifact_is_written(tmp_path):
    config = scoring_config()
    config["verifier"]["scoring"]["performance_baseline"]["unit"] = "videos/hour"
    task_dir = write_config(tmp_path / "plain", config)
    with pytest.raises(ValueError, match="unit must be 'tokens/s'"):
        build_task(task_dir, check=False)
    assert not (task_dir / "task.toml").exists()


def test_clean_removes_the_generated_artifacts_and_keeps_the_source(tmp_path, capsys):
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    build_task(task_dir, check=False)
    capsys.readouterr()
    clean_task(task_dir)
    output = capsys.readouterr().out
    for relative in GENERATED:
        assert not (task_dir / relative).exists()
        assert relative.split("/")[-1] in output
    assert (task_dir / "task.yaml").is_file()
    clean_task(task_dir)
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [[], ["--check"], ["--clean"]])
def test_a_path_without_a_task_yaml_is_reported_instead_of_skipped(tmp_path, capsys, extra):
    (tmp_path / "not-a-task").mkdir()
    assert main([*extra, str(tmp_path / "not-a-task")]) == 1
    assert "no task.yaml, not a task directory" in capsys.readouterr().err


def test_an_unexpanded_glob_fails_instead_of_checking_nothing(tmp_path, capsys):
    assert main(["--check", str(tmp_path / "tasks/*/")]) == 1
    assert "not a task directory" in capsys.readouterr().err


def test_the_command_line_compiles_then_checks_then_cleans(tmp_path, capsys):
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    assert main([str(task_dir)]) == 0
    assert main(["--check", str(task_dir)]) == 0
    assert main(["--clean", str(task_dir)]) == 0
    capsys.readouterr()
    assert main(["--check", str(task_dir)]) == 1
    assert "missing, cannot compare under --check" in capsys.readouterr().err


def test_the_command_line_checks_every_path_it_was_given(tmp_path, capsys):
    first = copy_task(LITE_TASK, tmp_path / "first")
    second = copy_task(TRAINING_TASK, tmp_path / "second")
    assert main([str(first), str(second)]) == 0
    (second / "instruction.md").write_text("hand written\n")
    assert main(["--check", str(first), str(second)]) == 1
    errors = capsys.readouterr().err
    assert str(second / "instruction.md") in errors
    assert str(first) not in errors


def test_the_installed_entry_point_reports_a_hand_edited_instruction(tmp_path):
    task_dir = copy_task(LITE_TASK, tmp_path / "lite")
    compile_task = subprocess.run(
        [sys.executable, "-m", "schemas.build", str(task_dir)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert compile_task.returncode == 0, compile_task.stderr
    instruction = task_dir / "instruction.md"
    instruction.write_text(instruction.read_text() + "\nAn extra sentence.\n")
    checked = subprocess.run(
        [sys.executable, "-m", "schemas.build", "--check", str(task_dir)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert checked.returncode == 1
    assert "differs from the instruction rendered from task.yaml" in checked.stderr


def test_the_published_tasks_pass_the_checklist_command():
    """The checklist runs this exact command, so it must hold for every tracked task."""
    task_dirs = sorted(path.parent for path in (ROOT / "tasks").glob("*/task.yaml"))
    assert len(task_dirs) >= 15
    assert main(["--check", *[str(path) for path in task_dirs]]) == 0
