"""Offline checks for the repository health tool: links, paths, records, fields, constants, tasks."""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

from scripts.release import check_repo_health
from scripts.release.check_repo_health import (
    BACKTICKED,
    BUILD_HINT,
    CANARY,
    CHECKS,
    CONSTANT_NAME,
    EXECUTABLE_MODE,
    NON_ENGLISH_EXEMPTIONS,
    RECORDED_FIELDS,
    UNREACHED_EXEMPTIONS,
    Repo,
    anchor_slug,
    bound_constants,
    check_callables,
    check_canary,
    check_documented_constants,
    check_documented_fields,
    check_documented_modules,
    check_documented_paths,
    check_documented_records,
    check_language,
    check_links,
    check_run_configs,
    check_task,
    check_tasks,
    check_workflows,
    constant_spellings,
    defined_callables,
    documented_constants,
    documented_fields,
    documented_modules,
    documented_records,
    field_read,
    field_readers,
    heading_anchors,
    main,
    module_field_names,
    non_english_exemption,
    path_matches,
    referenced_names,
    relative_link_targets,
    repository_command,
    resolve_link,
    run_checks,
    tracked_module_suffixes,
    tracked_modules,
    tracked_text_lines,
    version_satisfies,
    workflow_triggers,
)
from tests.guide_tables import (
    driven,
    exercised,
    groups,
    named_cases,
    rejections,
    reports,
    stem,
    unregistered,
)

ROOT = Path(__file__).resolve().parents[1]
TOOL = "scripts/release/check_repo_health.py"
SUITE = "tests/test_repo_health.py"
REGISTRY = "CHECKS"
REGULAR_MODE = 0o100644
TASK_ID = "infer-demo-1b"
TRAINING_TASK_ID = "train-demo-1b"
RECIPE_SOURCE = "RECIPE = {'micro_batch': 1, 'sequence_length': 4096}\n"
MODEL_MANIFEST = {"files": [{"path": "config.json", "bytes": 5, "sha256": "a" * 64}], "total_bytes": 5}
DATA_MANIFEST = {"files": [{"path": "prompts.jsonl", "bytes": 7, "sha256": "b" * 64}], "total_bytes": 7}
SOLVE_SCRIPT = """#!/usr/bin/env bash
# Oracle baseline for the synthetic task used by the health check tests.
set -euo pipefail
tar -czf /workspace/submit_oci.tar.gz oci
"""
LAUNCH_SCRIPT = """#!/usr/bin/env bash
# Published baseline launch command of the synthetic task.
exec python3 -m engine.launch_server --model /mnt/rsibench/demo
"""
SETUP_SCRIPT = """#!/usr/bin/env bash
# Image build step of the synthetic task.
set -euo pipefail
pip install --no-deps demo-engine
"""


def digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, indent=2).encode()).hexdigest()


def task_config() -> dict:
    """Return a synthetic task contract that satisfies every public task invariant."""
    return {
        "schema_version": "1.4",
        "task": {"name": f"rsibench/{TASK_ID}", "version": "0.1.0", "description": "Synthetic demo task"},
        "environment": {
            "os": "linux", "nodes": 1, "gpus": 1, "gpu_types": ["NVIDIA_H20"],
            "mounts": ["/mnt/rsibench/demo", "/mnt/rsibench/rsibench"],
        },
        "verifier": {
            "environment_mode": "separate",
            "environment": {"os": "linux", "nodes": 1, "gpus": 0, "gpu_types": ["CPU_ONLY"],
                            "mounts": ["/mnt/rsibench/demo"]},
            "scoring": {
                "layer_artifact": "submit_oci.tar.gz",
                "performance_baseline": {"unit": "tokens/s", "higher_is_better": True,
                                         "output_throughput": 101.5, "source": "Public calibration reference.",
                                         "protocol": "demo fixed window"},
            },
        },
        "platforms": {
            "modal": {
                "image": f"docker.io/demo/engine@sha256:{'c' * 64}",
                "setup": "runtimes/open-setup.sh",
                "baseline": "runtimes/modal-baseline.json",
                "model": {"repository": "Demo/Model-FP8", "revision": "d" * 40, "volume": "demo-model",
                          "mount": "/mnt/rsibench/demo", "manifest": "runtimes/open-model.json",
                          "manifest_sha256": digest(MODEL_MANIFEST)},
                "data": {"volume": "demo-data", "mount": "/mnt/rsibench/rsibench",
                         "manifest": "runtimes/open-data.json", "manifest_sha256": digest(DATA_MANIFEST)},
            }
        },
    }


def task_files(config: dict | None = None) -> dict[str, tuple[str, int | None]]:
    """Return the file layout of the synthetic task; a None mode marks an untracked compiled artifact."""
    config = task_config() if config is None else config
    task = f"tasks/{TASK_ID}"
    return {
        f"{task}/task.yaml": (yaml.safe_dump(config, sort_keys=False), REGULAR_MODE),
        f"{task}/environment/launch.sh": (LAUNCH_SCRIPT, EXECUTABLE_MODE),
        f"{task}/solution/solve.sh": (SOLVE_SCRIPT, EXECUTABLE_MODE),
        f"{task}/runtimes/open-model.json": (json.dumps(MODEL_MANIFEST, indent=2), REGULAR_MODE),
        f"{task}/runtimes/open-data.json": (json.dumps(DATA_MANIFEST, indent=2), REGULAR_MODE),
        f"{task}/runtimes/open-setup.sh": (SETUP_SCRIPT, REGULAR_MODE),
        f"{task}/runtimes/modal-baseline.json": (
            json.dumps({"performance_baseline": {"unit": "tokens/s", "output_throughput": 99.0,
                                                 "source": "Public calibration reference."}}), REGULAR_MODE),
        f"{task}/task.toml": ("name = 'rsibench/infer-demo-1b'\n", None),
        f"{task}/instruction.md": (f"# Demo\n\nContamination canary: {CANARY}\n", None),
        f"{task}/tests/verifier-config.json": (json.dumps({"serve_gpus_per_node": 1}), None),
    }


def training_task_config() -> dict:
    """Return a synthetic training contract: no platforms section, graded over a training curve."""
    config = task_config()
    config.pop("platforms")
    config["task"]["name"] = f"rsibench/{TRAINING_TASK_ID}"
    config["verifier"]["scoring"] = {
        "training_kind": "sft",
        "layer_artifact": "submit_oci.tar.gz",
        "evaluation_baseline": {"recipe.py": hashlib.sha256(RECIPE_SOURCE.encode()).hexdigest()},
        "performance_baseline": {"unit": "steps/h", "higher_is_better": True, "steps_per_hour": 12.5,
                                 "source": "Public calibration reference.", "protocol": "demo curve"},
    }
    return config


def training_task_files(config: dict | None = None) -> dict[str, tuple[str, int | None]]:
    """Return the file layout of the synthetic training task, which bundles no Modal runtimes."""
    files = {name.replace(TASK_ID, TRAINING_TASK_ID): value
             for name, value in task_files(config or training_task_config()).items()
             if "/runtimes/" not in name}
    files[f"tasks/{TRAINING_TASK_ID}/environment/recipe.py"] = (RECIPE_SOURCE, REGULAR_MODE)
    return files


def fake_repo(root: Path, files: dict[str, tuple[str, int | None]]) -> Repo:
    """Materialize a synthetic checkout; files with a None mode exist on disk but stay untracked."""
    tracked = {}
    for name, (text, mode) in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if mode is not None:
            tracked[name] = mode
    return Repo(root, tracked)


def docs_repo(root: Path, documents: dict[str, str], extra: dict[str, int] | None = None) -> Repo:
    files = {name: (text, REGULAR_MODE) for name, text in documents.items()}
    repo = fake_repo(root, files)
    repo.tracked.update(extra or {})
    return Repo(root, repo.tracked)


# --- Anchors and link resolution -------------------------------------------------------------


@pytest.mark.parametrize("title, slug", [
    ("Local Validation Checklist", "local-validation-checklist"),
    ("SOL (Speed-of-Light) Scores", "sol-speed-of-light-scores"),
    ("Run `schemas.build` first", "run-schemasbuild-first"),
    ("Citing RSIBench-Infra", "citing-rsibench-infra"),
    ("[Standalone](docs/standalone.md) evaluation", "standalone-evaluation"),
    ("GPU_TYPES and env", "gpu_types-and-env"),
])
def test_anchor_slug_matches_github_rules(title, slug):
    assert anchor_slug(title) == slug


def test_heading_anchors_skips_fenced_code_and_numbers_repeats():
    text = ("# Title\n\n```bash\n# Not A Heading\n```\n\n"
            "## Section\n\n## Section\n\n<a name=\"legacy-anchor\"></a>\n")
    assert heading_anchors(text) == {"title", "section", "section-1", "legacy-anchor"}


@pytest.mark.parametrize("name, target, resolved", [
    ("README.md", "docs/sol.md", "docs/sol.md"),
    ("docs/sol.md", "../README.md", "README.md"),
    ("docs/sol.md", "evidence/sol", "docs/evidence/sol"),
    ("docs/sol.md", "/README.md", "README.md"),
    ("README.md", "../outside.md", None),
    ("docs/sol.md", "../../outside.md", None),
])
def test_resolve_link_rejects_targets_outside_the_repository(name, target, resolved):
    assert resolve_link(name, target) == resolved


def test_relative_link_targets_skips_external_links_and_anchors():
    text = ("[a](docs/sol.md) [b](https://example.com) [c](mailto:x@example.com) "
            "[d](#section) [e](docs/sol.md#scoring) [f]()")
    assert relative_link_targets(text) == ["docs/sol.md", "docs/sol.md"]


# --- Link and documented-path checks ---------------------------------------------------------


def test_check_links_accepts_tracked_targets_directories_and_anchors(tmp_path):
    repo = docs_repo(tmp_path, {
        "README.md": ("# Title\n\n[docs](docs/sol.md) [dir](docs) [anchor](#title)\n"
                      "[deep](docs/sol.md#scoring-rules) [external](https://example.com/a.md)\n"),
        "docs/sol.md": "# Scoring Rules\n\n[back](../README.md#title)\n",
    })
    assert check_links(repo) == []


@pytest.mark.parametrize("document, fragment", [
    ("[gone](docs/missing.md)", "link target is not tracked by Git"),
    ("[anchor](docs/sol.md#absent)", "link anchor has no matching heading"),
    ("[outside](../elsewhere.md)", "link escapes the repository"),
    ("[empty]()", "empty link target"),
])
def test_check_links_reports_each_broken_link_kind(tmp_path, document, fragment):
    repo = docs_repo(tmp_path, {"README.md": f"# Title\n\n{document}\n",
                                "docs/sol.md": "# Scoring Rules\n"})
    problems = check_links(repo)
    assert len(problems) == 1 and fragment in problems[0]
    assert problems[0].startswith("README.md:3:")


def test_check_links_reports_untracked_target_that_exists_on_disk(tmp_path):
    repo = docs_repo(tmp_path, {"README.md": "# Title\n\n[local](notes.md)\n"})
    (tmp_path / "notes.md").write_text("# Local notes\n")
    assert check_links(repo) == ["README.md:3: link target is not tracked by Git: notes.md"]


def test_check_documented_paths_accepts_tracked_and_compiled_task_artifacts(tmp_path):
    repo = fake_repo(tmp_path, task_files() | {
        "README.md": ("Run `scripts/release/check_repo_health.py` and inspect\n"
                      "`tests/verifier-config.json` plus `tasks/infer-demo-1b/instruction.md`;\n"
                      "never hand-edit `tasks/<task>/task.toml` or `tasks/*/task.yaml`.\n", REGULAR_MODE),
        "scripts/release/check_repo_health.py": ("print('demo')\n", REGULAR_MODE),
    })
    assert check_documented_paths(repo) == []


def test_check_documented_paths_reads_the_whole_extension_of_a_quoted_path(tmp_path):
    """A '.jsonl' fixture is not a '.json' file, and '.json.gz' names neither: no phantom problem."""
    repo = fake_repo(tmp_path, task_files() | {
        "README.md": ("Fixtures live in `tests/fixtures/mmmu-mini.jsonl`, aggregates in\n"
                      "`docs/evidence/sol/demo-workload.json.gz`, and prose may end on a path\n"
                      "such as `scripts/release/check_repo_health.py`.\n", REGULAR_MODE),
        "tests/fixtures/mmmu-mini.jsonl": ("{}\n", REGULAR_MODE),
        "scripts/release/check_repo_health.py": ("print('demo')\n", REGULAR_MODE),
    })
    assert check_documented_paths(repo) == []


def test_check_documented_paths_still_reports_a_missing_jsonl_fixture(tmp_path):
    repo = fake_repo(tmp_path, task_files() | {
        "README.md": ("Fixtures live in `tests/fixtures/gone-mini.jsonl`.\n", REGULAR_MODE),
    })
    assert check_documented_paths(repo) == [
        "README.md:1: documented path is not tracked by Git: tests/fixtures/gone-mini.jsonl"]


def test_check_documented_paths_reports_renamed_scripts_and_configs(tmp_path):
    repo = fake_repo(tmp_path, task_files() | {
        "docs/running.md": ("Run `scripts/run/removed_runner.py` with `configs/harbor-gone.yaml`.\n",
                            REGULAR_MODE),
    })
    problems = check_documented_paths(repo)
    assert len(problems) == 2
    assert all(problem.startswith("docs/running.md:1: documented path is not tracked") for problem in problems)
    assert "scripts/run/removed_runner.py" in problems[0] and "configs/harbor-gone.yaml" in problems[1]


# --- Modules the documentation names ------------------------------------------------------------


MODULE_CHECKOUT = {
    "verify/delivery/serve_controller.py": "def status():\n    return {}\n",
    "verify/grading/grm_verifier.py": "class GrmVerifier:\n    pass\n",
    "tests/conftest.py": "import pytest\n",
}


def test_check_documented_modules_accepts_both_spellings_prose_uses(tmp_path):
    """A failure table names a module by its file name; a directory guide shortens the path to the
    tree it covers. Neither is a path the paths group resolves, and both land on a tracked module."""
    repo = docs_repo(tmp_path, dict(MODULE_CHECKOUT, **{
        "docs/evaluation.md": ("The controller in `serve_controller.py` writes the status row, and\n"
                               "`grm_verifier.py` opens the phase that scores it.\n"),
        "verify/README.md": "The base class lives in `grading/grm_verifier.py`.\n",
        "tests/README.md": "Shared fixtures live in `conftest.py`.\n",
    }))
    assert check_documented_modules(repo) == []


@pytest.mark.parametrize("quoted", ["serve_router.py", "grading/grm_scorer.py",
                                    "inference/serve_controller.py"])
def test_check_documented_modules_reports_a_module_this_checkout_does_not_carry(tmp_path, quoted):
    """The rot this group exists for: a module renamed, retired, or quoted under a tree it never
    sat in leaves a sentence sending the reader to a file nothing in the checkout can open."""
    repo = docs_repo(tmp_path, dict(MODULE_CHECKOUT, **{
        "docs/evaluation.md": f"The controller in `{quoted}` writes the status row.\n",
    }))
    assert check_documented_modules(repo) == [
        f"docs/evaluation.md:1: documented module name matches no tracked module: {quoted}"]


def test_check_documented_modules_leaves_the_paths_and_commands_another_group_reads_unread(tmp_path):
    """What the whole-token reading buys: a repository path is the paths group's to resolve, a
    command carries one in the middle of it, and an absolute path names a file inside a running job
    rather than a module of this checkout. Reading any of them here would report a stale quote
    twice, or report one that is not stale at all."""
    repo = docs_repo(tmp_path, dict(MODULE_CHECKOUT, **{
        "docs/standalone.md": ("Run `python scripts/release/check_repo_health.py` after the job\n"
                               "uploads `/logs/verifier/oci_layer.py`, whose source is\n"
                               "`verify/delivery/serve_controller.py`.\n"),
    }))
    assert check_documented_modules(repo) == []


def test_check_documented_modules_answers_a_module_that_moved_between_trees(tmp_path):
    """The limitation of naming a module by its file name, pinned rather than worked around: the
    spelling a sentence states survives the move, and a reader grepping for it still lands on the
    module, so the group stays silent on a page whose tree reference has gone stale."""
    repo = docs_repo(tmp_path, {
        "docs/evaluation.md": "The controller in `serve_controller.py` writes the status row.\n",
        "verify/inference/serve_controller.py": "def status():\n    return {}\n",
    })
    assert check_documented_modules(repo) == []


def test_check_documented_modules_names_a_document_absent_from_the_working_tree(tmp_path):
    """A page deleted with `rm` instead of `git rm` is named once, and the rest keeps being read."""
    repo = docs_repo(tmp_path, dict(MODULE_CHECKOUT, **{
        "docs/evaluation.md": "The controller in `serve_router.py` writes the status row.\n",
        "docs/running.md": "The entry point is `serve_controller.py`.\n",
    }))
    (tmp_path / "docs/running.md").unlink()
    assert check_documented_modules(repo) == [
        "docs/evaluation.md:1: documented module name matches no tracked module: serve_router.py",
        "docs/running.md: tracked document is unreadable in the working tree:"
        " No such file or directory"]


@pytest.mark.parametrize("token, modules", [
    ("serve_controller.py", ("serve_controller.py",)),
    ("grading/grm_verifier.py", ("grading/grm_verifier.py",)),
    ("__init__.py", ("__init__.py",)),
    ("verify/grading/grm_verifier.py", ()),
    ("tasks/infer-demo-1b/environment/launch.py", ()),
    ("/logs/verifier/oci_layer.py", ()),
    ("python scripts/release/export_source.py", ()),
    ("serve_controller.py:364", ()),
    ("grm_verifier", ()),
    ("instruction.md.tmpl", ()),
])
def test_documented_modules_reads_only_a_whole_shortened_spelling(token, modules):
    assert documented_modules(token) == modules


def test_tracked_module_suffixes_answers_every_tail_and_merges_a_shared_name(tmp_path):
    """A quote shortens a path from the left, so every tail of it answers; two modules of one name
    answer together, which is what a reader grepping for that name would find."""
    repo = docs_repo(tmp_path, {
        "tasks/infer-demo-1b/environment/build.py": "RECIPE_NAME = 'demo'\n",
        "tasks/train-demo-1b/environment/build.py": "SEQUENCE_LENGTH = 4096\n",
        "docs/development.md": "The task builds come from `build.py`.\n",
    })
    suffixes = tracked_module_suffixes(repo)
    assert {"build.py", "environment/build.py", "tasks/infer-demo-1b/environment/build.py",
            "tasks/train-demo-1b/environment/build.py"} <= suffixes
    assert "docs/development.md" not in suffixes and "development.md" not in suffixes


# --- Documented record and protocol names ------------------------------------------------------


# A module that stamps a record and one that implements a protocol: the two ways a name is declared.
WATCH_MODULE = """
def record(rank, code):
    return {"schema": "service-failure/1", "status": "INFRA_ERROR", "rank": rank, "rc": code}
"""
PROTOCOL_MODULE = """
PROTOCOL = "train-curve/1"
RESULT_SCHEMA = "train-curve-result/1"
"""
# A module that only compares a value against protocol names, which is how a reader of a protocol
# refers to one. Nothing here declares a version, so none of these names survives the module that
# does.
READER_MODULE = """
def selects(config):
    return config["gate_policy"]["version"] in {"rl-curve/4", "rl-curve/5", "rl-curve/6"}
"""


def test_check_documented_records_accepts_a_record_and_a_protocol_the_code_declares(tmp_path):
    repo = docs_repo(tmp_path, {
        "docs/training.md": ("The watch records `service-failure/1` evidence beside the trial and\n"
                             "the gate replays the `train-curve/1` protocol.\n"),
        "verify/grading/service_liveness.py": WATCH_MODULE,
        "verify/training/train_curve_protocol.py": PROTOCOL_MODULE,
    })
    assert check_documented_records(repo) == []


def test_check_documented_records_reports_a_schema_version_no_module_declares(tmp_path):
    """The rot this group exists for: a bumped version leaves every sentence quoting the old one."""
    repo = docs_repo(tmp_path, {
        "docs/training.md": ("Read what the verifier recorded.\n\n"
                             "The watch records `service-failure/2` evidence beside the trial.\n"),
        "verify/grading/service_liveness.py": WATCH_MODULE,
    })
    assert check_documented_records(repo) == [
        "docs/training.md:3: documented record schema is declared by no module: service-failure/2"]


def test_check_documented_records_reads_a_version_span_version_by_version(tmp_path):
    """A page writing `rl-curve/4..6` states three names, and keeps the two the protocols declare."""
    repo = docs_repo(tmp_path, {
        "verify/README.md": "Curve protocols (`rl-curve/4..6`) are replayed by the gate.\n",
        "verify/training/rl/rl_curve_protocol.py": 'PROTOCOL = "rl-curve/4"\n',
        "verify/training/rl/rl_ppo_kl_curve_protocol.py": 'PROTOCOL = "rl-curve/6"\n',
    })
    assert check_documented_records(repo) == [
        "verify/README.md:1: documented record schema is declared by no module: rl-curve/5"]


def test_check_documented_records_reads_only_a_token_that_is_the_name(tmp_path):
    """A sample line a page quotes is prose about a record, not a second reference to one."""
    repo = docs_repo(tmp_path, {
        "docs/sol-audit.md": ("The reason reads `train-curve/1 status=FAIL failures=1 -> fail`,\n"
                              "and the job directory is `jobs/2026-01-01/`.\n"),
    })
    assert check_documented_records(repo) == []


def test_check_documented_records_does_not_accept_a_name_only_a_fixture_spells(tmp_path):
    repo = docs_repo(tmp_path, {
        "verify/README.md": "The funnel writes a `verifier-infrastructure-error/1` receipt.\n",
        "tests/test_grm_verifier_wiring.py": '_INFRA_RECEIPT = "verifier-infrastructure-error/1"\n',
    })
    assert check_documented_records(repo) == [
        "verify/README.md:1: documented record schema is declared by no module:"
        " verifier-infrastructure-error/1"]


def test_check_documented_records_does_not_accept_a_name_a_module_only_reads(tmp_path):
    """Deleting the module that declares a protocol is what retires it, caller lists or not."""
    repo = docs_repo(tmp_path, {
        "docs/training.md": "The preflight covers the frozen `rl-curve/5` assets.\n",
        "verify/training/rl/rl_perf_driver.py": READER_MODULE,
    })
    assert check_documented_records(repo) == [
        "docs/training.md:1: documented record schema is declared by no module: rl-curve/5"]


def test_check_documented_records_reports_a_module_whose_declarations_cannot_be_read(tmp_path):
    repo = docs_repo(tmp_path, {
        "docs/training.md": "The gate replays the `train-curve/1` protocol.\n",
        "verify/training/train_curve_protocol.py": 'PROTOCOL = "train-curve/1"\ndef broken(\n',
    })
    problems = check_documented_records(repo)
    assert len(problems) == 2
    assert problems[0].startswith(
        "verify/training/train_curve_protocol.py:2: module does not parse, so the records it"
        " declares cannot be read: ")
    assert problems[1].endswith("declared by no module: train-curve/1")


@pytest.mark.parametrize("token, records", [
    ("service-failure/1", ("service-failure/1",)),
    ("rl-curve/4..6", ("rl-curve/4", "rl-curve/5", "rl-curve/6")),
    ("rl-curve/6..4", ("rl-curve/4", "rl-curve/5", "rl-curve/6")),
    ("verify/grading/service_liveness.py", ()),
    ("tasks/infer-demo-1b", ()),
    ("rsibench-infra/rsibench-infra-lite", ()),
    ("RL-CURVE/5", ()),
    ("train-curve/1 status=FAIL", ()),
])
def test_documented_records_reads_the_names_a_token_states(token, records):
    assert documented_records(token) == records


# --- Documented contract fields ---------------------------------------------------------------

# The verifier that resolves a trial budget from a Harbor dataclass, and the contract helper that is
# handed a section and reads a key out of it: the two shapes a documented field is answered by.
VERIFIER_MODULE = """
def budget(trial):
    base = trial.verifier.override_timeout_sec or trial.verifier.timeout_sec
    return min(base, trial.verifier.max_timeout_sec or float("inf"))
"""
CONTRACT_MODULE = """
def compare(summary, workload):
    failures = []
    if summary.get("warmup_step_count") != workload["warmup_steps"]:
        failures.append("summary.warmup_step_count")
    return failures
"""
# A validator that accepts a section by enumerating its keys, which is the only place the repository
# spells the two settings a training run configuration may carry.
VALIDATOR_MODULE = """
def settings(runtime):
    block = runtime["training"]
    if set(block) - {"task_env", "driver_env"}:
        raise ValueError("runtime.training only accepts task_env/driver_env")
    return block
"""
# A reader whose only mention of two names is the method it calls: the diagnostic it reaches is a
# field of the trial, while `append` and `splitlines` are methods of whatever it holds.
METHOD_MODULE = """
def record(trial, failures):
    failures.append(trial.verifier.diagnostics.splitlines()[0])
    return failures
"""
# A trusted driver as this repository writes one: the block arrives as a parameter, and a field it
# owes is read through the helper that names the block declaring none of it, so the field appears in
# no subscript of the module reading it.
DRIVER_MODULE = """
def declared(block, field, where):
    if field not in block:
        raise ValueError(f"{where} declares no {field}: {sorted(block)}")
    return block[field]


def renderer(dataset):
    return declared(dataset, "tokenizer_files", "verifier config dataset")
"""
# The same two-argument shape with another callee: a string a module hands to some other helper is
# the block a refusal is to name, or a label, and not a field read out of anything.
LABELLED_MODULE = """
def load(dataset):
    block = json_object(dataset, "verifier config dataset")
    return render(block, "tokenizer_files")
"""
# A probe that prints its record from a format string, so the keys of that record appear in no
# Python mapping of the module that writes it.
PROBE_MODULE = """
def probe_command(submission_dir):
    return ('printf \\'{"size_bytes": %s, "sha256": "%s"}\\''
            f' $(wc -c <"{submission_dir}/layer") $(sha256sum "{submission_dir}/layer")')


def rejection(submission):
    return None if submission.get("size_bytes") else "no measured size"
"""
# A typed model as the schemas of this repository declare one: the fields of a contract block are
# class-level annotations, and the block is reached field by field by `model_validate` rather than by
# any subscript of the module, so the annotation is the only place the key is spelled at all.
MODEL_MODULE = """
class Calibration(BaseModel):
    method: str
    sample_count: int = 0


def admitted(calibration):
    return Calibration.model_validate(calibration)
"""
# A module that names a block through the constant it binds for it, the way the curve protocols name
# the block every refusal raised under it is built from, so that renaming the block moves the read
# and the refusal together. The lower-case binding beside the two constants is no constant at all.
BLOCK_MODULE = """
POLICY_BLOCK = "gate_policy"
RECEIPT = "admission"
contract = "verifier.scoring"


def version(config):
    return config[POLICY_BLOCK]["version"]
"""
# A second module handed that name rather than binding it: one route imports the constant and reads
# the block by the bare name, another reaches it on the module that binds it, and a third subscript
# stands on a parameter, which names no block at all.
HANDED_MODULE = """
from policy_blocks import POLICY_BLOCK
import policy_blocks as base


def receipt(config, section):
    policy = config[POLICY_BLOCK]
    return policy.get(base.RECEIPT, {}), config[section]
"""


def test_check_documented_fields_accepts_the_shapes_a_module_reads_a_field_by(tmp_path):
    repo = docs_repo(tmp_path, {
        "docs/evaluation.md": ("The trial budget comes from `verifier.timeout_sec`, raised by\n"
                               "`verifier.override_timeout_sec` and capped by `verifier.max_timeout_sec`.\n"
                               "The comparison names `summary.warmup_step_count` on a breach, and\n"
                               "`runtime.training.task_env` reaches the training job itself.\n"
                               "A tolerated exit records `submission.sha256`.\n"),
        "verify/grading/grm_verifier.py": VERIFIER_MODULE,
        "verify/training/sft/sft_performance_contract.py": CONTRACT_MODULE,
        "schemas/training_run.py": VALIDATOR_MODULE,
        "harbor_envs/agents.py": PROBE_MODULE,
    })
    assert check_documented_fields(repo) == []


@pytest.mark.parametrize("quoted, reported", [
    ("verifier.timeout_seconds", "verifier.timeout_seconds"),
    ("verifier.retired_timeout_sec", "verifier.retired_timeout_sec"),
    ("runtime.training.worker_env", "runtime.training.worker_env"),
    ("runtime.retired.task_env", "runtime.retired.task_env"),
])
def test_check_documented_fields_reports_a_field_no_module_reads(tmp_path, quoted, reported):
    """The rot this group exists for: a renamed field leaves the sentence quoting the old key."""
    repo = docs_repo(tmp_path, {
        "docs/evaluation.md": f"The trial budget comes from `{quoted}`.\n",
        "verify/grading/grm_verifier.py": VERIFIER_MODULE,
        "schemas/training_run.py": VALIDATOR_MODULE,
    })
    assert check_documented_fields(repo) == [
        f"docs/evaluation.md:1: documented contract field is read by no module: {reported}"]


def test_check_documented_fields_accepts_a_field_a_typed_model_declares(tmp_path):
    """The shape a validated block is read by: an annotation, and no subscript anywhere.

    A contract section handed to `model_validate` is reached field by field by the annotations of
    the model, so a guide quoting one of those fields is answered by the class body. A neighbouring
    name the model never declares is still reported, which is what keeps the reading to the fields.
    """
    repo = docs_repo(tmp_path, {
        "docs/training.md": ("The admitted thresholds record `calibration.method` and\n"
                             "`calibration.sample_count`, measured at `calibration.recorded_at`.\n"),
        "schemas/curve_assets.py": MODEL_MODULE,
    })
    assert check_documented_fields(repo) == [
        "docs/training.md:2: documented contract field is read by no module:"
        " calibration.recorded_at"]


def test_check_documented_fields_accepts_a_field_a_contract_records_for_its_reader(tmp_path):
    """The exemption the recorded ledger opens: a key an author may edit that changes no run.

    A contract records provenance, prose, and the digest of a twin of a staged file for whoever
    reads the contract, and the guide owes a sentence saying so - a sentence this group would
    otherwise report for as long as the field stays recorded. The ledger is keyed by the path, so a
    neighbouring field of the same section is reported as before.
    """
    repo = docs_repo(tmp_path, {
        "docs/training.md": ("The thresholds were calibrated as `gate_policy.calibration_source`\n"
                             "argues, and replayed `gate_policy.retry_count` times.\n")})
    recorded = {"gate_policy.calibration_source": "argued in prose for a reviewer"}
    assert check_documented_fields(repo, recorded) == [
        "docs/training.md:2: documented contract field is read by no module:"
        " gate_policy.retry_count"]


def test_check_documented_fields_answers_every_recorded_field_out_of_the_ledger(tmp_path):
    """The ledger this checkout ships, read as the default: every entry of it is answered.

    `tests/test_training_contract_reads.py` holds the entries to the contracts declaring them, to
    the guide explaining them, and to being read by nothing. What this case holds is the wiring: a
    guide may quote all of them at once, and without the default this group would report each one.
    """
    repo = docs_repo(tmp_path, {
        "docs/training.md": "".join(f"Recorded: `{entry}`.\n" for entry in RECORDED_FIELDS)})
    assert check_documented_fields(repo) == []


def test_check_documented_fields_does_not_accept_a_field_only_a_fixture_spells(tmp_path):
    repo = docs_repo(tmp_path, {
        "verify/README.md": "The rollout is bounded by `agentic_rollout.rollout_timeout_sec`.\n",
        "tests/test_verifier_phases.py": 'AR = {"agentic_rollout": {"rollout_timeout_sec": 7200}}\n',
    })
    assert check_documented_fields(repo) == [
        "verify/README.md:1: documented contract field is read by no module:"
        " agentic_rollout.rollout_timeout_sec"]


def test_check_documented_fields_reports_a_module_whose_reads_cannot_be_read(tmp_path):
    repo = docs_repo(tmp_path, {
        "docs/evaluation.md": "The trial budget comes from `verifier.timeout_sec`.\n",
        "verify/grading/grm_verifier.py": "def budget(trial\n",
    })
    problems = check_documented_fields(repo)
    assert len(problems) == 2
    assert problems[0].startswith(
        "verify/grading/grm_verifier.py:1: module does not parse, so the contract fields it reads"
        " cannot be read: ")
    assert problems[1].endswith("read by no module: verifier.timeout_sec")


def test_check_documented_fields_reads_every_page_and_names_each_reference(tmp_path):
    """One module answers for a field whatever page quotes it, and a stale one is named per line."""
    repo = docs_repo(tmp_path, {
        "docs/evaluation.md": "Budget: `verifier.timeout_sec`, cap: `verifier.cap_timeout_sec`.\n",
        "verify/README.md": "The cap is `verifier.cap_timeout_sec`.\n",
        "verify/grading/grm_verifier.py": VERIFIER_MODULE,
    })
    assert check_documented_fields(repo) == [
        "docs/evaluation.md:1: documented contract field is read by no module:"
        " verifier.cap_timeout_sec",
        "verify/README.md:1: documented contract field is read by no module:"
        " verifier.cap_timeout_sec"]


@pytest.mark.parametrize("token, fields", [
    ("verifier.timeout_sec", ("verifier.timeout_sec",)),
    ("gate_policy.assets.frozen.sha256", ("gate_policy.assets.frozen.sha256",)),
    ("verifier", ()),
    ("tests/verifier-config.json", ()),
    ("reward.json", ()),
    ("tasks/infer-demo-1b/runtimes/modal-baseline.json", ()),
    ("VERIFIER.TIMEOUT_SEC", ()),
    ("verifier.timeout_sec is 7200", ()),
    ("sys.executable", ()),
    ("schemas.build", ()),
])
def test_documented_fields_reads_the_path_a_token_states(token, fields):
    """`sys` and `schemas` are imported by the modules below, so both tokens are Python names."""
    assert documented_fields(token, {"sys", "schemas"}) == fields


def test_documented_fields_keeps_a_contract_section_that_shares_a_module_name(tmp_path):
    """Only the leading segment is matched against the imports: `environment` is still a section."""
    assert documented_fields("environment.gpu_types", {"harbor_envs", "json"}) == (
        "environment.gpu_types",)


def test_field_readers_answers_nothing_from_the_test_suite(tmp_path):
    repo = docs_repo(tmp_path, {
        "tests/test_verifier_phases.py": 'AR = {"agentic_rollout": {"rollout_timeout_sec": 1}}\n',
        "verify/grading/grm_verifier.py": VERIFIER_MODULE,
    })
    readers, imported, problems = field_readers(repo)
    assert len(readers) == 1 and problems == [] and imported == set()
    keys, bound = readers[0]
    assert "timeout_sec" in keys and "rollout_timeout_sec" not in keys and "trial" in bound


def reader_names() -> tuple[set[str], set[str]]:
    keys, bound, _ = module_field_names(
        ast.parse(VERIFIER_MODULE + CONTRACT_MODULE.replace("def compare", "def compare2")))
    return keys, bound


@pytest.mark.parametrize("path, answered", [
    ("verifier.timeout_sec", True),
    ("summary.warmup_step_count", True),
    ("trial.verifier.timeout_sec", True),
    ("summary.timed_steps_sec", False),
    ("summary.trial", False),
    ("workload.warmup_steps", True),
    ("summary.append", False),
    ("summary.get", False),
])
def test_field_read_requires_the_leaf_as_a_key_and_the_sections_as_names(path, answered):
    """A bound name answers for a section but never for the key a path ends in.

    A method the module calls is no key either: the fixture spells both `failures.append` and
    `summary.get`, so a path ending in one of those names is answered by nothing even though the
    section above it is a parameter the module takes.
    """
    assert field_read(path, *reader_names()) is answered


def test_module_field_names_reads_an_attribute_under_a_method_but_not_the_method():
    """The attribute below a call is still a key: only the name in the `func` position is dropped.

    `trial.verifier.diagnostics.splitlines()` reaches a field of the trial through two attributes
    and then calls a method of the string it ends at, so both sections and the leaf stay readable
    while the method name answers for nothing.
    """
    keys, bound, _ = module_field_names(ast.parse(METHOD_MODULE))
    assert {"verifier", "diagnostics"} <= keys
    assert not {"splitlines", "append"} & keys
    assert {"trial", "failures"} <= bound


def test_module_field_names_still_reads_the_key_a_get_call_names():
    """The narrowing drops `get` itself, not the key the call reads through it."""
    keys, _, _ = module_field_names(ast.parse(CONTRACT_MODULE))
    assert {"warmup_step_count", "warmup_steps"} <= keys
    assert "get" not in keys


def test_module_field_names_reads_the_field_a_declared_call_names():
    """The read a trusted driver makes where a refusal has to name the block: the key is the second
    argument, the way the key a `get` call reads is its first.

    Nothing else of the call answers for a key - not the helper's own name, and not the block it is
    handed to put in front of the field - and the block itself stays a bound name, as a parameter is.
    """
    keys, bound, _ = module_field_names(ast.parse(DRIVER_MODULE))
    assert "tokenizer_files" in keys
    assert not {"declared", "sorted", "verifier config dataset"} & keys
    assert {"dataset", "block", "field", "where"} <= bound


def test_module_field_names_reads_the_key_a_typed_model_declares_as_an_annotation():
    """A class-level annotation is a key, because nothing else of the module spells that field.

    `Calibration.model_validate(block)` reaches `method` and `sample_count` without a subscript or
    an attribute read anywhere in the module, so the annotations are the whole reading. The call
    itself stays dropped, the way every other method name is.
    """
    keys, bound, _ = module_field_names(ast.parse(MODEL_MODULE))
    assert {"method", "sample_count"} <= keys
    assert not {"model_validate", "Calibration", "BaseModel"} & keys
    assert "calibration" in bound


def test_constant_spellings_reads_the_string_each_top_level_constant_binds():
    """What a name stands for, which no subscript spelling that name can say on its own.

    A lower-case binding is no constant: the reading answers for the names a module publishes as
    constants, and the spelling of a local or a module-level variable is whatever last ran.
    """
    assert constant_spellings(ast.parse(BLOCK_MODULE)) == {
        "POLICY_BLOCK": {"gate_policy"}, "RECEIPT": {"admission"}}
    assert constant_spellings(ast.parse(HANDED_MODULE)) == {}


def test_module_field_names_reads_the_block_a_constant_spells_rather_than_the_constant():
    """A block named through a constant is read as the block, so a module that stopped spelling the
    name in a literal still answers for the fields it reads out of it.

    Nothing answers under the name of the constant, which is no key any contract declares: the
    binding itself is a name the module holds, the way every assignment is.
    """
    keys, bound, _ = module_field_names(ast.parse(BLOCK_MODULE))
    assert "gate_policy" in keys and "POLICY_BLOCK" not in keys
    assert "POLICY_BLOCK" in bound
    assert field_read("gate_policy.version", keys, bound) is True


def test_module_field_names_reads_a_block_whose_constant_another_module_binds():
    """The spelling and the read are rarely in one module - a protocol binds the name and the
    protocols built on it are handed it - so the spellings of a whole checkout answer for a key.

    Both routes a handed name arrives by are read: the bare name an importing module spells, and the
    attribute a module reaches on the one that binds it. The premise is that a module subscripting
    with a constant name has that name in scope, so the mapping is merged rather than resolved
    through the imports; a name no module binds, such as the parameter the third subscript stands
    on, answers for nothing either way.
    """
    spelled = constant_spellings(ast.parse(BLOCK_MODULE))
    keys, bound, _ = module_field_names(ast.parse(HANDED_MODULE), spelled)
    assert {"gate_policy", "admission"} <= keys
    assert "section" not in keys and "section" in bound
    # Without the spellings of the module that binds them, this module names neither block.
    alone, _, _ = module_field_names(ast.parse(HANDED_MODULE))
    assert not {"gate_policy", "admission"} & alone


def test_field_readers_answers_for_a_block_one_module_binds_and_another_reads(tmp_path):
    """The whole reading end to end: one module publishes the name, the other reads the block by it,
    and a guide quoting a field of that block is answered rather than reported."""
    repo = docs_repo(tmp_path, {
        "docs/training.md": "The receipt is `gate_policy.admission` and the pin `gate_policy.version`.\n",
        "verify/training/policy_blocks.py": BLOCK_MODULE,
        "verify/training/handed_blocks.py": HANDED_MODULE,
    })
    assert check_documented_fields(repo) == []


def test_field_readers_leaves_out_the_modules_a_caller_skips(tmp_path):
    """A caller walking a published contract skips the module carrying the ledger of fields that
    walk cannot answer for, which would otherwise answer for every entry the ledger names."""
    repo = docs_repo(tmp_path, {
        "verify/training/policy_blocks.py": BLOCK_MODULE,
        "verify/training/handed_blocks.py": HANDED_MODULE,
    })
    assert len(field_readers(repo)[0]) == 2
    readers, _, problems = field_readers(repo, skip=("verify/training/policy_blocks.py",))
    assert problems == [] and len(readers) == 1
    # The skipped module takes its constant spellings with it, so the block it named is unread.
    assert not {"gate_policy", "admission"} & readers[0][0]


def test_module_field_names_does_not_read_the_second_argument_of_every_call():
    """The narrowing that keeps the shape above from answering for any word a module passes along.

    A helper outside `FIELD_CALLS` is handed the name of a block to report, or a label, or a path -
    none of which is a field the module reads - so only the helper named for the read is read.
    """
    keys, bound, _ = module_field_names(ast.parse(LABELLED_MODULE))
    assert not {"tokenizer_files", "verifier config dataset"} & keys
    assert {"dataset", "block"} <= bound


def test_check_documented_fields_accepts_a_field_a_driver_reads_by_naming_its_block(tmp_path):
    """The shape matters because it is the one no required-field check covers: `tokenizer_files` is
    pinned only by a contract selecting that renderer, so the module reading it through the helper
    is the only module of the checkout spelling it at all."""
    repo = docs_repo(tmp_path, {
        "docs/training.md": "The renderer verifies `dataset.tokenizer_files` before it renders.\n",
        "verify/training/sft/sft_train_driver.py": DRIVER_MODULE,
    })
    assert check_documented_fields(repo) == []


def test_check_documented_fields_does_not_accept_a_field_named_after_a_called_method(tmp_path):
    """A sentence whose leaf is a method of something is reported, not answered by every caller."""
    repo = docs_repo(tmp_path, {
        "docs/evaluation.md": ("The verdict carries `verifier.diagnostics`, trimmed by\n"
                               "`verifier.splitlines` and collected into `summary.append`.\n"),
        "verify/grading/grm_verifier.py": METHOD_MODULE,
    })
    assert check_documented_fields(repo) == [
        "docs/evaluation.md:2: documented contract field is read by no module: verifier.splitlines",
        "docs/evaluation.md:2: documented contract field is read by no module: summary.append"]


@pytest.mark.parametrize("path", ["timeout_sec.verifier", "trial.override_timeout_sec"])
def test_field_read_answers_for_a_path_a_module_only_handles_both_halves_of(path):
    """The documented limit: the reading proves the names, not that the chain resolves.

    `verifier` is an attribute of the dataclass and `timeout_sec` a key of it, so the reversed path
    is answered too, and a parameter named `trial` answers as the section of any key the module
    reaches. Following a section into the helper it is passed to would take the dataflow this
    reading refuses, so the group answers rather than reports here.
    """
    assert field_read(path, *reader_names()) is True


# --- Documented module constants ---------------------------------------------------------------

# The gate module as the guides point at it: the one definition of the verdicts it refuses to score,
# an annotated budget beside it, and a pair bound in one statement.
GATE_MODULE = """
NON_SCOREABLE_STATUSES = frozenset({"INFRA_ERROR", "CANCELLED"})
RETRY_LIMIT: int = 3
CURVE_FLOOR, CURVE_CEILING = 1, 9
lowercase_default = "pass"


def scoreable(status):
    LOCAL_LIMIT = RETRY_LIMIT
    return status not in NON_SCOREABLE_STATUSES and LOCAL_LIMIT > 0
"""


def test_check_documented_constants_accepts_the_assignments_the_named_module_binds(tmp_path):
    """Every top-level binding shape answers, while one made inside a function does not: a reader
    sent to a constant has to find it on the surface of the module the quote names."""
    repo = docs_repo(tmp_path, {
        "verify/README.md": ("Unscoreable verdicts are `rl_gate.NON_SCOREABLE_STATUSES`, retried up\n"
                             "to `rl_gate.RETRY_LIMIT` times between `rl_gate.CURVE_FLOOR` and\n"
                             "`rl_gate.CURVE_CEILING`.\n"),
        "verify/training/rl_gate.py": GATE_MODULE,
    })
    assert check_documented_constants(repo) == []


@pytest.mark.parametrize("quoted, problem", [
    ("rl_gate.SCOREABLE_STATUSES", "documented constant is bound by no rl_gate.py:"
                                   " rl_gate.SCOREABLE_STATUSES"),
    ("rl_gate.LOCAL_LIMIT", "documented constant is bound by no rl_gate.py: rl_gate.LOCAL_LIMIT"),
    ("gate_policy.NON_SCOREABLE_STATUSES", "documented constant names no module of this repository:"
                                           " gate_policy.NON_SCOREABLE_STATUSES"),
])
def test_check_documented_constants_reports_a_renamed_constant_or_module(tmp_path, quoted, problem):
    """The rot this group exists for, reported as whichever half of the quote is gone."""
    repo = docs_repo(tmp_path, {
        "verify/README.md": f"Unscoreable verdicts are `{quoted}`.\n",
        "verify/training/rl_gate.py": GATE_MODULE,
    })
    assert check_documented_constants(repo) == [f"verify/README.md:1: {problem}"]


def test_check_documented_constants_leaves_the_bare_upper_case_names_a_guide_quotes_unread(tmp_path):
    """What the qualified spelling buys: a guide quotes environment variables, receipt statuses,
    SKUs, and keywords of upstream tools as bare upper-case tokens, which no module binds, so
    reading those as constants would report sentences that are perfectly current. The last quote
    here is a name the module does bind, and it stays unread too: only the module half decides."""
    repo = docs_repo(tmp_path, {
        "docs/running.md": ("Set `RSIBENCH_SMOKE=1` for a wiring check; `TIMED_OUT` and\n"
                            "`INFRA_ERROR` are not scoreable, `NVIDIA_H20` is the SKU, and a\n"
                            "`FROM` directive takes the digest verbatim. `NON_SCOREABLE_STATUSES`\n"
                            "names them all.\n"),
        "verify/training/rl_gate.py": GATE_MODULE,
    })
    assert check_documented_constants(repo) == []


def test_check_documented_constants_reads_every_page_and_answers_from_the_test_suite(tmp_path):
    """A fixture cannot stand in for a module that retired a name, because the quote states which
    module binds it, so the tests guide may point at a constant of its own modules."""
    repo = docs_repo(tmp_path, {
        "tests/README.md": "The window comes from `test_instruction_template.WINDOW`.\n",
        "verify/README.md": "Unscoreable verdicts are `rl_gate.NON_SCOREABLE_STATUSES`.\n",
        "tests/test_instruction_template.py": "WINDOW = 4096\n",
        "verify/training/rl_gate.py": GATE_MODULE,
    })
    assert check_documented_constants(repo) == []


def test_check_documented_constants_reports_a_module_whose_bindings_cannot_be_read(tmp_path):
    repo = docs_repo(tmp_path, {
        "verify/README.md": "Unscoreable verdicts are `rl_gate.NON_SCOREABLE_STATUSES`.\n",
        "verify/training/rl_gate.py": "NON_SCOREABLE_STATUSES = frozenset(\n",
    })
    problems = check_documented_constants(repo)
    assert len(problems) == 2
    assert problems[0].startswith(
        "verify/training/rl_gate.py:1: module does not parse, so the constants it binds cannot be"
        " read: ")
    assert problems[1].endswith("names no module of this repository: rl_gate.NON_SCOREABLE_STATUSES")


def test_check_documented_constants_names_a_module_and_a_document_absent_from_the_working_tree(tmp_path):
    """A file deleted with `rm` instead of `git rm` is reported, not raised out of the run, and the
    module it was is then one no quote can be answered by."""
    repo = docs_repo(tmp_path, {
        "verify/README.md": "Unscoreable verdicts are `rl_gate.NON_SCOREABLE_STATUSES`.\n",
        "docs/development.md": "The exemptions are `check_repo_health.NON_ENGLISH_EXEMPTIONS`.\n",
        "verify/training/rl_gate.py": GATE_MODULE,
    })
    (tmp_path / "verify/training/rl_gate.py").unlink()
    (tmp_path / "docs/development.md").unlink()
    assert check_documented_constants(repo) == [
        "verify/training/rl_gate.py: tracked module is unreadable in the working tree:"
        " No such file or directory",
        "docs/development.md: tracked document is unreadable in the working tree:"
        " No such file or directory",
        "verify/README.md:1: documented constant names no module of this repository:"
        " rl_gate.NON_SCOREABLE_STATUSES"]


def test_bound_constants_keys_a_module_that_binds_nothing_and_merges_a_shared_name(tmp_path):
    """A module with no constant still answers for its own name, which is what keeps a renamed
    module apart from a renamed constant, and two modules of one name answer together."""
    repo = docs_repo(tmp_path, {
        "verify/resources.py": "def gpus():\n    return 8\n",
        "tasks/infer-demo-1b/environment/build.py": "RECIPE_NAME = 'demo'\n",
        "tasks/train-demo-1b/environment/build.py": "SEQUENCE_LENGTH = 4096\n",
    })
    bound, problems = bound_constants(repo)
    assert problems == [] and bound["resources"] == set()
    assert bound["build"] == {"RECIPE_NAME", "SEQUENCE_LENGTH"}


@pytest.mark.parametrize("token, constants", [
    ("rl_gate.NON_SCOREABLE_STATUSES", (("rl_gate", "NON_SCOREABLE_STATUSES"),)),
    ("check_repo_health.CANARY", (("check_repo_health", "CANARY"),)),
    ("NON_SCOREABLE_STATUSES", ()),
    ("RSIBENCH_SMOKE", ()),
    ("rl_gate.NON_SCOREABLE_STATUSES is empty", ()),
    ("verify/training/rl_gate.py", ()),
    ("verifier.timeout_sec", ()),
    ("FP8.E4M3", ()),
    ("Guide.PHASES", ()),
    ("rl_gate.scoreable", ()),
])
def test_documented_constants_reads_the_qualified_name_a_token_states(token, constants):
    """`FP8.E4M3` and `Guide.PHASES` state no module: every module here is named in lower case, so
    a value and a class attribute stay out of a reading about module constants."""
    assert documented_constants(token) == constants


# --- Callables the checkout names --------------------------------------------------------------

# A verifier as a route defines one: an entry point the base class calls, the helper it calls, a
# method reached through an attribute of an object rather than a bare name, and a validator pydantic
# calls under no name at all.
INFER_ROUTE_MODULE = """
from pydantic import BaseModel, model_validator


class Report(BaseModel):
    @model_validator(mode="after")
    def complete(self):
        return self


class InferVerifier:
    def __init__(self, environment):
        self.environment = environment

    async def _verify_impl(self, config):
        def tail(text):
            return text[-10:]

        await self.collect_artifacts()
        return tail(await self.environment.read_log())

    async def collect_artifacts(self):
        return Report()
"""
DEAD_HELPER = """
    async def _run_trusted_command(self, command, name):
        return await self.environment.exec(command)
"""


def callables_repo(root: Path, modules: dict[str, str]) -> Repo:
    """Materialize a checkout of modules alone: this group reads no documentation."""
    return fake_repo(root, {name: (text, REGULAR_MODE) for name, text in modules.items()})


def route_files(extra: str = "") -> dict[str, str]:
    """The route and what names its way in: the base class calls the method the route defines, and
    the suite drives the base class, which is how a checkout names an entry point at all."""
    return {
        "verify/inference/infer_verifier.py": INFER_ROUTE_MODULE + extra,
        "verify/grading/grm_verifier.py": ("class GrmGradedVerifier:\n"
                                           "    async def verify(self, config):\n"
                                           "        return await self._verify_impl(config)\n"),
        "tests/test_grm_verifier_wiring.py": ("from verify.grading.grm_verifier import"
                                              " GrmGradedVerifier\n\n\n"
                                              "def test_wiring():\n"
                                              "    assert GrmGradedVerifier().verify({})\n"),
    }


def test_check_callables_accepts_a_route_whose_every_helper_is_reached(tmp_path):
    """The four ways a callable is named, all of which a reader can follow: the base class calls
    the entry point by attribute, the entry point calls its own helper, a method of another object
    is reached through that object, and a validator is handed to pydantic by its decorator."""
    assert check_callables(callables_repo(tmp_path, route_files()), exemptions={}) == []


def test_check_callables_reports_a_method_nothing_reaches(tmp_path):
    """The rot this group exists for: a helper that keeps parsing and keeps reading as part of the
    route it sits in long after its last caller went."""
    repo = callables_repo(tmp_path, route_files(DEAD_HELPER))
    assert check_callables(repo, exemptions={}) == [
        "verify/inference/infer_verifier.py:25: method is named nowhere in this checkout, so"
        " nothing reaches it: InferVerifier._run_trusted_command"]


def test_check_callables_reports_a_module_level_function_nothing_reaches(tmp_path):
    """A function is reported under its own name, a method under the class that owns it, so the
    report says where to look without a reader having to open the file first."""
    repo = callables_repo(tmp_path, {
        "scripts/release/build_standalone_bundle.py": ("def stage_data(path):\n"
                                                       "    return path\n\n\n"
                                                       "def copy_grm_bundle(path):\n"
                                                       "    return path\n"),
        "tests/test_standalone_bundle.py": "from scripts.release.build_standalone_bundle import"
                                           " stage_data\n",
    })
    assert check_callables(repo, exemptions={}) == [
        "scripts/release/build_standalone_bundle.py:5: function is named nowhere in this checkout,"
        " so nothing reaches it: copy_grm_bundle"]


def test_check_callables_answers_from_a_call_the_test_suite_makes(tmp_path):
    """Most of these modules are driven by the suite and by nothing else in the checkout, so a call
    a test makes answers: what the group reports is a helper nothing reaches at all."""
    repo = callables_repo(tmp_path, {
        "verify/training/rl_gate.py": "def evaluate_gate(curve):\n    return curve\n",
        "tests/test_rl_gate.py": ("from verify.training import rl_gate\n\n\n"
                                  "def test_gate():\n"
                                  "    assert rl_gate.evaluate_gate([])\n"),
    })
    assert check_callables(repo, exemptions={}) == []


def test_check_callables_reads_no_definition_out_of_a_task_tree_or_the_suite(tmp_path):
    """A task environment patches an upstream framework, which calls the methods it defines from
    outside this checkout, and pytest calls a test by collecting it: holding either to a reference
    the checkout makes would report modules that are doing exactly their job."""
    repo = callables_repo(tmp_path, {
        "tasks/train-demo-1b/environment/recipe_pipeline.py":
            "class TwoStageP2PCommunicator:\n    def _communicate_shapes(self, tensor):\n"
            "        return tensor\n",
        "tests/test_training_payload.py": "def test_payload():\n    assert True\n",
    })
    assert check_callables(repo, exemptions={}) == []


def test_check_callables_leaves_a_nested_function_and_a_dunder_unread(tmp_path):
    """A function defined inside another body is handed over where it is defined, and the
    interpreter calls a dunder by protocol: neither has a name some other module could spell."""
    defined = defined_callables(ast.parse(INFER_ROUTE_MODULE))
    assert [(name, owner) for name, _, owner in defined] == [
        ("_verify_impl", "InferVerifier"), ("collect_artifacts", "InferVerifier")]
    assert check_callables(callables_repo(tmp_path, route_files()), exemptions={}) == []


@pytest.mark.parametrize("decorator, reported", [
    ("model_validator(mode='after')", False),
    ("field_validator('status')", False),
    ("model_serializer(mode='wrap')", False),
    ("pydantic.model_validator(mode='after')", False),
    ("property", True),
    ("staticmethod", True),
])
def test_check_callables_exempts_only_the_decorators_that_hand_a_callable_to_pydantic(
        tmp_path, decorator, reported):
    """`property` and `staticmethod` leave the name a caller still writes, so a dead one among
    those is reported; a validator or a serializer is called by pydantic under no name at all."""
    repo = callables_repo(tmp_path, {
        "verify/training/rl/rl_curve_protocol.py": (
            "class FrozenDatum:\n"
            f"    @{decorator}\n"
            "    def aligned(self):\n"
            "        return True\n"),
    })
    problems = check_callables(repo, exemptions={})
    assert bool(problems) is reported
    assert problems == ([
        "verify/training/rl/rl_curve_protocol.py:3: method is named nowhere in this checkout, so"
        " nothing reaches it: FrozenDatum.aligned"] if reported else [])


def test_check_callables_leaves_an_exempt_vendored_module_unread_but_still_answering(tmp_path):
    """A vendored module answers to the command line it ships with, not to this checkout, so its
    own callables are left unread - while the calls it makes still answer for everything else."""
    repo = callables_repo(tmp_path, {
        "verify/inference/vendored_bench_serving.py": ("from verify.resources import payload_file\n"
                                                       "\n\ndef set_global_args(args):\n"
                                                       "    return payload_file(args)\n"),
        "verify/resources.py": "def payload_file(name):\n    return name\n",
    })
    assert check_callables(repo, exemptions=dict(UNREACHED_EXEMPTIONS)) == []


def test_check_callables_reports_an_exemption_that_names_no_tracked_module(tmp_path):
    """The allowlist shrinks when a vendored file goes, the way the language exemptions do."""
    repo = callables_repo(tmp_path, {"verify/resources.py": "def gpus():\n    return 8\n"})
    assert check_callables(repo, exemptions={"verify/inference/retired.py": "vendored"}) == [
        "verify/resources.py:1: function is named nowhere in this checkout, so nothing reaches it:"
        " gpus",
        "scripts/release/check_repo_health.py: unreached-callable exemption"
        " 'verify/inference/retired.py' names no tracked module of this repository; remove it from"
        " UNREACHED_EXEMPTIONS"]


def test_check_callables_reports_a_module_it_cannot_read_once(tmp_path):
    """An unparsed module hides both the callables it defines and the references it makes, so it is
    named once and the group goes on reading the rest."""
    repo = callables_repo(tmp_path, {
        "verify/inference/infer_verifier.py": "class InferVerifier:\n    async def collect(self\n",
        "verify/resources.py": "def gpus():\n    return 8\n",
    })
    problems = check_callables(repo, exemptions={})
    assert len(problems) == 2
    assert problems[0].startswith("verify/inference/infer_verifier.py:2: module does not parse, so"
                                  " the names it refers to cannot be read: ")
    assert problems[1] == ("verify/resources.py:1: function is named nowhere in this checkout, so"
                           " nothing reaches it: gpus")


def test_referenced_names_reads_an_import_but_not_a_string(tmp_path):
    """An import is how a route re-exports a helper it never calls itself; a string is not read at
    all, or the wording of a log message would answer for a helper that lost its last caller."""
    trees, problems = tracked_modules(callables_repo(tmp_path, {
        "verify/inference/__init__.py": "from verify.inference.clean_benchmark import run_window\n",
        "verify/resources.py": "LOG = 'collect_artifacts failed'\n",
    }))
    assert problems == []
    assert "run_window" in referenced_names(trees)
    assert "collect_artifacts" not in referenced_names(trees)


# --- Task contract checks --------------------------------------------------------------------


def task_problems(root: Path, *, config: dict | None = None,
                  files: dict[str, tuple[str, int | None]] | None = None) -> list[str]:
    layout = task_files(config) if files is None else files
    return check_tasks(fake_repo(root, layout))


def test_check_tasks_accepts_the_synthetic_public_contract(tmp_path):
    assert task_problems(tmp_path) == []


def test_check_tasks_requires_at_least_one_task(tmp_path):
    repo = fake_repo(tmp_path, {"README.md": ("# Title\n", REGULAR_MODE)})
    assert check_tasks(repo) == ["tasks/: no tracked task.yaml found"]


@pytest.mark.parametrize("mutate, fragment", [
    (lambda c: c["task"].__setitem__("name", "rsibench/other"), "task.name must be rsibench/infer-demo-1b"),
    (lambda c: c["task"].__setitem__("version", " "), "task.version must not be empty"),
    (lambda c: c.__setitem__("schema_version", ""), "schema_version must not be empty"),
    (lambda c: c["environment"].__setitem__("gpu_types", ["NVIDIA_H200"]),
     "environment.gpu_types must declare exactly [NVIDIA_H20]"),
    (lambda c: c["environment"].__setitem__("gpus", 0),
     "environment.gpus disagrees with environment.gpu_types"),
    (lambda c: c["environment"].__setitem__("nodes", 0), "environment.nodes must be a positive integer"),
    (lambda c: c["environment"].__setitem__("gpus", -1),
     "environment.gpus must be a nonnegative integer"),
    (lambda c: c["verifier"]["environment"].__setitem__("gpus", 2),
     "verifier.environment.gpus disagrees with verifier.environment.gpu_types"),
    (lambda c: c["verifier"]["environment"].__setitem__("mounts", ["/scratch/private"]),
     "verifier.environment mount is outside /mnt/rsibench"),
    (lambda c: c["environment"].__setitem__("mounts", ["/mnt/rsibenchmark/demo"]),
     "environment mount is outside /mnt/rsibench"),
    (lambda c: c["verifier"].__setitem__("environment_mode", "shared"),
     "verifier.environment_mode must stay 'separate'"),
    (lambda c: c["platforms"]["modal"].__setitem__("image", "docker.io/demo/engine:latest"),
     "platforms.modal.image must pin a public registry digest"),
    (lambda c: c["platforms"]["modal"].__setitem__("image", f"registry.internal/demo@sha256:{'c' * 64}"),
     "platforms.modal.image must pin a public registry digest"),
    (lambda c: c["platforms"]["modal"]["model"].__setitem__("revision", "main"),
     "platforms.modal.model.revision must pin a 40-character commit"),
    (lambda c: c["platforms"]["modal"]["model"].__setitem__("repository", "Model-FP8"),
     "platforms.modal.model.repository must be an upstream '<org>/<name>' path"),
    (lambda c: c["platforms"]["modal"]["model"].__setitem__("manifest_sha256", "e" * 64),
     "platforms.modal.model manifest_sha256 does not match the manifest content"),
    (lambda c: c["platforms"]["modal"]["data"].__setitem__("manifest", "runtimes/absent.json"),
     "platforms.modal.data manifest is missing or untracked"),
    (lambda c: c["platforms"]["modal"]["data"].__setitem__("mount", "/mnt/other/data"),
     "platforms.modal.data mount is outside /mnt/rsibench"),
    (lambda c: c["platforms"]["modal"]["data"].__setitem__("volume", ""),
     "platforms.modal.data has no volume name"),
    (lambda c: c["platforms"]["modal"].pop("data"),
     "platforms.modal.data has no manifest path"),
    (lambda c: c["verifier"]["scoring"]["performance_baseline"].__setitem__("output_throughput", 0),
     "performance_baseline.output_throughput must be a positive baseline denominator"),
    (lambda c: c["verifier"]["scoring"]["performance_baseline"].__setitem__("unit", ""),
     "verifier.scoring.performance_baseline.unit must not be empty"),
    (lambda c: c["verifier"]["scoring"].__setitem__("layer_artifact", "layer.tar.gz"),
     "oracle solution must produce layer.tar.gz"),
    (lambda c: c["platforms"]["modal"].__setitem__("setup", "runtimes/absent-setup.sh"),
     "image setup script is missing or untracked"),
    (lambda c: c["platforms"]["modal"].__setitem__("baseline", "runtimes/absent-baseline.json"),
     "recorded platform baseline is missing or untracked"),
])
def test_check_tasks_reports_contract_regressions(tmp_path, mutate, fragment):
    config = task_config()
    mutate(config)
    problems = task_problems(tmp_path, config=config)
    assert any(fragment in problem for problem in problems), problems


@pytest.mark.parametrize("name, replacement, mode, fragment", [
    ("solution/solve.sh", SOLVE_SCRIPT, REGULAR_MODE, "must be tracked as executable (mode 100755)"),
    ("solution/solve.sh", SOLVE_SCRIPT.replace("set -euo pipefail\n", ""), EXECUTABLE_MODE,
     "must enable 'set -euo pipefail'"),
    ("solution/solve.sh", SOLVE_SCRIPT.replace("#!/usr/bin/env bash", "#!/bin/sh"), EXECUTABLE_MODE,
     "must start with a bash shebang"),
    ("solution/solve.sh", SOLVE_SCRIPT.replace("submit_oci.tar.gz", "layer.tar.gz"), EXECUTABLE_MODE,
     "oracle solution must produce submit_oci.tar.gz"),
    ("environment/launch.sh", LAUNCH_SCRIPT, REGULAR_MODE, "must be tracked as executable (mode 100755)"),
    ("runtimes/open-setup.sh", SETUP_SCRIPT.replace("set -euo pipefail\n", ""), REGULAR_MODE,
     "must enable 'set -euo pipefail'"),
    ("runtimes/open-model.json", "{not json", REGULAR_MODE, "runtime artifact is not valid JSON"),
])
def test_check_tasks_reports_script_and_artifact_regressions(tmp_path, name, replacement, mode, fragment):
    files = task_files()
    files[f"tasks/{TASK_ID}/{name}"] = (replacement, mode)
    problems = task_problems(tmp_path, files=files)
    assert any(fragment in problem for problem in problems), problems


def test_check_tasks_reports_invalid_frozen_manifest(tmp_path):
    files = task_files()
    broken = deepcopy(MODEL_MANIFEST)
    broken["total_bytes"] = 4096
    config = task_config()
    config["platforms"]["modal"]["model"]["manifest_sha256"] = digest(broken)
    files[f"tasks/{TASK_ID}/task.yaml"] = (yaml.safe_dump(config, sort_keys=False), REGULAR_MODE)
    files[f"tasks/{TASK_ID}/runtimes/open-model.json"] = (json.dumps(broken, indent=2), REGULAR_MODE)
    problems = task_problems(tmp_path, files=files)
    assert problems == [f"tasks/{TASK_ID}/runtimes/open-model.json: platforms.modal.model manifest is not a "
                        "valid frozen asset manifest: Asset total_bytes does not match the file list"]


@pytest.mark.parametrize("removed", ["task.toml", "instruction.md", "tests/verifier-config.json"])
def test_check_tasks_reports_missing_compiled_artifacts_with_build_hint(tmp_path, removed):
    files = {name: value for name, value in task_files().items()
             if name != f"tasks/{TASK_ID}/{removed}"}
    problems = task_problems(tmp_path, files=files)
    assert problems == [f"tasks/{TASK_ID}/{removed}: compiled task artifact is absent; "
                        "run 'python -m schemas.build tasks/*/' to compile it"]


def test_check_task_reports_untracked_contract_without_reading_it(tmp_path):
    files = task_files()
    files[f"tasks/{TASK_ID}/task.yaml"] = ("not: [valid", None)
    # A task whose contract is untracked is reported rather than parsed, so no YAML error escapes.
    assert check_task(fake_repo(tmp_path, files), TASK_ID) == [
        f"tasks/{TASK_ID}/task.yaml: authoritative task contract is missing or untracked"]


@pytest.mark.parametrize("content, cause", [
    ("task: [unterminated\n", "invalid YAML: expected ',' or ']', but got '<stream end>' "
                              "(line 2, column 1), while parsing a flow sequence from line 1"),
    ("- a sequence, not a mapping\n", "top level must be a mapping, got list."),
    ("task:\n  name: a\n  name: b\n", "Duplicate key 'name' (line 3)."),
    ("task: &shared\n  name: a\n", "YAML anchor '&shared' is forbidden (line 1)."),
])
def test_check_tasks_reports_a_contract_that_does_not_parse(tmp_path, content, cause):
    """Why the contract does not load is named: an author cannot fix 'it does not load'."""
    files = task_files()
    files[f"tasks/{TASK_ID}/task.yaml"] = (content, REGULAR_MODE)
    problems = task_problems(tmp_path, files=files)
    assert problems == [f"tasks/{TASK_ID}/task.yaml: authoritative task contract does not load as "
                        f"a strict YAML mapping: {cause}"]
    # One problem stays one line, which is what the report and its consumers in CI read.
    assert "\n" not in problems[0]


@pytest.mark.parametrize("mutate, problem", [
    (lambda c: c.__setitem__("environment", "linux-h20"), "environment must be a mapping, not str"),
    (lambda c: c["verifier"].__setitem__("environment", ["h20"]),
     "verifier.environment must be a mapping, not list"),
    (lambda c: c["verifier"].__setitem__("scoring", "sol"), "verifier.scoring must be a mapping, not str"),
    (lambda c: c["platforms"].__setitem__("modal", "modal"), "platforms.modal must be a mapping, not str"),
    (lambda c: c["platforms"]["modal"].__setitem__("model", "Demo/Model-FP8"),
     "platforms.modal.model must be a mapping, not str"),
    (lambda c: c["platforms"]["modal"].__setitem__("extra_models", ["Demo/Draft-FP8"]),
     "platforms.modal.extra_models[0] must be a mapping, not str"),
    (lambda c: c["platforms"]["modal"].__setitem__("extra_models", "Demo/Draft-FP8"),
     "platforms.modal.extra_models must be a list, not str"),
    (lambda c: c["platforms"]["modal"].__setitem__("data", ["demo-data"]),
     "platforms.modal.data must be a mapping, not list"),
    (lambda c: c["verifier"]["environment"].__setitem__("mounts", {"demo": "/mnt/rsibench/demo"}),
     "verifier.environment.mounts must be a list, not dict"),
])
def test_check_tasks_names_a_contract_node_of_the_wrong_shape(tmp_path, mutate, problem):
    """A node of another shape is named once instead of raising from the first attribute lookup."""
    config = task_config()
    mutate(config)
    problems = task_problems(tmp_path, config=config)
    assert f"tasks/{TASK_ID}/task.yaml: {problem}" in problems, problems


def test_check_tasks_reports_a_quoted_mount_list_once_not_once_per_character(tmp_path):
    config = task_config()
    config["environment"]["mounts"] = "/mnt/rsibench/demo"
    assert task_problems(tmp_path, config=config) == [
        f"tasks/{TASK_ID}/task.yaml: environment.mounts must be a list, not str"]


def test_check_tasks_keeps_checking_the_other_tasks_after_a_malformed_contract(tmp_path):
    """One contract the checker cannot read must not hide the contract problems of another task."""
    malformed = task_config()
    malformed["verifier"]["scoring"] = "sol"
    second = training_task_config()
    second["verifier"]["scoring"]["performance_baseline"]["steps_per_hour"] = 0
    problems = check_tasks(fake_repo(tmp_path, task_files(malformed) | training_task_files(second)))
    assert problems == [
        f"tasks/{TASK_ID}/task.yaml: verifier.scoring must be a mapping, not str",
        f"tasks/{TRAINING_TASK_ID}/task.yaml: verifier.scoring.performance_baseline.steps_per_hour "
        "must be a positive baseline denominator"]


# --- Training task contracts -------------------------------------------------------------------


def test_check_tasks_accepts_a_training_contract_without_a_platforms_section(tmp_path):
    assert check_tasks(fake_repo(tmp_path, training_task_files())) == []


@pytest.mark.parametrize("mutate, problem", [
    (lambda c: c["verifier"]["scoring"].pop("evaluation_baseline"),
     f"tasks/{TRAINING_TASK_ID}/task.yaml: training task must declare "
     "verifier.scoring.evaluation_baseline"),
    (lambda c: c["verifier"]["scoring"].__setitem__("evaluation_baseline", {}),
     f"tasks/{TRAINING_TASK_ID}/task.yaml: training task must declare "
     "verifier.scoring.evaluation_baseline"),
    (lambda c: c["verifier"]["scoring"]["evaluation_baseline"].__setitem__("absent.py", "a" * 64),
     f"tasks/{TRAINING_TASK_ID}/environment/absent.py: evaluation_baseline file is missing or untracked"),
    (lambda c: c["verifier"]["scoring"]["evaluation_baseline"].__setitem__("recipe.py", "b" * 64),
     f"tasks/{TRAINING_TASK_ID}/environment/recipe.py: evaluation_baseline SHA-256 mismatch"),
])
def test_check_tasks_reports_training_baseline_regressions(tmp_path, mutate, problem):
    config = training_task_config()
    mutate(config)
    problems = check_tasks(fake_repo(tmp_path, training_task_files(config)))
    assert problem in problems, problems


def test_check_tasks_names_a_frozen_training_asset_absent_from_the_working_tree(tmp_path):
    repo = fake_repo(tmp_path, training_task_files())
    (tmp_path / f"tasks/{TRAINING_TASK_ID}/environment/recipe.py").unlink()
    assert check_tasks(repo) == [
        f"tasks/{TRAINING_TASK_ID}/environment/recipe.py: evaluation_baseline file is unreadable in "
        "the working tree: No such file or directory"]


def test_check_tasks_reports_a_platform_baseline_that_does_not_parse(tmp_path):
    name = f"tasks/{TASK_ID}/runtimes/modal-baseline.json"
    files = task_files()
    files[name] = ("{truncated", REGULAR_MODE)
    problems = task_problems(tmp_path, files=files)
    assert [problem.split(":")[1].strip() for problem in problems] == [
        "recorded platform baseline is not valid JSON", "runtime artifact is not valid JSON"]
    assert all(problem.startswith(f"{name}: ") for problem in problems)


# --- Inputs the index names but the working tree cannot read -----------------------------------


def test_check_links_and_paths_name_a_document_absent_from_the_working_tree(tmp_path):
    """A file deleted with `rm` instead of `git rm` is reported, not raised out of the run."""
    repo = docs_repo(tmp_path, {"README.md": "# Title\n\n[deep](docs/sol.md#scoring-rules)\n",
                                "docs/sol.md": "# Scoring Rules\n"})
    (tmp_path / "docs/sol.md").unlink()
    unreadable = ("docs/sol.md: tracked document is unreadable in the working tree: "
                  "No such file or directory")
    # The anchor of a document that does not read stays unjudged: the document itself is the problem.
    assert check_links(repo) == [unreadable]
    assert check_documented_paths(repo) == [unreadable]


def test_check_links_names_a_document_that_is_not_utf8_text(tmp_path):
    repo = docs_repo(tmp_path, {"README.md": "# Title\n"})
    (tmp_path / "README.md").write_bytes(b"# Title \xff\n\n[docs](docs/sol.md)\n")
    problems = check_links(repo)
    assert len(problems) == 1 and problems[0].startswith(
        "README.md: tracked document is not valid UTF-8 text: ")


def test_check_tasks_names_a_contract_absent_from_the_working_tree(tmp_path):
    """A contract deleted with `rm` instead of `git rm` reads differently from a malformed one."""
    repo = fake_repo(tmp_path, task_files())
    (tmp_path / f"tasks/{TASK_ID}/task.yaml").unlink()
    assert check_tasks(repo) == [
        f"tasks/{TASK_ID}/task.yaml: authoritative task contract is unreadable in the working "
        "tree: No such file or directory"]


def test_check_tasks_names_a_contract_that_is_not_utf8_text(tmp_path):
    """A contract saved in another encoding is one problem, not a UnicodeDecodeError traceback."""
    repo = fake_repo(tmp_path, task_files())
    (tmp_path / f"tasks/{TASK_ID}/task.yaml").write_bytes(b"task:\n  name: rsibench/\xff\n")
    problems = check_tasks(repo)
    assert problems == [f"tasks/{TASK_ID}/task.yaml: authoritative task contract is not valid "
                        "UTF-8 text: invalid start byte"]


def test_check_tasks_names_an_oracle_solution_absent_from_the_working_tree(tmp_path):
    """The layer-artifact check is skipped rather than reported as a missing artifact."""
    repo = fake_repo(tmp_path, task_files())
    (tmp_path / f"tasks/{TASK_ID}/solution/solve.sh").unlink()
    assert check_tasks(repo) == [
        f"tasks/{TASK_ID}/solution/solve.sh: oracle solution is unreadable in the working tree: "
        "No such file or directory"]


def test_check_tasks_names_a_frozen_manifest_absent_from_the_working_tree(tmp_path):
    repo = fake_repo(tmp_path, task_files())
    (tmp_path / f"tasks/{TASK_ID}/runtimes/open-data.json").unlink()
    assert check_tasks(repo) == [
        f"tasks/{TASK_ID}/runtimes/open-data.json: platforms.modal.data manifest is unreadable in "
        "the working tree: No such file or directory",
        f"tasks/{TASK_ID}/runtimes/open-data.json: runtime artifact is tracked but unreadable in "
        "the working tree"]


def test_check_tasks_reports_a_recorded_baseline_that_is_not_a_json_object(tmp_path):
    files = task_files()
    files[f"tasks/{TASK_ID}/runtimes/modal-baseline.json"] = ("[101.5]", REGULAR_MODE)
    assert task_problems(tmp_path, files=files) == [
        f"tasks/{TASK_ID}/runtimes/modal-baseline.json: recorded platform baseline must contain a "
        "JSON object",
        f"tasks/{TASK_ID}/runtimes/modal-baseline.json: runtime artifact must contain a JSON object"]


# --- Canary and run configuration checks -----------------------------------------------------


def canary_repo(tmp_path, *, instruction: str | None = None) -> Repo:
    files = task_files()
    if instruction is not None:
        files[f"tasks/{TASK_ID}/instruction.md"] = (instruction, None)
    documents = {name: (f"# Doc\n\nCanary {CANARY}\n", REGULAR_MODE)
                 for name in ("README.md", "PROVENANCE.md",
                              "schemas/templates/instruction.md.tmpl",
                              "schemas/templates/training-instruction.md.tmpl")}
    return fake_repo(tmp_path, files | documents)


def test_check_canary_accepts_documents_and_compiled_instructions(tmp_path):
    assert check_canary(canary_repo(tmp_path)) == []


def test_check_canary_reports_stripped_instruction_canary(tmp_path):
    repo = canary_repo(tmp_path, instruction="# Demo\n\nNo canary here.\n")
    assert check_canary(repo) == [f"tasks/{TASK_ID}/instruction.md: contamination canary is absent "
                                  "from the compiled instruction"]


def test_check_canary_reports_stripped_document_canary(tmp_path):
    repo = canary_repo(tmp_path)
    (tmp_path / "PROVENANCE.md").write_text("# Provenance\n\nNo canary.\n")
    assert check_canary(repo) == ["PROVENANCE.md: contamination canary is absent"]


def test_check_canary_reports_an_untracked_canary_document(tmp_path):
    repo = canary_repo(tmp_path)
    repo.tracked.pop("PROVENANCE.md")
    assert check_canary(repo) == ["PROVENANCE.md: canary document is missing or untracked"]


def test_check_canary_names_a_canary_document_absent_from_the_working_tree(tmp_path):
    repo = canary_repo(tmp_path)
    (tmp_path / "PROVENANCE.md").unlink()
    assert check_canary(repo) == ["PROVENANCE.md: canary document is unreadable in the working "
                                 "tree: No such file or directory"]


def test_check_canary_reports_an_instruction_that_was_never_compiled(tmp_path):
    repo = canary_repo(tmp_path)
    (tmp_path / f"tasks/{TASK_ID}/instruction.md").unlink()
    assert check_canary(repo) == [
        f"tasks/{TASK_ID}/instruction.md: compiled task artifact is absent; {BUILD_HINT}"]


def test_check_canary_names_a_compiled_instruction_that_is_not_utf8_text(tmp_path):
    repo = canary_repo(tmp_path)
    (tmp_path / f"tasks/{TASK_ID}/instruction.md").write_bytes(b"# Demo\n\n\xff\xfe canary\n")
    assert check_canary(repo) == [f"tasks/{TASK_ID}/instruction.md: compiled instruction is not "
                                  "valid UTF-8 text: invalid start byte"]


def run_config(**overrides) -> dict:
    config = {
        "jobs_dir": "jobs",
        "environment": {"import_path": "harbor_envs.demo:DemoEnvironment"},
        "verifier": {"import_path": "verify.demo_verifier:DemoVerifier"},
        "tasks": [{"path": f"tasks/{TASK_ID}"}],
    }
    config.update(overrides)
    return config


def config_repo(tmp_path, config: dict) -> Repo:
    return fake_repo(tmp_path, task_files() | {
        "configs/harbor-modal.yaml": (yaml.safe_dump(config, sort_keys=False), REGULAR_MODE),
        "harbor_envs/demo/__init__.py": ("class DemoEnvironment:\n    pass\n", REGULAR_MODE),
        "verify/demo_verifier.py": ("class DemoVerifier:\n    pass\n", REGULAR_MODE),
    })


def test_check_run_configs_accepts_tracked_tasks_and_modules(tmp_path):
    assert check_run_configs(config_repo(tmp_path, run_config())) == []


def test_check_run_configs_requires_a_tracked_configuration(tmp_path):
    repo = fake_repo(tmp_path, task_files())
    assert check_run_configs(repo) == ["configs/: no tracked Harbor run configuration found"]


@pytest.mark.parametrize("overrides, fragment", [
    ({"tasks": [{"path": "tasks/infer-removed-1b"}]}, "task path has no tracked task.yaml: tasks/infer-removed-1b"),
    ({"jobs_dir": "/var/tmp/jobs"}, "jobs_dir must be a relative path inside the checkout"),
    ({"environment": {"import_path": "harbor_envs.demo"}},
     "environment.import_path must use the 'module:attribute' form"),
    ({"environment": {"import_path": "harbor_envs.removed:DemoEnvironment"}},
     "environment.import_path module is not tracked: harbor_envs.removed"),
    ({"verifier": {"import_path": "verify.demo_verifier:RenamedVerifier"}},
     "verifier.import_path attribute RenamedVerifier is absent from verify/demo_verifier.py"),
])
def test_check_run_configs_reports_dangling_references(tmp_path, overrides, fragment):
    problems = check_run_configs(config_repo(tmp_path, run_config(**overrides)))
    assert len(problems) == 1 and fragment in problems[0]


def test_check_run_configs_names_a_module_absent_from_the_working_tree(tmp_path):
    repo = config_repo(tmp_path, run_config())
    (tmp_path / "verify/demo_verifier.py").unlink()
    assert check_run_configs(repo) == [
        "verify/demo_verifier.py: verifier.import_path module is unreadable in the working tree: "
        "No such file or directory"]


def test_check_run_configs_reports_a_configuration_that_does_not_parse(tmp_path):
    repo = config_repo(tmp_path, run_config())
    (tmp_path / "configs/harbor-modal.yaml").write_text("tasks: [unterminated\n")
    assert check_run_configs(repo) == [
        "configs/harbor-modal.yaml: Harbor run configuration does not load as a strict YAML "
        "mapping: invalid YAML: expected ',' or ']', but got '<stream end>' (line 2, column 1), "
        "while parsing a flow sequence from line 1"]


@pytest.mark.parametrize("damage, cause", [
    (lambda path: path.unlink(), "is unreadable in the working tree: No such file or directory"),
    (lambda path: path.write_bytes(b"jobs_dir: \xff\n"),
     "is not valid UTF-8 text: invalid start byte"),
])
def test_check_run_configs_names_a_configuration_the_working_tree_cannot_read(tmp_path, damage, cause):
    """Both read-level causes are worded the way the other groups word them, before any YAML parse."""
    repo = config_repo(tmp_path, run_config())
    damage(tmp_path / "configs/harbor-modal.yaml")
    assert check_run_configs(repo) == [f"configs/harbor-modal.yaml: Harbor run configuration {cause}"]


# --- The gate and the checklist it is held to ---------------------------------------------------

WORKFLOW_NAME = ".github/workflows/ci.yml"
GATE_COMMANDS = ("python -m schemas.build tasks/*/", "python -m pytest tests -q",
                 "python scripts/release/export_source.py")


def checklist_document(*commands: str) -> str:
    """Return a CONTRIBUTING.md whose validation checklist publishes the given commands."""
    published = "\n".join(commands)
    return ("# Contributing\n\n## Local Validation Checklist\n\nRun these from the root:\n\n"
            f"```bash\nuv sync --frozen --extra modal\nsource .venv/bin/activate\n{published}\n```\n\n"
            "## Task Contract Rules\n\nNothing here is a gate: `python -m pytest tests/unit -q`.\n")


def workflow_document(*commands: str, trigger: str = "pull_request", version: str = "'3.12'") -> str:
    """Return a workflow whose single job runs the given commands behind the uv runner."""
    steps = "".join(f"      - name: Step {index}\n        run: uv run {command}\n"
                    for index, command in enumerate(commands))
    return ("name: CI\n\n"
            f"on:\n  {trigger}:\n\n"
            "jobs:\n  test:\n    runs-on: ubuntu-latest\n    steps:\n"
            "      - uses: astral-sh/setup-uv@v5\n        with:\n"
            f"          python-version: {version}\n{steps}")


def gate_repo(tmp_path, *, checklist: str | None = None, workflow: str | None = None,
              extra: dict[str, tuple[str, int | None]] | None = None) -> Repo:
    """Materialize a checkout carrying one workflow, one checklist, and the metadata they share."""
    files = {
        "CONTRIBUTING.md": (checklist if checklist is not None else checklist_document(*GATE_COMMANDS),
                            REGULAR_MODE),
        WORKFLOW_NAME: (workflow if workflow is not None else workflow_document(*GATE_COMMANDS),
                        REGULAR_MODE),
        "pyproject.toml": ('[project]\nrequires-python = ">=3.12,<3.14"\n', REGULAR_MODE),
        "scripts/release/export_source.py": ("print('scan')\n", REGULAR_MODE),
    }
    return fake_repo(tmp_path, files | (extra or {}))


def test_check_workflows_accepts_a_gate_that_runs_the_published_checklist(tmp_path):
    assert check_workflows(gate_repo(tmp_path)) == []


def test_check_workflows_reports_a_published_check_no_workflow_runs(tmp_path):
    """The silent half: a gate that drops a check stays green, so the checklist has to answer."""
    repo = gate_repo(tmp_path, workflow=workflow_document(*GATE_COMMANDS[:-1]))
    assert check_workflows(repo) == [
        "CONTRIBUTING.md:12: no workflow runs this published check: "
        "python scripts/release/export_source.py"]


def test_check_workflows_reports_a_gate_check_the_checklist_does_not_publish(tmp_path):
    """The loud half: a contributor cannot reproduce a failure the documentation never named."""
    repo = gate_repo(tmp_path, checklist=checklist_document(*GATE_COMMANDS[:-1]))
    assert check_workflows(repo) == [
        f"{WORKFLOW_NAME}: the gate runs a check the contributor checklist does not publish: "
        "python scripts/release/export_source.py"]


def test_check_workflows_reads_the_arguments_as_part_of_the_command(tmp_path):
    """A gate running a narrower selection than the checklist publishes is drift, not a synonym."""
    repo = gate_repo(tmp_path, workflow=workflow_document("python -m schemas.build tasks/*/",
                                                          "python -m pytest tests/unit -q",
                                                          GATE_COMMANDS[2]))
    assert check_workflows(repo) == [
        "CONTRIBUTING.md:11: no workflow runs this published check: python -m pytest tests -q",
        f"{WORKFLOW_NAME}: the gate runs a check the contributor checklist does not publish: "
        "python -m pytest tests/unit -q"]


def test_check_workflows_reports_a_gate_that_never_runs_on_a_pull_request(tmp_path):
    repo = gate_repo(tmp_path, workflow=workflow_document(*GATE_COMMANDS, trigger="schedule"))
    assert check_workflows(repo) == [
        ".github/workflows/: no workflow runs the published checks on a pull request"]


def test_check_workflows_reports_a_path_the_gate_runs_that_is_not_tracked(tmp_path):
    repo = gate_repo(tmp_path)
    repo.tracked.pop("scripts/release/export_source.py")
    assert check_workflows(Repo(tmp_path, repo.tracked)) == [
        f"{WORKFLOW_NAME}: the gate runs a path that is not tracked by Git: "
        "scripts/release/export_source.py"]


def test_check_workflows_reports_a_canary_grep_that_quotes_a_prefix(tmp_path):
    """A truncated literal still greps clean, which is the one way this step degrades in silence."""
    workflow = workflow_document(*GATE_COMMANDS) + f"      - run: grep -q '{CANARY[:8]}' README.md\n"
    assert check_workflows(gate_repo(tmp_path, workflow=workflow)) == [
        f"{WORKFLOW_NAME}: the gate greps README.md for a literal that is not the contamination "
        f"canary: {CANARY[:8]}"]


def test_check_workflows_accepts_the_canary_grep_and_leaves_other_greps_unread(tmp_path):
    workflow = (workflow_document(*GATE_COMMANDS)
                + f"      - run: grep -q '{CANARY}' PROVENANCE.md\n"
                + "      - run: grep -q 'FAIL' /tmp/report.txt\n")
    assert check_workflows(gate_repo(tmp_path, workflow=workflow)) == []


def test_check_workflows_reports_an_interpreter_outside_the_supported_range(tmp_path):
    repo = gate_repo(tmp_path, workflow=workflow_document(*GATE_COMMANDS, version="'3.11'"))
    assert check_workflows(repo) == [
        f"{WORKFLOW_NAME}: pinned interpreter 3.11 is outside the requires-python range of "
        "pyproject.toml: >=3.12,<3.14"]


def test_check_workflows_reports_an_unquoted_interpreter_yaml_reads_as_a_number(tmp_path):
    """An unquoted 3.10 is the number 3.1, which installs an interpreter nobody asked for."""
    repo = gate_repo(tmp_path, workflow=workflow_document(*GATE_COMMANDS, version="3.10"))
    assert check_workflows(repo) == [
        f"{WORKFLOW_NAME}: python-version must be quoted; YAML reads it as 3.1"]


def test_check_workflows_reports_a_checkout_without_a_workflow(tmp_path):
    repo = gate_repo(tmp_path)
    repo.tracked.pop(WORKFLOW_NAME)
    assert check_workflows(Repo(tmp_path, repo.tracked)) == [
        ".github/workflows/: no tracked workflow found"]


@pytest.mark.parametrize("checklist, problem", [
    ("# Contributing\n\n## Task Contract Rules\n\nNo checklist here.\n",
     "no '## Local Validation Checklist' section publishes the commands a gate has to run"),
    ("# Contributing\n\n## Local Validation Checklist\n\n```bash\nuv sync --frozen\n```\n",
     "the local validation checklist publishes no command that enters this repository"),
])
def test_check_workflows_separates_a_missing_checklist_from_an_empty_one(tmp_path, checklist, problem):
    """The two need different fixes: a heading that moved, and a checklist that gates nothing."""
    problems = check_workflows(gate_repo(tmp_path, checklist=checklist))
    assert problems[0] == f"CONTRIBUTING.md: {problem}"


def test_check_workflows_names_a_checklist_the_working_tree_cannot_read(tmp_path):
    repo = gate_repo(tmp_path)
    (tmp_path / "CONTRIBUTING.md").unlink()
    assert check_workflows(repo) == ["CONTRIBUTING.md: contributor checklist is unreadable in the "
                                     "working tree: No such file or directory"]


@pytest.mark.parametrize("workflow, problem", [
    ("name: CI\non:\n  pull_request:\njobs: []\n", "jobs must be a mapping, not list"),
    ("name: CI\non:\n  pull_request:\njobs:\n  test: []\n", "jobs.test must be a mapping, not list"),
    ("name: CI\non:\n  pull_request:\njobs:\n  test:\n    steps: {}\n",
     "jobs.test.steps must be a list, not dict"),
    ("name: CI\non:\n  pull_request:\njobs:\n  test:\n    steps:\n      - checkout\n",
     "jobs.test.steps[0] must be a mapping, not str"),
])
def test_check_workflows_names_a_malformed_workflow_once(tmp_path, workflow, problem):
    """A node of the wrong shape is named rather than raising from the first step that reads it."""
    problems = check_workflows(gate_repo(tmp_path, workflow=workflow))
    assert problems[0] == f"{WORKFLOW_NAME}: {problem}"


@pytest.mark.parametrize("line, command", [
    ("uv run python -m pytest tests -q", "python -m pytest tests -q"),
    ("  python   -m   schemas.build   tasks/*/  ", "python -m schemas.build tasks/*/"),
    ("$ python scripts/release/check_repo_health.py", "python scripts/release/check_repo_health.py"),
    ("python -m pytest tests -q  # the suite", "python -m pytest tests -q"),
    ("python -m pytest tests -q && echo done", "python -m pytest tests -q"),
    ("uv sync --frozen --extra modal", None),
    ("source .venv/bin/activate", None),
    ("grep -q 'canary' README.md", None),
])
def test_repository_command_reads_the_command_and_leaves_the_environment_unread(line, command):
    assert repository_command(line) == command


@pytest.mark.parametrize("version, verdict", [
    ("3.12", True), ("3.13", True), ("3.12.1", True), ("3.14", False), ("3.11", False),
    ("3.9", False), ("3.13.0rc1", None),
])
def test_version_satisfies_compares_a_bound_by_the_segments_it_states(version, verdict):
    assert version_satisfies(version, ">=3.12,<3.14") is verdict


def test_version_satisfies_leaves_a_range_it_cannot_read_unjudged():
    """An unread specifier makes no comparison rather than a guess that would report a green pin."""
    assert version_satisfies("3.12", "~=3.12") is None


def test_workflow_triggers_reads_the_key_yaml_resolves_to_a_boolean():
    """GitHub documents the key as `on`, which every YAML 1.1 loader resolves to True."""
    assert workflow_triggers(yaml.safe_load("on:\n  pull_request:\n  push:\n")) == {"pull_request",
                                                                                   "push"}
    assert workflow_triggers(yaml.safe_load("on: [pull_request]\n")) == {"pull_request"}
    assert workflow_triggers(yaml.safe_load('"on": pull_request\n')) == {"pull_request"}
    assert workflow_triggers(yaml.safe_load("name: CI\n")) == set()


# --- English-only language check ---------------------------------------------------------------

# One ideograph and one fullwidth digit, written as escapes so this file itself stays ASCII.
IDEOGRAPH, FULLWIDTH = "\u4e2d", "\uff11"
EXEMPTIONS = {"tasks/*/solution/solve.sh": "byte-frozen delivery protocol"}
FROZEN = {"tasks/infer-demo-1b/solution/solve.sh": f"# {IDEOGRAPH}\n"}


def language_repo(tmp_path, documents: dict[str, str]) -> Repo:
    """Materialize a checkout of tracked text files for the English-only check."""
    return fake_repo(tmp_path, {name: (text, REGULAR_MODE) for name, text in documents.items()})


def test_check_language_accepts_english_text_and_latin_punctuation(tmp_path):
    repo = language_repo(tmp_path, {
        "README.md": "Title \u2014 caf\u00e9, 10\u00d7 speedup, \u2248 1.5 tokens/s.\n",
        "verify/text/demo_eval.py": "LABEL = 'answer'\n",
    })
    assert check_language(repo, {}) == []


@pytest.mark.parametrize("name, text, line", [
    ("verify/text/demo_eval.py", f"# {IDEOGRAPH}\nvalue = 1\n", 1),
    ("verify/text/demo_eval.py", f"value = 1\nLABEL = '{FULLWIDTH}'\n", 2),
    ("docs/running.md", f"# Title\n\n{IDEOGRAPH}\n", 3),
    ("configs/harbor-modal.yaml", f"jobs_dir: jobs\nnote: {IDEOGRAPH}\n", 2),
])
def test_check_language_reports_non_english_lines_outside_exemptions(tmp_path, name, text, line):
    repo = language_repo(tmp_path, FROZEN | {name: text})
    assert check_language(repo, EXEMPTIONS) == [
        f"{name}:{line}: non-English text outside the documented exemptions; translate it or mark "
        "the line with 'non-english-ok: <reason>'"]


def test_check_language_accepts_an_escaped_line_and_an_exempt_path(tmp_path):
    escaped = f"MARKER = '{IDEOGRAPH}'  # non-english-ok: frozen solve.sh text\n"
    repo = language_repo(tmp_path, FROZEN | {"tests/test_demo.py": escaped})
    assert check_language(repo, EXEMPTIONS) == []


def test_check_language_reports_an_exemption_that_covers_nothing(tmp_path):
    repo = language_repo(tmp_path, {"README.md": "English only.\n"})
    assert check_language(repo, {"docs/legacy-*.md": "historical record"}) == [
        "scripts/release/check_repo_health.py: non-English exemption 'docs/legacy-*.md' no longer "
        "covers any tracked file; remove it from NON_ENGLISH_EXEMPTIONS"]


def test_check_language_skips_binary_and_undecodable_blobs(tmp_path):
    """Binary content is a necessary skip: this group is the only one that reads every path."""
    repo = language_repo(tmp_path, FROZEN)
    for name, payload in (("tests/fixtures/demo.tar.gz", b"\x1f\x8b\x08\x00" + IDEOGRAPH.encode()),
                          ("tests/fixtures/demo.bin", IDEOGRAPH.encode()[:2])):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        repo.tracked[name] = REGULAR_MODE
        assert tracked_text_lines(repo, name) == (None, [])
    assert tracked_text_lines(repo, "tasks/infer-demo-1b/solution/solve.sh") == (
        [f"# {IDEOGRAPH}"], [])
    assert check_language(repo, EXEMPTIONS) == []


def test_check_language_names_a_tracked_file_absent_from_the_working_tree(tmp_path):
    """An unreadable path is not binary: nothing else names a file no document refers to."""
    repo = language_repo(tmp_path, FROZEN | {"assets/demo-pricing.json": "{}\n",
                                             "docs/running.md": f"# Title\n\n{IDEOGRAPH}\n"})
    (tmp_path / "assets/demo-pricing.json").unlink()
    unreadable = ("assets/demo-pricing.json: tracked file is unreadable in the working tree: "
                  "No such file or directory")
    assert tracked_text_lines(repo, "assets/demo-pricing.json") == (None, [unreadable])
    # The file is named once and the remaining files are still read, exemptions included.
    assert check_language(repo, EXEMPTIONS) == [
        unreadable,
        "docs/running.md:3: non-English text outside the documented exemptions; translate it or "
        "mark the line with 'non-english-ok: <reason>'"]


@pytest.mark.parametrize("pattern, name, matches", [
    ("tasks/*/solution/solve.sh", "tasks/infer-demo-1b/solution/solve.sh", True),
    ("tasks/*/solution/solve.sh", "tasks/infer-demo-1b/environment/launch.sh", False),
    ("tasks/*/solution/solve.sh", "tasks/a/b/solution/solve.sh", False),
    ("tasks/*/runtimes/*.json", "tasks/demo/runtimes/baseline-history/old.json", False),
    ("tasks/infer-museglimmer-30b/task.yaml", "tasks/infer-museglimmer-30b/task.yaml", True),
])
def test_path_matches_never_lets_a_star_cross_a_separator(pattern, name, matches):
    assert path_matches(pattern, name) is matches
    assert (non_english_exemption(name, {pattern: "reason"}) == pattern) is matches


def test_real_exemptions_cover_the_frozen_protocol_files():
    repo = Repo.from_git(ROOT)
    for pattern, reason in NON_ENGLISH_EXEMPTIONS.items():
        assert reason.strip(), pattern
        assert any(path_matches(pattern, name) for name in repo.tracked), pattern
    frozen = json.loads((ROOT / "assets/lite-protocol-sha256.json").read_text())
    for task_id, entry in frozen.items():
        for relative in entry["files"]:
            name = f"tasks/{task_id}/{relative}"
            assert non_english_exemption(name, NON_ENGLISH_EXEMPTIONS), name


# --- Repository integration and command line ---------------------------------------------------


def test_from_git_reports_index_modes_of_the_real_repository():
    repo = Repo.from_git(ROOT)
    assert repo.mode("README.md") == REGULAR_MODE
    assert repo.mode(f"tasks/{sorted(repo.task_ids())[0]}/solution/solve.sh") == EXECUTABLE_MODE
    assert repo.has_directory("scripts/release") and not repo.has_file("scripts/release")
    assert len(repo.task_ids()) == 15 and repo.run_configs()


@pytest.mark.parametrize("group", sorted(CHECKS))
def test_repository_passes_every_health_check_group(group):
    assert run_checks(Repo.from_git(ROOT), group) == {group: []}


def test_every_health_check_group_is_driven_to_report_a_problem_by_a_named_case():
    """The case above runs every group and proves this checkout is clean, which is the one thing a
    clean checkout can say; it says nothing about whether a group would still report a defect.

    This tool raises almost nothing and files no verdict at a status: each group appends sentences
    to a list, built out of a path, a line, and a fragment of the defect, so the unit a case is owed
    for is the group an operator runs and this table registers. A group added to the table with only
    an acceptance case, or one whose driving case stops reaching a defect because a guard upstream
    tightened, shows up here as a group nothing drives rather than as a check that silently reports
    nothing. Only what a case asserts a report carries counts, so the clean run above credits none.
    """
    registered = groups(TOOL, REGISTRY)
    found = exercised(registered, reports(SUITE, [group.check for group in registered]))

    assert [(group.name, group.check) for group in registered] == [
        (name, check.__name__) for name, check in CHECKS.items()]
    assert [group.name for group in found.undriven()] == []
    # A group driven only from a shared helper is reached, but under no name a row of the guide,
    # a reviewer, or whoever reworks the group next could cite.
    assert [group.name for group in found.positional()] == []


def test_every_check_the_health_tool_defines_is_registered_or_reached_by_a_group():
    """A check left out of the table runs nowhere - no checklist and no workflow selects it - while
    the cases driving it pass and the `callables` group goes on seeing it referenced."""
    assert unregistered(TOOL, REGISTRY) == ()


def test_the_real_documentation_quotes_modules_this_group_reads():
    """A reading that stopped seeing module names would pass the group in silence, so hold its floor.

    The guides name modules far more often than they spell a path to one, which is why the group
    exists at all, and both shapes it reads are quoted by this checkout: the file name alone, in
    the index of the tests guide and in the route guides, and the path relative to the directory
    guide covering the tree. A renamed module is reported under either spelling.
    """
    repo = Repo.from_git(ROOT)
    carried = tracked_module_suffixes(repo)
    quoted = {module for name in repo.markdown_files()
              for match in BACKTICKED.finditer(repo.read_text(name))
              for module in documented_modules(match.group(1))}
    assert len(quoted) >= 100
    assert {"run_eval.py", "grading/grm_verifier.py"} <= quoted
    assert quoted <= carried
    for module in ("run_eval.py", "grading/grm_verifier.py"):
        head, _, leaf = module.rpartition("/")
        assert f"{head}/retired_{leaf}".lstrip("/") not in carried, module


def test_the_real_documentation_quotes_contract_fields_this_group_reads():
    """A reading that stopped seeing fields would pass the group in silence, so hold its floor.

    The floor guards the reading, not the count: what binds each path is the comparison itself, and
    a field a page stops quoting is not a problem. The two named paths are the shapes the group was
    written for - a section no shipped contract declares, and an attribute of the trial the harness
    hands the verifier - and a renamed leaf of either is reported rather than answered.
    """
    repo = Repo.from_git(ROOT)
    readers, imported, problems = field_readers(repo)
    assert problems == []
    paths = set()
    for name in repo.markdown_files():
        text = repo.read_text(name)
        for match in BACKTICKED.finditer(text):
            paths.update(documented_fields(match.group(1), imported))
    assert len(paths) >= 40
    assert {"agentic_rollout.rollout_timeout_sec", "verifier.timeout_sec"} <= paths
    for path in ("agentic_rollout.rollout_timeout_sec", "verifier.timeout_sec"):
        sections, _, leaf = path.rpartition(".")
        assert any(field_read(path, keys, bound) for keys, bound in readers), path
        renamed = f"{sections}.retired_{leaf}"
        assert not any(field_read(renamed, keys, bound) for keys, bound in readers), renamed


def test_a_method_the_real_modules_call_is_read_as_a_field_by_none_of_them():
    """The narrowing held against the checkout: a method name answers for no documented field.

    Reading every attribute as a key would let any module that calls `append` answer for a sentence
    quoting `verifier.append`, which is the way this group fails quietly: it would report nothing
    while binding nothing. Each probe is first shown to really be called somewhere in the checkout,
    so the assertion cannot pass by naming a method the code never spells, and the section above it
    is a name the modules do reach, so the leaf is what the answer turns on.
    """
    repo = Repo.from_git(ROOT)
    readers, _, problems = field_readers(repo)
    assert problems == []
    called = set()
    for name in sorted(repo.tracked):
        if name.endswith(".py") and not name.startswith("tests/"):
            for node in ast.walk(ast.parse(repo.read_text(name))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    called.add(node.func.attr)
    assert {"append", "splitlines", "startswith"} <= called
    assert any(field_read("verifier.timeout_sec", keys, bound) for keys, bound in readers)
    for method in ("append", "splitlines", "startswith"):
        path = f"verifier.{method}"
        assert not any(field_read(path, keys, bound) for keys, bound in readers), path


def test_the_real_documentation_quotes_module_constants_this_group_reads():
    """A reading that stopped seeing constants would pass the group in silence, so hold its floor.

    The two named quotes are the shapes the group was written for - a gate's one definition of the
    verdicts it refuses to score, and the exemption list of this very script - and each is held to
    both halves of its quote: renaming the constant, or the module binding it, is reported rather
    than answered somewhere else.
    """
    repo = Repo.from_git(ROOT)
    bound, problems = bound_constants(repo)
    assert problems == []
    quoted = set()
    for name in repo.markdown_files():
        text = repo.read_text(name)
        for match in BACKTICKED.finditer(text):
            quoted.update(documented_constants(match.group(1)))
    assert {("rl_gate", "NON_SCOREABLE_STATUSES"),
            ("check_repo_health", "NON_ENGLISH_EXEMPTIONS")} <= quoted
    for module, constant in sorted(quoted):
        assert constant in bound.get(module, set()), f"{module}.{constant}"
        assert f"RETIRED_{constant}" not in bound[module], f"{module}.RETIRED_{constant}"
        assert f"{module}_retired" not in bound, f"{module}_retired.{constant}"


def test_the_bare_upper_case_names_the_real_documentation_quotes_stay_unread():
    """What the qualified spelling buys on the real pages, which is where its cost would land.

    Every upper-case token the tracked pages quote bare is one the group leaves alone, and the
    examples the development guide names for that are among them. Reading them as constants would
    be wrong twice over, and both halves of that are measured here: nearly every one is bound
    nowhere, so current sentences would be reported, while the few words some module happens to
    reuse - a fixture's `TASK`, the audit tool's own `FAILED` verdict - would be answered out of an
    assignment the sentence has nothing to do with.
    """
    repo = Repo.from_git(ROOT)
    bound, problems = bound_constants(repo)
    assert problems == []
    bare = {match.group(1) for name in repo.markdown_files()
            for match in BACKTICKED.finditer(repo.read_text(name))
            if CONSTANT_NAME.fullmatch(match.group(1))}
    assert {"RSIBENCH_SMOKE", "TIMED_OUT", "FROM", "EPIPE"} <= bare
    assert [token for token in sorted(bare) if documented_constants(token)] == []
    reused = {token for token in bare if any(token in names for names in bound.values())}
    assert {"TASK", "FAILED"} <= reused and len(reused) * 4 <= len(bare), sorted(reused)


def test_the_development_guide_tabulates_every_health_check_group():
    """A group no guide names is a group nobody runs on purpose, in the order a run reports them."""
    sections = (ROOT / "docs/development.md").read_text().split("## Repository health check", 1)
    assert len(sections) == 2, "docs/development.md must keep a Repository health check section"
    rows = [match.group(1) for line in sections[1].split("\n## ", 1)[0].splitlines()
            if (match := re.match(r"\|\s*`(\w+)`\s*\|", line))]
    assert rows == list(CHECKS)


def test_the_help_text_names_every_health_check_group():
    """The `--only` choices come from CHECKS itself, so only the prose beside them can go stale."""
    groups = check_repo_health.__doc__.split("Check groups:", 1)[1].split("\nArguments:", 1)[0]
    assert re.findall(r"^  (\w+) ", groups, re.MULTILINE) == list(CHECKS)


# A page that summarises the audit for a reader deciding whether to run it, and names the groups
# `--only` takes: the paragraph of the contributor checklist, and the row of the script index. Each
# opens with a line nothing else in its document writes, and holds one block - a paragraph of prose,
# or a single row of a table.
SUMMARIES = (("CONTRIBUTING.md", "The health check is the fastest way", False),
             ("scripts/README.md", f"| `{TOOL}` |", True))
# A group name as a summary writes one: a bare lowercase word inside backticks. A summary needing to
# quote some other bare word spells it the way the group reading it does - with the module that
# binds it, or the path it sits at - because inside these blocks a bare word answers for a group.
SUMMARISED_GROUP = re.compile(r"[a-z]+")


def summary_block(text: str, opens: str, row: bool) -> str:
    """Return the one block of `text` that `opens` starts: a row of a table, or a prose paragraph."""
    lines = text.splitlines()
    starts = [number for number, line in enumerate(lines) if line.startswith(opens)]
    if len(starts) != 1:
        raise ValueError(f"{len(starts)} lines open the summary {opens!r}; exactly one must")
    if row:
        return lines[starts[0]]
    end = starts[0]
    while end < len(lines) and lines[end].strip():
        end += 1
    return "\n".join(lines[starts[0]:end])


def summarised_groups(block: str) -> list[str]:
    """Return the group names a summary block writes, in the order it writes them."""
    return [match.group(1) for match in BACKTICKED.finditer(block)
            if SUMMARISED_GROUP.fullmatch(match.group(1))]


@pytest.mark.parametrize("document,opens,row", SUMMARIES, ids=[name for name, _, _ in SUMMARIES])
def test_every_summary_of_the_audit_names_every_group_it_runs(document, opens, row):
    """Registering a group means editing five places: CHECKS, the help text, and the group table of
    the development guide, each pinned by a case above, and these two summaries, kept by hand until
    now - so a group added to the table reached a contributor through three of the five.

    A summary is not asked to explain a group, only to name it, which leaves the prose beside the
    name free and still reports the three ways such a sentence goes wrong: a group left out, a group
    the tool stopped running, and an order a run does not report them in. The sentence of README.md,
    the item of the pull request template, and the opening line of the development guide abbreviate
    on purpose - they name a few of the covers and link to the group table for the rest - so they
    are left unread rather than reported for a shortness that is the point of them.
    """
    block = summary_block(Repo.from_git(ROOT).read_text(document), opens, row)
    assert summarised_groups(block) == list(CHECKS)


def test_a_summary_names_a_group_by_a_bare_word_and_nothing_else_it_quotes():
    block = ("Offline audit, one group per `--only`: documentation `links`, the `modules` a page "
             "names, `verifier.timeout_sec`, `rl_gate.NON_SCOREABLE_STATUSES`, `run_eval.py`, and "
             "`scripts/release/check_repo_health.py` itself")
    assert summarised_groups(block) == ["links", "modules"]


def test_a_summary_that_stops_naming_a_group_no_longer_answers_for_the_registry():
    kept = [name for name in CHECKS if name != "canary"]
    block = ", ".join(f"`{name}`" for name in kept)
    assert summarised_groups(block) == kept != list(CHECKS)


def test_a_prose_summary_is_the_paragraph_its_opening_line_starts():
    text = "Before.\n\nThe audit covers `links`\nand `paths`.\n\nAnd `tasks` elsewhere.\n"
    assert summarised_groups(summary_block(text, "The audit covers", False)) == ["links", "paths"]


def test_a_tabulated_summary_is_the_one_row_its_opening_cell_starts():
    text = "| Script | Purpose |\n| --- | --- |\n| `a.py` | Audits `links` |\n| `b.py` | And `tasks` |\n"
    assert summarised_groups(summary_block(text, "| `a.py` |", True)) == ["links"]


def test_summary_block_refuses_an_opening_line_no_document_writes():
    with pytest.raises(ValueError, match=re.escape("0 lines open the summary 'The audit covers'")):
        summary_block("Nothing opens it.\n", "The audit covers", False)


def test_summary_block_refuses_an_opening_line_written_twice():
    text = "The audit covers `links`.\n\nThe audit covers `tasks`.\n"
    with pytest.raises(ValueError, match=re.escape("2 lines open the summary 'The audit covers'")):
        summary_block(text, "The audit covers", False)


def test_command_line_reports_a_clean_repository(capsys):
    assert main([]) == 0
    captured = capsys.readouterr().out
    assert captured.count("PASS") == len(CHECKS) + 1
    assert "FAIL" not in captured


def test_command_line_rejects_an_unknown_group():
    with pytest.raises(SystemExit):
        main(["--only", "unknown"])


def git(root: Path, *args: str, stdin: str | None = None) -> None:
    subprocess.run(["git", "-C", str(root), *args], input=stdin, text=True,
                   capture_output=True, check=True)


def test_from_git_refuses_a_directory_that_is_not_a_checkout(tmp_path):
    # The sentence is pinned up to the bracket git's own last line arrives in, which is the one part
    # of the refusal this repository does not write and no version of git owes a fixed wording for.
    with pytest.raises(ValueError, match=re.escape(
            "not a Git checkout; the health check reads the index (")):
        Repo.from_git(tmp_path)


def test_from_git_refuses_a_checkout_with_an_empty_index(tmp_path):
    git(tmp_path, "init", "-q", "-b", "main")
    with pytest.raises(ValueError, match=re.escape(
            "No Git-tracked files found; run the health check inside a checkout")):
        Repo.from_git(tmp_path)


def test_from_git_refuses_an_unmerged_index(tmp_path):
    """A conflicted path has one mode per stage, so no published file exists until it resolves."""
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "solve.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n")
    blob = subprocess.run(["git", "-C", str(tmp_path), "hash-object", "-w", "solve.sh"],
                          text=True, capture_output=True, check=True).stdout.strip()
    stages = "".join(f"{mode} {blob} {stage}\tsolve.sh\n"
                     for stage, mode in enumerate(("100644", "100644", "100755"), start=1))
    git(tmp_path, "update-index", "--index-info", stdin=stages)
    with pytest.raises(ValueError, match=re.escape(
            "solve.sh: unmerged index entry; resolve the merge before checking")):
        Repo.from_git(tmp_path)


def test_every_refusal_of_the_health_check_is_driven_by_a_named_case():
    """The groups report what a checkout gets wrong; these refusals turn the checkout itself down.

    A tree whose index cannot be judged as published has no health to report - every group reads its
    paths and modes out of that index - so the input layer raises where a group would file a problem,
    and the command line prints the sentence and exits 2 rather than counting it among the findings.
    The reading by group accounts for none of these, which is how a refusal added beside them ships
    driven by nothing: the case that runs the whole tool over this checkout stays green, because a
    readable checkout never reaches one. The entry point spells no sentence of its own - it raises
    the status `main` returns - so it is a refusal no case could name and no reading owes one.
    """
    found = driven(rejections(TOOL), named_cases(SUITE))

    assert found.read, f"{TOOL} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    # A refusal of the input layer is met by whoever ran the tool in the wrong tree, so the case for
    # it has to carry a name they, or whoever rewords it next, can cite.
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_command_line_reports_each_problem_of_a_failing_group(tmp_path, monkeypatch, capsys):
    """A readable checkout with problems prints them under their group and exits 1, not 2."""
    git(tmp_path, "init", "-q", "-b", "main")
    (tmp_path / "README.md").write_text("# Title\n\nSee [the plan](docs/absent.md).\n")
    git(tmp_path, "add", "README.md")
    monkeypatch.setattr(check_repo_health, "ROOT", tmp_path)
    assert main(["--only", "links"]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "FAIL: links (1 problems)" in captured.out
    assert "  README.md:3: link target is not tracked by Git: docs/absent.md" in captured.out
    assert captured.out.rstrip().endswith("FAIL: repository health check found 1 problems")


def test_command_line_reports_an_unusable_checkout_without_a_traceback(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(check_repo_health, "ROOT", tmp_path)
    assert main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("error: not a Git checkout")


def test_tracked_text_is_decoded_as_utf8_under_a_non_utf8_locale(tmp_path):
    """The verdict must not depend on the operator's locale: tracked text is UTF-8 by contract."""
    (tmp_path / "README.md").write_bytes("Title \u2014 caf\u00e9\n".encode())
    program = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
               "from pathlib import Path\n"
               "from scripts.release.check_repo_health import Repo\n"
               f"repo = Repo(Path({str(tmp_path)!r}), {{'README.md': {REGULAR_MODE}}})\n"
               "print(repo.read_text('README.md').strip())\n")
    locale_env = {"LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0", "PYTHONUTF8": "0",
                  "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "-c", program], text=True, capture_output=True,
                            env={**os.environ, **locale_env})
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Title \u2014 caf\u00e9"
