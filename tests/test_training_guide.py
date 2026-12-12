"""Offline checks that the training route guide stays bound to the route it documents.

A route guide rots in four ways: the run configuration it publishes stops compiling, the contract
facts it tabulates drift away from `task.yaml`, the messages it promises in its troubleshooting
table are reworded in the code, and a failure moves between being raised and being recorded without
the guide following. Each is checked here against the real compiler, the real contracts, and the
real modules, so the guide cannot describe a route the repository no longer has.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re

import pytest
import yaml

from schemas.build import load_yaml
from schemas.run_config import prepare_run
from verify.training.train_verifier import _build_rewards

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs/training.md"
VERIFIER = "verify/training/train_verifier.py"
TASKS = ("train-mimo-7b-sft-fp8", "train-qwen3-4b-longctxgrpo")
YAML_FENCE = re.compile(r"^```yaml\n(.*?)^```", re.DOTALL | re.MULTILINE)
BACKTICKED = re.compile(r"`([^`]+)`")
RULE_CELL = re.compile(r"^:?-+:?$")


def guide_text() -> str:
    return GUIDE.read_text()


def section(title: str) -> str:
    """Return the body of one level-two section, so a table elsewhere cannot satisfy its contract."""
    parts = guide_text().split(f"\n## {title}\n", 1)
    assert len(parts) == 2, f"docs/training.md must keep a '{title}' section"
    return parts[1].split("\n## ", 1)[0]


def tables(title: str) -> list[list[list[str]]]:
    """Return every table of one section as rows of stripped cells, alignment rules removed."""
    found: list[list[list[str]]] = []
    inside = False
    for line in section(title).splitlines():
        if not line.startswith("|"):
            inside = False
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(RULE_CELL.match(cell) for cell in cells):
            continue
        if not inside:
            found.append([])
            inside = True
        found[-1].append(cells)
    return found


def quoted(cell: str) -> str:
    """Return the first backticked token of a table cell, which is the value the guide states."""
    match = BACKTICKED.search(cell)
    assert match is not None, f"docs/training.md: table cell states no quoted value: {cell!r}"
    return match.group(1)


def string_literals(node: ast.AST) -> list[str]:
    """Return every string literal under one node, including the pieces of an f-string."""
    return [child.value for child in ast.walk(node)
            if isinstance(child, ast.Constant) and isinstance(child.value, str)]


def raised_texts(module: str) -> list[str]:
    """Return the literals a `raise` statement of one module builds its message from."""
    tree = ast.parse((ROOT / module).read_text())
    return [text for node in ast.walk(tree)
            if isinstance(node, ast.Raise) for text in string_literals(node)]


def returned_texts(module: str) -> tuple[list[str], list[str]]:
    """Return the literals one module hands back to a caller instead of raising them.

    The two shapes are told apart because the guide tabulates them separately. A bare return is a
    note a caller interpolates into its own raised message, so it still reaches the operator as an
    exception. A literal appended to a failure list, or returned inside one, is a recorded breach:
    it reaches the operator through `performance_contract_failures` in a complete score record.
    """
    tree = ast.parse((ROOT / module).read_text())
    notes: list[str] = []
    recorded: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("append", "extend")):
            recorded.extend(string_literals(node))
        elif isinstance(node, ast.Return) and node.value is not None:
            target = recorded if any(isinstance(child, (ast.List, ast.ListComp))
                                     for child in ast.walk(node.value)) else notes
            target.extend(string_literals(node.value))
    return notes, recorded


def failure_rows(title: str) -> list[tuple[str, str]]:
    """Return the quoted message and module of every row of one failure table."""
    _, *body = tables(title)[0]
    return [(quoted(row[0]), quoted(row[1])) for row in body]


def documented_run_config() -> dict:
    """Return the one run configuration the guide publishes, parsed from its YAML block."""
    fences = YAML_FENCE.findall(guide_text())
    assert len(fences) == 1, "docs/training.md must publish exactly one run configuration"
    return yaml.safe_load(fences[0])


def documented_facts(scoring: dict) -> dict[str, str]:
    """Return the per-task requirements the guide tabulates, derived from one task contract."""
    experiments = scoring["experiments"]
    baseline = scoring["performance_baseline"]
    shared = {
        field: {profile[field] for profile in experiments.values()}
        for field in ("nodes", "gpus_per_node", "readiness_timeout_sec", "driver_timeout_sec")
    }
    uneven = sorted(field for field, values in shared.items() if len(values) != 1)
    assert not uneven, f"the guide states one value per task for each of: {uneven}"
    return {
        "Training kind": scoring["training_kind"],
        "Curve gate protocol": scoring["gate_policy"]["version"],
        "Nodes per experiment": str(shared["nodes"].pop()),
        "GPUs per node": str(shared["gpus_per_node"].pop()),
        "Gate driver": experiments["gate"]["driver"],
        "Performance driver": experiments["performance"]["driver"],
        "Readiness budget, seconds": str(shared["readiness_timeout_sec"].pop()),
        "Driver budget, seconds": str(shared["driver_timeout_sec"].pop()),
        # Printed at full precision: a rounded denominator in a guide is a different denominator.
        "Baseline denominator, step/hour": repr(baseline["steps_per_hour"]),
        "Timed steps behind the denominator": str(baseline["timed_step_count"]),
        "parallel_experiments": str(scoring.get("parallel_experiments", True)).lower(),
    }


def scoring_contract(task: str) -> dict:
    return load_yaml(ROOT / "tasks" / task / "task.yaml")["verifier"]["scoring"]


def test_requirements_table_matches_every_training_contract():
    """The guide publishes the topology, budgets, and denominator a caller plans a cluster around."""
    header, *body = tables("Task requirements")[0]
    assert [quoted(cell) for cell in header[1:]] == list(TASKS), \
        "the requirements table must have one column per training task, in a stable order"
    documented = {row[0].strip("`"): row[1:] for row in body}
    for column, task in enumerate(TASKS):
        expected = documented_facts(scoring_contract(task))
        assert set(documented) == set(expected), \
            "every requirements row must name a fact derived from the contracts"
        for label, value in expected.items():
            cell = documented[label][column]
            assert quoted(cell) == value, (
                f"docs/training.md: {task} {label} is documented as {quoted(cell)!r}, "
                f"but task.yaml declares {value!r}"
            )


def test_every_quoted_message_is_raised_by_the_module_the_guide_names():
    """A troubleshooting table is only useful while an operator can still find the message."""
    header, *body = tables("Troubleshooting")[0]
    assert header[:2] == ["Message", "Raised by"], \
        "the troubleshooting table must quote a message and name the module that raises it"
    assert len(body) >= 10, "the troubleshooting table must cover the named rejections of the route"
    for row in body:
        message, module = quoted(row[0]), quoted(row[1])
        source = ROOT / module
        assert source.is_file(), f"docs/training.md names an untracked module: {module}"
        assert message in source.read_text(), (
            f"docs/training.md quotes a message {module} no longer raises: {message!r}"
        )


def test_the_troubleshooting_table_only_claims_messages_that_really_abort_a_run():
    """A recorded breach in this table would send an operator looking for an exception that never
    comes: it leaves a scored result behind instead, so it belongs to the other table."""
    for message, module in failure_rows("Troubleshooting"):
        notes, recorded = returned_texts(module)
        assert not any(message in text for text in recorded), (
            f"docs/training.md lists {message!r} as raised, but {module} records it as a "
            "contract failure; move the row to Performance contract failures"
        )
        # A module may also hand a note back for a caller to interpolate into its own message,
        # which is how the absent log tail reaches an operator.
        assert any(message in text for text in [*raised_texts(module), *notes]), (
            f"docs/training.md quotes {message!r} as a message of {module}, but the module "
            "neither raises it nor returns it for a caller to raise"
        )


def test_every_recorded_failure_is_returned_by_the_module_the_guide_names():
    """The performance contracts report a breach by returning it, so an operator finds its text in
    `gate-result.json` rather than in a traceback. The table has to describe that, key for key."""
    header, *body = tables("Performance contract failures")[0]
    assert header[:2] == ["Failure", "Recorded by"], \
        "the table must quote a failure and name the module that records it"
    assert len(body) >= 10, \
        "the table must cover the breaches both performance contracts can record"
    verifier = (ROOT / VERIFIER).read_text()
    for message, module in failure_rows("Performance contract failures"):
        assert (ROOT / module).is_file(), f"docs/training.md names an untracked module: {module}"
        notes, recorded = returned_texts(module)
        assert any(message in text for text in recorded), (
            f"docs/training.md quotes {message!r} as a failure {module} records, but the module "
            "no longer returns that text in a failure list"
        )
        assert not any(message in text for text in raised_texts(module)), (
            f"docs/training.md lists {message!r} as recorded, but {module} raises it; a raised "
            "message aborts the trial instead of being collected, so the row belongs to "
            "Troubleshooting"
        )
        # The list only exists because TrainVerifier folds these modules into it: one is imported
        # by name, the other is loaded out of the trusted payload bundle by file name.
        assert module == VERIFIER or Path(module).stem in verifier, (
            f"docs/training.md credits {module} with recording a performance contract failure, "
            f"but {VERIFIER} does not use it"
        )


def test_the_two_failure_tables_never_claim_the_same_text():
    """One text cannot both abort a trial and be collected into its score record."""
    raised = {message for message, _ in failure_rows("Troubleshooting")}
    recorded = {message for message, _ in failure_rows("Performance contract failures")}
    assert not raised & recorded, \
        f"docs/training.md tabulates the same text as raised and as recorded: {raised & recorded}"


def test_reward_key_table_names_every_published_reward_key():
    """A caller reads the guide to know what a scored training run publishes, key for key."""
    published = _build_rewards({"timed_steps_sec": 120.0, "timed_step_count": 4},
                               {"status": "PASS"}, 100.0)
    rows = tables("5. Read what the verifier recorded")[1]
    header, *body = rows
    assert header[0] == "Key", "the second table of the outputs section must name the reward keys"
    documented = {token for row in body for token in BACKTICKED.findall(row[0])}
    assert documented == set(published), \
        f"the reward key table disagrees with the score record: {documented ^ set(published)}"


@pytest.mark.parametrize("task", TASKS)
def test_documented_run_configuration_compiles_for_every_training_task(tmp_path, task):
    """The published configuration is the one a caller copies, so it must really compile."""
    config = documented_run_config()
    assert config["tasks"] == [{"path": f"tasks/{TASKS[0]}"}], \
        "the published configuration must select one training task by its repository path"
    config["tasks"] = [{"path": f"tasks/{task}"}]
    result = prepare_run(config, root=ROOT, directory=tmp_path / "compiled")
    assert "runtime" not in result
    assert result["verifier"]["import_path"] == "verify.training.train_verifier:TrainVerifier"
    compiled = load_yaml(Path(result["tasks"][0]["path"]) / "task.yaml")
    # The guide states which side each caller block lands on; a swap would hand the training job a
    # credential meant for the verifier environment, or hide a cluster request from the provider.
    settings = config["runtime"]["training"]
    assert compiled["environment"]["env"] == settings["task_env"]
    assert compiled["verifier"]["environment"]["env"] == settings["driver_env"]
    recorded = json.loads((tmp_path / "compiled" / "sources.json").read_text())
    assert recorded["provider"] == config["environment"]["import_path"]
    assert recorded["verifier_disabled"] is False
    assert recorded["injected_env_keys"] == {"task_env": sorted(settings["task_env"]),
                                             "driver_env": sorted(settings["driver_env"])}


def test_the_documented_provider_is_not_a_repository_module():
    """The guide asks the caller to supply the provider, so its example must not look importable."""
    module = documented_run_config()["environment"]["import_path"].split(":")[0]
    assert not (ROOT / f"{module.replace('.', '/')}.py").exists(), \
        "the example provider must stay a placeholder a caller has to replace"
