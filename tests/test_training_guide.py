"""Offline checks that the training route guide stays bound to the route it documents.

A route guide rots in five ways: the run configuration it publishes stops compiling, the contract
facts it tabulates drift away from `task.yaml`, the messages it promises in its troubleshooting
table are reworded in the code, a failure moves between being raised and being recorded without the
guide following, and a new rejection reaches an operator with no row at all. Each is checked here
against the real compiler, the real contracts, and the real modules, so the guide cannot describe a
route the repository no longer has.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import yaml

from schemas.build import load_yaml
from schemas.run_config import prepare_run
from tests.guide_tables import (
    ROOT,
    Coverage,
    Guide,
    coverage,
    raised_texts,
    rejections,
    returned_texts,
    unexplained,
)
from verify.training.train_verifier import _build_rewards

GUIDE = Guide("docs/training.md")
VERIFIER = "verify/training/train_verifier.py"
RL_CONTRACT = "verify/training/rl/rl_performance_contract.py"
TASKS = ("train-mimo-7b-sft-fp8", "train-qwen3-4b-longctxgrpo")
YAML_FENCE = re.compile(r"^```yaml\n(.*?)^```", re.DOTALL | re.MULTILINE)
BACKTICKED = re.compile(r"`([^`]+)`")


def documented_run_config() -> dict:
    """Return the one run configuration the guide publishes, parsed from its YAML block."""
    fences = YAML_FENCE.findall(GUIDE.text())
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
    header, *body = GUIDE.tables("Task requirements")[0]
    assert [GUIDE.quoted(cell) for cell in header[1:]] == list(TASKS), \
        "the requirements table must have one column per training task, in a stable order"
    documented = {row[0].strip("`"): row[1:] for row in body}
    for column, task in enumerate(TASKS):
        expected = documented_facts(scoring_contract(task))
        assert set(documented) == set(expected), \
            "every requirements row must name a fact derived from the contracts"
        for label, value in expected.items():
            cell = documented[label][column]
            assert GUIDE.quoted(cell) == value, (
                f"docs/training.md: {task} {label} is documented as {GUIDE.quoted(cell)!r}, "
                f"but task.yaml declares {value!r}"
            )


def test_every_quoted_message_is_raised_by_the_module_the_guide_names():
    """A troubleshooting table is only useful while an operator can still find the message."""
    header, *body = GUIDE.tables("Troubleshooting")[0]
    assert header[:2] == ["Message", "Raised by"], \
        "the troubleshooting table must quote a message and name the module that raises it"
    assert len(body) >= 10, "the troubleshooting table must cover the named rejections of the route"
    for row in body:
        message, module = GUIDE.quoted(row[0]), GUIDE.quoted(row[1])
        source = ROOT / module
        assert source.is_file(), f"docs/training.md names an untracked module: {module}"
        assert message in source.read_text(), (
            f"docs/training.md quotes a message {module} no longer raises: {message!r}"
        )


def test_the_troubleshooting_table_only_claims_messages_that_really_abort_a_run():
    """A recorded breach in this table would send an operator looking for an exception that never
    comes: it leaves a scored result behind instead, so it belongs to the other table."""
    for message, module in GUIDE.failure_rows("Troubleshooting"):
        handed = returned_texts(module)
        assert not any(message in text for text in handed.recorded), (
            f"docs/training.md lists {message!r} as raised, but {module} records it as a "
            "contract failure; move the row to Performance contract failures"
        )
        assert not any(message in text for text in handed.unattributed), (
            f"docs/training.md lists {message!r} as raised, but {module} hands that text back in "
            "a shape tests/guide_tables.py cannot place; raise it, or hand it back from a function "
            "that promises a string so the row says how an operator reads it"
        )
        # A module may also hand a note back for a caller to interpolate into its own message,
        # which is how the absent log tail reaches an operator.
        assert any(message in text for text in [*raised_texts(module), *handed.notes]), (
            f"docs/training.md quotes {message!r} as a message of {module}, but the module "
            "neither raises it nor returns it for a caller to raise"
        )


def test_every_recorded_failure_is_returned_by_the_module_the_guide_names():
    """The performance contracts report a breach by returning it, so an operator finds its text in
    `gate-result.json` rather than in a traceback. The table has to describe that, key for key."""
    header, *body = GUIDE.tables("Performance contract failures")[0]
    assert header[:2] == ["Failure", "Recorded by"], \
        "the table must quote a failure and name the module that records it"
    assert len(body) >= 10, \
        "the table must cover the breaches both performance contracts can record"
    verifier = (ROOT / VERIFIER).read_text()
    for message, module in GUIDE.failure_rows("Performance contract failures"):
        assert (ROOT / module).is_file(), f"docs/training.md names an untracked module: {module}"
        handed = returned_texts(module)
        assert not any(message in text for text in handed.unattributed), (
            f"docs/training.md quotes {message!r} as a failure {module} records, but the module "
            "hands that text back in a shape tests/guide_tables.py cannot place as a collected "
            "failure; collect it into the list of failures the contract returns"
        )
        assert any(message in text for text in handed.recorded), (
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


def rl_coverage() -> Coverage:
    """Return how the troubleshooting rows quoting the RL contract divide its rejections.

    Read per `raise` rather than per literal, so a message assembled out of a fixed stem and a
    joiner is one rejection the stem covers - and a message built out of joiners alone, with no
    stem a row could quote, is one nothing covers.
    """
    return coverage([message for message, module in GUIDE.failure_rows("Troubleshooting")
                     if module == RL_CONTRACT], rejections(RL_CONTRACT))


def test_the_troubleshooting_table_names_every_rejection_of_the_rl_contract():
    """The other direction of the same binding: a row cannot outlive its message, and a message
    cannot stay undocumented either. Held for this one module because its table coverage is
    complete - every rejection it can raise has a row - and a new rejection added beside them
    would otherwise reach an operator as a traceback the guide never mentions."""
    found = rl_coverage()
    assert found.named, f"docs/training.md must keep the rejections of {RL_CONTRACT} in its table"
    assert not found.unnamed, (
        f"{RL_CONTRACT} raises {[rejection.texts for rejection in found.unnamed]}, but no "
        "troubleshooting row of docs/training.md quotes it; document the rejection, lead its "
        "message with a stem a row can quote, or raise it from a module the guide covers in part"
    )


def test_no_rl_contract_row_stands_for_a_rejection_another_row_explains():
    """The same attribution read row by row. A row quotes the fixed part of a message, so a short
    quote also reaches the longer message of another rejection; coverage held by bare containment
    would then let one row answer for two failures, and deleting the more specific row would leave
    its rejection explained by a fix written for something else. A row may stand for several
    rejections only while they spell the message the same way, and a row standing for none is one
    a more specific row already covers."""
    found = rl_coverage()
    conflated = found.conflated()
    assert not conflated, (
        f"docs/training.md rows {sorted(conflated)} each cover rejections of {RL_CONTRACT} that "
        f"spell their message differently ({conflated}); quote a longer piece of each message so "
        "every rejection has the row whose fix explains it"
    )
    stale = unexplained(RL_CONTRACT, found)
    assert not stale, (
        f"docs/training.md rows {list(stale)} quote {RL_CONTRACT} but name no rejection a more "
        "specific row does not already name; drop the row, or quote the message of the rejection "
        "it was meant to explain"
    )


def test_the_two_failure_tables_never_claim_the_same_text():
    """One text cannot both abort a trial and be collected into its score record."""
    raised = {message for message, _ in GUIDE.failure_rows("Troubleshooting")}
    recorded = {message for message, _ in GUIDE.failure_rows("Performance contract failures")}
    assert not raised & recorded, \
        f"docs/training.md tabulates the same text as raised and as recorded: {raised & recorded}"


def test_reward_key_table_names_every_published_reward_key():
    """A caller reads the guide to know what a scored training run publishes, key for key."""
    published = _build_rewards({"timed_steps_sec": 120.0, "timed_step_count": 4},
                               {"status": "PASS"}, 100.0)
    rows = GUIDE.tables("5. Read what the verifier recorded")[1]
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
