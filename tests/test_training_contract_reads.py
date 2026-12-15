"""Every field the published training contracts declare, read back against the code that runs them.

A `task.yaml` is the document a third party edits: it is where a run's image, dataset, workload,
budgets, gate policy, and admitted thresholds are stated, and the guides send an author there for
each of them. A key that document declares and nothing reads is the one failure that document can
hide - the edit is accepted, the compile passes, the run ignores it, and the receipt comes back as
if the number had been honoured - and no required-field check can see it, because every such check
reads the contract from the code outwards and a field no code reads is a field no check visits.

So this file reads the other direction, once over each published training contract: every field it
declares, down to the values that are not sections, against what the modules of this checkout reach
by name. What answers a field is `field_read` with the limits the `fields` group of the repository
health check documents - the leaf has to be a key some module reaches and every section above it a
name that module handles, which proves the names rather than the chain - so a key nobody spells is
reported while a key two modules happen to share is answered. A field read on a route this checkout
only hands to a cluster is answered the same way, because the module that writes the launch command
spells it.

Two ledgers stand in front of that walk, each holding the fields the reading cannot answer for.
RECORDED_FIELDS, in the health check itself, holds the fields a contract records for whoever reads
the contract rather than for a read: provenance, prose, a digest of a twin of a staged file, a
retry nothing retries. They are the entries this walk keeps honest - every one is still declared by
a published contract, still explained by the training guide, and, where it is a single value,
still read by nothing. OPEN_BLOCKS, below, holds the blocks that are read whole instead of key by
key: a map keyed by file name, the environment a job is started with, the per-family thresholds, the
optimizer parameters an upstream call is handed. The walk stops at those blocks and says why.

The reading is kept from passing in silence from both ends: the number of fields it visits has a
floor, a field no module reads is shown to be reported out of a contract written for that purpose,
and the contracts are shown to hide no field inside a list the walk steps over. What a contract has
to declare, and what each block owes its readers, is in `test_curve_contract_blocks.py`,
`test_train_verifier_host.py`, and the per-driver suites; the health check group that holds the
guides to these same fields is in `test_repo_health.py`.

One thing the walk above depends on is read here in its own right. Every field of the gate policy is
answered only because the modules that reach that block name it through the constant the curve
protocol binds, and `field_read` resolves a key named that way. So the last section holds the
checkout to that: the block is spelled in one place, the modules that read it are counted, and with
constant resolution dropped every one of those fields goes unanswered at once.
"""
from __future__ import annotations

import ast
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path

import pytest

from schemas.build import load_yaml
from scripts.release.check_repo_health import (
    NOT_DECLARING,
    RECORDED_FIELDS,
    Repo,
    constant_spellings,
    field_read,
    field_readers,
    module_field_names,
    read_tracked_text,
)
from verify.resources import payload_module

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("train-mimo-7b-sft-fp8", "train-qwen3-4b-longctxgrpo")
# The section of a contract this file walks, reached by `published` through this name. The sibling
# file that walks everything outside it prunes it by the same name and routes a block merged into it
# by the name each walk binds, so the constant has to be the section the walk really reads.
CONTRACT = "verifier.scoring"
GUIDE = "docs/training.md"
# The module RECORDED_FIELDS is written in, left out of the readers below: a table naming a field
# spells it, so the module carrying the ledger answers for every entry the ledger holds.
LEDGER = "scripts/release/check_repo_health.py"
# The gate policy, named the way every module that reads it names it, and the one module allowed to
# spell that name. Taking the block off the protocol rather than spelling it here is what makes the
# last section a reading of this checkout instead of a comparison of two copies of one word.
PROTOCOL = "verify/training/rl/rl_curve_protocol.py"
POLICY_BLOCK = payload_module("rl_curve_protocol.py").POLICY_BLOCK
# The blocks this walk stops at, mapped to what reads each one whole. Unlike a recorded field these
# are read - by an upstream call handed the block, by the job the environment is exported into, or
# by a reading that takes the whole mapping - so no key-by-key answer exists for them and a key
# inside one is not a knob an author is offered.
OPEN_BLOCKS = {
    "evaluation_baseline": "the baseline sources a task stages, keyed by the file name each is"
                           " written under rather than by a field name",
    "dataset.tokenizer_files": "the tokenizer files a renderer stages, keyed by file name the same"
                               " way, and verified as a set before the dataset is rendered",
    "launch_env": "the environment a training job is started with, keyed by variable name and read"
                  " inside the job by the recipe rather than by a module of this checkout",
    "experiments.*.overrides.launch_env": "what a branch changes in that environment, keyed and read"
                                          " the same way",
    "gate_policy.semantic_families": "the per-family thresholds a verdict is read against, keyed by"
                                     " family name and read family by family against the signals",
    "workload.adam": "the optimizer parameters, handed whole to the upstream optimizer rather than"
                     " read key by key",
}


def section(document: dict, path: str) -> dict:
    """Return one named section of a contract, reached name by name down the path given.

    Both walks of the scoring block reach it through CONTRACT this way instead of subscripting the
    two names inline, which is what makes that constant answerable: the file that walks the rest of
    a contract prunes the section each of these names and re-asks a merged block against the walk
    that reads it, so a name no walk reached would route a re-ask by a label rather than by a
    section.
    """
    for name in path.split("."):
        document = document[name]
    return document


def published(task: str) -> dict:
    """Return the scoring contract of one published training task."""
    return section(load_yaml(ROOT / f"tasks/{task}/task.yaml"), CONTRACT)


def declared(block: dict, prefix: str = ""):
    """Yield every `(path, value)` a contract section declares, the sections themselves included.

    A path is spelled relative to the section it is walked from, which is how a guide quotes one:
    `gate_policy.retry_on_inconclusive`, not the whole route to it through `verifier.scoring`.

    The rows of a list of objects are walked under the path of the list itself, so a field declared
    once per row is reached as the key a module reads it by. A training contract carries no such
    list, which the case below holds it to; an inference contract carries one, and the walk in
    `test_inference_contract_reads.py` reaches those fields through this same descent.
    """
    for key, value in block.items():
        path = f"{prefix}{key}"
        yield path, value
        if isinstance(value, dict) and value:
            yield from declared(value, f"{path}.")
        elif isinstance(value, list):
            for row in value:
                if isinstance(row, dict):
                    yield from declared(row, f"{path}.")


def answered(path: str, ledger) -> bool:
    """Return whether a ledger entry covers a path: the entry itself, or anything under it."""
    return any(fnmatchcase(path, entry) or fnmatchcase(path, f"{entry}.*") for entry in ledger)


@lru_cache(maxsize=1)
def contract_readers() -> tuple[tuple[frozenset[str], frozenset[str]], ...]:
    """Return the keys and bound names of every module that can read a published contract.

    Built by the health check's own reader, so a key named through a constant is answered here the
    way the `fields` group answers it rather than by a second reading of the same modules. The test
    suite answers nothing, for the reason the health check gives at `NOT_DECLARING`, and the ledger
    module is the one this walk skips on top of that, for the reason given at `LEDGER`.
    """
    readers, _, problems = field_readers(Repo.from_git(ROOT), skip=(LEDGER,))
    assert problems == [], problems
    return tuple((frozenset(keys), frozenset(bound)) for keys, bound in readers)


def unread_fields(scoring: dict) -> list[str]:
    """Return the fields a contract declares that no module reaches and no ledger answers for."""
    return sorted(path for path, value in declared(scoring)
                  if not isinstance(value, dict)
                  and not answered(path, RECORDED_FIELDS) and not answered(path, OPEN_BLOCKS)
                  and not any(field_read(path, keys, bound) for keys, bound in contract_readers()))


def recorded_values(entry: str) -> list:
    """Return the values the published contracts declare under one recorded entry."""
    return [value for task in TASKS for path, value in declared(published(task))
            if fnmatchcase(path, entry)]


# --- what a published contract declares and nothing reads -----------------------------------


@pytest.mark.parametrize("task", TASKS)
def test_a_published_training_contract_declares_no_field_the_code_never_reads(task):
    """The walk this file exists for, with a floor under the number of fields it visits.

    The floor guards the reading rather than the contracts: a walk that stopped descending, or a
    `field_read` that started answering for everything, would pass this in silence while binding
    nothing. What each path is held to is the comparison itself.
    """
    scoring = published(task)
    visited = [path for path, value in declared(scoring) if not isinstance(value, dict)]
    assert len(visited) >= 150
    assert unread_fields(scoring) == []


def test_the_walk_reports_a_field_no_module_reads():
    """The other end of the reading: a contract written to declare one unread key is reported.

    `gate_policy.version` is read by every curve protocol, so the answered half of the contract is
    the half this checkout really reads, and the reported half is the key beside it that nothing
    spells - which is the shape a retired or misspelled field arrives in.
    """
    assert unread_fields({"gate_policy": {"version": "train-curve/1", "retry_budget": 3}}) == [
        "gate_policy.retry_budget"]


@pytest.mark.parametrize("task", TASKS)
def test_a_published_training_contract_hides_no_field_inside_a_list(task):
    """Every path of this walk is one a guide can quote as it stands, so hold the contracts to that.

    Every list a training contract declares is a list of values - family names, accepted statuses,
    the per-step seconds of a recorded baseline - so every path above reads as a route from the
    contract root through named sections, which is how `docs/training.md` quotes one. A block that
    starts arriving as a list of objects is walked into rather than skipped, but the fields inside
    it are reached under the path of the list, and a guide quoting one of those would be quoting a
    key that exists once per row.
    """
    nested = sorted(path for path, value in declared(published(task))
                    if isinstance(value, list) and any(isinstance(row, dict) for row in value))
    assert nested == []


# --- the ledger of fields a contract records for its reader ----------------------------------


def test_every_recorded_field_is_still_declared_by_a_published_contract():
    """An entry covering nothing is reported, the way the other exemption tables shrink.

    A field retired from both contracts leaves an entry describing a key no author can edit, which
    reads to the next person as if the contract still carried it.
    """
    for entry in RECORDED_FIELDS:
        assert recorded_values(entry), entry


def test_every_recorded_field_is_explained_by_the_training_guide():
    """The reason an entry exists is owed to the reader of the contract, not to this table.

    A recorded field is one an author can edit without changing a run, so the guide that sends an
    author to `task.yaml` has to say so field by field; an entry the guide names nowhere leaves the
    contract looking like it offers a knob it does not.
    """
    guide = Repo.from_git(ROOT).read_text(GUIDE)
    for entry in RECORDED_FIELDS:
        assert f"`{entry}`" in guide, entry


def test_a_recorded_field_is_still_read_by_nothing():
    """The direction that shrinks the ledger: a field wired up stops being a recorded one.

    Only a single value is held here. A recorded block - `recipe` - is answered by whichever module
    spells that word beside a key of its own, which is the limit the health check documents for this
    reading, so the entry covering a block is held by the two directions above instead.
    """
    started = sorted(entry for entry in RECORDED_FIELDS
                     if not any(isinstance(value, dict) for value in recorded_values(entry))
                     and any(field_read(entry, keys, bound) for keys, bound in contract_readers()))
    assert started == []


def test_no_published_contract_asks_for_a_retry_no_route_performs():
    """The recorded field this ledger was opened for, pinned to the behaviour the code has.

    `gate_policy.retry_on_inconclusive` reads as the number of times an inconclusive curve verdict
    is replayed before it is believed. No route replays one: a verdict the gate cannot score ends
    the trial, and the field is read by nothing, so any value other than zero would describe
    behaviour this repository does not have to whoever reads the contract.
    """
    for task in TASKS:
        assert published(task)["gate_policy"]["retry_on_inconclusive"] == 0, task


def test_the_checkpoint_root_a_branch_exports_agrees_with_the_contract():
    """`checkpoints_base` is recorded, and the branch that exports it is where a run reads it.

    A branch hands the directory to its job as an environment variable, so the two spellings of one
    path are what an author has to keep together; a branch that exports a different root would have
    the contract record a directory no run writes to.
    """
    for task in TASKS:
        scoring = published(task)
        for branch, experiment in scoring["experiments"].items():
            exported = experiment.get("overrides", {}).get("launch_env", {})
            if "HARBOR_CHECKPOINTS_BASE" in exported:
                assert exported["HARBOR_CHECKPOINTS_BASE"] == scoring["checkpoints_base"], branch


# --- the ledger of blocks that are read whole -------------------------------------------------


def test_every_open_block_is_still_a_block_a_published_contract_declares():
    """An entry of the second ledger covering nothing is reported for the same reason as the first.

    A block renamed or retired leaves an entry that stops the walk at nothing, and with it the
    sentence explaining what reads that block whole.
    """
    sections = {path for task in TASKS for path, value in declared(published(task))
                if isinstance(value, dict)}
    for entry in OPEN_BLOCKS:
        assert any(fnmatchcase(section, entry) for section in sections), entry


def test_the_two_ledgers_answer_for_different_fields():
    """A field in both tables would be documented as recorded and as read whole at once.

    The ledgers differ in what they claim - that nothing reads a field, and that something reads a
    block without reaching its keys - so one field cannot be held by both.
    """
    assert not set(RECORDED_FIELDS) & set(OPEN_BLOCKS)


# --- the constant the gate policy of a contract is named through ------------------------------


@lru_cache(maxsize=1)
def parsed_modules() -> tuple[tuple[str, ast.Module], ...]:
    """Return every module the walk above reads a contract through, parsed, kept under its path.

    The same set `contract_readers` is built out of - the test suite answers nothing, for the reason
    the health check gives at `NOT_DECLARING`, and the ledger module is skipped on top of that, for
    the reason given at `LEDGER` - but kept by path rather than folded into readers, because the
    cases below ask which module reaches the gate policy and not whether any module does.
    """
    repo = Repo.from_git(ROOT)
    modules = []
    for name in sorted(repo.tracked):
        if not name.endswith(".py") or name.startswith(NOT_DECLARING) or name == LEDGER:
            continue
        text, unreadable = read_tracked_text(repo, name, "tracked module")
        assert unreadable == [], unreadable
        modules.append((name, ast.parse(text)))
    return tuple(modules)


@lru_cache(maxsize=1)
def checkout_spellings() -> dict[str, frozenset[str]]:
    """Return the string each top-level constant of this checkout binds, merged by constant name.

    Merged the way the health check merges them, so a module handed the name of a block by the
    module binding it answers for that block here as well.
    """
    merged: dict[str, set[str]] = {}
    for _, tree in parsed_modules():
        for constant, values in constant_spellings(tree).items():
            merged.setdefault(constant, set()).update(values)
    return {constant: frozenset(values) for constant, values in merged.items()}


def policy_readers() -> tuple[list[str], list[str]]:
    """Return the modules reaching the gate policy, split by how each of them names that block.

    A module is read twice: once with no constant resolved at all, which leaves only the block names
    it writes out as string literals, and once with the spellings of the whole checkout, which is how
    the health check reads it. A module reaching the block in the first reading spells the name; one
    reaching it only in the second names it through the constant that spells it.
    """
    spelled_out, through_constant = [], []
    for name, tree in parsed_modules():
        if POLICY_BLOCK in module_field_names(tree, {})[0]:
            spelled_out.append(name)
        elif POLICY_BLOCK in module_field_names(tree, checkout_spellings())[0]:
            through_constant.append(name)
    return through_constant, spelled_out


def policy_fields(task: str) -> list[str]:
    """Return the gate policy fields of one published contract the walk above answers for itself."""
    return sorted(path for path, value in declared(published(task))
                  if not isinstance(value, dict) and path.split(".")[0] == POLICY_BLOCK
                  and not answered(path, RECORDED_FIELDS) and not answered(path, OPEN_BLOCKS))


def test_the_gate_policy_is_spelled_by_the_one_module_that_binds_the_constant_naming_it():
    """The block name lives in one assignment, and no module reaches the block around it.

    A second spelling is what makes the reading of the whole block accidental: a module writing
    `config["gate_policy"]` out answers for every field under that block on its own, so the policy
    goes on reading as answered after the constant it is supposed to be named through stops spelling
    that word, and the refusals raised under the block then name a path the contracts no longer
    declare. The constant itself is read off the protocol rather than quoted here, so a rename moves
    both this case and the modules it is about.
    """
    binding = sorted(name for name, tree in parsed_modules()
                     if any(POLICY_BLOCK in values
                            for values in constant_spellings(tree).values()))
    assert binding == [PROTOCOL]
    assert policy_readers()[1] == []


def test_every_module_that_reaches_the_gate_policy_names_it_through_that_constant():
    """What the one spelling buys, counted: the readers that reach the block hold the same name.

    The floor is on the reading rather than on the modules - a count that collapsed because
    `module_field_names` stopped resolving constants, or because the readers stopped being parsed,
    would leave the case below passing for a reason it is not written about - and the protocol is
    named explicitly because the module binding the constant is also a reader of the block.
    """
    through_constant, _ = policy_readers()
    assert PROTOCOL in through_constant
    assert len(through_constant) >= 12


@pytest.mark.parametrize("task", TASKS)
def test_dropping_constant_resolution_leaves_the_whole_gate_policy_unanswered(task):
    """The walk above is held to depending on that resolution, once per published contract.

    Every field of the gate policy is answered through one name, so the reading is re-run with no
    constant resolved and the whole block has to go unanswered at once: that is what says the
    `fields` reading of the health check carries this block on its constant resolution rather than
    on a literal left somewhere in the checkout. Nothing outside the block may be lost in the same
    re-run, which is what keeps the case about this one name instead of about the reading as a
    whole.
    """
    bare = [(keys, bound) for keys, bound, _ in
            (module_field_names(tree, {}) for _, tree in parsed_modules())]
    fields = policy_fields(task)
    assert len(fields) >= 40
    assert [path for path in fields if any(field_read(path, keys, bound) for keys, bound in bare)] == []
    outside = sorted(path for path, value in declared(published(task))
                     if not isinstance(value, dict) and path.split(".")[0] != POLICY_BLOCK
                     and not answered(path, RECORDED_FIELDS) and not answered(path, OPEN_BLOCKS))
    assert [path for path in outside
            if not any(field_read(path, keys, bound) for keys, bound in bare)] == []
