"""Every field the published inference contracts declare, read back against the code that runs them.

`test_training_contract_reads.py` reads the two training contracts this way and says why: a key a
`task.yaml` declares and nothing reads is the one failure that document can hide, because every
required-field check reads a contract from the code outwards and a field no code reads is a field
no such check visits. The thirteen inference contracts are the larger half of that exposure - a
scored inference run is configured by a benchmark client block, a recorded denominator, a
correctness gate, and a reference gate, and an author editing any of them is editing the document
this repository publishes as the place to edit.

So this file reads the same direction over each published inference contract: every field it
declares, down to the values that are not sections and including the fields a list of objects
carries once per row, against what the modules of this checkout reach by name. What answers a field
is `field_read` with the limits the `fields` group of the repository health check documents, and the
walk, the readers it is held against, and the glob reading of a ledger are the ones that file
defines, so both halves of this reading answer the same way.

Three ledgers stand in front of the walk. RECORDED_FIELDS, in the health check, already holds the
measurement detail every recorded baseline keeps beside its timing, which both contract families
declare. RECORDED, below, holds what only an inference contract records for whoever reads the
contract: the provenance of a reference gate, a note about a timeout, the reference measurement a
calibration run took beside the denominator, and the secondary baselines and benchmark clients a
task carries as the record of a workload it is not scored on. OPEN_BLOCKS holds the blocks that are
read whole instead of key by key: an environment exported to a benchmark script, the arguments one
request is made with, the identity a reference pool is compared against.

Every entry of either ledger is held to shrinking. It still has to be declared by a published
contract, it still has to answer for a field this walk would otherwise report, and a recorded field
still has to be read by nothing - a field wired up stops being recorded. The guide an author is sent
to has to explain each recorded entry, spelled the way the contract spells it, so the knob that is
not one reads as what it is; that duty covers the health check's own entry as well, which these
contracts declare and only the training guide stated before. The reading itself is kept from passing in silence from both ends: the
number of fields it visits has a floor, a field no module reads is shown to be reported out of a
contract written for that purpose, and the fields inside a list of objects are shown to be reached.

What a published inference contract has to declare is in `test_open_lite_tasks.py`,
`test_h20_open_tasks.py`, and the per-evaluator suites; the health check group that holds the guides
to these same fields is in `test_repo_health.py`.
"""
from __future__ import annotations

from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from schemas.build import load_yaml
from scripts.release.check_repo_health import RECORDED_FIELDS, TASK_YAML, Repo, field_read
from tests.test_training_contract_reads import answered, contract_readers, declared, section

ROOT = Path(__file__).resolve().parents[1]
# The section of a contract this file walks, reached by `published` through this name, for the
# reason the training file gives beside the same constant: the walk over everything outside this
# section prunes it by the name each walk binds and re-asks a merged block against the walk that
# reads the section it arrives in.
CONTRACT = "verifier.scoring"
GUIDE = "docs/evaluation.md"
# What only an inference contract records for whoever reads it. A recorded path is quoted by the
# guide without backticks, because the `fields` group of the health check reports a quoted contract
# path no module reads and this ledger is the answer that group does not carry.
RECORDED = {
    "gate_gsm8k_reference.source": "where the thresholds of the GSM8K reference gate come from,"
                                   " recorded for whoever reproduces the calibration",
    "gate_gpqa_reference.source": "the same provenance for the GPQA reference gate",
    "bench_serving.bench_timeout_note": "prose on how the benchmark timeout was arrived at, for the"
                                        " reviewer of a measurement rather than for the client",
    "performance_baseline.gate_reference": "what the reference gate measured during the calibration"
                                           " run that recorded the denominator; a scored run is held"
                                           " to the gate itself, not to this measurement",
    "bench_serving_random": "the benchmark client of a random-prompt workload a task records but is"
                            " not scored on",
    "bench_serving_random_ids": "the same, for the random token-id workload",
    "performance_baseline_random": "the throughput that random-prompt workload reached, recorded"
                                   " beside the scored denominator rather than as one",
    "performance_baseline_random_ids": "the same, for the random token-id workload",
    "performance_baseline_pre_256k_window": "the throughput the task reached before its measurement"
                                            " window grew, kept as the record of what changed",
}
# The blocks this walk stops at, mapped to what reads each one whole. Unlike a recorded field these
# are read - spread into a request, exported to a process, or compared as one mapping - so no
# key-by-key answer exists for them and a key inside one is not a knob an author is offered.
OPEN_BLOCKS = {
    "bench_serving.agent_script_env": "the environment the benchmark script is started with, keyed"
                                      " by variable name and read inside that process",
    "realtime_video_benchmark.init": "the arguments the realtime session is opened with, handed"
                                     " whole to the endpoint after the keys it reserves are refused",
    "realtime_video_benchmark.events.payload": "the body of one injected event, forwarded whole to"
                                               " the endpoint as the event the session receives",
    "tts_benchmark.request": "the arguments each speech request is made with, spread whole into the"
                             " payload beside the text of a case",
    "video_benchmark.request": "the arguments each video request is made with, spread whole into the"
                               " payload and into the warmup request beside it",
    "video_benchmark.identity": "the sampling, metric, image, and hardware identity a reference pool"
                                " was built under, compared as one mapping against its manifest",
}
# A secondary block is a suffixed sibling of a block that is read: `bench_serving_random` beside
# `bench_serving`, `performance_baseline_random` beside `performance_baseline`. That is how one
# arrives in a contract, and the sibling it is named after is what it has to differ from.
SECONDARY = {"bench_serving": "dataset_name", "performance_baseline": "protocol"}


def inference_tasks() -> tuple[str, ...]:
    """Return every published task whose contract is scored on a platform rather than by training.

    The tasks are read off the checkout rather than listed, so a task added to this repository is
    walked by this file without an edit; a training contract declares no `platforms` section, which
    is the rule `CONTRIBUTING.md` states and the one that tells the two families apart.
    """
    repo = Repo.from_git(ROOT)
    names = []
    for name in sorted(repo.tracked):
        match = TASK_YAML.match(name)
        if match and load_yaml(ROOT / name).get("platforms"):
            names.append(match.group(1))
    return tuple(names)


TASKS = inference_tasks()


def published(task: str) -> dict:
    """Return the scoring contract of one published inference task."""
    return section(load_yaml(ROOT / f"tasks/{task}/task.yaml"), CONTRACT)


def unread_fields(scoring: dict, recorded=None, open_blocks=None) -> list[str]:
    """Return the fields a contract declares that no module reaches and no ledger answers for.

    The two local ledgers are arguments so that dropping one entry can be shown to report a field,
    which is how an entry that has stopped answering for anything is found.
    """
    recorded = RECORDED if recorded is None else recorded
    open_blocks = OPEN_BLOCKS if open_blocks is None else open_blocks
    return sorted({path for path, value in declared(scoring)
                   if not isinstance(value, dict)
                   and not answered(path, RECORDED_FIELDS) and not answered(path, recorded)
                   and not answered(path, open_blocks)
                   and not any(field_read(path, keys, bound) for keys, bound in contract_readers())})


def sections(entry: str) -> list[str]:
    """Return the published sections one ledger entry covers, for an entry naming a block."""
    return [path for task in TASKS for path, value in declared(published(task))
            if isinstance(value, dict) and fnmatchcase(path, entry)]


def values(entry: str) -> list:
    """Return the values the published contracts declare under one ledger entry."""
    return [value for task in TASKS for path, value in declared(published(task))
            if fnmatchcase(path, entry)]


# --- what a published contract declares and nothing reads -----------------------------------


@pytest.mark.parametrize("task", TASKS)
def test_a_published_inference_contract_declares_no_field_the_code_never_reads(task):
    """The walk this file exists for, with a floor under the number of fields it visits.

    The floor guards the reading rather than the contracts: a walk that stopped descending, or a
    `field_read` that started answering for everything, would pass this in silence while binding
    nothing. What each path is held to is the comparison itself.
    """
    scoring = published(task)
    visited = [path for path, value in declared(scoring) if not isinstance(value, dict)]
    assert len(visited) >= 30
    assert unread_fields(scoring) == []


def test_the_walk_covers_every_published_inference_task():
    """The task list is derived, so the derivation is what a retired `platforms` section would break.

    A contract that stopped being recognised as an inference one would leave this file walking
    twelve documents and reporting nothing about the thirteenth, which is the silence the floor
    above cannot see.
    """
    assert len(TASKS) >= 13
    assert all((ROOT / f"tasks/{task}/task.yaml").is_file() for task in TASKS)


def test_the_walk_reports_a_field_no_module_reads():
    """The other end of the reading: a contract written to declare one unread key is reported.

    `bench_serving.dataset_name` is read by the benchmark client, so the answered half of the
    contract is the half this checkout really reads, and the reported half is the key beside it that
    nothing spells - which is the shape a retired or misspelled field arrives in.
    """
    assert unread_fields({"bench_serving": {"dataset_name": "mooncake", "warmup_prompts": 4}}) == [
        "bench_serving.warmup_prompts"]


def test_the_walk_reaches_the_fields_a_list_of_objects_carries():
    """A list of rows carries fields once per row, and the walk is held to reaching them.

    A contract that declares its injected events as a list would otherwise hide every key inside
    those rows from this reading, so the descent is shown both ways: a key the realtime evaluator
    reads off an event answers, and a key beside it that nothing spells is reported.
    """
    assert unread_fields({"realtime_video_benchmark": {
        "events": [{"after_chunk": 3, "replay_count": 2}]}}) == [
        "realtime_video_benchmark.events.replay_count"]


# --- the ledger of fields a contract records for its reader ----------------------------------


def test_every_recorded_field_is_still_declared_by_a_published_contract():
    """An entry covering nothing is reported, the way the other exemption tables shrink.

    A field retired from every contract leaves an entry describing a key no author can edit, which
    reads to the next person as if the contract still carried it.
    """
    for entry in RECORDED:
        assert values(entry), entry


def test_a_recorded_field_is_still_read_by_nothing():
    """The direction that shrinks this ledger: a field wired up stops being a recorded one.

    Every entry here is held to it, blocks included, because no module of this checkout spells the
    name of any of them - a secondary baseline is reached by nothing at all, and the reference
    measurement beside a denominator is reached by no module that also names the block carrying it.
    """
    started = sorted(entry for entry in RECORDED
                     if any(field_read(entry, keys, bound) for keys, bound in contract_readers()))
    assert started == []


def test_every_recorded_field_is_explained_by_the_evaluation_guide():
    """The reason an entry exists is owed to the reader of the contract, not to this table.

    A recorded field is one an author can edit without changing a run, so the guide that sends an
    author to `task.yaml` has to say so field by field; an entry the guide names nowhere leaves the
    contract looking like it offers a knob it does not. A path is held to being named unquoted, for
    the reason given at RECORDED: a backticked path reaches the `fields` group of the health check,
    which would report the sentence for the rest of time.
    """
    guide = Repo.from_git(ROOT).read_text(GUIDE)
    for entry in RECORDED:
        assert entry in guide, entry
        if "." in entry:
            assert f"`{entry}`" not in guide, entry


def test_a_recorded_field_both_families_declare_is_explained_by_this_guide_too():
    """A field the health check's table answers for is owed to this guide as well, not only to one.

    RECORDED_FIELDS is explained field by field by `docs/training.md`, which is the guide a training
    author is sent to; an author editing one of the thirteen inference contracts is sent here. A
    field this walk answers out of that table while a published inference contract declares it is
    therefore a key an inference author can edit without changing a run, with the only sentence
    saying so in a guide written about the other contract family.

    Unlike RECORDED, these paths are held to being quoted, the way the training guide quotes them:
    the `fields` group of the health check exempts a path its own table holds, so a backticked path
    here states the field without being reported - and a path dropped from that table goes back to
    being reported rather than going quiet.
    """
    guide = Repo.from_git(ROOT).read_text(GUIDE)
    shared = sorted(entry for entry in RECORDED_FIELDS if values(entry))
    assert shared, "no entry of the health check's table answers for an inference contract any more"
    for entry in shared:
        assert f"`{entry}`" in guide, entry


def test_every_recorded_secondary_block_states_a_workload_the_scored_one_does_not():
    """The recorded blocks this ledger was opened for, pinned to what makes them unscoreable.

    A secondary baseline or benchmark client is the record of a workload a task is not scored on, and
    what says so inside the contract is the protocol or dataset it names: a block copying the scored
    sibling's workload would describe the measurement that is scored while being read by nothing,
    which is the one way a reader of these blocks can be misled about which number the score used.
    """
    for task in TASKS:
        scoring = published(task)
        for sibling, field in SECONDARY.items():
            for name in sorted(key for key in scoring if key.startswith(f"{sibling}_")):
                assert name in RECORDED, f"{task}: {name} is a secondary block no ledger holds"
                assert scoring[name].get(field) != scoring[sibling][field], f"{task}: {name}"


# --- the ledger of blocks that are read whole -------------------------------------------------


def test_every_open_block_is_still_a_block_a_published_contract_declares():
    """An entry of the second ledger covering nothing is reported for the same reason as the first.

    A block renamed or retired leaves an entry that stops the walk at nothing, and with it the
    sentence explaining what reads that block whole.
    """
    for entry in OPEN_BLOCKS:
        assert sections(entry), entry


# --- the ledgers held against each other and against the walk ---------------------------------


@pytest.mark.parametrize("entry", sorted(RECORDED) + sorted(OPEN_BLOCKS))
def test_every_ledger_entry_answers_for_a_field_this_walk_would_report(entry):
    """An entry that has stopped standing in front of anything is dead weight, so drop one and look.

    Both directions above hold an entry to a block or value a contract still declares, which a block
    whose keys the code has since started reading goes on satisfying. What is left to find is the
    entry nothing needs: with it gone the walk reports at least one field, or the sentence it carries
    explains a stop the reading no longer makes.
    """
    kept = {name: reason for name, reason in RECORDED.items() if name != entry}
    open_kept = {name: reason for name, reason in OPEN_BLOCKS.items() if name != entry}
    assert any(unread_fields(published(task), recorded=kept, open_blocks=open_kept)
               for task in TASKS), entry


def test_the_three_ledgers_answer_for_different_fields():
    """A field held twice would be documented as recorded and as read whole, or explained twice.

    The ledgers differ in what they claim - that nothing reads a field, and that something reads a
    block without reaching its keys - so one field cannot be held by both, and the health check's
    own table of recorded fields is what the training walk explains, so a path cannot be owed to two
    guides at once.
    """
    assert not set(RECORDED) & set(OPEN_BLOCKS)
    assert not set(RECORDED) & set(RECORDED_FIELDS)
    assert not set(OPEN_BLOCKS) & set(RECORDED_FIELDS)
