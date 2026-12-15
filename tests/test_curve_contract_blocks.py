"""The two gate blocks every curve protocol reads a compiled training contract for.

`verifier.scoring.gate_policy` pins the protocol version, the admitted identity and schedule, the
three assets a replay is scored against, the path its reference is published under, the receipt
that admitted them, and the per-family thresholds a verdict is read against; `verifier.scoring.gate`
sizes the replay and names the frozen trajectories it reads. Both are read key by key, and both are
read in two places: by the offline compiler on the host, which loads the contract before a cluster
exists, and by the trusted driver of a branch, which is started with a per-branch copy of the same
document on a pod where no loader runs in front of it. A field either reader reaches that the
contract never declared used to end a trial with a bare key error naming neither the document nor
the block it came out of, which is nothing an author can act on.

So the shared check both routes read these blocks through is held here: every refusal it raises,
the fields each published contract is read for on each of the two routes a run takes - scored and
recording - and both directions of the field sets themselves, so a field a protocol starts reading
cannot ship unrequired and a required one cannot outlive the read it stands in front of. The host
loader's reading of the document these two blocks sit in is in `test_train_verifier_host.py`, and
what an admitted contract is held to beyond declaring these fields is in `test_rl_gate.py` and the
per-protocol driver suites.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

import pytest

from schemas.build import load_yaml
from tests.test_sft_driver_inputs import section_fields
from verify.resources import payload_module

base_protocol = payload_module("rl_curve_protocol.py")
sft_protocol = payload_module("train_curve_protocol.py")
ppo_protocol = payload_module("rl_ppo_curve_protocol.py")
kl_protocol = payload_module("rl_ppo_kl_curve_protocol.py")
driver_module = payload_module("rl_curve_driver.py")

ROOT = Path(__file__).resolve().parents[1]
TASKS = (ROOT / "tasks/train-mimo-7b-sft-fp8", ROOT / "tasks/train-qwen3-4b-longctxgrpo")
# Every published curve protocol, by the version a gate policy pins it under, so a contract is read
# through the protocol it names rather than through one this file pairs with its task by hand.
PROTOCOLS = {module.PROTOCOL: module
             for module in (base_protocol, sft_protocol, ppo_protocol, kl_protocol)}
MODULES = ("verify/training/rl/rl_curve_protocol.py", "verify/training/train_curve_protocol.py",
           "verify/training/rl/rl_ppo_curve_protocol.py",
           "verify/training/rl/rl_ppo_kl_curve_protocol.py")
CONTRACT = base_protocol.CONTRACT
# Each block by the path an author edits it at, by the name it is bound to inside those modules -
# which is how every read of it is written - and by what it owes a recording and a scored run.
BLOCKS = (
    ("gate_policy", "policy", base_protocol.POLICY_FIELDS, base_protocol.ADMITTED_POLICY_FIELDS),
    ("gate", "gate", base_protocol.GATE_FIELDS, base_protocol.ADMITTED_GATE_FIELDS),
)
A_BARE_READ = (KeyError, AttributeError, IndexError)
# The phrases the interpreter writes when a block is indexed or descended into as the wrong type,
# none of which can name a section of a contract.
ABOUT_PYTHON = ("list indices must be", "object has no attribute", "object is not subscriptable")


def published(task: Path):
    """Return a published compiled contract beside the curve protocol its gate policy pins."""
    scoring = load_yaml(task / "task.yaml")["verifier"]["scoring"]
    return scoring, PROTOCOLS[scoring["gate_policy"]["version"]]


def missing_fields(section: str, absent) -> str:
    """Return the refusal a block is given once it declares none of what is read off it."""
    return f"{CONTRACT}.{section} is missing the fields this curve gate reads: {sorted(absent)}"


# --- what the shared check refuses ---------------------------------------------------------


def test_a_contract_that_is_not_an_object_is_refused_before_a_block_is_indexed():
    """A recording run is pointed at a configuration written by hand rather than compiled, so the
    document itself can arrive as something other than a JSON object. Indexing one reaches whoever
    is holding it as a message about Python list indices or a missing attribute, which names
    neither the contract nor the block that was being looked for in it."""
    for document in ([], "gate_policy", 7, None):
        with pytest.raises(TypeError, match=f"^{re.escape(CONTRACT)} must be a JSON object, got "):
            base_protocol.gate_block(document, "gate_policy", base_protocol.POLICY_FIELDS)


@pytest.mark.parametrize("section", [section for section, *_ in BLOCKS])
def test_a_gate_block_a_contract_never_declares_is_refused_by_the_block_it_owes(section):
    """The refusal names the block and the document, because a driver reading a per-branch file on
    a pod reaches an operator as a log tail with nothing else in it."""
    with pytest.raises(ValueError, match=f"^{re.escape(CONTRACT)} is missing the {section} block"):
        base_protocol.gate_block({}, section, ())


@pytest.mark.parametrize("section", [section for section, *_ in BLOCKS])
def test_a_gate_block_declared_as_something_else_is_refused_by_the_path_it_is_edited_at(section):
    """A block that is not an object is refused before a field is read off it, under the path an
    author edits it at rather than as whatever the first read of it would have said."""
    where = re.escape(f"{CONTRACT}.{section}")
    for block in ([], "frozen", 3):
        with pytest.raises(TypeError, match=f"^{where} must be a JSON object, got "):
            base_protocol.gate_block({section: block}, section, ())


def test_every_field_a_gate_block_owes_is_named_at_once():
    """One refusal rather than one per read: whoever holds this has the compiled contract in front
    of them and nothing else, so a block short of five fields is worth one fix rather than five."""
    with pytest.raises(ValueError) as refusal:
        base_protocol.gate_block({"gate_policy": {"version": base_protocol.PROTOCOL}},
                                 "gate_policy", base_protocol.ADMITTED_POLICY_FIELDS)
    absent = set(base_protocol.ADMITTED_POLICY_FIELDS) - {"version"}
    assert str(refusal.value) == missing_fields("gate_policy", absent)
    # A block declaring everything read off it is handed back, which is what the callers index.
    block = {name: name for name in base_protocol.GATE_FIELDS}
    assert base_protocol.gate_block({"gate": block}, "gate", base_protocol.GATE_FIELDS) is block


# --- what the published contracts are read for -----------------------------------------------


@pytest.mark.parametrize("task", TASKS, ids=["sft", "rl"])
def test_no_field_dropped_from_a_published_gate_block_reaches_a_reader_as_a_bare_read(task):
    """Read over both blocks of a published contract, field by field and route by route: no field
    either one declares may be dropped into a bare read of it or into a message about Python types.

    The cases above hold the check itself; this holds the field sets it is called with, which is
    what a protocol gaining a read has to pass. A field read by name and required of neither route
    is invisible to them - both published contracts declare it, so both load - and reaches an author
    only as the key error it ends the trial with. A field no route reads loads cleanly, and one a
    check of its own already covers is refused under that check's sentence; either answers this.
    """
    scoring, protocol = published(task)
    bare = {}
    for section, *_ in BLOCKS:
        for field in sorted(scoring[section]):
            for admitted in (True, False):
                config = copy.deepcopy(scoring)
                config[section].pop(field)
                where = f"{CONTRACT}.{section}.{field} admitted={admitted}"
                try:
                    protocol.validate_config(config, admitted=admitted)
                except A_BARE_READ as refusal:
                    bare[where] = f"{type(refusal).__name__}: {refusal}"
                except (ValueError, TypeError) as refusal:
                    if any(phrase in str(refusal) for phrase in ABOUT_PYTHON):
                        bare[where] = f"{type(refusal).__name__}: {refusal}"
    assert bare == {}, (
        f"{protocol.PROTOCOL} ends a trial with a read no author can act on for a contract that "
        f"omits: {bare}; name the field in the set its block is read for"
    )


@pytest.mark.parametrize("task", TASKS, ids=["sft", "rl"])
def test_a_recording_run_owes_only_the_fields_every_route_reads(task):
    """A recording run reads the contract to replay a calibration curve, not to score one: it
    reaches no admission receipt, no asset, and no threshold, so it owes none of those fields.

    Requiring them of it anyway would refuse the recording an admission is argued from before the
    assets it is meant to produce exist. Each field is therefore dropped from a published contract
    and the recording route run over it: the fields every route reads are named, and the rest load.
    """
    scoring, protocol = published(task)
    for section, _, always, admitted_fields in BLOCKS:
        for field in admitted_fields:
            config = copy.deepcopy(scoring)
            config[section].pop(field)
            if field in always:
                expected = re.escape(missing_fields(section, {field}))
                with pytest.raises(ValueError, match=f"^{expected}$"):
                    protocol.validate_config(config, admitted=False)
            else:
                protocol.validate_config(config, admitted=False)
                # The same contract is refused once the run is scored rather than recorded.
                with pytest.raises(ValueError, match=f"^{re.escape(missing_fields(section, {field}))}$"):
                    protocol.validate_config(config, admitted=True)


# --- what those field sets are held against ---------------------------------------------------


@pytest.mark.parametrize(
    "section,bound,always,admitted_fields", BLOCKS, ids=[section for section, *_ in BLOCKS],
)
def test_every_field_a_protocol_reads_off_a_gate_block_is_one_the_block_must_declare(
    section, bound, always, admitted_fields
):
    """Read in both directions against the modules, so neither side of this can go stale quietly.

    A field read off one of these blocks by name and with no default is a field the contract owes,
    and a field required of every future contract that no module reads any more is one asked for in
    vain - the refusal fires before the read that would have proved it, which is what leaves this
    reading as the only thing that could report it. The four protocol modules are read together
    because they share one base: the version, identity, and schedule are read off the policy there,
    the admission receipt by the two PPO contracts, and the thresholds by the family check.
    """
    read = set().union(*(section_fields(module, bound) for module in MODULES))
    assert read == set(admitted_fields), (
        f"{CONTRACT}.{section} is read for {sorted(read)} and required to declare "
        f"{sorted(admitted_fields)}; a read with no default is a field the contract owes, and a "
        f"required field no module reads is one every future contract is asked for in vain"
    )
    assert set(always) <= read, (
        f"{CONTRACT}.{section} is required of a recording run for {sorted(set(always) - read)}, "
        f"which no module reads"
    )


def test_selecting_a_curve_protocol_names_the_block_the_version_is_pinned_in():
    """The first read of the per-branch file on a pod, before any protocol has been chosen to read
    the rest of it: a contract that declares no gate policy, or one that pins no version, is
    refused here by the block an author edits rather than as a bare key error in a log tail."""
    with pytest.raises(ValueError, match=f"^{re.escape(CONTRACT)} is missing the gate_policy block"):
        driver_module.protocol_for({})
    with pytest.raises(ValueError) as refusal:
        driver_module.protocol_for({"gate_policy": {}})
    assert str(refusal.value) == missing_fields("gate_policy", base_protocol.POLICY_FIELDS)
