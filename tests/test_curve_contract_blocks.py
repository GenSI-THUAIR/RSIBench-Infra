"""The two gate blocks every curve protocol reads a compiled training contract for, and the
admission receipt nested in one of them.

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
cannot ship unrequired and a required one cannot outlive the read it stands in front of. The same
check settles `gate_policy.admission`, the receipt a scored contract carries one level further in,
which is read for the verdict a run is refused on and for the identifier its calibration asset is
bound to. Held with them is the name each of the three blocks is read under, because a block name is
written both where the block is indexed and into the refusals raised under it: renaming one at the
read alone would leave a scored run pointed at a path its contract no longer has, which is a wrong
answer rather than an error. Held beside them is the version each protocol is pinned under, because
selecting a protocol is a match against the versions its candidates bind: two protocols pinned under
one version are answered by whichever a reader hands over first, and the frozen list of versions the
legacy driver branches on would go on naming a protocol nothing binds. The host loader's reading of
the document these two blocks sit in is in `test_train_verifier_host.py`, and what an admitted
contract is held to beyond declaring these fields is in `test_rl_gate.py` and the per-protocol
driver suites.
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from schemas.build import load_yaml
from tests.guide_tables import parsed
from tests.test_sft_driver_inputs import section_fields
from verify.resources import PAYLOADS, payload_module

base_protocol = payload_module("rl_curve_protocol.py")
sft_protocol = payload_module("train_curve_protocol.py")
ppo_protocol = payload_module("rl_ppo_curve_protocol.py")
kl_protocol = payload_module("rl_ppo_kl_curve_protocol.py")
driver_module = payload_module("rl_curve_driver.py")
train_driver = payload_module("rl_train_driver.py")

ROOT = Path(__file__).resolve().parents[1]
TASKS = (ROOT / "tasks/train-mimo-7b-sft-fp8", ROOT / "tasks/train-qwen3-4b-longctxgrpo")
# The route of the payload bundle these protocols ship on, which is what makes the set of them
# readable at all: a curve protocol is a training payload that binds a version, not a module this
# file remembers to name.
ROUTE = "training"


def source(module) -> str:
    """Return the repository path the payload bundle ships one imported module from."""
    return f"verify/{PAYLOADS[f'{module.__name__}.py']}"


# Every published curve protocol, the base one first because the other three are built on it and
# the readings below resolve a name against it.
CURVE = (base_protocol, sft_protocol, ppo_protocol, kl_protocol)
# Each of them by the version a gate policy pins it under, so a contract is read through the
# protocol it names rather than through one this file pairs with its task by hand.
PROTOCOLS = {module.PROTOCOL: module for module in CURVE}
# Where each of them is parsed from, read off the manifest that ships it rather than written out a
# second time, so a source read below cannot be one of a module this file never loaded.
MODULES = tuple(source(module) for module in CURVE)
CONTRACT = base_protocol.CONTRACT
# Each block by the name the protocols spell it under - which is both the path an author edits it at
# and the word every refusal raised under it carries - by the name it is bound to inside those
# modules, and by what it owes a recording and a scored run.
POLICY_BLOCK = base_protocol.POLICY_BLOCK
GATE_BLOCK = base_protocol.GATE_BLOCK
BLOCKS = (
    (POLICY_BLOCK, "policy", base_protocol.POLICY_FIELDS, base_protocol.ADMITTED_POLICY_FIELDS),
    (GATE_BLOCK, "gate", base_protocol.GATE_FIELDS, base_protocol.ADMITTED_GATE_FIELDS),
)
# The receipt nested inside the gate policy, by the name it is spelled under and the name it is
# bound to inside those modules. A recording run declares none of it, which is why it is held apart
# from the two blocks above rather than listed beside them.
RECEIPT = base_protocol.RECEIPT_BLOCK
POLICY_PATH = f"{CONTRACT}.{POLICY_BLOCK}"
# Every block name those modules hand the shared check, so neither the table above nor the reading
# of the call sites below can be left naming a block no protocol reads any more.
BLOCK_NAMES = (POLICY_BLOCK, GATE_BLOCK, RECEIPT)
A_BARE_READ = (KeyError, AttributeError, IndexError)
# The phrases the interpreter writes when a block is indexed or descended into as the wrong type,
# none of which can name a section of a contract.
ABOUT_PYTHON = ("list indices must be", "object has no attribute", "object is not subscriptable")


def published(task: Path):
    """Return a published compiled contract beside the curve protocol its gate policy pins."""
    scoring = load_yaml(task / "task.yaml")["verifier"]["scoring"]
    return scoring, PROTOCOLS[scoring[POLICY_BLOCK]["version"]]


def gate_block_calls(module: str) -> list[ast.Call]:
    """Return every call one module makes to the shared check, by the name it reaches it under."""
    return [node for node in ast.walk(parsed(module))
            if isinstance(node, ast.Call) and len(node.args) >= 2
            and "gate_block" in (getattr(node.func, "id", None),
                                 getattr(node.func, "attr", None))]


def module_constants(module: str) -> dict[str, str]:
    """Return the module-level string constants one module binds, by the name a read of it spells."""
    found: dict[str, str] = {}
    for node in parsed(module).body:
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)):
            found.update({target.id: node.value.value for target in node.targets
                          if isinstance(target, ast.Name)})
    return found


def block_spelled(node: ast.expr, module: str) -> str | None:
    """Return the block name one argument of the shared check names, through the constant it reads.

    The name is resolved against the constants that module binds and, for the three protocols built
    on the base one, against the base: `base.POLICY_BLOCK` and the bare name the SFT contract
    imports are the same constant. A string literal in that position answers nothing, which is what
    keeps a block spelled twice - once at the read and once in the path its nested receipt is
    refused under - from being counted as read while only one of the two spellings has moved.
    """
    name = getattr(node, "id", None) or getattr(node, "attr", None)
    if name is None:
        return None
    return {**module_constants(MODULES[0]), **module_constants(module)}.get(name)


def path_pieces(node: ast.expr) -> tuple[str, ...]:
    """Return the literal pieces of a nesting path, with whatever is formatted into it left out."""
    if isinstance(node, ast.JoinedStr):
        return tuple(part.value for part in node.values
                     if isinstance(part, ast.Constant) and isinstance(part.value, str))
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return (node.value,)
    return ()


def settled_blocks(module: str, bound: str) -> set[str]:
    """Return the blocks one module reads off a bound section through the shared check itself.

    `section_fields` reads what is indexed on a name, which is how every field of these blocks is
    reached; a block nested inside one of them is instead handed to `gate_block`, which names it in
    the refusal rather than letting the index speak. Counting those keeps the reading below honest
    about what is read off a block once part of it stops being indexed on it directly.
    """
    found = set()
    for call in gate_block_calls(module):
        if bound in (getattr(call.args[0], "id", None), getattr(call.args[0], "attr", None)):
            found.add(block_spelled(call.args[1], module))
    return found - {None}


def missing_fields(section: str, absent, under: str = CONTRACT) -> str:
    """Return the refusal a block is given once it declares none of what is read off it."""
    return f"{under}.{section} is missing the fields this curve gate reads: {sorted(absent)}"


# --- what the shared check refuses ---------------------------------------------------------


def test_a_contract_that_is_not_an_object_is_refused_before_a_block_is_indexed():
    """A recording run is pointed at a configuration written by hand rather than compiled, so the
    document itself can arrive as something other than a JSON object. Indexing one reaches whoever
    is holding it as a message about Python list indices or a missing attribute, which names
    neither the contract nor the block that was being looked for in it."""
    for document in ([], "gate_policy", 7, None):
        with pytest.raises(TypeError, match=f"^{re.escape(CONTRACT)} must be a JSON object, got "):
            base_protocol.gate_block(document, POLICY_BLOCK, base_protocol.POLICY_FIELDS)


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
        base_protocol.gate_block({POLICY_BLOCK: {"version": base_protocol.PROTOCOL}},
                                 POLICY_BLOCK, base_protocol.ADMITTED_POLICY_FIELDS)
    absent = set(base_protocol.ADMITTED_POLICY_FIELDS) - {"version"}
    assert str(refusal.value) == missing_fields(POLICY_BLOCK, absent)
    # A block declaring everything read off it is handed back, which is what the callers index.
    block = {name: name for name in base_protocol.GATE_FIELDS}
    assert base_protocol.gate_block({"gate": block}, "gate", base_protocol.GATE_FIELDS) is block


def test_an_admission_receipt_a_policy_never_declares_is_refused_by_the_policy_that_owes_it():
    """The receipt sits one level inside the gate policy, so its refusals name the policy rather
    than the contract root: an author editing a recipe fixes `gate_policy.admission`, and a reader
    told only that `verifier.scoring` is short of something has to find which block that was."""
    with pytest.raises(ValueError) as refusal:
        base_protocol.admission_block({})
    assert str(refusal.value) == (
        f"{POLICY_PATH} is missing the {RECEIPT} block this curve gate is read from"
    )


def test_an_admission_receipt_declared_as_something_else_is_refused_by_the_path_it_is_edited_at():
    """A receipt that is not an object is refused before the verdict is read off it. Descending into
    one reaches a scored run as a message about Python indices, which was how a policy carrying
    `admission: []` ended a trial: no part of the contract is named in that sentence."""
    where = re.escape(f"{POLICY_PATH}.{RECEIPT}")
    for receipt in ([], "admitted", 1, None):
        with pytest.raises(TypeError, match=f"^{where} must be a JSON object, got "):
            base_protocol.admission_block({RECEIPT: receipt})
    # A policy that is not an object at all is refused under the policy, not under the receipt.
    with pytest.raises(TypeError, match=f"^{re.escape(POLICY_PATH)} must be a JSON object, got "):
        base_protocol.admission_block([])


def test_every_field_the_admission_receipt_owes_is_named_at_once():
    """One refusal rather than one per read, the way the blocks above are named: a receipt a
    calibration tool wrote halfway through is worth one fix rather than one per missing field."""
    with pytest.raises(ValueError) as refusal:
        base_protocol.admission_block({RECEIPT: {}})
    assert str(refusal.value) == missing_fields(
        RECEIPT, base_protocol.ADMISSION_FIELDS, under=POLICY_PATH
    )
    # A receipt declaring everything read off it is handed back, which is what the callers index.
    receipt = {name: name for name in base_protocol.ADMISSION_FIELDS}
    assert base_protocol.admission_block({RECEIPT: receipt}) is receipt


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


@pytest.mark.parametrize("task", TASKS, ids=["sft", "rl"])
def test_no_part_of_a_published_admission_receipt_reaches_a_reader_as_a_bare_read(task):
    """The same reading as above, one level further in: neither a field the published receipt
    declares nor the receipt itself may be dropped or mistyped into a read no author can act on.

    This is where the two routes used to part. A contract whose receipt was written as a list loaded
    cleanly on the SFT route and ended the RL one with `list indices must be integers`, and a receipt
    short of the verdict ended it with `KeyError: 'status'` - the verdict is read by the two PPO
    protocols before anything else, so that read is the first thing a malformed receipt reaches.
    """
    scoring, protocol = published(task)
    cases = []
    for shape in ({}, [], "admitted", 1, None):
        config = copy.deepcopy(scoring)
        config[POLICY_BLOCK][RECEIPT] = shape
        cases.append((f"{POLICY_PATH}.{RECEIPT} = {shape!r}", config))
    for field in sorted(scoring[POLICY_BLOCK][RECEIPT]):
        config = copy.deepcopy(scoring)
        config[POLICY_BLOCK][RECEIPT].pop(field)
        cases.append((f"{POLICY_PATH}.{RECEIPT}.{field} dropped", config))

    unreadable = {}
    for where, config in cases:
        try:
            protocol.validate_config(config, admitted=True)
        except A_BARE_READ as refusal:
            unreadable[where] = f"{type(refusal).__name__}: {refusal}"
        except (ValueError, TypeError) as refusal:
            if any(phrase in str(refusal) for phrase in ABOUT_PYTHON):
                unreadable[where] = f"{type(refusal).__name__}: {refusal}"
    assert unreadable == {}, (
        f"{protocol.PROTOCOL} ends a scored trial with a read no author can act on for a receipt "
        f"that is: {unreadable}; settle the receipt before the verdict is read off it"
    )


@pytest.mark.parametrize("task", TASKS, ids=["sft", "rl"])
def test_a_recording_run_owes_no_admission_receipt(task):
    """A recording run is what produces the receipt, so it cannot be held to carrying one: the whole
    block is dropped from a published contract and the recording route still loads, while the same
    contract is refused once scored - by the policy, which is the block the receipt is missing from.
    """
    scoring, protocol = published(task)
    config = copy.deepcopy(scoring)
    config[POLICY_BLOCK].pop(RECEIPT)
    protocol.validate_config(config, admitted=False)
    expected = re.escape(missing_fields(POLICY_BLOCK, {RECEIPT}))
    with pytest.raises(ValueError, match=f"^{expected}$"):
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
    the admission receipt by the two PPO contracts, and the thresholds by the family check. The
    receipt is counted as read even though nothing indexes it on the policy any more - it is handed
    to the shared check, which names it, and `settled_blocks` is what reads that.
    """
    read = set().union(*(section_fields(module, bound) | settled_blocks(module, bound)
                         for module in MODULES))
    assert read == set(admitted_fields), (
        f"{CONTRACT}.{section} is read for {sorted(read)} and required to declare "
        f"{sorted(admitted_fields)}; a read with no default is a field the contract owes, and a "
        f"required field no module reads is one every future contract is asked for in vain"
    )
    assert set(always) <= read, (
        f"{CONTRACT}.{section} is required of a recording run for {sorted(set(always) - read)}, "
        f"which no module reads"
    )


def test_every_field_a_protocol_reads_off_the_admission_receipt_is_one_it_must_declare():
    """Read in both directions, the way the two blocks above are, because the receipt is required of
    every scored contract by one set and read by four modules in three places: the verdict before
    anything else on the two PPO routes, and the calibration identifier where the three assets are
    bound to the receipt that admitted them, on the host and on a pod alike.

    The verdict is read by two of the four modules and the identifier by all of them, and the receipt
    is one document either way: a contract that pins a calibration but states no verdict is one a
    tool stopped halfway through writing, so both are held against the one set rather than per route.
    """
    read = set().union(*(section_fields(module, RECEIPT) for module in MODULES))
    assert read == set(base_protocol.ADMISSION_FIELDS), (
        f"{POLICY_PATH}.{RECEIPT} is read for {sorted(read)} and required to declare "
        f"{sorted(base_protocol.ADMISSION_FIELDS)}; a read with no default is a field the receipt "
        f"owes, and a required field no module reads is one every future receipt is asked for in vain"
    )


def test_selecting_a_curve_protocol_names_the_block_the_version_is_pinned_in():
    """The first read of the per-branch file on a pod, before any protocol has been chosen to read
    the rest of it: a contract that declares no gate policy, or one that pins no version, is
    refused here by the block an author edits rather than as a bare key error in a log tail."""
    with pytest.raises(ValueError,
                       match=f"^{re.escape(CONTRACT)} is missing the {POLICY_BLOCK} block"):
        driver_module.protocol_for({})
    with pytest.raises(ValueError) as refusal:
        driver_module.protocol_for({POLICY_BLOCK: {}})
    assert str(refusal.value) == missing_fields(POLICY_BLOCK, base_protocol.POLICY_FIELDS)


# --- what each block is named by ---------------------------------------------------------------


def rename(monkeypatch, constant: str, renamed: str) -> None:
    """Rebind one block-name constant wherever these modules bind it, the way a rename would.

    Two of the four protocols import the names and two reach them on the base module, so a rename is
    acted out by rebinding every namespace that holds the constant rather than the base alone.
    """
    holders = [module for module in (base_protocol, sft_protocol, ppo_protocol, kl_protocol)
               if constant in vars(module)]
    assert holders, f"{constant} is bound by none of the curve protocol modules"
    for module in holders:
        monkeypatch.setattr(module, constant, renamed)


def test_every_block_the_shared_check_is_given_is_named_by_the_constant_its_path_is_built_from():
    """A block name is written twice: once where the block is read off the contract, and once into
    the path a block nested inside it is refused under. Spelled as literals, the two can part - the
    receipt of a renamed gate policy would keep being refused under `verifier.scoring.gate_policy`,
    a path the contract no longer has, which is a wrong answer rather than an error and so reaches
    nobody. So every call of the shared check names its block through one of the constants, no
    nesting path spells a block name in its own literal text, and the constants are exactly the
    blocks these four modules settle - a constant left behind by the last read of it is reported
    here rather than kept as a name nothing uses.
    """
    literals, named, in_paths = {}, set(), {}
    for module in MODULES:
        for call in gate_block_calls(module):
            spelled = block_spelled(call.args[1], module)
            if spelled is None:
                literals[f"{module}:{call.lineno}"] = ast.unparse(call.args[1])
            else:
                named.add(spelled)
            for keyword in call.keywords:
                if keyword.arg != "under":
                    continue
                for piece in path_pieces(keyword.value):
                    if any(block in piece for block in BLOCK_NAMES):
                        in_paths[f"{module}:{call.lineno}"] = piece
    assert literals == {}, (
        f"the shared check is handed a block name no constant answers for: {literals}; name it "
        f"through the constant every refusal raised under that block is built from"
    )
    assert in_paths == {}, (
        f"a nesting path spells a block name in its own text: {in_paths}; format the constant into "
        f"it, so a renamed block moves the path its nested blocks are refused under with it"
    )
    assert named == set(BLOCK_NAMES), (
        f"the shared check settles {sorted(named)} and this file holds {sorted(BLOCK_NAMES)}; a "
        f"block no protocol reads any more is one named here in vain"
    )


@pytest.mark.parametrize("task", TASKS, ids=["sft", "rl"])
@pytest.mark.parametrize("constant", ["POLICY_BLOCK", "GATE_BLOCK"])
def test_a_gate_block_renamed_at_its_constant_is_read_off_a_contract_under_the_new_name(
    task, constant, monkeypatch
):
    """Rename a block at the one place it is spelled and read a published contract again: it is the
    new name the protocol looks for, and the contract as published is now refused by the block the
    constant names. Both halves matter - a protocol that still found the old block would prove the
    constant is not what the read goes through, and one that refused the new name under the old
    would prove the refusal does not.
    """
    scoring, protocol = published(task)
    section = getattr(base_protocol, constant)
    renamed = f"{section}_renamed"
    rename(monkeypatch, constant, renamed)
    moved = copy.deepcopy(scoring)
    moved[renamed] = moved.pop(section)
    protocol.validate_config(moved, admitted=True)
    with pytest.raises(ValueError, match=f"^{re.escape(CONTRACT)} is missing the {renamed} block"):
        protocol.validate_config(copy.deepcopy(scoring), admitted=True)


def test_the_admission_receipt_is_refused_under_the_policy_block_by_the_name_that_constant_binds(
    monkeypatch,
):
    """The receipt is the one block refused under another block rather than under the contract root,
    which is the spelling this closes over: with the policy renamed, every refusal the receipt is
    given has to name the new path. The three cases above hold those same refusals under the
    published name; what a renamed policy used to be handed instead was a path naming a block its
    contract does not declare, and nothing in a log tail tells that apart from a contract that
    really is short of the receipt.
    """
    rename(monkeypatch, "POLICY_BLOCK", "gate_rules")
    moved = f"{CONTRACT}.gate_rules"
    with pytest.raises(ValueError) as refusal:
        base_protocol.admission_block({})
    assert str(refusal.value) == (
        f"{moved} is missing the {RECEIPT} block this curve gate is read from"
    )
    with pytest.raises(TypeError, match=f"^{re.escape(moved)} must be a JSON object, got "):
        base_protocol.admission_block([])
    with pytest.raises(ValueError) as short:
        base_protocol.admission_block({RECEIPT: {}})
    assert str(short.value) == missing_fields(
        RECEIPT, base_protocol.ADMISSION_FIELDS, under=moved
    )


# --- the version each protocol is pinned under ---------------------------------------------------


def identities() -> dict[str, str]:
    """Return the protocol identity each training-route payload binds, by the path it ships at.

    A curve protocol is what ships beside the drivers and binds a version at module level, which is
    what lets the set of them be read instead of listed: the manifest that ships a module answers
    whether it exists, so a protocol added to that route reaches the readings below as soon as it
    binds an identity rather than when somebody remembers to write it down twice.
    """
    found: dict[str, str] = {}
    for shipped in sorted(PAYLOADS.values()):
        if not (shipped.startswith(ROUTE) and shipped.endswith(".py")):
            continue
        version = module_constants(f"verify/{shipped}").get("PROTOCOL")
        if version is not None:
            found[f"verify/{shipped}"] = version
    return found


def pinning(version) -> dict:
    """Return a contract pinning one version and declaring the rest of what a selection reads."""
    policy = {field: {} for field in base_protocol.POLICY_FIELDS}
    return {POLICY_BLOCK: {**policy, "version": version}}


def selections() -> dict[str, tuple[str | None, ...]]:
    """Return the candidate set each reader hands the shared selection, by where it hands it over."""
    found: dict[str, tuple[str | None, ...]] = {}
    for shipped in sorted(PAYLOADS.values()):
        if not (shipped.startswith(ROUTE) and shipped.endswith(".py")):
            continue
        path = f"verify/{shipped}"
        for node in ast.walk(parsed(path)):
            if (isinstance(node, ast.Call) and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Tuple)
                    and "protocol_for" in (getattr(node.func, "id", None),
                                           getattr(node.func, "attr", None))):
                found[f"{path}:{node.lineno}"] = tuple(
                    getattr(element, "id", None) or getattr(element, "attr", None)
                    for element in node.args[1].elts)
    return found


def test_every_curve_protocol_the_bundle_ships_is_pinned_under_a_version_no_other_one_binds():
    """A pinned version is selected by matching it against the versions the candidates bind, in the
    order the reader asking for one hands them over, so the version is a protocol's identity. With
    two protocols sharing one, every reader of a contract pinning it answers with whichever comes
    first - the gate driver replaying all three, the preflight tool beside it, the host loader
    branching on the version it was handed, and the table in this file pairing a published contract
    with the protocol that reads it, which would hold one of them and drop the other - and a version
    a reader does not act on is refused by a list naming the shared one twice. None of that is an
    error anywhere, so it is held here, over the protocols the bundle ships rather than over a list
    of modules kept by hand.
    """
    shipped = identities()
    assert shipped == {source(module): module.PROTOCOL for module in CURVE}, (
        f"the training route ships {sorted(shipped)} binding a curve protocol identity and this "
        f"file loads {sorted(MODULES)}; a protocol shipped beside the drivers is held to the blocks "
        f"it reads a contract for, the version it is pinned under, and the legacy driver's list of "
        f"versions only once it is loaded here"
    )
    pinned: dict[str, list[str]] = {}
    for path, version in shipped.items():
        pinned.setdefault(version, []).append(path)
    shared = {version: paths for version, paths in pinned.items() if len(paths) > 1}
    assert shared == {}, (
        f"these protocols are pinned under a version another one binds too: {shared}; a contract "
        f"pinning it is answered by whichever of them the reader selecting one hands over first"
    )


def test_two_protocols_pinned_under_one_version_leave_a_selection_answering_with_the_first():
    """What the reading above stands in front of, acted out on candidates built here: the selection
    returns the first module whose version matches and never reaches the second, and a version
    outside the set is refused by a list carrying the shared one once per candidate. Neither is an
    error, and a protocol selected that way reads a contract admitted for the other one.
    """
    first = SimpleNamespace(PROTOCOL="rl-curve/97")
    second = SimpleNamespace(PROTOCOL="rl-curve/97")
    assert base_protocol.protocol_for(pinning("rl-curve/97"), (first, second)) is first
    with pytest.raises(ValueError) as refusal:
        base_protocol.protocol_for(pinning("rl-curve/98"), (first, second))
    assert str(refusal.value).endswith("this reader acts on rl-curve/97, rl-curve/97")


def test_the_driver_a_curve_task_is_kept_out_of_lists_exactly_the_versions_these_protocols_bind():
    """The legacy checkpoint driver branches on a frozen list of curve versions three times: for the
    gate keys a configuration owes, for whether sampler probe prompts are counted into the prompts a
    profile loads, and for refusing its own command line a curve task while naming the driver to run
    instead. Nothing there can derive the list - the modules binding these versions ship from two
    directories of the bundle and are imported flat on a pod, which a checkout cannot do - so it is
    written out, and a version renamed or added at its constant would leave it naming one nothing
    binds: the refusal that sends an operator to the curve driver is then not raised at all.
    """
    assert set(train_driver.CURVE_PROTOCOLS) == set(PROTOCOLS), (
        f"the legacy driver branches on {sorted(train_driver.CURVE_PROTOCOLS)} and these protocols "
        f"bind {sorted(PROTOCOLS)}; a curve task pinning a version that list omits is read for the "
        f"legacy gate keys and accepted by the checkpoint command line"
    )


def test_each_reader_hands_the_selection_candidates_out_of_the_protocols_shipped_beside_it():
    """Each reader states the protocols it acts on, because the published set is not the whole set
    for every one of them, and the set it states is read here off the call it hands over: a module
    binding no identity reaches a pod as an attribute error rather than as a refusal naming the
    versions a contract could have pinned, and one handed over twice is carried twice by that
    refusal. Which protocols a reader holds is its own call; that they are protocols at all is not.
    """
    handed = selections()
    assert len(handed) >= 2, (
        f"only {sorted(handed)} hands the shared selection a candidate set, and both the gate "
        f"driver and the preflight tool beside it do; a reading finding fewer has stopped finding "
        f"the call rather than found a reader that stopped making it"
    )
    shipped = {module.__name__ for module in CURVE}
    for where, candidates in handed.items():
        unknown = sorted(repr(name) for name in set(candidates) - shipped)
        assert unknown == [], (
            f"{where} hands the selection {', '.join(unknown)}, which binds no curve protocol "
            f"identity; reading `PROTOCOL` off it ends the run as an attribute error on a pod"
        )
        assert len(set(candidates)) == len(candidates), (
            f"{where} hands the selection {candidates}, where one protocol is handed over twice; a "
            f"version it does not act on is then refused by a list naming that one twice"
        )
