"""Every field a published contract declares outside its scoring block, read back against the code.

`test_training_contract_reads.py` and `test_inference_contract_reads.py` read the scoring block of
all fifteen published contracts this way and say why: a key a `task.yaml` declares and nothing reads
is the one failure that document can hide, because every required-field check reads a contract from
the code outwards and a field no code reads is a field no such check visits. The scoring block is
not all of that document. Outside it a contract states the image and model a run is served from, the
asset groups and mount paths those arrive through, the resource profile the platform allocates, the
timeouts a trial is held to, and the display metadata the agent-facing instruction is rendered from
- sections an author edits exactly as often, and in the same file.

So this file reads the same direction over the rest of each published contract: every field it
declares outside `verifier.scoring`, down to the values that are not sections, against what this
checkout reaches by name. What answers a field is `field_read` with the limits the `fields` group of
the repository health check documents, and the walk and the glob reading of a ledger are the ones
`test_training_contract_reads.py` defines, so all three readings answer the same way.

One reader the sibling files have no need of is added here. The agent-facing instruction is not
written by a module: `schemas/instruction_template.py` builds a context and hands it to a Jinja
template, and the template is where `metadata.display.python_row` or `environment.skills_dir` is
spelled. A reading that parsed only Python would report those fields as read by nothing while the
published instruction states them, so the templates are parsed too, by the same discipline the
module reader uses - a name reached as an attribute, a string subscript, or the first argument of a
`get` call is a key, an attribute in the function position of a call is a method rather than a key,
and a template variable is a bound name. Each template answers on its own, and each is held to
answering for a field nothing else reads.

Two ledgers stand in front of the walk. RECORDED holds the pointers a contract carries for whoever
reads it rather than for a run - the upstream cookbook a clean launch follows, and the readable tag
of an image a run pulls by digest - and `tasks/README.md` is where each of them is explained,
unquoted, because the `fields` group of the health check reports a quoted contract path no module
reads. OVERRIDES holds a block that is not read at the path it is written at: a platform block
merged into the scoring contract before anything reads it, whose fields are therefore re-asked at
the paths they arrive under, against the walk that reads the section they land in. Which walk that
is takes both halves of the question: the sibling files read one section each by the name they bind,
and both of them bind `verifier.scoring`, so the section an override names is paired with the family
of the task carrying it rather than handed to a fixed one of the two.

Both ledgers are held to shrinking, the way the sibling ledgers are: an entry still has to cover
something a published contract declares, a recorded pointer still has to be read by nothing, and an
entry that has stopped standing in front of a field the walk would report is dead weight. The
reading itself is kept from passing in silence from both ends: the number of fields it visits has a
floor, a field no module reads is shown to be reported, the pruned block is shown to be exactly the
one the sibling files read, and the three walks together are shown to visit every field the
contracts declare, so no section is left read by none of them.

What a published contract has to declare is in `test_schemas_build.py`, `test_open_lite_tasks.py`,
`test_h20_open_tasks.py`, and the per-evaluator suites; the health check group that holds the guides
to these same fields is in `test_repo_health.py`.
"""
from __future__ import annotations

import copy
from fnmatch import fnmatchcase
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from jinja2 import Environment, nodes

from schemas.build import load_yaml
from scripts.release.check_repo_health import RECORDED_FIELDS, TASK_YAML, Repo, field_read
from tests import test_inference_contract_reads as inference
from tests import test_training_contract_reads as training
from tests.test_training_contract_reads import answered, contract_readers, declared, section

ROOT = Path(__file__).resolve().parents[1]
# The block the two sibling files read, pruned here so that every field of a contract is visited by
# exactly one of the three walks and none of them reads a section twice.
CONTRACT = "verifier.scoring"
GUIDE = "tasks/README.md"
TEMPLATE_DIR = "schemas/templates/"
TEMPLATE_SUFFIX = ".tmpl"
# The names a Jinja call reads a key by, which are the names the module reader takes a key from too.
TEMPLATE_KEY_CALLS = {"get", "pop", "setdefault"}
# What a contract records for whoever reads it rather than for a run. A recorded path is named by
# the guide without backticks, because the `fields` group of the health check reports a quoted
# contract path no module reads and this ledger is the answer that group does not carry.
RECORDED = {
    "environment.cookbook_url": "the upstream cookbook or recipe the clean launch follows, recorded"
                                " for whoever compares this contract against it",
    "environment.image_name": "the readable tag of the image a run is served from, recorded beside"
                              " the digest the run actually pulls",
}
# The blocks a contract declares in one place and something reads in another, mapped to the section
# each is merged into before it is read. A field inside one is not answered where it is written: it
# is re-asked under the path it arrives at, against the walk that reads the section it lands in.
OVERRIDES = {
    "platforms.modal.video_calibration": CONTRACT,
}
# The walks this file re-asks a merged block against, each reading one section of the contracts it
# claims. Both of these read `verifier.scoring`, each over one contract family, so the section an
# override names does not on its own say which of them answers: `rereads` pairs the name with the
# family of the task carrying the block.
SIBLINGS = (inference, training)


def published_tasks() -> tuple[str, ...]:
    """Return every published task of this checkout, both contract families.

    The tasks are read off the checkout rather than listed, so a task added to this repository is
    walked by this file without an edit, and `test_the_three_walks_read_the_same_contracts` holds
    this list to being the union of the two lists the sibling files walk.
    """
    repo = Repo.from_git(ROOT)
    return tuple(match.group(1) for match in (TASK_YAML.match(name) for name in sorted(repo.tracked))
                 if match)


TASKS = published_tasks()


def instruction_templates() -> tuple[str, ...]:
    """Return every instruction template this repository renders, read off the checkout."""
    repo = Repo.from_git(ROOT)
    return tuple(name for name in sorted(repo.tracked)
                 if name.startswith(TEMPLATE_DIR) and name.endswith(TEMPLATE_SUFFIX))


TEMPLATES = instruction_templates()


def template_field_names(source: str) -> tuple[set[str], set[str]]:
    """Return the keys one instruction template reaches and the variables it is rendered with.

    This is `module_field_names` read over a Jinja tree instead of a Python one, and it keeps the
    same limits for the same reasons: a key is a name the template reaches a value by - an attribute,
    a string subscript, or the first argument of a `get`/`pop`/`setdefault` call - and an attribute
    in the function position of a call is a method the template calls rather than a key it reads, so
    a path whose leaf is `items` or `lower` is not answered by every template that walks a mapping.
    A bound name is a template variable, which is how a section reaches the template: the context
    aliases `verifier.scoring` to `vc` and `metadata.display` to `disp`, so a section a path runs
    through is often named by the context that renders the template rather than by its body.
    """
    tree = Environment().parse(source)
    called = {node.node for node in tree.find_all(nodes.Call)}
    keys: set[str] = set()
    bound: set[str] = set()
    for node in tree.find_all((nodes.Getattr, nodes.Getitem, nodes.Name, nodes.Call)):
        if isinstance(node, nodes.Getattr):
            if node not in called:
                keys.add(node.attr)
        elif isinstance(node, nodes.Getitem):
            if isinstance(node.arg, nodes.Const) and isinstance(node.arg.value, str):
                keys.add(node.arg.value)
        elif isinstance(node, nodes.Name):
            bound.add(node.name)
        elif isinstance(node, nodes.Call):
            if (isinstance(node.node, nodes.Getattr) and node.node.attr in TEMPLATE_KEY_CALLS
                    and node.args and isinstance(node.args[0], nodes.Const)
                    and isinstance(node.args[0].value, str)):
                keys.add(node.args[0].value)
    return keys, bound


@lru_cache(maxsize=None)
def template_readers(templates: tuple[str, ...] = TEMPLATES):
    """Return what each named instruction template reaches, one reader per template.

    A template answers on its own rather than as part of a union of all of them, which is how the
    module readers answer and what makes a single template droppable: the case below renders the
    walk without one template and looks for the field that template is the only reader of.
    """
    repo = Repo.from_git(ROOT)
    readers = []
    for name in templates:
        keys, bound = template_field_names(repo.read_text(name))
        readers.append((frozenset(keys), frozenset(bound)))
    return tuple(readers)


@lru_cache(maxsize=None)
def readers(templates: tuple[str, ...] = TEMPLATES):
    """Return every reader a field declared outside the scoring block can be answered by."""
    return contract_readers() + template_readers(templates)


def pruned(document: dict) -> dict:
    """Return one contract with the block the sibling files read removed from it."""
    document = copy.deepcopy(document)
    head, _, block = CONTRACT.partition(".")
    document.get(head, {}).pop(block, None)
    return document


def rereads(target: str, task: str | None):
    """Return the walk that reads the section a merged block arrives in, for one contract.

    An override states the section its block is merged into, and the walk reading that section is
    where the fields landing there are answered - with the readers and the ledgers of the family
    whose contracts that walk claims. Both sibling walks read `verifier.scoring`, so the section
    name picks between them only together with the task: a block merged into a training contract is
    re-asked against the training walk, and the same block on an inference contract against the
    inference one. Neither a section no sibling walk reads nor a task no sibling walk claims leaves
    anything to re-ask against, which is raised here rather than answered out of whichever walk this
    line would otherwise have named.
    """
    for module in SIBLINGS:
        if module.CONTRACT == target and task in module.TASKS:
            return module.unread_fields
    raise LookupError(f"no walk of this suite reads {target} of {task}")


def published(task: str) -> dict:
    """Return the published contract of one task, outside the block the sibling files read."""
    return pruned(load_yaml(ROOT / f"tasks/{task}/task.yaml"))


def leaves(document: dict) -> list[str]:
    """Return every path a walk visits in one document: the values that are not sections."""
    return [path for path, value in declared(document) if not isinstance(value, dict)]


def unread_fields(document, task=None, recorded=None, overrides=None,
                  templates=TEMPLATES) -> list[str]:
    """Return the fields a contract declares outside its scoring block that nothing reads.

    A field inside an override block is re-asked under the path it arrives at, including a field
    that would answer where it is written: what the contract offers an author is a value that
    reaches the merged section, so the merged path is the only one worth proving. The re-ask is
    grouped by the section each block is merged into and handed to the walk `rereads` names for it,
    so the task is required of any document carrying an override - it is what tells the two walks of
    the scoring block apart. The ledgers and the templates are arguments so that dropping one entry
    or one template can be shown to report a field, which is how an entry or a reader that has
    stopped answering for anything is found.
    """
    recorded = RECORDED if recorded is None else recorded
    overrides = OVERRIDES if overrides is None else overrides
    reader_set = readers(templates)
    reported: set[str] = set()
    merged: dict[str, dict[str, tuple[str, object]]] = {}
    for path, value in declared(document):
        if isinstance(value, dict):
            continue
        entry = next((name for name in overrides if path.startswith(f"{name}.")), None)
        if entry is not None:
            merged.setdefault(overrides[entry], {})[path[len(entry) + 1:]] = (path, value)
        elif (not answered(path, recorded)
                and not any(field_read(path, keys, bound) for keys, bound in reader_set)):
            reported.add(path)
    for target, arrivals in merged.items():
        rebased = {arrival: value for arrival, (_, value) in arrivals.items()}
        reported.update(arrivals[arrival][0] for arrival in rereads(target, task)(rebased))
    return sorted(reported)


def carrying(entry: str, block: dict) -> dict:
    """Return a document declaring one block at the path a ledger entry names.

    The entry is read off the ledger rather than spelled, so the cases below state what a merged
    block is answered by without also pinning where the one entry of that ledger sits.
    """
    document = block
    for name in reversed(entry.split(".")):
        document = {name: document}
    return document


def values(entry: str) -> list:
    """Return the values the published contracts declare under one ledger entry."""
    return [value for task in TASKS for path, value in declared(published(task))
            if fnmatchcase(path, entry)]


# --- what a published contract declares outside its scoring block and nothing reads ------------


@pytest.mark.parametrize("task", TASKS)
def test_a_published_contract_declares_no_field_outside_the_scoring_block_the_code_never_reads(task):
    """The walk this file exists for, with a floor under the number of fields it visits.

    The floor guards the reading rather than the contracts: a walk that stopped descending, or a
    `field_read` that started answering for everything, would pass this in silence while binding
    nothing. What each path is held to is the comparison itself.
    """
    document = published(task)
    assert len(leaves(document)) >= 30
    assert unread_fields(document, task) == []


def test_the_walk_reports_a_field_no_module_reads():
    """The other end of the reading: a contract written to declare one unread key is reported.

    `environment.gpu_types` is read where a task is compiled and where a platform allocates for it,
    so the answered half of this document is the half this checkout really reads, and the reported
    half is the key beside it that nothing spells - which is the shape a retired or misspelled field
    arrives in.
    """
    assert unread_fields({"environment": {"gpu_types": ["NVIDIA_H20"], "gpu_fanout": 2}}) == [
        "environment.gpu_fanout"]


def test_the_walk_prunes_the_scoring_block_and_nothing_else():
    """The pruned block is one section, not everything a contract says about verification.

    The sibling files read `verifier.scoring` and this one reads the rest, so a prune that took the
    whole `verifier` section would leave the timeouts and flags declared beside that block read by
    none of the three walks, which is a silence no floor can see.
    """
    assert unread_fields(pruned({"verifier": {"scoring": {"spelled_by_nothing": 1}}})) == []
    assert unread_fields(pruned({"verifier": {"spelled_by_nothing": 1}})) == [
        "verifier.spelled_by_nothing"]


def test_the_three_walks_read_the_same_contracts():
    """Every contract read here has its scoring block read by one of the two sibling files.

    This file derives its tasks from the checkout and the training file lists its two by name, so a
    new contract arrives here first; a contract no sibling file claims would have its scoring block -
    the larger half of the document - read by nothing at all.
    """
    assert len(TASKS) >= 15
    assert set(TASKS) == set(inference.TASKS) | set(training.TASKS)
    assert not set(inference.TASKS) & set(training.TASKS)


def test_each_sibling_walk_reads_the_section_this_file_prunes_by_the_name_it_binds():
    """The three files agree on one section only while each reaches the section it names.

    This file prunes CONTRACT and routes a merged block to the walk whose own CONTRACT is the
    section the override names, so both readings rest on a sibling's constant being the section its
    walk really reads. Each sibling now reaches its block through that name, which leaves one way
    for the three to part: a constant edited in one file alone. That would leave this file pruning a
    block no sibling walks - or routing a re-ask by a name no walk answers to - and the walk over
    the rest of the document would go on passing.
    """
    assert {module.CONTRACT for module in SIBLINGS} == {CONTRACT}
    for module in SIBLINGS:
        task = module.TASKS[0]
        assert module.published(task) == section(load_yaml(ROOT / f"tasks/{task}/task.yaml"),
                                                 CONTRACT), module.__name__


@pytest.mark.parametrize("task", TASKS)
def test_the_three_walks_visit_every_field_a_published_contract_declares(task):
    """Together the walks read the whole document, so no section is left to none of them.

    Each walk holds a floor under what it visits, and each would go on passing if a section stopped
    arriving in it. What cannot be hidden from all three is the document itself: every field a
    contract declares is either outside the scoring block, and visited here, or inside it, and
    visited there.
    """
    whole = set(leaves(load_yaml(ROOT / f"tasks/{task}/task.yaml")))
    scored = inference.published(task) if task in inference.TASKS else training.published(task)
    assert whole == set(leaves(published(task))) | {f"{CONTRACT}.{path}" for path in leaves(scored)}


# --- the instruction templates, which read a contract without being modules --------------------


def test_every_instruction_template_this_repository_renders_is_read_as_a_contract_reader():
    """The templates are derived from the checkout, so a new one is parsed without an edit here.

    A template added beside these and left out of the reading would make every field only it spells
    look like a field nothing reads. That arrives as a failure of the walk rather than as silence,
    but it arrives against the author of a contract, with no sentence saying why.
    """
    assert len(TEMPLATES) >= 2
    assert len(template_readers()) == len(TEMPLATES)
    assert all(keys for keys, _ in template_readers())


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_instruction_template_answers_for_a_field_nothing_else_reads(template):
    """Each template is load-bearing, which is what makes parsing all of them worth the reading.

    Drop one and the walk reports a field: the inference instruction is the only reader of the
    display rows and launch phrases a scored task is stated with, and the training instruction is
    the only reader of the method a training contract displays. A template whose every field some
    module also reaches would be answered without being parsed, and this case is where that shows.
    """
    kept = tuple(name for name in TEMPLATES if name != template)
    assert any(unread_fields(published(task), task, templates=kept) for task in TASKS), template


def test_a_template_reads_the_keys_it_reaches_rather_than_the_methods_it_calls():
    """The limit this reader keeps from the module reader, shown on a template written for it.

    An attribute in the function position of a call is a method, so a template that walks a mapping
    does not thereby answer for every contract field called `items`; the key a `get` call reads is
    its first argument, which is taken instead.
    """
    keys, bound = template_field_names(
        "{% for key, value in task.rows.items() %}{{ value.get('label') }}{% endfor %}")
    assert {"rows", "label"} <= keys
    assert "items" not in keys
    assert {"task", "value"} <= bound


# --- the ledger of pointers a contract records for its reader ----------------------------------


def test_every_recorded_pointer_is_still_declared_by_a_published_contract():
    """An entry covering nothing is reported, the way the other exemption tables shrink.

    A field retired from every contract leaves an entry describing a key no author can edit, which
    reads to the next person as if the contract still carried it.
    """
    for entry in RECORDED:
        assert values(entry), entry


def test_a_recorded_pointer_is_still_read_by_nothing():
    """The direction that shrinks this ledger: a field wired up stops being a recorded one.

    The templates are included in the question, because a field the published instruction states is
    read by this repository whether or not a module of it spells the name.
    """
    started = sorted(entry for entry in RECORDED
                     if any(field_read(entry, keys, bound) for keys, bound in readers()))
    assert started == []


def test_every_recorded_pointer_is_explained_by_the_task_guide():
    """The reason an entry exists is owed to the reader of the contract, not to this table.

    A recorded pointer is one an author can edit without changing a run, so the guide that owns the
    task directories has to say so field by field; an entry the guide names nowhere leaves the
    contract looking like it offers a knob it does not. A path is held to being named unquoted, for
    the reason given at RECORDED: a backticked path reaches the `fields` group of the health check,
    which would report the sentence for the rest of time.
    """
    guide = Repo.from_git(ROOT).read_text(GUIDE)
    for entry in RECORDED:
        assert entry in guide, entry
        assert f"`{entry}`" not in guide, entry


def test_the_recorded_image_name_comes_from_the_registry_the_pinned_digest_is_pulled_from():
    """The recorded tag is pinned to the image a run really serves, which is what it describes.

    Nothing reads the tag, so nothing would notice it naming a different registry than the digest
    beside it - and a reader of the contract would take the readable name for the artifact the run
    pulls. The repository is deliberately not compared: a task may record the tag of one image
    family while pulling another from the same registry, and the digest is what a run is held to.
    """
    for task in TASKS:
        document = published(task)
        name = document.get("environment", {}).get("image_name")
        if name is None:
            continue
        assert name.split("/")[0] == document["platforms"]["modal"]["image"].split("/")[0], task


def test_the_recorded_cookbook_url_is_an_address_a_reader_can_open():
    """A pointer nothing reads is worth only as much as the reader who follows it.

    The URL is recorded so that whoever compares this contract against the upstream recipe can find
    it, so it is held to being an absolute `https` address with a host; the English-only rule and
    the `language` group of the health check are what keep a private host out of it.
    """
    for task in TASKS:
        url = published(task).get("environment", {}).get("cookbook_url")
        if url is None:
            continue
        split = urlsplit(url)
        assert split.scheme == "https" and split.netloc, f"{task}: {url}"


# --- the ledger of blocks read at a different path than the one they are written at -------------


def test_every_override_block_is_still_a_block_a_published_contract_declares():
    """An entry of the second ledger covering nothing is reported for the same reason as the first.

    A block renamed or retired leaves an entry that re-asks nothing, and with it the sentence saying
    where that block is really read.
    """
    sections = {path for task in TASKS for path, value in declared(published(task))
                if isinstance(value, dict)}
    for entry in OVERRIDES:
        assert any(fnmatchcase(section, entry) for section in sections), entry


def test_every_override_block_names_blocks_the_section_it_merges_into_declares():
    """The merge target is held to the contract, not only to the name this ledger writes down.

    A block is re-asked under the paths its fields arrive at, which is sound only while those paths
    exist in the section it is merged into: an override naming a block that section never declares
    would be re-asked as a field of nothing and answered out of whatever else this checkout spells.
    The published contract of the task carrying the override is what says which blocks it has.
    """
    for task in TASKS:
        contract = load_yaml(ROOT / f"tasks/{task}/task.yaml")
        for entry, target in OVERRIDES.items():
            for path, block in declared(published(task)):
                if path != entry or not isinstance(block, dict):
                    continue
                merged = contract
                for section in target.split("."):
                    merged = merged[section]
                assert set(block) <= set(merged), f"{task}: {entry}"


def test_a_merged_block_is_re_asked_against_the_walk_that_reads_its_section_for_that_family():
    """A merged block is answered by the family whose contract carries it, shown both ways round.

    The two walks of the scoring block answer differently, because each carries the ledgers of its
    own family: `launch_env` is a block the training walk stops at and the inference walk has never
    heard of, and `bench_serving.agent_script_env` is the same the other way round. So a block
    merged into a training contract is answered by the training ledgers and reported by the
    inference ones, and a block merged into an inference contract the reverse. A re-ask handed to
    one fixed sibling would answer half of this out of the wrong family - reporting a field the
    merged section really does read, or passing one it does not.
    """
    entry = next(name for name, target in OVERRIDES.items() if target == CONTRACT)
    exported = {"launch_env": {"SPELLED_BY_NOTHING": "1"}}
    client = {"bench_serving": {"agent_script_env": {"SPELLED_BY_NOTHING": "1"}}}
    cases = ((training, inference, exported, f"{entry}.launch_env.SPELLED_BY_NOTHING"),
             (inference, training, client,
              f"{entry}.bench_serving.agent_script_env.SPELLED_BY_NOTHING"))
    for answering, reporting, block, path in cases:
        document = carrying(entry, block)
        assert unread_fields(document, answering.TASKS[0]) == [], path
        assert unread_fields(document, reporting.TASKS[0]) == [path]


def test_a_merged_block_with_no_walk_to_re_ask_against_is_refused():
    """Neither an unread section nor an unclaimed contract is answered out of a default walk.

    This is what the routing exists to prevent, stated directly: an override merged into a section
    no walk of this suite reads, and an override on a contract neither sibling claims, both leave
    the fields arriving there with nothing to re-ask them against. Answering them out of whichever
    walk a fixed call named would exempt them against the ledgers of a family they never reach,
    which is the one outcome worse than reporting them.
    """
    entry = next(name for name, target in OVERRIDES.items() if target == CONTRACT)
    document = carrying(entry, {"launch_env": {"SPELLED_BY_NOTHING": "1"}})
    with pytest.raises(LookupError, match="verifier.scored"):
        unread_fields(document, training.TASKS[0], overrides={entry: "verifier.scored"})
    with pytest.raises(LookupError, match="task-no-walk-claims"):
        unread_fields(document, "task-no-walk-claims")


# --- the ledgers held against each other and against the walk ---------------------------------


@pytest.mark.parametrize("entry", sorted(RECORDED) + sorted(OVERRIDES))
def test_every_ledger_entry_answers_for_a_field_this_walk_would_report(entry):
    """An entry that has stopped standing in front of anything is dead weight, so drop one and look.

    The cases above hold an entry to a field or a block a contract still declares, which an override
    whose fields the code has since started reading where they are written goes on satisfying. What
    is left to find is the entry nothing needs: with it gone the walk reports at least one field.
    """
    kept = {name: reason for name, reason in RECORDED.items() if name != entry}
    overrides = {name: target for name, target in OVERRIDES.items() if name != entry}
    assert any(unread_fields(published(task), task, recorded=kept, overrides=overrides)
               for task in TASKS), entry


def test_no_field_this_walk_visits_is_answered_by_a_ledger_of_the_scoring_block():
    """The three readings hold different fields, so no field is explained in two guides at once.

    RECORDED_FIELDS and the ledgers of the sibling files are written in the paths of the scoring
    block, which this walk prunes. A path held both there and here would be exempted twice and owed
    to two guides, and the entry whose contract stopped declaring it would be the one left standing.
    """
    visited = {path for task in TASKS for path in leaves(published(task))}
    for ledger in (RECORDED_FIELDS, inference.RECORDED, inference.OPEN_BLOCKS,
                   training.OPEN_BLOCKS):
        assert not sorted(path for path in visited if answered(path, ledger))
    assert not set(RECORDED) & set(OVERRIDES)
