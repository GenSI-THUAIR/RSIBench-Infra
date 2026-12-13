"""Offline checks that a page with no failure table still names files its own code writes.

Three guides tabulate the failures of a route, and each of them holds the files its sentences name
beside the files its rows do. Every other page of the checkout names such files too - the score
record a reviewer is asked to attach to a report, the frozen contract an audit reads a result back
through, the manifests a self-hosted run unpacks - and a sentence is where an artifact name rots
with nothing to show for it: no row states the name, so a renamed receipt leaves a page sending
someone to a file no run has and nothing anywhere goes red.

The reading is the one those guides use, applied page by page. What cannot be shared is which code
may answer: a name resolved against the whole repository would let a tool, a test fixture, or the
other route's verifier answer for a file the page's own route never writes, so each page states the
modules behind it - the verification tree for a page about scoring a trial, the platform adapters
for one about the tree a run leaves, the compiler for one about a compiled contract, the bundle
builder for one about a self-hosted run.

A page may also name a file the harness itself leaves beside a trial: a submission is asked for the
per-trial `lock.json` Harbor writes, which nothing in this checkout reads or writes.
Such a name is declared on the page that quotes it, and the declaration is held to being answered
by nobody here - the day something in the repository does write one, the declaration is what goes
red rather than the page quietly losing a binding.

The sweep over the tracked documents is what holds the table in the other direction: a page whose
sentences name a run's file has to be held either here or by the guide module that already holds
it, so a page cannot start quoting a receipt with nothing anywhere bound to the quote.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pytest

from scripts.release.check_repo_health import Repo
from tests.guide_tables import ROOT, ArtifactNames, Guide, artifact_names


def tree(directory: str) -> tuple[str, ...]:
    """Return every module of one directory, the way a guide passes its own writers in.

    The index is read rather than the worktree, so what may answer for a name is what this
    repository publishes: a module left in a checkout by a local experiment would otherwise be
    allowed to write the receipts a page names.
    """
    prefix = f"{directory}/"
    return tuple(sorted(name for name in Repo.from_git(ROOT).tracked
                        if name.startswith(prefix) and name.endswith(".py")))


@lru_cache(maxsize=None)
def names_for(writers: tuple[str, ...]) -> ArtifactNames:
    """Return the names one page's writers put in a run's tree, read once per set of modules."""
    return artifact_names(writers)


def renamed(token: str) -> str:
    """Return one documented name with the stem of its last segment renamed.

    Holding a name is only worth something if the reading would notice the rename it exists to
    catch, and a count of what a page names says nothing about that: a reading that answered for
    everything would pass the same way. The stem is what a module spells, so renaming it is the
    change a route really makes when a receipt is given a new name.
    """
    segments = token.split("/")
    index = max(position for position, segment in enumerate(segments) if segment)
    stem, dot, suffix = segments[index].partition(".")
    segments[index] = f"{stem}-renamed{dot}{suffix}"
    return "/".join(segments)


# The verification tree: what scores a trial and writes the receipts a scored run leaves behind.
VERIFIER = tree("verify")
# The platform adapters, which create the job and trial directories a run's output is collected
# into and leave the agent-side records of a trial beside them.
ADAPTERS = tree("harbor_envs")
# The offline compiler, which writes the contracts and the provenance a run is scored against.
COMPILER = tree("schemas")
# The two packagers, each of which writes the payload its own route is driven from.
BUNDLE = ("scripts/release/build_standalone_bundle.py",)
DATASET = ("scripts/release/build_harbor_dataset.py",)


@dataclass(frozen=True)
class Page:
    """One page held here: the code that may answer for the files it names, and the harness's own.

    The writers are per page for the reason `artifact_names` gives for taking them as an argument,
    and the harness names are per page as well: a file Harbor leaves beside a trial is quoted by
    the pages that send a reviewer to the job directory, and declaring it where it is quoted is
    what keeps the declaration readable next to the sentence it exempts.
    """

    writers: tuple[str, ...]
    harness: tuple[str, ...] = ()


PAGES = {
    # Retaining a job directory for review: the Harbor records of a trial beside the verifier's own.
    "CONTRIBUTING.md": Page(VERIFIER + COMPILER + ADAPTERS, harness=("lock.json",)),
    # What a report may carry and what a reviewer may ask for: the frozen contract and the reward.
    "SECURITY.md": Page(COMPILER + VERIFIER),
    # The documentation index, which says where a scored run leaves its reward.
    "docs/README.md": Page(VERIFIER),
    # Driving a run and reading what came back, including the agent-side records of a trial.
    "docs/running.md": Page(ADAPTERS + VERIFIER),
    # Auditing a recorded result: every file the audit reads back, Harbor's own included.
    "docs/sol-audit.md": Page(VERIFIER + COMPILER + ADAPTERS, harness=("lock.json",)),
    # The self-hosted route: the bundle's own manifests and markers, the contracts it ships, and
    # the receipts its evaluator writes.
    "docs/standalone.md": Page(BUNDLE + COMPILER + VERIFIER),
    # The adapter guide, which names the records a trial's agent side leaves.
    "harbor_envs/README.md": Page(ADAPTERS),
    # The compiler guide: what compilation writes, and what each packager carries it into.
    "schemas/README.md": Page(COMPILER + DATASET + BUNDLE),
}
# The pages whose sentences are held beside their own failure, field, or record tables. A guide is
# read there with the writers that guide passes, so holding it again here would answer for it twice.
BOUND = {
    "docs/evaluation.md": "tests/test_evaluation_guide.py",
    "docs/training.md": "tests/test_training_guide.py",
    "verify/README.md": "tests/test_grm_verifier_wiring.py",
}


def test_every_page_naming_a_run_artifact_in_a_sentence_is_held_by_one_of_these_tables():
    """A page added to the checkout quotes the receipts of a run as readily as a guide does, and a
    quote nothing is bound to is exactly the one that outlives the rename. Every tracked document
    whose sentences place a file in a run's tree is therefore held either here, with the modules of
    its own route, or by the guide module that already reads it."""
    naming = {name: sorted(Guide(name).prose_artifacts())
              for name in Repo.from_git(ROOT).markdown_files()}
    naming = {name: read for name, read in naming.items() if read}
    assert sum(len(read) for read in naming.values()) >= 30, \
        "the documentation must keep naming the artifacts its sentences send a reader to"
    for name, read in sorted(naming.items()):
        held = name in PAGES or name in BOUND
        assert held, (
            f"{name} names {', '.join(read)} in a sentence, but no check holds those names to the "
            "code that writes them; add the page to PAGES in tests/test_prose_artifacts.py with "
            "the modules of the route it documents"
        )


@pytest.mark.parametrize("name", sorted(PAGES))
def test_every_artifact_a_page_names_in_a_sentence_is_one_its_own_code_still_writes(name: str):
    """These pages carry no failure table, so a file one of them names is held by nothing else: a
    renamed receipt leaves the sentence sending a reader to a file no trial has. Each name is
    therefore resolved against the modules of the page's own route, and a page that has stopped
    naming any artifact is reported too, since its row of the table is then standing for nothing."""
    page = PAGES[name]
    names = names_for(page.writers)
    read = sorted(Guide(name).prose_artifacts())
    assert read, (
        f"{name} names no artifact in a sentence any more; drop its row from PAGES in "
        "tests/test_prose_artifacts.py rather than leaving a row that holds nothing"
    )
    for token in read:
        if token in page.harness:
            continue
        unwritten = names.unwritten(token)
        assert not unwritten, (
            f"{name} names {token!r} in a sentence, but no module this page documents writes "
            f"{', '.join(unwritten)}; name the file the run really produces, drop the name rather "
            "than leaving one nothing writes, or declare it as the harness's own"
        )


@pytest.mark.parametrize("name", sorted(PAGES))
def test_every_artifact_a_page_names_is_one_the_rename_it_guards_against_would_report(name: str):
    """Reading each name as written is only half of what the table claims: a reading that answered
    for every token would pass exactly as this one does, and a page would then be free to name a
    file no run has. Each name a page gives is therefore renamed in memory - the stem a module
    spells, which is what a renamed receipt really changes - and the rename has to be reported, so
    the names of a page are held one at a time rather than by their number."""
    page = PAGES[name]
    names = names_for(page.writers)
    for token in Guide(name).prose_artifacts():
        if token in page.harness:
            continue
        assert names.unwritten(renamed(token)), (
            f"renaming {token!r} of {name} to {renamed(token)!r} is still answered for by a module "
            "this page documents, so naming it in a sentence holds nothing; narrow the modules the "
            "page passes or hold the name through a reading that separates the two"
        )


@pytest.mark.parametrize("name", sorted(page for page, held in PAGES.items() if held.harness))
def test_every_name_a_page_credits_to_the_harness_is_one_nothing_here_writes(name: str):
    """A name credited to the harness is a name this reading stops holding, so the credit is held
    instead: the page has to still quote it, and no module the page documents may write it. The
    first keeps a declaration from outliving the sentence that needed it; the second turns the
    declaration red the day the repository starts writing the file itself, where leaving it in
    place would exempt a name the page could be held to."""
    page = PAGES[name]
    names = names_for(page.writers)
    read = Guide(name).prose_artifacts()
    for token in page.harness:
        assert token in read, (
            f"{name} no longer names {token!r} in a sentence; drop it from the harness names of "
            "that page in tests/test_prose_artifacts.py"
        )
        assert names.unwritten(token), (
            f"{name} credits {token!r} to the harness, but a module this page documents writes it; "
            "drop the declaration so the name is held to that module"
        )
