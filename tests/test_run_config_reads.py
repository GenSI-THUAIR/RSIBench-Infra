"""Every key a published run configuration declares, read back against the code that runs it.

`test_training_contract_reads.py`, `test_inference_contract_reads.py`, and
`test_contract_section_reads.py` read all fifteen published contracts this way and say why: a key a
document declares and nothing reads is the one failure that document can hide, because every
required-field check reads a document from the code outwards and a key no code reads is a key no
such check visits. A `task.yaml` is not the only YAML this repository publishes for a third party to
edit. A run configuration is the other one: `configs/README.md` sends an operator there to choose
the task list, the environment, the verifier, and the mode a run reports in, and the `configs` group
of the repository health check reads one from the code outwards as well - the task paths resolve,
the import paths name tracked modules, the jobs directory stays inside the checkout - so a key
nobody reads is as invisible there as it is in a contract.

So this file reads the other direction over every run configuration this checkout publishes: every
key one declares, down to the values that are not sections, against what a run really reaches. Three
readers answer, because a run configuration is read by three things rather than one.

The modules of this checkout read it first, where it is compiled: `schemas/run_config.py` resolves
`runtime` and the mode, the launchers rewrite what an operator overrides, and the adapters read what
they are handed. What answers a key there is `field_read` with the limits the `fields` group of the
health check documents, over the module readers `test_training_contract_reads.py` defines, so all
four readings answer the same way.

The Harbor job model reads it next. `prepare_run` holds the top-level keys to `JobConfig` and hands
the document back for Harbor to resolve through that model, so a key the model declares is read by
the run even when no module here spells it: `environment.delete` is read where the sandbox is
deleted, which is not code this repository owns. The model is walked in the paths a configuration
writes, so a key it declares is answered as itself rather than by its name appearing somewhere.

The class an `import_path` names reads the keywords beside it last. The model stops at `kwargs`,
which it declares as an open mapping, and Harbor hands that mapping to the class as keyword
arguments. `app_name` and `sandbox_timeout_secs` are spelled by no module here and declared by no
field of the model: they are parameters of the upstream environment this repository's adapter
forwards `**kwargs` to, and a keyword no initializer in that chain names is one the construction
rejects, with the job already under way. A keyword is therefore answered by the signature it is
handed to rather than by a name some module happens to spell.

No ledger of exemptions stands in front of the walk, because the published configurations declare no
key these three readers leave unanswered. The reading is kept from passing in silence from both
ends instead: the number of keys it visits has a floor, a key nothing reads is shown to be reported,
a key hidden in the rows of a list is shown to be reached, each reader is shown to answer for
something no other reader does, and every tracked configuration file is held to being one this walk
reads, so a file added under `configs/` cannot be left out of the reading by its name alone.

What a run configuration may declare, and what each section is refused for, is in
`test_run_config.py`, `test_run_config_inputs.py`, and `test_run_task_model_derivation.py`; the
health check group that resolves these same files is in `test_repo_health.py`.
"""
from __future__ import annotations

from collections.abc import Iterator
import importlib
import inspect
from functools import lru_cache
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import pytest
from harbor.models.job.config import JobConfig

from schemas.build import load_yaml
from scripts.release.check_repo_health import Repo, field_read
from tests.test_training_contract_reads import contract_readers, declared

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = "configs/"
CONFIG_SUFFIXES = (".yaml", ".yml")
# The section a run configuration hands to a class, and the key naming the class it is handed to.
KEYWORDS = "kwargs"
IMPORT_PATH = "import_path"


def published_configurations() -> tuple[str, ...]:
    """Return every Harbor run configuration this checkout publishes, read off the Git index.

    The list is the one the `configs` group of the health check resolves, so the two readings of
    these files - from the code outwards and back - never disagree about which files they are.
    """
    return tuple(Repo.from_git(ROOT).run_configs())


CONFIGS = published_configurations()


def published(name: str) -> dict:
    """Return one published run configuration as the launcher loads it."""
    return load_yaml(ROOT / name)


def leaves(document: dict) -> list[str]:
    """Return every path a walk visits in one document: the values that are not sections."""
    return [path for path, value in declared(document) if not isinstance(value, dict)]


def nested_models(annotation) -> Iterator[type]:
    """Yield every model one annotation carries, through the lists and unions it is written with."""
    if hasattr(annotation, "model_fields"):
        yield annotation
        return
    for argument in get_args(annotation):
        yield from nested_models(argument)


def model_fields(model: type, prefix: str = "", seen: frozenset[type] = frozenset()) -> set[str]:
    """Return every field path the Harbor job model declares, in the paths a configuration writes.

    A nested model is descended into under the name of the field carrying it, and a list or an
    optional of one is descended the same way, because `declared` walks the rows of a list under the
    path of the list itself: `tasks.path` and `agents.name` are the paths both sides spell. A field
    annotated as an open mapping - `environment.kwargs` - carries no model, which is why the
    keywords inside it are answered by the signature they are handed to instead of by this walk.
    """
    paths = set()
    for name, field in model.model_fields.items():
        path = f"{prefix}{name}"
        paths.add(path)
        for nested in nested_models(field.annotation):
            if nested not in seen:
                paths |= model_fields(nested, f"{path}.", seen | {nested})
    return paths


MODEL_FIELDS = model_fields(JobConfig)


def class_keywords(target: type) -> frozenset[str]:
    """Return every keyword some initializer in the hierarchy of one class names.

    The whole method resolution order is read because the class a configuration names forwards what
    it does not consume: this repository's Modal adapter declares four keywords of its own and hands
    the rest to the upstream environment, where `app_name` is a parameter. A keyword no initializer
    in that chain names is one the construction would reject.
    """
    keywords: set[str] = set()
    for base in target.__mro__:
        initializer = base.__dict__.get("__init__")
        if initializer is None:
            continue
        try:
            signature = inspect.signature(initializer)
        except (TypeError, ValueError):  # an initializer written in C states no parameters
            continue
        keywords |= {parameter.name for parameter in signature.parameters.values()
                     if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)}
    return frozenset(keywords)


@lru_cache(maxsize=None)
def accepted_keywords(import_path: str) -> frozenset[str] | None:
    """Return the keywords the class one import path names accepts, or None when it cannot import.

    None is the answer for an optional dependency of that class rather than for the class itself:
    the Modal adapter imports the `modal` extra, which the tests guide lists as optional, and an
    install without it would otherwise have every published keyword reported as read by nothing.
    A module this checkout tracks going missing is raised instead, because that is the import path
    itself being wrong, which the `configs` group of the health check reports as such.
    """
    module, _, attribute = import_path.partition(":")
    try:
        target = importlib.import_module(module)
    except ModuleNotFoundError as error:
        absent = error.name or module
        if module == absent or module.startswith(f"{absent}."):
            raise
        return None
    return class_keywords(getattr(target, attribute))


def keyword_classes(document: dict) -> dict[str, str]:
    """Return every `kwargs` section of one configuration, mapped to the class it is handed to.

    The class is the one named beside the section rather than one listed here, so a configuration
    that pins its own agent, or names a second environment, is read against whatever it names. A
    section with no import path beside it is left to the readers above, because Harbor then hands it
    to a class its own default selects and this repository does not name.
    """
    values = dict(declared(document))
    sections = {}
    for path, value in values.items():
        if not path.endswith(f".{KEYWORDS}") or not isinstance(value, dict):
            continue
        named = values.get(f"{path[:-len(KEYWORDS)]}{IMPORT_PATH}")
        if isinstance(named, str):
            sections[path] = named
    return sections


def unread_keys(document: dict, *, modules=None, model=None, accepts=accepted_keywords) -> list[str]:
    """Return the keys a run configuration declares that none of the three readers answers.

    Each reader is an argument so that dropping one can be shown to report a key, which is how a
    reader that has stopped answering for anything is found. A keyword is asked only of the class it
    is handed to: a name some module of this checkout spells is not what makes that construction
    accept it, and a keyword the chain rejects is reported however widely the name is spelled.
    """
    modules = contract_readers() if modules is None else modules
    model = MODEL_FIELDS if model is None else model
    classes = keyword_classes(document)
    reported = set()
    for path, value in declared(document):
        if isinstance(value, dict):
            continue
        section, _, leaf = path.rpartition(".")
        if accepts is not None and section in classes:
            accepted = accepts(classes[section])
            if accepted is not None and leaf not in accepted:
                reported.add(path)
        elif (path not in model
                and not any(field_read(path, keys, bound) for keys, bound in modules)):
            reported.add(path)
    return sorted(reported)


def keyword_sections(document: dict) -> set[str]:
    """Return every `kwargs` section one configuration declares, named or not."""
    return {path for path, value in declared(document)
            if path.endswith(f".{KEYWORDS}") and isinstance(value, dict)}


# --- what a published run configuration declares and nothing reads -----------------------------


@pytest.mark.parametrize("name", CONFIGS)
def test_a_published_run_configuration_declares_no_key_the_code_never_reads(name):
    """The walk this file exists for, with a floor under the number of keys it visits.

    The floor guards the reading rather than the configurations: a walk that stopped descending, or
    a reader that started answering for everything, would pass this in silence while binding
    nothing. What each path is held to is the comparison itself.
    """
    document = published(name)
    assert len(leaves(document)) >= 20
    assert unread_keys(document) == []


def test_the_walk_reports_a_key_nothing_reads():
    """The other end of the reading: a configuration written to declare one unread key is reported.

    `jobs_dir` is where every job directory of a run is written, so the answered half of this
    document is the half a run really reads, and the reported half is the key beside it that nothing
    declares - which is the shape a retired or misspelled key arrives in.
    """
    assert unread_keys({"jobs_dir": "jobs", "jobs_root": "jobs"}) == ["jobs_root"]


def test_the_walk_reaches_a_key_declared_inside_the_rows_of_a_list():
    """A configuration states its tasks and agents as rows, so the walk has to descend into them.

    A walk that stopped at a list would report nothing for the two sections an operator edits most,
    and the floor above would go on being met by the scalars around them.
    """
    assert unread_keys({"tasks": [{"path": "tasks/infer-qwen3p8-27b"}, {"paths": "tasks/x"}]}) == [
        "tasks.paths"]


def test_every_tracked_run_configuration_is_one_this_walk_reads():
    """A configuration file is read by name, so hold the name pattern to the files that are there.

    Both readings of these files - this walk and the `configs` group of the health check - find them
    through one pattern over the Git index. A YAML added under `configs/` under a name that pattern
    does not match is resolved by neither: its task paths, import paths, and jobs directory are
    checked by nothing, and every key it declares is read back by nothing.
    """
    tracked = sorted(name for name in Repo.from_git(ROOT).tracked
                     if name.startswith(CONFIG_DIR) and name.endswith(CONFIG_SUFFIXES))
    assert len(CONFIGS) >= 4
    assert tracked == sorted(CONFIGS)


# --- the Harbor job model, which reads what this repository does not ----------------------------


def test_the_job_model_is_read_down_to_the_sections_a_configuration_writes():
    """The model reader is walked, not merely imported, so hold it to the paths it has to answer.

    A model walk that stopped at the top level, or that missed the rows of a list, would leave the
    environment and verifier sections answered only by whichever module happens to spell a key, and
    `runtime` is held to the other side of the same reading: it is this repository's own extension,
    popped before Harbor validates anything, so no field of the model may answer for it.
    """
    assert {"jobs_dir", "n_attempts", "environment.import_path", "environment.delete",
            "environment.kwargs", "verifier.import_path", "verifier.disable", "verifier.kwargs",
            "tasks.path", "agents.name"} <= MODEL_FIELDS
    assert not {path for path in MODEL_FIELDS if path.split(".")[0] == "runtime"}


def test_the_job_model_answers_for_a_key_no_module_of_this_checkout_reads():
    """Drop the model reader and the walk reports a key, which is what makes it worth reading.

    `environment.delete` decides whether a sandbox is removed when a trial ends. Nothing in this
    repository reads it, because nothing here deletes a sandbox; a reading of the modules alone
    would report a published key that works, and an author told to remove it would change what every
    scored run leaves behind.
    """
    reported = {path for name in CONFIGS for path in unread_keys(published(name), model=frozenset())}
    assert "environment.delete" in reported


# --- the class an import path names, which reads the keywords beside it -------------------------


@pytest.mark.parametrize("name", CONFIGS)
def test_every_keyword_a_published_configuration_hands_a_class_is_one_that_class_accepts(name):
    """The binding this reader exists for, run against the classes the published files name.

    A keyword is handed to a constructor rather than looked up by a module, so a parameter renamed
    upstream takes every configuration naming that class with it - and the failure arrives when the
    environment is built, after a job has started. Each section is held to naming the class it is
    handed to as well: a `kwargs` block beside no import path would be read by neither this case nor
    the walk, because Harbor would hand it to a class this repository never names.
    """
    document = published(name)
    classes = keyword_classes(document)
    assert classes and set(classes) == keyword_sections(document)
    for section, import_path in sorted(classes.items()):
        accepted = accepted_keywords(import_path)
        if accepted is None:
            pytest.skip(f"{import_path} needs the modal extra, which is not installed")
        handed = set(dict(declared(document))[section])
        assert handed and handed <= accepted, f"{name}: {section}"


def test_the_class_an_import_path_names_answers_for_the_keywords_nothing_else_reads():
    """Drop the signature reader and the walk reports the keywords every published file hands over.

    This is what the other two readers cannot answer: the model declares `environment.kwargs` as an
    open mapping and stops, and no module of this repository spells the parameters the upstream
    environment names. Reading them as ordinary keys would report a published configuration that
    launches, which is the reading this reader replaces.
    """
    reported = {path for name in CONFIGS for path in unread_keys(published(name), accepts=None)}
    assert {"environment.kwargs.app_name", "environment.kwargs.sandbox_timeout_secs"} <= reported


def test_a_keyword_the_initializer_chain_rejects_is_reported_rather_than_answered():
    """The walk against a class, driven on a pair written for it: forwarded keywords are accepted.

    The adapter a configuration names consumes a few keywords and forwards the rest, so a reading
    that stopped at the first initializer would report every parameter the upstream class names.
    A keyword no initializer in the chain names is the one this reader is for.
    """
    assert {"named_by_the_adapter", "named_by_the_upstream_class"} <= class_keywords(_Adapter)
    assert "spelled_by_nothing" not in class_keywords(_Adapter)
    assert unread_keys({"environment": {"import_path": f"{__name__}:_Adapter",
                                        "kwargs": {"named_by_the_upstream_class": 1,
                                                   "spelled_by_nothing": 2}}}) == [
        "environment.kwargs.spelled_by_nothing"]


def test_an_import_path_whose_module_needs_an_absent_extra_is_answered_rather_than_reported():
    """An optional dependency is not a missing import path, and the two are told apart by name.

    Without the modal extra the adapter cannot be imported, and reporting its keywords would fail
    the walk in an install the tests guide says is supported. A module this checkout tracks going
    missing is a different fault, so it is raised here instead of being answered: nothing would
    construct that class either, and a keyword handed to an import path that resolves to nothing is
    not a keyword anything accepts.
    """
    absent = ModuleNotFoundError("No module named 'an_absent_extra'", name="an_absent_extra")
    with patch("importlib.import_module", side_effect=absent):
        assert accepted_keywords("harbor_envs.needs_an_extra:Environment") is None
    with pytest.raises(ModuleNotFoundError):
        accepted_keywords("schemas.no_such_module:Absent")


class _Upstream:
    """Stand-in for the environment a configuration's keywords are forwarded to."""

    def __init__(self, *args, named_by_the_upstream_class=None, **kwargs):
        self.named_by_the_upstream_class = named_by_the_upstream_class


class _Adapter(_Upstream):
    """Stand-in for the adapter a configuration names, which forwards what it does not consume."""

    def __init__(self, *args, named_by_the_adapter=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.named_by_the_adapter = named_by_the_adapter
