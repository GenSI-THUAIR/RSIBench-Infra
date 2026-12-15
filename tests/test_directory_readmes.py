"""Offline checks that each directory guide, and the counted list a suite opens its own docstring
with, stay in sync with the files, contracts, and checks they document."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import pytest

from schemas.build import is_training_scoring, load_yaml
from scripts.release.build_harbor_dataset import LITE_RELEASE
from scripts.release.check_repo_health import (GENERATED_TASK_FILES, Repo, heading_anchors,
                                               markdown_link_targets, relative_link_targets,
                                               resolve_link)
from scripts.release.export_source import findings

ROOT = Path(__file__).resolve().parents[1]
# Directories whose contract is documented by their own README and indexed from the root README.
GUIDES = ('configs', 'docs', 'docs/evidence/sol', 'harbor_envs', 'schemas', 'scripts', 'tasks',
          'tests', 'verify')
BACKTICKED = re.compile(r'`([^`]+)`')
FENCE = re.compile(r'^```.*?^```', re.DOTALL | re.MULTILINE)
SCHEMAS_MODULE = re.compile(r'schemas/\w+\.py')
SCRIPTS_ENTRY_POINT = re.compile(r'scripts/\w+/[\w.-]+\.(?:py|sh)')
RUN_CONFIG_NAME = re.compile(r'harbor-[\w.-]+\.ya?ml')
TEST_MODULE = re.compile(r'test_\w+\.py')
TEST_FIXTURE = re.compile(r'tests/fixtures/[\w./-]+')
# Evidence entries as the SOL guide names them: files of its own directory, geometry, and systems.
EVIDENCE_ENTRY = re.compile(r'[\w-]+\.json(?:\.gz)?|models/[\w.-]+/config\.json'
                            r'|systems/[\w.-]+\.ya?ml')
REPRICE_SCRIPT = re.compile(r'scripts/analysis/reprice_\w+\.py')
# A helper a document names, spelled as the call it is: `tests/guide_tables.py:nesting()`,
# `Guide.phase_nesting()`, `phases()`, or `role_pod_names()`.
CALL_REFERENCE = re.compile(r'(?:([\w./-]+\.py):)?((?:\w+\.)?\w+)\(\)')
# The same, written with the parameters it takes: `start(force_build=False)`, `service_endpoint(port)`.
# Whether such a token hands over a name or explains a call is settled by `argument_names()`.
ARGUMENT_REFERENCE = re.compile(r'(?:([\w./-]+\.py):)?((?:\w+\.)?\w+)\(([^()]+)\)')
# The module holding the readings both route guides are driven through, for a name quoted bare.
SHARED_READER = 'tests/guide_tables.py'
# A module a page quotes, which is how a page naming a helper bare states where to look for it.
PYTHON_MODULE = re.compile(r'[\w./-]+\.py')
# Rows of the end-to-end walkthrough: `| 1. Install the toolchain | entry point | owner |`.
STAGE_ROW = re.compile(r'^\|\s*(\d+)\.\s')
# Rows of the per-task layout table: `| `entry` | owner | contents |`.
LAYOUT_ROW = re.compile(r'\|\s*`([\w./-]+)`\s*\|\s*([\w -]+?)\s*\|')
REPOSITORY_ROW = re.compile(r'^\|\s*(?:\[)?`([\w./]+)/`(?:\]\([^)]*\))?\s*\|', re.MULTILINE)
NUMBER_WORDS = {word: value for value, word in enumerate(
    ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen '
     'fifteen sixteen seventeen eighteen nineteen twenty').split())}
NUMBER_WORD = re.compile(r'\b(' + '|'.join(NUMBER_WORDS) + r')\b', re.IGNORECASE)
# A stated task count with the words qualifying it, as in "the eight extended H20 inference tasks".
# Sentence and table-cell boundaries end the phrase, so a count cannot be read across clauses.
TASK_COUNT = re.compile(r'([^.;:|]{0,60})\btasks\b', re.IGNORECASE)
# The header a suite opens a counted list of what it covers with: `Twelve properties are covered:`.
# The verb is left open so a reworded header keeps being read, and the figure is resolved as a
# number word, which is how every such header writes it.
COUNTED_HEADER = re.compile(r'^(\w+) ([a-z]+) (?:is|are) \w+:$', re.MULTILINE)
# One property of such a list, and the lines continuing it: both are indented by the dash's width.
COUNTED_ITEM = '  - '
COUNTED_CONTINUATION = '    '
# The same figure stated inline, the colon running on into the properties themselves rather than
# opening a list beneath them: `Three units are covered: run_grm.py, the judge entry point ...`.
COUNTED_INLINE = re.compile(r'^(\w+) ([a-z]+) (?:is|are) \w+:[ \t]*(\S.*)$', re.MULTILINE)
# The checks a property answers for, named where that property opens: `` `test_the_launcher`: the
# best-effort launcher ... ``, the last of a list free to open with its conjunction first. Only this
# position is read as a claim, so a backticked token the prose itself reaches for is left to it.
COUNTED_CLAIM = re.compile(r'^(?:and )?((?:`[^`]+`)(?:, `[^`]+`)*): ')


@lru_cache(maxsize=1)
def tracked() -> Repo:
    return Repo.from_git(ROOT)


@lru_cache(maxsize=None)
def guide(directory: str) -> str:
    return (ROOT / directory / 'README.md').read_text()


def prose(text: str) -> str:
    """Return the document without fenced code blocks, so examples cannot stand in for an index entry."""
    return FENCE.sub('', text)


def mentioned(text: str, pattern: re.Pattern[str]) -> set[str]:
    """Return the backticked tokens of a document that are exactly the names the pattern describes."""
    return set(counted(text, pattern))


def counted(text: str, pattern: re.Pattern[str]) -> Counter:
    """Return how often each backticked token matching the pattern appears outside code fences."""
    return Counter(token for token in BACKTICKED.findall(prose(text)) if pattern.fullmatch(token))


def tracked_under(prefix: str) -> set[str]:
    """Return the tracked files below a directory, named relative to it and without its own guide."""
    return {name[len(prefix) + 1:] for name in tracked().tracked
            if name.startswith(f'{prefix}/') and name != f'{prefix}/README.md'}


@lru_cache(maxsize=None)
def defined_parameters(module: str) -> dict[str, frozenset[str]]:
    """Return what one module defines at its top level, a method as `Class.name`, with its parameters.

    A class is mapped to no parameters: a page naming one is naming the type, not a call. A missing
    module yields nothing rather than raising, so a guide pointing at a file that is gone is
    reported beside the readings it names instead of ending the check with a traceback.
    """
    path = ROOT / module
    if not path.is_file():
        return {}
    found: dict[str, frozenset[str]] = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[node.name] = parameter_names(node)
        elif isinstance(node, ast.ClassDef):
            found[node.name] = frozenset()
            found.update({f'{node.name}.{child.name}': parameter_names(child) for child in node.body
                          if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))})
    return found


def parameter_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    """Return every parameter name a definition takes, however a caller is allowed to pass it."""
    arguments = node.args
    named = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
             *(slot for slot in (arguments.vararg, arguments.kwarg) if slot is not None)]
    return frozenset(slot.arg for slot in named)


def defined_names(module: str) -> frozenset[str]:
    """Return what one module defines at its top level, a method as `Class.name`."""
    return frozenset(defined_parameters(module))


def call_references(text: str) -> set[tuple[str | None, str]]:
    """Return the helpers a document quotes as calls, as (module stated by the quote, name) pairs.

    The module is `None` where the quote names only the helper, which is how prose names one whose
    module the page already points at. Code fences are left out, so an example cannot stand in for
    a sentence.
    """
    return {(match.group(1), match.group(2)) for token in BACKTICKED.findall(prose(text))
            if (match := CALL_REFERENCE.fullmatch(token))}


def defines(module: str, name: str) -> bool:
    """Return whether a module defines a name, which may be written bare for one of its methods.

    Prose names a method the way a reader meets it on the surface it describes - `role_pod_names()`
    rather than `PatchEnvironment.role_pod_names()` - so a bare name is held to a method as well as
    to a top-level definition. A name that does state a class is held to that class.
    """
    found = defined_names(module)
    return name in found or ('.' not in name
                             and any(defined.endswith(f'.{name}') for defined in found))


@dataclass(frozen=True)
class Counted:
    """The counted list a suite opens its docstring with: the figure it states and what it lists."""

    count: int
    noun: str
    items: tuple[str, ...]


def counted_coverage(text: str) -> Counted | None:
    """Return the counted list of properties a docstring opens, where it opens one.

    A suite that enumerates what it covers states the figure as a word - `Twelve properties are
    covered:` - and lists the properties beneath it, one per dash, a property running over several
    lines continued at the indent of the dash. Both halves are read here so the figure can be held
    to the list: nothing derives that figure, and it is edited by hand every time a property is
    added or retired.

    The list ends at the first line that is neither a property nor a continuation of one, so the
    paragraph after it, and any later list of the docstring, cannot be read as a property. A header
    whose figure is not a number word states no count and opens no list, because a sentence of the
    shape this reads - `Both routes are covered:` - is prose about the suite rather than a claim
    about how many properties it covers. A header whose figure is a number word is read even where
    the list beneath it has been reformatted away, so a list the reading can no longer find is
    reported as a figure standing against nothing rather than passing as a suite listing nothing.

    A figure stated inline, the colon running on into the properties themselves, opens no list for
    this reading and is left to `counted_claim_inline()`, which reports it.
    """
    match = COUNTED_HEADER.search(text)
    if match is None or match.group(1).lower() not in NUMBER_WORDS:
        return None
    items: list[str] = []
    item: str | None = None
    for line in text[match.end():].splitlines()[1:]:
        if line.startswith(COUNTED_ITEM):
            if item is not None:
                items.append(item)
            item = line[len(COUNTED_ITEM):].strip()
        elif item is not None and line.strip() and line.startswith(COUNTED_CONTINUATION):
            item = f'{item} {line.strip()}'
        else:
            break
    if item is not None:
        items.append(item)
    return Counted(count=NUMBER_WORDS[match.group(1).lower()], noun=match.group(2),
                   items=tuple(items))


def counted_claim_inline(text: str) -> str | None:
    """Return the line a docstring states a count on inline, where it states one that way.

    A suite stating how many things it covers writes the figure the same way whether a list opens
    beneath the colon or the things themselves run on from it, so the shape is read here too - but
    only as a claim, never as the things claimed. Splitting that sentence on its commas is what this
    reading refuses to do: an appositive, a backticked path and a subordinate clause each carry
    commas of their own, so the segments answer for the punctuation rather than for the units, and a
    figure the segment count happens to agree with keeps agreeing through an edit that redistributes
    them. Reporting the claim instead leaves the figure held by the one shape a reading can hold it
    in, which is the list `counted_coverage()` reads.

    The direction is to report rather than to miss: a sentence that merely borrows this shape
    without claiming coverage - `One case is skipped: ...` - is reported as well, and is written
    around rather than exempted.
    """
    for match in COUNTED_INLINE.finditer(text):
        if match.group(1).lower() in NUMBER_WORDS:
            return match.group(0).strip()
    return None


@lru_cache(maxsize=1)
def suite_docstrings() -> dict[str, str]:
    """Return the docstring every suite of this checkout opens with, by module."""
    return {name: ast.get_docstring(ast.parse((ROOT / name).read_text())) or ''
            for name in sorted(tracked().tracked)
            if name.startswith('tests/') and TEST_MODULE.fullmatch(Path(name).name)}


@lru_cache(maxsize=1)
def counted_lists() -> dict[str, Counted]:
    """Return the counted list every suite of this checkout that opens one declares, by module."""
    found = {}
    for module, docstring in suite_docstrings().items():
        counted = counted_coverage(docstring)
        if counted is not None:
            found[module] = counted
    return found


@lru_cache(maxsize=1)
def inline_counted_claims() -> dict[str, str]:
    """Return the counted claim every suite stating one inline makes, by module."""
    found = {module: claim for module, docstring in suite_docstrings().items()
             if (claim := counted_claim_inline(docstring)) is not None}
    return found


def suite_checks(module: str) -> frozenset[str]:
    """Return the checks one suite defines, a method of a case class counted as one of them."""
    return frozenset(name for name in defined_names(module)
                     if name.rpartition('.')[2].startswith('test_'))


def claimed_checks(item: str) -> tuple[str, ...]:
    """Return the checks one property of a counted list opens by naming, in the order it names them.

    Only the opening of a property is read, because a property states what it covers in prose and
    reaches for backticked names of fields, files and labels while doing so. A property naming
    nothing where a claim would stand returns nothing, which is reported as a check answered for by
    no property rather than passed over.
    """
    match = COUNTED_CLAIM.match(item)
    return tuple(BACKTICKED.findall(match.group(1))) if match else ()


def claims_of(counted: Counted) -> tuple[tuple[str, ...], ...]:
    """Return the checks each property of a counted list claims, property by property."""
    return tuple(claimed_checks(item) for item in counted.items)


def names_check(claim: str, check: str) -> bool:
    """Return whether one name a property opens with claims one check of its suite.

    A check is written bare or as `Class.name`, and a claim reaches it as that name itself, as the
    class holding a group of them, or as the stem such a group shares - `test_the_launcher` for every
    check of the launcher. The reach ends at a segment boundary of the name, so a claim cannot creep
    one check further than it reads: `test_the_gate` does not claim `test_the_gateway_is_bound`.
    """
    return any(name == claim or name.startswith(f'{claim}.') or name.startswith(f'{claim}_')
               for name in (check, check.rpartition('.')[2]))


def answered(checks: frozenset[str],
             properties: tuple[tuple[str, ...], ...]) -> dict[str, tuple[tuple[int, str], ...]]:
    """Return which properties of a counted list answer for each check, as (property, claim) pairs.

    A check can be named twice over - once by the class or stem of the group holding it, once by
    itself - and the longer name is the one that answers for it, which is how a property carving one
    check out of a group leaves the group answering for the rest. Names of equal reach are returned
    together rather than resolved: two properties claiming one check is a list disagreeing with
    itself about which property covers it. A check no name reaches is returned with no pair at all.
    """
    found: dict[str, tuple[tuple[int, str], ...]] = {}
    for check in sorted(checks):
        naming = [(index, claim) for index, claims in enumerate(properties) for claim in claims
                  if names_check(claim, check)]
        reach = max((len(claim) for _, claim in naming), default=0)
        found[check] = tuple(pair for pair in naming if len(pair[1]) == reach)
    return found


def idle_claims(checks: frozenset[str],
                properties: tuple[tuple[str, ...], ...]) -> tuple[tuple[int, str], ...]:
    """Return the names a counted list opens its properties with that answer for no check.

    A name answers for nothing once the check it was written for is renamed or retired, and also
    where every check of the group it names has been carved out by a more specific name beside it.
    Both leave a property claiming coverage the suite no longer has, so the resolved answers are
    what this is read off rather than the bare reach of each name.
    """
    answering = {pair for pairs in answered(checks, properties).values() for pair in pairs}
    return tuple((index, claim) for index, claims in enumerate(properties) for claim in claims
                 if (index, claim) not in answering)


def argument_names(arguments: str) -> tuple[str, ...] | None:
    """Return the parameters an argument list writes, or `None` where it writes something else.

    A page points at a member of a surface by writing that member's own parameters - `port`,
    `force_build=False` - so an argument list of keywords and bare names is read as a quote of a
    definition, and every other shape is a call the prose is explaining rather than a name it hands
    over: a value (`bind(0)`), an elision (`phase(...)`), a splat, or a formula that is not Python at
    all. A value passed to a parameter the quote names is not read, since `force_build=False` and
    `force_build=True` name the same parameter of the same definition.
    """
    try:
        call = ast.parse(f'_({arguments})', mode='eval').body
    except SyntaxError:
        return None
    if not isinstance(call, ast.Call):
        return None
    if any(not isinstance(argument, ast.Name) for argument in call.args):
        return None
    if any(keyword.arg is None for keyword in call.keywords):
        return None
    return (*(argument.id for argument in call.args),
            *(keyword.arg for keyword in call.keywords))


def argument_references(text: str) -> set[tuple[str | None, str, tuple[str, ...]]]:
    """Return the quoted calls that write their parameters, as (module, name, parameters) triples.

    The module is `None` where the quote names only the helper, as in `call_references()`, and code
    fences are left out the same way.
    """
    found = set()
    for token in BACKTICKED.findall(prose(text)):
        match = ARGUMENT_REFERENCE.fullmatch(token)
        if match and (written := argument_names(match.group(3))) is not None:
            found.add((match.group(1), match.group(2), written))
    return found


def takes(module: str, name: str, arguments: tuple[str, ...]) -> bool:
    """Return whether a module defines the name a quote states and the parameters it writes beside it.

    Resolution follows `defines()`: a bare name is held to a method as well as to a top-level
    definition, and a name stating a class is held to that class. Where a bare name resolves to
    several definitions - a protocol stub beside its implementation - the quote is current if any
    one of them takes the parameters, because the page is naming the surface and not the module.
    """
    table = defined_parameters(module)
    resolved = [table[name]] if name in table else (
        [] if '.' in name else [parameters for defined, parameters in table.items()
                                if defined.endswith(f'.{name}')])
    return any(set(arguments) <= parameters for parameters in resolved)


def quoted_modules(text: str) -> set[str]:
    """Return the tracked modules a document quotes, the search space for a helper it names bare."""
    return {token for token in mentioned(text, PYTHON_MODULE) if tracked().has_file(token)}


@lru_cache(maxsize=1)
def documentation_pages() -> tuple[str, ...]:
    """Return every tracked documentation page, the search space of a repository-wide reading."""
    pages = tuple(sorted(name for name in tracked().tracked if name.endswith('.md')))
    assert pages, 'the repository must track documentation pages'
    return pages


def task_directory_entries() -> set[str]:
    """Return every tracked second-level entry of a task directory, with '/' marking a subdirectory."""
    entries = set()
    for name in tracked().tracked:
        parts = name.split('/')
        if parts[0] == 'tasks' and len(parts) > 2:
            entries.add(f'{parts[2]}/' if len(parts) > 3 else parts[2])
    return entries


@lru_cache(maxsize=1)
def task_groups() -> dict[str, frozenset[str]]:
    """Return the task sets the guides name, derived from the contracts instead of from prose.

    `Lite` is the Harbor Hub release set, `training` is every contract graded by TrainVerifier,
    and `extended` is the remaining H20 inference tasks that only the standalone route scores.
    """
    training, inference = set(), set()
    for path in sorted((ROOT / 'tasks').glob('*/task.yaml')):
        scoring = load_yaml(path).get('verifier', {}).get('scoring') or {}
        (training if is_training_scoring(scoring) else inference).add(path.parent.name)
    return {'Lite': frozenset(LITE_RELEASE), 'training': frozenset(training),
            'extended': frozenset(inference - set(LITE_RELEASE))}


def documented_counts(text: str) -> list[tuple[str, int, str]]:
    """Return the (group, count, phrase) task counts a document states outside its code fences."""
    counts = []
    for match in TASK_COUNT.finditer(' '.join(prose(text).split())):
        phrase = match.group(1)
        groups = [group for group in task_groups() if group.lower() in phrase.lower()]
        numbers = NUMBER_WORD.findall(phrase)
        if len(groups) == 1 and numbers:
            # The number word closest to the noun is the count: "the only one that scores the
            # eight extended H20 inference tasks" states eight, not one.
            counts.append((groups[0], NUMBER_WORDS[numbers[-1].lower()], match.group(0).strip()))
    return counts


def section(text: str, title: str) -> str:
    """Return the body of one level-two section, so a link elsewhere cannot satisfy its contract."""
    parts = text.split(f'\n## {title}\n', 1)
    assert len(parts) == 2, f'the document must keep a "{title}" section'
    return parts[1].split('\n## ', 1)[0]


def docs_pages() -> set[str]:
    """Return the tracked documentation pages the index must name, excluding the index itself."""
    return {name for name in tracked().tracked
            if name.startswith('docs/') and name.endswith('.md') and name != 'docs/README.md'}


def linked(name: str, text: str) -> Counter:
    """Return how often each relative link of a document resolves to a repository path."""
    return Counter(resolve_link(name, target) for target in relative_link_targets(text))


def layout_rows() -> dict[str, str]:
    """Return the per-task layout table of the tasks guide as an entry to owner mapping."""
    return {match.group(1): match.group(2) for line in guide('tasks').splitlines()
            if (match := LAYOUT_ROW.match(line))}


@pytest.mark.parametrize('directory', GUIDES)
def test_directory_guide_is_tracked_and_titled(directory):
    name = f'{directory}/README.md'
    assert tracked().has_file(name), f'{name} must be tracked by Git'
    text = tracked().read_text(name)
    assert text.startswith('# '), f'{name} must open with a level-one title'
    assert text.endswith('\n'), f'{name} must end with a newline'


@pytest.mark.parametrize('directory', GUIDES)
def test_directory_guide_relative_links_resolve(directory):
    name = f'{directory}/README.md'
    for target in relative_link_targets(tracked().read_text(name)):
        resolved = resolve_link(name, target)
        assert resolved is not None, f'{name}: link escapes the repository: {target}'
        assert tracked().has_file(resolved) or tracked().has_directory(resolved), \
            f'{name}: link target is not tracked by Git: {target}'


@pytest.mark.parametrize('directory', GUIDES)
def test_directory_guide_passes_the_public_release_scan(directory):
    name = f'{directory}/README.md'
    assert findings(name, (ROOT / name).read_bytes()) == []


def test_root_readme_repository_table_links_every_directory_guide():
    links = set(relative_link_targets((ROOT / 'README.md').read_text()))
    missing = [f'{directory}/README.md' for directory in GUIDES
               if f'{directory}/README.md' not in links]
    assert not missing, f'README.md must link every directory guide; missing: {missing}'


def test_root_readme_repository_table_rows_name_tracked_directories():
    overview = (ROOT / 'README.md').read_text().split('## Repository', 1)
    assert len(overview) == 2, 'README.md must keep a Repository section'
    rows = REPOSITORY_ROW.findall(overview[1])
    assert set(GUIDES) <= set(rows), 'the Repository table must list every documented directory'
    for row in rows:
        assert tracked().has_directory(row), f'README.md lists a missing directory: {row}/'


def test_development_guide_section_links_every_directory_guide():
    sections = (ROOT / 'docs/development.md').read_text().split('## Directory guides', 1)
    assert len(sections) == 2, 'docs/development.md must keep a Directory guides section'
    linked = {resolve_link('docs/development.md', target)
              for target in relative_link_targets(sections[1].split('\n## ', 1)[0])}
    missing = [f'{directory}/README.md' for directory in GUIDES
               if f'{directory}/README.md' not in linked]
    assert not missing, f'the Directory guides section must link every guide; missing: {missing}'


def test_schemas_guide_documents_every_compilation_module():
    modules = {name for name in tracked().tracked if SCHEMAS_MODULE.fullmatch(name)}
    modules -= {'schemas/__init__.py'}
    assert mentioned(guide('schemas'), SCHEMAS_MODULE) == modules
    assert 'schemas/templates/instruction.md.tmpl' in guide('schemas'), \
        'the schemas guide must name the authoritative instruction template'


def test_scripts_guide_documents_every_entry_point():
    entry_points = {name for name in tracked().tracked if SCRIPTS_ENTRY_POINT.fullmatch(name)}
    assert mentioned(guide('scripts'), SCRIPTS_ENTRY_POINT) == entry_points


def test_configs_guide_documents_every_run_configuration():
    configurations = {Path(name).name for name in tracked().run_configs()}
    assert mentioned(guide('configs'), RUN_CONFIG_NAME) == configurations


def test_tasks_guide_layout_table_matches_the_task_directories():
    assert set(layout_rows()) == task_directory_entries() | set(GENERATED_TASK_FILES)


def test_tasks_guide_marks_exactly_the_compiled_artifacts_as_generated():
    generated = {entry for entry, owner in layout_rows().items() if owner == 'generated'}
    assert generated == set(GENERATED_TASK_FILES)


def test_tests_guide_indexes_every_module_in_exactly_one_area():
    modules = {Path(name).name for name in tracked().tracked
               if name.startswith('tests/') and TEST_MODULE.fullmatch(Path(name).name)}
    counts = counted(guide('tests'), TEST_MODULE)
    assert set(counts) == modules
    repeated = {name: count for name, count in counts.items() if count > 1}
    assert not repeated, f'the tests guide must list every module in one area only: {repeated}'


def test_tests_guide_names_readings_its_helpers_still_define():
    """The discipline section of the tests guide is where a new reading of a guide is handed to the
    next contributor, so a reading it names has to be one the shared reader still defines: renamed
    or withdrawn, the sentence pointing at it would otherwise send that contributor looking for a
    helper that is gone, and a second reading beside it is the cheaper thing to write.

    Only the readings spelled as a call are held this way. A bare identifier cannot be told apart
    from a contract field or a receipt key, and the section quotes plenty of both.
    """
    named = sorted({(module or SHARED_READER, name) for module, name
                    in call_references(section(guide('tests'), 'Contract boundaries'))})
    assert named, 'the contract boundaries must name the readings a guide binding is driven through'
    stale = [f'{module}:{name}' for module, name in named if not defines(module, name)]
    assert not stale, f'the tests guide names readings its helpers do not define: {stale}'


def test_every_counted_property_list_states_the_number_of_properties_it_enumerates():
    """A suite opening with a count of what it covers is the only place that count is written, and
    it is written in words, so a property added to the list leaves the figure above it stale unless
    a reading holds the two together.

    Both directions land here. A figure raised without a property added claims one the list does not
    state, and a property added without the figure raised leaves a reader counting one fewer than
    the suite covers. A list reformatted until the reading finds no property in it reports the same
    way, as a figure standing against nothing.
    """
    found = counted_lists()
    assert len(found) >= 3, ('the suites opening with a counted list of what they cover are read '
                             f'here; {len(found)} were found, so the header has been reworded')
    miscounted = {module: (counted.count, len(counted.items))
                  for module, counted in found.items() if counted.count != len(counted.items)}
    assert not miscounted, ('a counted list must state the number of properties it enumerates, as '
                            f'(stated, listed): {miscounted}')


def test_every_counted_property_list_closes_each_property_the_way_its_count_is_read():
    """The count is read off the dashes, so where one property ends and the next begins is what the
    figure above them measures. Every such list punctuates that boundary the same way - a semicolon
    after each property but the last, a full stop after it - and holding the punctuation keeps the
    boundary legible: a property pasted in without its dash joins the one above it instead, taking
    the count down by one while the prose reads as though nothing moved.

    A list the reading finds no property in is left to the check above, so one defect is reported
    once rather than by both.
    """
    malformed = {}
    for module, counted in counted_lists().items():
        closing = tuple(item[-1:] for item in counted.items)
        if counted.items and closing != (';',) * (len(closing) - 1) + ('.',):
            malformed[module] = closing
    assert not malformed, ('each property of a counted list closes with a semicolon and the last '
                           f'with a full stop, which these do not: {malformed}')


def test_no_counted_property_list_claims_more_properties_than_its_suite_has_checks():
    """The other direction the figure goes stale in: a suite whose checks were merged or retired
    goes on claiming the properties they covered, and no reading of the list alone can tell.

    What is held is an upper bound rather than an equality, because a list groups: one property is
    covered by a case driven once per failure it plants, and several checks can stand for one
    property between them. A figure above the number of checks is nevertheless claiming properties
    the suite has nothing left to cover them with.
    """
    overclaimed = {module: (counted.count, len(suite_checks(module)))
                   for module, counted in counted_lists().items()
                   if counted.count > len(suite_checks(module))}
    assert not overclaimed, ('a counted list cannot claim more properties than its suite defines '
                             f'checks, as (stated, checks): {overclaimed}')


def test_every_check_a_counted_suite_defines_is_answered_for_by_exactly_one_property():
    """The direction the readings above cannot reach: a check added to such a suite that the list
    says nothing about. The figure is held to the list, the list to its punctuation, and the figure
    to the number of checks, but none of the three moves when a suite grows a check no property
    covers, so the list quietly stops being the index it reads as.

    Which property answers for which check is declared, not inferred. Each property opens by naming
    what it covers - a check of its own, the class holding a group of them, or the stem such a group
    shares - because attributing them by the words a property and a check happen to share was
    measured to mis-answer: three case classes of `tests/test_grm_gate.py` were named by no property
    of its list at all, which a reading guessing from the prose reported as coverage. Grouping
    survives the move, which is why a name may stand for a class or a stem: a check added to a group
    the list already states needs no new property, while a check outside every group has nowhere to
    sit. The most specific name wins, so a property carving one check out of a group leaves the group
    answering for the rest.

    Three defects are reported, and between them they brace the reading against collapsing into a
    pass: a check no property names, a check two properties name with equal reach, and a name that
    answers for no check. A claim shape reworded until nothing is read leaves every check unanswered,
    and a suite whose checks cannot be found leaves every name idle.
    """
    unanswered: dict[str, tuple[str, ...]] = {}
    contested: dict[str, dict[str, tuple[int, ...]]] = {}
    idle: dict[str, tuple[tuple[int, str], ...]] = {}
    for module, counted in counted_lists().items():
        checks = suite_checks(module)
        properties = claims_of(counted)
        answers = answered(checks, properties)
        if missing := tuple(check for check, pairs in answers.items() if not pairs):
            unanswered[module] = missing
        if shared := {check: tuple(index + 1 for index, _ in pairs)
                      for check, pairs in answers.items() if len(pairs) > 1}:
            contested[module] = shared
        if unused := idle_claims(checks, properties):
            idle[module] = tuple((index + 1, claim) for index, claim in unused)
    assert not unanswered, ('every check of a suite opening a counted list is answered for by one of '
                            f'its properties, which these are not: {unanswered}')
    assert not contested, ('a check is answered for by one property of a counted list, not by two of '
                           f'equal reach, as (check, properties counting from the top): {contested}')
    assert not idle, ('a property of a counted list names only checks its suite still defines, '
                      f'which these do not, as (property counting from the top, name): {idle}')


def test_no_suite_states_its_count_inline_where_nothing_can_hold_the_figure_to_the_list():
    """The three readings above hold a figure to the list beneath it, so a suite that states the
    figure and then runs straight on into the properties is making the same claim with nothing
    holding it: the count is edited by hand like any other, and a property folded into the sentence
    or lifted out of it moves no reading at all.

    The claim is reported rather than parsed. A sentence of this shape reaches the figure through
    its commas, and in this corpus commas belong to appositives, backticked paths and subordinate
    clauses as readily as to the units themselves - `tests/test_standalone_grm.py` once stated three
    units in a sentence whose commas cut it into a name, a clause describing that name, and a
    segment naming two more units, which a splitter would have called three. A reading that lands on
    the right figure for the wrong reason survives the edit it exists to catch, so the shape is sent
    back to the list form instead of being taught to guess.
    """
    inline = inline_counted_claims()
    assert not inline, ('a suite states how many things it covers as a list the reading holds, not '
                        f'as a sentence the figure runs on into: {inline}')


def suite_docstring(body: str) -> str:
    """Return a suite docstring carrying *body*, laid out the way a suite lays its own out."""
    return (f'Unit tests for one surface of this repository.\n\n{body}\n\n'
            'Example: PYTHONPATH=. python -m unittest tests.test_example\n')


def test_a_counted_list_is_read_as_the_figure_it_states_and_the_properties_beneath_it():
    counted = counted_coverage(suite_docstring(
        'Three properties are covered:\n  - the first;\n  - the second;\n  - and the third.'))
    assert counted is not None
    assert (counted.count, counted.noun) == (3, 'properties')
    assert counted.items == ('the first;', 'the second;', 'and the third.')


def test_a_property_written_over_several_lines_is_read_as_one():
    counted = counted_coverage(suite_docstring(
        'One property is covered:\n  - the first, which takes\n    two lines to state.'))
    assert counted is not None
    assert (counted.count, counted.items) == (1, ('the first, which takes two lines to state.',))


def test_a_list_further_down_a_docstring_is_not_read_as_part_of_the_counted_one():
    counted = counted_coverage(suite_docstring(
        'Two properties are covered:\n  - the first;\n  - and the second.\n\nRun offline:\n'
        '  - with no socket open.'))
    assert counted is not None
    assert counted.items == ('the first;', 'and the second.')


def test_a_header_counting_nothing_opens_no_counted_list():
    assert counted_coverage(suite_docstring(
        'Both routes are covered:\n  - the first;\n  - and the second.')) is None


def test_a_figure_written_as_a_digit_opens_no_counted_list():
    assert counted_coverage(suite_docstring(
        '2 properties are covered:\n  - the first;\n  - and the second.')) is None


def test_a_docstring_opening_no_counted_list_reads_as_having_none():
    assert counted_coverage(suite_docstring('Arguments: none.')) is None


def test_a_counted_list_reformatted_away_is_read_as_a_figure_standing_against_nothing():
    counted = counted_coverage(suite_docstring(
        'Two properties are covered:\nThe first, and the second.'))
    assert counted is not None
    assert (counted.count, counted.items) == (2, ())


def test_a_count_stated_inline_is_read_as_the_claim_it_makes():
    claim = counted_claim_inline(suite_docstring(
        'Three units are covered: `a.py`, the one every bundle ships, and the two helpers of\n'
        '`b.py` that wire it in.'))
    assert claim == ('Three units are covered: `a.py`, the one every bundle ships, and the two '
                     'helpers of')


def test_a_count_stated_inline_opens_no_list_for_the_reading_that_holds_lists():
    assert counted_coverage(
        suite_docstring('Three units are covered: the first, second, third.')) is None


def test_a_counted_list_is_not_read_as_a_count_stated_inline():
    assert counted_claim_inline(suite_docstring(
        'Two properties are covered:\n  - the first;\n  - and the second.')) is None


def test_a_sentence_stating_no_figure_is_not_read_as_a_count_stated_inline():
    assert counted_claim_inline(suite_docstring(
        'Both routes are covered: the first, and the second.')) is None


def test_the_checks_a_property_claims_are_read_off_the_names_it_opens_with():
    counted = counted_coverage(suite_docstring(
        'Two properties are covered:\n  - `CaseTest`, `test_alone`: the first, which covers both;\n'
        '  - and `test_other`: the second, which names `reward.json` in passing.'))
    assert counted is not None
    assert claims_of(counted) == (('CaseTest', 'test_alone'), ('test_other',))


def test_a_property_naming_nothing_where_a_claim_would_stand_claims_nothing():
    assert claimed_checks('the first property, which covers `reward.json`;') == ()


def test_a_property_claims_every_check_of_the_class_or_stem_it_names():
    answers = answered(frozenset(('CaseTest.test_first', 'CaseTest.test_second', 'test_the_gate_x')),
                       (('CaseTest',), ('test_the_gate',)))
    assert {check: tuple(claim for _, claim in pairs) for check, pairs in answers.items()} == {
        'CaseTest.test_first': ('CaseTest',), 'CaseTest.test_second': ('CaseTest',),
        'test_the_gate_x': ('test_the_gate',)}


def test_a_stem_does_not_claim_the_check_whose_name_it_merely_opens():
    assert not names_check('test_the_gate', 'test_the_gateway_is_bound')
    assert names_check('test_the_gate', 'test_the_gate_zeroes_a_reward')


def test_the_most_specific_name_carves_one_check_out_of_the_group_beside_it():
    checks = frozenset(('CaseTest.test_first', 'CaseTest.test_second'))
    answers = answered(checks, (('CaseTest',), ('test_first',)))
    assert answers['CaseTest.test_first'] == ((1, 'test_first'),)
    assert answers['CaseTest.test_second'] == ((0, 'CaseTest'),)
    assert idle_claims(checks, (('CaseTest',), ('test_first',))) == ()


def test_a_check_no_property_names_is_answered_for_by_nothing():
    assert answered(frozenset(('test_unnamed',)), (('test_other',),)) == {'test_unnamed': ()}


def test_two_properties_naming_one_check_with_equal_reach_both_answer_for_it():
    answers = answered(frozenset(('CaseTest.test_first',)), (('CaseTest',), ('CaseTest',)))
    assert answers['CaseTest.test_first'] == ((0, 'CaseTest'), (1, 'CaseTest'))


def test_a_name_whose_every_check_is_carved_out_beside_it_is_reported_as_idle():
    checks = frozenset(('CaseTest.test_first',))
    assert idle_claims(checks, (('CaseTest',), ('test_first',))) == ((0, 'CaseTest'),)
    assert idle_claims(checks, (('test_first', 'test_retired'),)) == ((0, 'test_retired'),)


def test_documents_name_helpers_the_modules_they_quote_still_define():
    """A page explaining a surface by the calls it offers is where a renamed helper rots unseen: no
    table states the name, and the sentence around it stays readable, so the only thing left to hold
    it to is the module that defines it.

    Which module that is comes from the quote itself where it names one, and otherwise from the
    modules the page quotes elsewhere - the search space a reader of that page has. A page-to-module
    table would go stale the same silent way the sentence does. A name several of those modules
    define is current either way, a protocol stub beside an implementation being two definitions of
    one helper, so only a name none of them defines is reported.
    """
    quoted, unresolved = 0, []
    for page in documentation_pages():
        text = tracked().read_text(page)
        modules = quoted_modules(text)
        references = sorted(call_references(text), key=lambda quote: (quote[0] or '', quote[1]))
        for module, name in references:
            quoted += 1
            if not any(defines(candidate, name) for candidate in ([module] if module else modules)):
                unresolved.append(f'{page}: `{name}()` is defined by no module the page names'
                                  if module is None else f'{page}: {module} does not define {name}')
    assert quoted, 'the documentation must name the helpers it explains as the calls they are'
    assert not unresolved, ('documents name helpers their modules no longer define: '
                            + '; '.join(unresolved))


def test_documents_name_call_arguments_the_definitions_still_take():
    """A page explaining a surface writes the parameters a member takes - `start(force_build=False)`
    - and a renamed parameter rots there the same silent way a renamed helper does: the sentence
    stays readable and no table states the name. Each parameter a quote writes is therefore held to
    the definition the page resolves the name to, which holds the name itself along the way, a
    parameter list being worth nothing once nothing of that name takes it.

    Resolution is the one `test_documents_name_helpers_the_modules_they_quote_still_define` uses.
    What separates a quote of a definition from a call the prose is explaining is the shape of the
    argument list, read by `argument_names()`.
    """
    quoted, unresolved = 0, []
    for page in documentation_pages():
        text = tracked().read_text(page)
        modules = sorted(quoted_modules(text))
        references = sorted(argument_references(text),
                            key=lambda quote: (quote[0] or '', quote[1], quote[2]))
        for module, name, arguments in references:
            quoted += 1
            candidates = [module] if module else modules
            written = f'{name}({", ".join(arguments)})'
            if not any(takes(candidate, name, arguments) for candidate in candidates):
                unresolved.append(f'{page}: `{written}` is taken by no definition the page names'
                                  if module is None else
                                  f'{page}: {module} defines no {written}')
                continue
            for index, argument in enumerate(arguments):
                renamed = (*arguments[:index], f'{argument}_renamed', *arguments[index + 1:])
                assert not any(takes(candidate, name, renamed) for candidate in candidates), (
                    f'{page}: `{written}` stays current with `{argument}` renamed, so the reading '
                    'is answering from the name alone')
    assert quoted >= 3, ('the documentation must name surface members with the parameters they '
                         f'take; the reading found {quoted}')
    assert not unresolved, ('documents write parameters their definitions no longer take: '
                            + '; '.join(unresolved))


def test_argument_reference_reading_separates_a_quoted_member_from_a_call_the_prose_explains():
    """Only an argument list written as parameter names hands a name over; a value, an elision, a
    splat, and a formula are all a call a page is explaining, and a code fence is never read."""
    text = ('The provider offers `start(force_build=False)`, `service_endpoint(port)` and\n'
            '`stop(delete=True)`, grouped by `tests/guide_tables.py:phases(module)`. Prose explaining\n'
            'a call writes `bind(0)`, `phase(...)`, `failures.append(...)`, `start(**options)` or\n'
            '`mean(3600 / seconds_i + 1)`, and `role_pod_names()` is read without an argument.\n'
            '\n```python\nhidden(port)\n```\n')
    assert argument_references(text) == {(None, 'start', ('force_build',)),
                                         (None, 'service_endpoint', ('port',)),
                                         (None, 'stop', ('delete',)),
                                         ('tests/guide_tables.py', 'phases', ('module',))}
    assert argument_names('seconds, workers=4') == ('seconds', 'workers')
    assert argument_names('3600 × 4 / seconds_i') is None
    # A page writing the signature rather than a call of it - a keyword-only marker, an annotation -
    # is not read. The direction is safe: such a quote goes unbound, it is never read as stale.
    assert argument_names('*, force_build=False') is None
    assert argument_names('port: int') is None


def test_parameter_reading_holds_a_quoted_parameter_to_the_definition_the_quote_names():
    """A quote is current when the name resolves and the definition takes every parameter beside it;
    a parameter that was renamed, or a class the surface does not offer it on, is the staleness."""
    platform = 'harbor_envs/abstract_mlplat/mlplatform_base.py'
    assert takes(platform, 'start', ('force_build',))
    assert takes(platform, 'MLPlatformEnvironment.start', ('force_build',))
    assert takes(platform, 'service_endpoint', ('port',)) and takes(platform, 'stop', ('delete',))
    assert not takes(platform, 'start', ('force_rebuild',))
    assert not takes(platform, 'MLPlatformEnvironment.service_endpoint', ('force_build',))
    assert not takes(platform, 'ExecResult.start', ('force_build',))
    assert not takes('harbor_envs/abstract_mlplat/withdrawn_platform.py', 'start', ('force_build',))
    assert takes(SHARED_READER, 'nesting', ('module', 'entry', 'enclosing'))


def test_call_reference_reading_reads_a_quoted_call_and_nothing_beside_it():
    """The reading is narrow on purpose: a bare identifier cannot be told apart from a contract
    field or a receipt key. A call written with an argument is left to `argument_references()`,
    which holds the parameters beside the name as well, so this reading takes no position on it."""
    text = ('The provider surface is `role_pod_names()` and `service_endpoint(port)`, read by\n'
            '`tests/guide_tables.py:nesting()` and `Guide.phase_nesting()`, never by `exec` or\n'
            '`bind(0)`.\n\n```python\nhidden()\n```\n')
    assert call_references(text) == {(None, 'role_pod_names'), (None, 'Guide.phase_nesting'),
                                     ('tests/guide_tables.py', 'nesting')}


def test_definition_reading_resolves_a_method_named_bare_but_not_under_another_class():
    """A page names a method the way the surface offers it, so the bare spelling has to resolve;
    stating the wrong class, or a module that is gone, is the staleness this reading reports."""
    assert defines('verify/delivery/patch_eval.py', 'role_pod_names')
    assert defines('verify/delivery/patch_eval.py', 'PatchEnvironment.role_pod_names')
    assert not defines('verify/delivery/patch_eval.py', 'ServiceEndpointError.role_pod_names')
    assert not defines('verify/delivery/patch_eval.py', 'role_pod_name')
    assert defines(SHARED_READER, 'nesting') and defines(SHARED_READER, 'Guide.phase_nesting')
    assert defined_names('verify/delivery/withdrawn_helper.py') == frozenset()


def test_tests_guide_documents_every_committed_fixture():
    fixtures = {name for name in tracked().tracked if name.startswith('tests/fixtures/')}
    assert fixtures, 'the tests guide covers committed fixtures; none are tracked'
    assert mentioned(guide('tests'), TEST_FIXTURE) == fixtures


def test_evidence_guide_indexes_every_input_and_receipt():
    assert mentioned(guide('docs/evidence/sol'), EVIDENCE_ENTRY) == tracked_under('docs/evidence/sol')


def test_evidence_guide_names_every_repricing_entry_point():
    scripts = {name for name in tracked().tracked if REPRICE_SCRIPT.fullmatch(name)}
    assert mentioned(guide('docs/evidence/sol'), REPRICE_SCRIPT) == scripts


def test_evidence_guide_names_the_preset_that_binds_it_to_the_scorer():
    text = guide('docs/evidence/sol')
    assert 'assets/sol-presets.json' in text, \
        'the evidence guide must name the preset file that pins the evidence digests'
    for entry in tracked_under('docs/evidence/sol'):
        if entry.startswith('models/'):
            assert entry.split('/')[1] in text, \
                f'the evidence guide must name the task owning {entry}'


def test_docs_index_names_every_documentation_page_once():
    counts = linked('docs/README.md', section(guide('docs'), 'Guide index'))
    assert set(counts) == docs_pages()
    repeated = {name: count for name, count in counts.items() if count > 1}
    assert not repeated, f'the guide index must list every page in one row only: {repeated}'


def test_docs_index_route_table_names_every_execution_route():
    routes = set(linked('docs/README.md', section(guide('docs'), 'Pick a route')))
    expected = {'docs/running.md', 'docs/standalone.md', 'datasets/rsibench-open-lite/README.md'}
    assert expected <= routes, f'the route table must link every route; missing: {expected - routes}'


def test_docs_index_walkthrough_numbers_its_stages_consecutively():
    stages = [int(match.group(1)) for line in section(guide('docs'), 'Walk one evaluation end to end')
              .splitlines() if (match := STAGE_ROW.match(line))]
    assert stages == list(range(1, len(stages) + 1)), \
        f'the walkthrough stages must be numbered without a gap or repeat: {stages}'
    assert len(stages) >= 8, 'the walkthrough must cover install through submission'


def test_docs_index_walkthrough_reaches_running_scoring_auditing_and_submitting():
    walkthrough = set(linked('docs/README.md', section(guide('docs'),
                                                       'Walk one evaluation end to end')))
    expected = {'docs/running.md', 'docs/standalone.md', 'docs/evaluation.md', 'docs/sol-audit.md',
                'CONTRIBUTING.md'}
    missing = expected - walkthrough
    assert not missing, f'the walkthrough must reach every stage document; missing: {missing}'


def test_docs_index_names_only_tracked_tooling():
    text = guide('docs')
    entry_points = mentioned(text, SCRIPTS_ENTRY_POINT)
    assert entry_points, 'the walkthrough must name the entry points of its stages'
    untracked = {name for name in entry_points if not tracked().has_file(name)}
    assert not untracked, f'the index names entry points that are not tracked: {untracked}'
    configurations = {Path(name).name for name in tracked().run_configs()}
    unknown = mentioned(text, RUN_CONFIG_NAME) - configurations
    assert not unknown, f'the index names run configurations that do not exist: {unknown}'


def test_docs_index_link_anchors_resolve_to_existing_headings():
    """The index is pure navigation, so a stale anchor is the defect it is most exposed to."""
    for target in markdown_link_targets(guide('docs')):
        path, _, anchor = target.partition('#')
        if not anchor or target.startswith(('http://', 'https://', 'mailto:')):
            continue
        resolved = 'docs/README.md' if not path else resolve_link('docs/README.md', path)
        assert resolved is not None and resolved.endswith('.md'), \
            f'docs/README.md: anchored link does not name a document: {target}'
        assert anchor in heading_anchors(tracked().read_text(resolved)), \
            f'docs/README.md: link anchor has no matching heading: {target}'


def test_tasks_guide_subdirectories_exist_in_a_task():
    task_ids = tracked().task_ids()
    assert task_ids, 'the health check view must see tracked tasks'
    for entry in layout_rows():
        if entry.endswith('/'):
            name = entry.rstrip('/')
            assert any(tracked().has_directory(f'tasks/{task_id}/{name}') for task_id in task_ids), \
                f'the tasks guide documents a subdirectory no task has: {entry}'


def test_documents_quote_the_task_counts_the_contracts_declare():
    """A published count goes stale the moment a task lands, so derive it from the contracts."""
    groups = task_groups()
    assert all(groups.values()), f'every documented task group must exist: {groups}'
    stale = []
    for name in sorted(page for page in tracked().tracked if page.endswith('.md')):
        for group, count, phrase in documented_counts(tracked().read_text(name)):
            if count != len(groups[group]):
                stale.append(f'{name}: "{phrase}" states {count}, '
                             f'but {len(groups[group])} {group} tasks are published')
    assert not stale, 'documents quote task counts the contracts contradict: ' + '; '.join(stale)


def test_route_guides_scope_the_training_tasks_to_their_own_route():
    """The bundle builder rejects a training task, so no guide may advertise one as bundle-able."""
    standalone = prose(tracked().read_text('docs/standalone.md'))
    promised = sorted(task for task in task_groups()['training'] if task in standalone)
    assert not promised, f'docs/standalone.md names tasks it cannot score: {promised}'
    assert 'training' in standalone, \
        'docs/standalone.md must say that the training tasks are out of its scope'
    routes = section(guide('docs'), 'Pick a route')
    assert 'schemas/training_run.py' in routes, \
        'the route section must name the route that scores the training tasks'
