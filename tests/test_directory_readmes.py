"""Offline checks that each directory guide stays in sync with the files and contracts it documents."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
from pathlib import Path
import re

import pytest

from scripts.release.check_repo_health import (GENERATED_TASK_FILES, Repo, relative_link_targets,
                                               resolve_link)
from scripts.release.export_source import findings

ROOT = Path(__file__).resolve().parents[1]
# Directories whose contract is documented by their own README and indexed from the root README.
GUIDES = ('configs', 'docs/evidence/sol', 'harbor_envs', 'schemas', 'scripts', 'tasks', 'tests',
          'verify')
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
# Rows of the per-task layout table: `| `entry` | owner | contents |`.
LAYOUT_ROW = re.compile(r'\|\s*`([\w./-]+)`\s*\|\s*([\w -]+?)\s*\|')
REPOSITORY_ROW = re.compile(r'^\|\s*(?:\[)?`([\w./]+)/`(?:\]\([^)]*\))?\s*\|', re.MULTILINE)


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


def task_directory_entries() -> set[str]:
    """Return every tracked second-level entry of a task directory, with '/' marking a subdirectory."""
    entries = set()
    for name in tracked().tracked:
        parts = name.split('/')
        if parts[0] == 'tasks' and len(parts) > 2:
            entries.add(f'{parts[2]}/' if len(parts) > 3 else parts[2])
    return entries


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


def test_tasks_guide_subdirectories_exist_in_a_task():
    task_ids = tracked().task_ids()
    assert task_ids, 'the health check view must see tracked tasks'
    for entry in layout_rows():
        if entry.endswith('/'):
            name = entry.rstrip('/')
            assert any(tracked().has_directory(f'tasks/{task_id}/{name}') for task_id in task_ids), \
                f'the tasks guide documents a subdirectory no task has: {entry}'
