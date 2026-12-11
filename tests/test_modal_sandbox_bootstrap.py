"""Freeze the clean engine baseline tree that every agent submission is later measured against.

Arguments: none. Example: PYTHONPATH=. .venv/bin/python3 -m pytest tests/test_modal_sandbox_bootstrap.py -q
Drives harbor_envs/modal/sandbox_bootstrap.py, the step each task image build runs, against real
temporary Git repositories. The published tree path and the prepared container directories are
redirected into the temporary tree, so no container path is written and no remote resource is used.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest

from harbor_envs.modal import sandbox_bootstrap as bootstrap

# The engine image carries no committer identity of its own, so every helper call supplies one.
IDENTITY = ('-c', 'user.name=test', '-c', 'user.email=test@example.invalid')


def git(repo: Path, *args: str, env: dict | None = None) -> str:
    return subprocess.check_output(['git', *IDENTITY, '-C', str(repo), *args], env=env, text=True).strip()


def recompute_tree(repo: Path, index: Path) -> str:
    """Recompute the work-tree digest the way verify/delivery/collect_oci_layer.py does after the agent."""
    env = {**os.environ, 'GIT_INDEX_FILE': str(index)}
    git(repo, 'read-tree', 'HEAD', env=env)
    git(repo, 'add', '-A', '--', '.', env=env)
    return git(repo, 'write-tree', env=env)


def changed_paths(repo: Path, baseline: str, final: str) -> list[str]:
    """Name the paths the collect hook would report as agent changes between two trees."""
    raw = subprocess.check_output(
        ['git', '-C', str(repo), 'diff', '--name-only', '-z', baseline, final, '--'])
    return [name for name in raw.decode().rstrip('\0').split('\0') if name]


def engine(root: Path, *, initialized: bool) -> Path:
    """Create an upstream-looking engine source tree, optionally already carrying its own history."""
    repo = root / 'engine'
    (repo / 'python').mkdir(parents=True)
    (repo / 'python/server.py').write_text('VALUE = 1\n')
    (repo / 'README.md').write_text('engine\n')
    (repo / '.gitignore').write_text('build/\n')
    (repo / 'build').mkdir()
    (repo / 'build/artifact.o').write_bytes(b'\x00stale')
    if initialized:
        git(repo, 'init', '-q', '-b', 'main')
        git(repo, 'add', '-A', '--', '.')
        git(repo, 'commit', '-qm', 'upstream history')
    return repo


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """Redirect the published tree file and the prepared container directories into the temporary tree."""
    monkeypatch.delenv(bootstrap.BASELINE_TREE_ENV, raising=False)
    (tmp_path / 'published').mkdir()
    monkeypatch.setattr(bootstrap, 'BASELINE_TREE_FILE', tmp_path / 'published/baseline-tree')
    monkeypatch.setattr(bootstrap, 'PREPARED_DIRS', tuple(
        str(tmp_path / 'container' / name)
        for name in ('logs/submission', 'logs/verifier', 'workspace/deploy')))
    return tmp_path


def test_engine_repository_must_be_an_existing_absolute_directory(workspace):
    (workspace / 'engine.tar').write_bytes(b'not a tree')
    for candidate in (Path('engine'), workspace / 'missing', workspace / 'engine.tar'):
        with pytest.raises(ValueError, match='existing absolute directory'):
            bootstrap.prepare(candidate)
    assert not bootstrap.BASELINE_TREE_FILE.exists()


def test_fresh_image_commits_a_fixed_identity_and_a_reproducible_tree(workspace):
    repo = engine(workspace, initialized=False)
    tree = bootstrap.prepare(repo)
    assert git(repo, 'log', '-1', '--format=%an|%ae|%aI|%cn|%ce|%cI|%s') == (
        'harbor|harbor@example.invalid|2000-01-01T00:00:00+00:00|'
        'harbor|harbor@example.invalid|2000-01-01T00:00:00+00:00|image baseline')
    assert git(repo, 'rev-parse', 'HEAD^{tree}') == tree
    # Two images built from identical sources must freeze the same tree, whatever the build clock says.
    assert bootstrap.prepare(engine(workspace / 'twin', initialized=False)) == tree


def test_published_tree_is_what_the_collect_hook_reads_back(workspace):
    repo = engine(workspace, initialized=True)
    tree = bootstrap.prepare(repo)
    assert bootstrap.BASELINE_TREE_FILE.read_text() == tree + '\n'
    # Every reader strips the published line before resolving it as a tree object.
    assert bootstrap.BASELINE_TREE_FILE.read_text().strip() == tree
    assert git(repo, 'rev-parse', 'refs/harbor/baseline-tree') == tree
    assert git(repo, 'config', 'gc.auto') == '0'
    git(repo, 'gc', '--prune=now', '-q')
    git(repo, 'cat-file', '-e', f'{tree}^{{tree}}')


def test_override_publishes_the_tree_where_the_readers_look(workspace, monkeypatch):
    repo = engine(workspace, initialized=True)
    relocated = workspace / 'published/relocated-tree'
    monkeypatch.setenv(bootstrap.BASELINE_TREE_ENV, str(relocated))
    tree = bootstrap.prepare(repo)
    assert relocated.read_text().strip() == tree
    assert not bootstrap.BASELINE_TREE_FILE.exists()
    # The shell readers expand '${HARBOR_BASELINE_TREE_FILE:-...}', so an empty value is unset.
    monkeypatch.setenv(bootstrap.BASELINE_TREE_ENV, '')
    assert bootstrap.prepare(repo) == tree
    assert bootstrap.BASELINE_TREE_FILE.read_text().strip() == tree


def test_frozen_tree_records_the_work_tree_and_leaves_the_engine_history_alone(workspace):
    repo = engine(workspace, initialized=True)
    head = git(repo, 'rev-parse', 'HEAD')
    (repo / 'python/server.py').write_text('VALUE = 2\n')
    (repo / 'vendor.patch').write_text('patch\n')
    (repo / 'build/fresh.o').write_bytes(b'\x00fresh')
    tree = bootstrap.prepare(repo)
    listed = git(repo, 'ls-tree', '-r', '--name-only', tree).splitlines()
    assert 'vendor.patch' in listed
    assert [name for name in listed if name.startswith('build/')] == []
    assert git(repo, 'cat-file', 'blob', f'{tree}:python/server.py') == 'VALUE = 2'
    assert git(repo, 'rev-parse', 'HEAD') == head
    # The scratch index leaves the engine index alone, so an image build stages nothing.
    assert git(repo, 'diff', '--name-only', '--cached') == ''
    assert git(repo, 'diff', '--name-only') == 'python/server.py'
    (repo / 'python/server.py').write_text('VALUE = 3\n')
    again = bootstrap.prepare(repo)
    assert again != tree
    assert bootstrap.BASELINE_TREE_FILE.read_text().strip() == again
    assert git(repo, 'rev-parse', 'refs/harbor/baseline-tree') == again


def test_frozen_tree_is_the_baseline_an_agent_diff_is_measured_against(workspace):
    repo = engine(workspace, initialized=True)
    baseline = bootstrap.prepare(repo)
    assert changed_paths(repo, baseline, recompute_tree(repo, workspace / 'clean.index')) == []
    (repo / 'python/server.py').write_text('VALUE = 2\n')
    (repo / 'launch.sh').write_text('#!/bin/bash\necho launch\n')
    (repo / 'launch.sh').chmod(0o755)
    (repo / 'README.md').unlink()
    (repo / 'build/ignored-change.o').write_bytes(b'\x00')
    assert changed_paths(repo, baseline, recompute_tree(repo, workspace / 'final.index')) == [
        'README.md', 'launch.sh', 'python/server.py']


def test_prepared_directories_are_created_world_writable(workspace):
    repo = engine(workspace, initialized=True)
    existing = Path(bootstrap.PREPARED_DIRS[0])
    existing.mkdir(parents=True)
    existing.chmod(0o700)
    bootstrap.prepare(repo)
    for directory in bootstrap.PREPARED_DIRS:
        assert Path(directory).is_dir(), directory
        assert Path(directory).stat().st_mode & 0o777 == 0o777, directory


def test_task_files_are_copied_only_after_the_tree_is_frozen(workspace):
    repo = engine(workspace, initialized=True)
    baseline = workspace / 'task-environment'
    with pytest.raises(ValueError, match='contain task files'):
        bootstrap.prepare(repo, baseline)
    baseline.mkdir()
    with pytest.raises(ValueError, match='contain task files'):
        bootstrap.prepare(repo, baseline)
    (baseline / 'launch.sh').write_text('#!/bin/bash\necho task\n')
    tree = bootstrap.prepare(repo, baseline)
    assert (repo / 'launch.sh').read_text() == '#!/bin/bash\necho task\n'
    assert 'launch.sh' not in git(repo, 'ls-tree', '-r', '--name-only', tree).splitlines()
    # Injected task files land after the freeze, so the baseline stays the clean engine source.
    assert changed_paths(repo, tree, recompute_tree(repo, workspace / 'after.index')) == ['launch.sh']


def test_command_line_trusts_only_the_engine_path_and_prints_the_tree(workspace, monkeypatch, capsys):
    repo = engine(workspace, initialized=False)
    baseline = workspace / 'task-environment'
    baseline.mkdir()
    (baseline / 'launch.sh').write_text('#!/bin/bash\necho task\n')
    # Only the system-wide trust call is intercepted; the image build runs it as root, the suite cannot.
    trust = Mock(return_value=subprocess.CompletedProcess([], 0))
    real_run = subprocess.run

    def run(args, **kwargs):
        return trust(args, **kwargs) if args[:3] == ['git', 'config', '--system'] else real_run(args, **kwargs)

    monkeypatch.setattr(bootstrap.subprocess, 'run', run)
    monkeypatch.setattr(sys, 'argv', ['sandbox_bootstrap.py', str(repo), '--baseline', str(baseline)])
    bootstrap.main()
    assert capsys.readouterr().out.strip() == git(repo, 'rev-parse', 'refs/harbor/baseline-tree')
    assert (repo / 'launch.sh').is_file()
    trust.assert_called_once_with(
        ['git', 'config', '--system', '--add', 'safe.directory', str(repo)], check=True)
