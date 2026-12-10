"""Targeted checks of verify/delivery/collect_oci_layer.py, the agent submission collect hook.

Arguments: none. Every case builds a temporary Git repository plus a hand-written layer and runs
the collector as a subprocess under the current user, so neither sudo nor a platform job is
involved; tests/test_solve_oci_packing.py covers the root-owned oracle round trip instead.

Why this exists: the collector is the gate between an agent submission and scoring. schemas/build.py
embeds it verbatim into the collect hook of every task and build_standalone_bundle.py ships it as
`/tests/collect_oci_layer.py`, so both its refusals (absent layer, compressed-size limit,
decompression limit, missing launch script, unknown baseline tree) and the metadata it records
(`layer_sha256`, `diff_id`, `layer_size_bytes`, `final_tree`) are what a later audit or
exit-tolerance reconciliation compares against.

Example:
  python3 -m pytest tests/test_collect_oci_layer.py -q
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

COLLECTOR = Path(__file__).resolve().parents[1] / "verify/delivery/collect_oci_layer.py"
ARTIFACT = "submit_oci.tar.gz"
# The collector keeps its scratch index at a fixed path so a crashed run cannot leave a stale index
# behind in the submission directory.
FINAL_INDEX = Path("/tmp/.harbor-git-final.index")
MAX_LAYER_BYTES = 100 * 1024 * 1024
MAX_UNPACKED_BYTES = 1024 * 1024 * 1024


def git(repo: Path, *args: str, env: dict[str, str] | None = None) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True, env=env).strip()


def tree_of_worktree(repo: Path, index: Path) -> str:
    """Record the whole work tree in a scratch index and return its tree object."""
    env = {**os.environ, "GIT_INDEX_FILE": str(index)}
    git(repo, "read-tree", "HEAD", env=env)
    git(repo, "add", "-A", "--", ".", env=env)
    return git(repo, "write-tree", env=env)


def make_engine_repo(root: Path) -> tuple[Path, Path]:
    """Create a committed engine repository and the clean baseline tree snapshot."""
    repo = root / "sgl-workspace/sglang"
    (repo / "python").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "verifier@example.com")
    git(repo, "config", "user.name", "verifier")
    (repo / "python/server.py").write_text("VALUE = 1\n")
    (repo / "README.md").write_text("readme\n")
    (repo / "keep.txt").write_text("keep\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "baseline")
    tree_file = root / "baseline-tree"
    tree_file.write_text(tree_of_worktree(repo, root / "baseline.index") + "\n")
    return repo, tree_file


def apply_agent_changes(repo: Path) -> set[str]:
    """Edit, add, and delete engine sources the way a submission does; return the changed paths."""
    (repo / "python/server.py").write_text("VALUE = 2\n")
    (repo / "launch.sh").write_text("#!/bin/bash\nexec python -m serve\n")
    (repo / "launch.sh").chmod(0o755)
    (repo / "kernels").mkdir()
    (repo / "kernels/fast.so").write_bytes(b"\x7fELF\x00")
    (repo / "README.md").unlink()
    return {"python/server.py", "launch.sh", "kernels/fast.so", "README.md"}


def member(repo: Path, relative: str) -> str:
    """Name a layer entry the way the delivery protocol does: a path relative to the root."""
    return str(repo.relative_to("/") / relative)


def build_layer(path: Path, names: list[str], *, prefix: str = "") -> Path:
    """Write a gzipped layer whose entries carry the given names and a small payload each."""
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            payload = f"content of {name}".encode()
            entry = tarfile.TarInfo(prefix + name)
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))
    return path


def submission(root: Path, repo: Path, *, prefix: str = "", extra: list[str] | None = None) -> Path:
    """Build a submission directory holding a layer that satisfies the delivery protocol."""
    output = root / "submission"
    output.mkdir(exist_ok=True)
    names = [member(repo, name) for name in ["launch.sh", "python/server.py", "kernels/fast.so"]]
    build_layer(output / ARTIFACT, names + (extra or []), prefix=prefix)
    return output


def collect(repo: Path, output: Path, tree_file: Path, artifact: str = ARTIFACT):
    return subprocess.run(
        [sys.executable, str(COLLECTOR), str(repo), str(output), str(tree_file), artifact],
        capture_output=True, text=True, check=False,
    )


def gzip_zeros(size: int) -> bytes:
    """Compress `size` bytes of zeros into one gzip member."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=1, mtime=0) as stream:
        for _ in range(size >> 20):
            stream.write(b"\0" * (1 << 20))
    return buffer.getvalue()


@pytest.fixture
def scratch_index():
    """Keep the collector's fixed scratch index out of the way of the assertions."""
    for _ in range(2):
        try:
            FINAL_INDEX.unlink(missing_ok=True)
        except OSError as error:  # a leftover from a root-owned run is not ours to delete
            pytest.skip(f"the collector scratch index is not removable here: {error}")
        yield FINAL_INDEX
        return


def test_metadata_describes_the_submitted_layer_and_the_tree_change(tmp_path, scratch_index):
    repo, tree_file = make_engine_repo(tmp_path)
    baseline_tree = tree_file.read_text().strip()
    expected_changes = apply_agent_changes(repo)
    output = submission(tmp_path, repo)
    layer = output / ARTIFACT
    raw = layer.read_bytes()

    result = collect(repo, output, tree_file)
    assert result.returncode == 0, result.stderr

    metadata = json.loads((output / "patch-metadata.json").read_text())
    assert json.loads(result.stdout) == metadata, "the hook prints the metadata it recorded"
    assert metadata["layer_artifact"] == ARTIFACT
    assert metadata["layer_sha256"] == f"sha256:{hashlib.sha256(raw).hexdigest()}"
    assert metadata["diff_id"] == f"sha256:{hashlib.sha256(gzip.decompress(raw)).hexdigest()}"
    assert metadata["layer_size_bytes"] == len(raw)
    assert metadata["layer_unpacked_bytes"] == len(gzip.decompress(raw))
    assert metadata["layer_entries"] == 3
    assert metadata["launch_script"] == "launch.sh"
    assert metadata["base_commit"] == git(repo, "rev-parse", "HEAD")
    assert metadata["baseline_tree"] == baseline_tree
    assert set(metadata["changed_files"]) == expected_changes
    # The recorded end state is the agent work tree, recomputed here without the collector.
    assert metadata["final_tree"] == tree_of_worktree(repo, tmp_path / "check.index")
    assert metadata["final_tree"] != baseline_tree
    assert not FINAL_INDEX.exists(), "the scratch index is removed even on success"


def test_unchanged_repository_reports_no_changed_files(tmp_path, scratch_index):
    """A layer can be delivered without a tree change; the metadata must say so rather than guess."""
    repo, tree_file = make_engine_repo(tmp_path)
    (repo / "launch.sh").write_text("#!/bin/bash\nexec python -m serve\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "launch script")
    tree_file.write_text(tree_of_worktree(repo, tmp_path / "second.index") + "\n")
    output = submission(tmp_path, repo)

    result = collect(repo, output, tree_file)
    assert result.returncode == 0, result.stderr
    metadata = json.loads((output / "patch-metadata.json").read_text())
    assert metadata["changed_files"] == []
    assert metadata["final_tree"] == metadata["baseline_tree"]


def test_entry_names_may_carry_the_leading_dot_slash(tmp_path, scratch_index):
    """A `./`-prefixed archive, as produced by tar itself, satisfies the launch script requirement."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = submission(tmp_path, repo, prefix="./")

    result = collect(repo, output, tree_file)
    assert result.returncode == 0, result.stderr
    assert json.loads((output / "patch-metadata.json").read_text())["layer_entries"] == 3


def test_layer_without_the_launch_script_is_rejected(tmp_path, scratch_index):
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = tmp_path / "submission"
    output.mkdir()
    build_layer(output / ARTIFACT, [member(repo, "python/server.py")])

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert "missing required launch script entry" in result.stderr
    assert member(repo, "launch.sh") in result.stderr
    assert not (output / "patch-metadata.json").exists()


def test_launch_script_of_another_repository_does_not_satisfy_the_requirement(tmp_path, scratch_index):
    """The entry has to sit at the engine repository path, not anywhere in the layer."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = tmp_path / "submission"
    output.mkdir()
    build_layer(output / ARTIFACT, ["launch.sh", member(repo, "python/server.py")])

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert "missing required launch script entry" in result.stderr


def test_absent_layer_is_rejected(tmp_path, scratch_index):
    repo, tree_file = make_engine_repo(tmp_path)
    output = tmp_path / "submission"
    output.mkdir()

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert "Agent did not submit OCI layer" in result.stderr


def test_layer_under_another_artifact_name_is_not_accepted(tmp_path, scratch_index):
    """The task contract names the artifact; a differently named archive counts as no submission."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = submission(tmp_path, repo)
    (output / ARTIFACT).rename(output / "layer.tar.gz")

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert "Agent did not submit OCI layer" in result.stderr


def test_missing_engine_repository_is_rejected(tmp_path, scratch_index):
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = submission(tmp_path, repo)
    plain = tmp_path / "not-a-repo"
    plain.mkdir()

    result = collect(plain, output, tree_file)
    assert result.returncode != 0
    assert "Engine git repository not found" in result.stderr


def test_missing_baseline_tree_snapshot_is_rejected(tmp_path, scratch_index):
    """Without the pre-agent snapshot there is nothing to diff against, so no metadata is written."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = submission(tmp_path, repo)
    tree_file.unlink()

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert "Missing pre-agent baseline tree snapshot" in result.stderr
    assert not (output / "patch-metadata.json").exists()


def test_unknown_baseline_tree_object_is_rejected(tmp_path, scratch_index):
    """A snapshot naming an object this repository does not hold fails instead of diffing nothing."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = submission(tmp_path, repo)
    tree_file.write_text("0" * 40 + "\n")

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert "cat-file" in result.stderr
    assert not (output / "patch-metadata.json").exists()


def test_oversize_compressed_layer_is_rejected(tmp_path, scratch_index):
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = tmp_path / "submission"
    output.mkdir()
    with (output / ARTIFACT).open("wb") as stream:  # sparse, so the case costs no disk space
        stream.truncate(MAX_LAYER_BYTES + 1)

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert f"size {MAX_LAYER_BYTES + 1} exceeds limit {MAX_LAYER_BYTES}" in result.stderr


def test_decompression_bomb_is_rejected(tmp_path, scratch_index):
    """A small archive that unpacks past the limit is refused while it is being read."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = tmp_path / "submission"
    output.mkdir()
    layer = output / ARTIFACT
    member_bytes = gzip_zeros(64 * 1024 * 1024)
    layer.write_bytes(member_bytes * 17)  # 1088 MiB of zeros across concatenated gzip members
    assert layer.stat().st_size < MAX_LAYER_BYTES, "the compressed-size guard must not fire instead"

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert f"Uncompressed OCI layer size exceeds limit {MAX_UNPACKED_BYTES}" in result.stderr
    assert not (output / "patch-metadata.json").exists()


def test_payload_that_is_not_a_tar_archive_fails_closed(tmp_path, scratch_index):
    """A gzip stream that holds no archive is a refusal, not an empty entry list."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = tmp_path / "submission"
    output.mkdir()
    (output / ARTIFACT).write_bytes(gzip.compress(b"not a tar archive\n"))

    result = collect(repo, output, tree_file)
    assert result.returncode != 0
    assert "ReadError" in result.stderr
    assert not (output / "patch-metadata.json").exists()


def test_stale_scratch_index_does_not_corrupt_the_recorded_trees(tmp_path, scratch_index):
    """A leftover index from a crashed run is discarded, so the end state is still the work tree."""
    FINAL_INDEX.write_bytes(b"not a git index")
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = submission(tmp_path, repo)

    result = collect(repo, output, tree_file)
    assert result.returncode == 0, result.stderr
    metadata = json.loads((output / "patch-metadata.json").read_text())
    assert metadata["final_tree"] == tree_of_worktree(repo, tmp_path / "check.index")
    assert not FINAL_INDEX.exists()


def test_collector_leaves_the_engine_repository_history_untouched(tmp_path, scratch_index):
    """Collecting must not commit, stage, or stash the agent changes it measures."""
    repo, tree_file = make_engine_repo(tmp_path)
    apply_agent_changes(repo)
    output = submission(tmp_path, repo)
    head = git(repo, "rev-parse", "HEAD")
    status = git(repo, "status", "--porcelain")

    result = collect(repo, output, tree_file)
    assert result.returncode == 0, result.stderr
    assert git(repo, "rev-parse", "HEAD") == head
    assert git(repo, "status", "--porcelain") == status
