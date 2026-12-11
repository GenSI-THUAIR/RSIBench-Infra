"""Freeze the clean engine git baseline tree inside a container before injecting task files.

Args: absolute path to the engine repository; optional --baseline directory to copy afterward.
Example: python3 sandbox_bootstrap.py /workspace/engine --baseline /tmp/task-environment
Standard library only; Agent and Verifier must run this identical step on the same base image.
The frozen tree is published at HARBOR_BASELINE_TREE_FILE when set, the override the solution
scripts and the collect hook already accept, and at /tmp/.harbor-git-baseline-tree otherwise.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

BASELINE_TREE_ENV = "HARBOR_BASELINE_TREE_FILE"
BASELINE_TREE_FILE = Path("/tmp/.harbor-git-baseline-tree")
PREPARED_DIRS = ("/logs/submission", "/logs/verifier", "/workspace/deploy")


def baseline_tree_path() -> Path:
    """Resolve the published tree path, treating an empty override as unset like the shell readers do."""
    override = os.environ.get(BASELINE_TREE_ENV)
    return Path(override) if override else BASELINE_TREE_FILE


def prepare(repo: Path, baseline: Path | None = None, *, trust_repository: bool = False) -> str:
    if not repo.is_absolute() or not repo.is_dir():
        raise ValueError("Engine repository must be an existing absolute directory")
    if trust_repository:
        # Upstream image source trees may be owned by a build user; trust only this engine path.
        subprocess.run(["git", "config", "--system", "--add", "safe.directory", str(repo)], check=True)
    env = {**os.environ, "GIT_AUTHOR_DATE": "2000-01-01T00:00:00 +0000",
           "GIT_COMMITTER_DATE": "2000-01-01T00:00:00 +0000"}

    def git(*args, git_env=env):
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={repo}", "-C", str(repo), *args],
            env=git_env, text=True,
        ).strip()

    if not (repo / ".git").exists():
        git("init", "-q", "-b", "main")
        git("config", "user.name", "harbor")
        git("config", "user.email", "harbor@example.invalid")
        git("add", "-A", "--", ".")
        git("commit", "--allow-empty", "-qm", "image baseline")
    with tempfile.TemporaryDirectory(prefix="rsibench-index-") as temp:
        index_env = {**env, "GIT_INDEX_FILE": str(Path(temp) / "index")}
        git("read-tree", "HEAD", git_env=index_env)
        git("add", "-A", "--", ".", git_env=index_env)
        tree = git("write-tree", git_env=index_env)
    git("update-ref", "refs/harbor/baseline-tree", tree)
    git("config", "gc.auto", "0")
    baseline_tree_path().write_text(tree + "\n")
    for directory in PREPARED_DIRS:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        path.chmod(0o777)
    if baseline is not None:
        if not baseline.is_dir() or not any(baseline.iterdir()):
            raise ValueError("Baseline directory must exist and contain task files")
        shutil.copytree(baseline, repo, dirs_exist_ok=True)
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    print(prepare(args.repo, args.baseline, trust_repository=True))


if __name__ == "__main__":
    main()
