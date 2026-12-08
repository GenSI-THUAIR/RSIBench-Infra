"""Validate an agent-submitted OCI filesystem layer and emit patch-metadata.json.

Embedded into each task's [[verifier.collect]] hook by schemas/build.py and executed as root
at the end of the agent phase using standard-library Python only.

Args:
  argv[1] engine_repo         Engine git repository path
  argv[2] output_dir          Submission directory (/logs/submission)
  argv[3] baseline_tree_file  Clean baseline git tree recorded before agent start
  argv[4] layer_artifact      Expected OCI layer filename (submit_oci.tar.gz)
"""
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

MAX_LAYER_BYTES = 100 * 1024 * 1024
MAX_UNPACKED_BYTES = 1024 * 1024 * 1024

repo = Path(sys.argv[1])
output = Path(sys.argv[2])
baseline_tree_file = Path(sys.argv[3])
layer_artifact = sys.argv[4]
layer_path = output / layer_artifact
if not (repo / ".git").is_dir():
    raise RuntimeError(f"Engine git repository not found: {repo}")
if not baseline_tree_file.is_file():
    raise RuntimeError(f"Missing pre-agent baseline tree snapshot: {baseline_tree_file}")
if not layer_path.is_file():
    raise RuntimeError(f"Agent did not submit OCI layer: {layer_path}")

size = layer_path.stat().st_size
if size > MAX_LAYER_BYTES:
    raise RuntimeError(f"Compressed OCI layer size {size} exceeds limit {MAX_LAYER_BYTES}")
blob = hashlib.sha256(layer_path.read_bytes()).hexdigest()
diff = hashlib.sha256()
unpacked = 0
with gzip.open(layer_path, "rb") as stream:
    while True:
        chunk = stream.read(1 << 20)
        if not chunk:
            break
        diff.update(chunk)
        unpacked += len(chunk)
        if unpacked > MAX_UNPACKED_BYTES:
            raise RuntimeError(f"Uncompressed OCI layer size exceeds limit {MAX_UNPACKED_BYTES}")
launch_member = str(Path(*repo.parts[1:]) / "launch.sh")
with tarfile.open(layer_path, "r:gz") as tar:
    names = [name.removeprefix("./") for name in tar.getnames()]
if launch_member not in names:
    raise RuntimeError(f"OCI layer is missing required launch script entry: {launch_member}")

base_commit = subprocess.check_output(
    ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
).strip()
baseline_tree = baseline_tree_file.read_text().strip()
subprocess.run(
    ["git", "-C", str(repo), "cat-file", "-e", f"{baseline_tree}^{{tree}}"], check=True
)
final_index = Path("/tmp/.harbor-git-final.index")
final_index.unlink(missing_ok=True)
env = {**os.environ, "GIT_INDEX_FILE": str(final_index)}
try:
    subprocess.run(["git", "-C", str(repo), "read-tree", "HEAD"], env=env, check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A", "--", "."], env=env, check=True)
    final_tree = subprocess.check_output(
        ["git", "-C", str(repo), "write-tree"], env=env, text=True
    ).strip()
finally:
    final_index.unlink(missing_ok=True)
changed = subprocess.check_output(
    ["git", "-C", str(repo), "diff", "--name-only", "-z", baseline_tree, final_tree, "--"]
).decode(errors="surrogateescape").rstrip("\0").split("\0")

metadata = {
    "layer_artifact": layer_artifact,
    "layer_sha256": f"sha256:{blob}",
    "diff_id": f"sha256:{diff.hexdigest()}",
    "layer_size_bytes": size,
    "layer_unpacked_bytes": unpacked,
    "layer_entries": len(names),
    "base_commit": base_commit,
    "baseline_tree": baseline_tree,
    "final_tree": final_tree,
    "changed_files": [name for name in changed if name],
    "launch_script": "launch.sh",
}
(output / "patch-metadata.json").write_text(
    json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
)
print(json.dumps(metadata, ensure_ascii=False))
