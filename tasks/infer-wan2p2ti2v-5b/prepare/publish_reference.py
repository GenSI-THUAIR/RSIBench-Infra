#!/usr/bin/env python3
"""Verify the raw reference run and every video hash, then publish one read-only reference directory atomically.

The warmup clip is never published.

Arguments: the finished local reference directory and the destination directory on the shared data mount.
Example: python publish_reference.py /path/to/reference /mnt/rsibench/wan22-artifacts/h20-reference
"""
import json
import os
import shutil
import sys
from pathlib import Path

from video_eval import _sha256

source, target = map(Path, sys.argv[1:])
manifest_path = source / "reference-manifest.json"
manifest = json.loads(manifest_path.read_text())
measurement = json.loads((source / "measurement.json").read_text())
if len(manifest["cases"]) != 4 or not all(case["contract"]["passed"] for case in measurement["cases"]):
    raise ValueError("the reference did not pass the media contract on all four cases")
if target.exists():
    raise FileExistsError("refusing to overwrite an already published reference")
staging = target.with_name(target.name + ".publishing")
staging.mkdir(parents=True, exist_ok=False)
for case in manifest["cases"]:
    relative = Path(case["reference"])
    if relative.name != str(relative):
        raise ValueError("a reference entry must be the frozen bare file name")
    path = source / relative
    if _sha256(path) != case["sha256"]:
        raise ValueError("local reference hash mismatch")
    destination = staging / relative
    shutil.copyfile(path, destination)
    if _sha256(destination) != case["sha256"]:
        raise ValueError("published reference hash mismatch")
    destination.chmod(0o444)
shutil.copyfile(manifest_path, staging / manifest_path.name)
(staging / manifest_path.name).chmod(0o444)
staging.chmod(0o555)
os.replace(staging, target)
print(json.dumps({"reference_manifest_sha256": _sha256(target / manifest_path.name),
                  "measurement_sha256": _sha256(source / "measurement.json"),
                  "target": str(target), "cases": manifest["cases"]}), flush=True)
