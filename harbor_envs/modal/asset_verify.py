"""Stream-verify model or dataset assets against a frozen manifest without loading weights or requesting GPUs.

Args: manifest JSON path and asset root directory. Example: python3 asset_verify.py manifest.json /model
Standard library only; verifies regular files within the root against exact byte sizes and SHA-256 digests.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def validate_manifest(manifest):
    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise ValueError("Asset manifest must contain a nonempty files list")
    paths = set()
    for item in files:
        relative = PurePosixPath(item["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) != item["path"] or not relative.parts:
            raise ValueError(f"Invalid asset path: {item['path']!r}")
        if item["path"] in paths:
            raise ValueError(f"Duplicate asset: {item['path']}")
        paths.add(item["path"])
        if type(item["bytes"]) is not int or item["bytes"] < 0:
            raise ValueError("Asset byte counts must be nonnegative integers")
        if not isinstance(item["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise ValueError("Asset SHA-256 must contain 64 lowercase hex digits")
    if sum(item["bytes"] for item in files) != manifest["total_bytes"]:
        raise ValueError("Asset total_bytes does not match the file list")


def validate_ready_marker(raw, manifest_sha256):
    """Parse a published readiness marker and confirm it attests one manifest digest.

    The marker is the only record a later run reads to decide that a volume already holds verified
    assets, so an unreadable or truncated marker is refused by name here instead of surfacing as a
    decoding failure, and a marker that is not a JSON object cannot reach the field lookups.
    """
    try:
        marker = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Volume readiness marker is not valid JSON") from exc
    if not isinstance(marker, dict):
        raise ValueError(f"Volume readiness marker must be a JSON object, got {type(marker).__name__}")
    if marker.get("verified") is not True or marker.get("manifest_sha256") != manifest_sha256:
        raise ValueError("Volume readiness marker attests a different or unverified manifest")
    return marker


def verify_assets(manifest, root: Path, progress=None):
    validate_manifest(manifest)
    root = root.resolve(strict=True)
    for index, item in enumerate(manifest["files"], 1):
        path = root / item["path"]
        if path.is_symlink() or not path.is_file() or not path.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"Asset is not a regular file inside root: {item['path']}")
        if path.stat().st_size != item["bytes"]:
            raise ValueError(f"Asset size mismatch: {item['path']}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(4 * 1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError(f"Asset SHA-256 mismatch: {item['path']}")
        if progress:
            progress(index, item["path"])
    return {"verified": True, "file_count": len(manifest["files"]), "total_bytes": manifest["total_bytes"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    print(json.dumps(verify_assets(manifest, args.root)))


if __name__ == "__main__":
    main()
