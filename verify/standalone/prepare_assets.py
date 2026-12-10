#!/usr/bin/env python3
"""Prepare and SHA-256 verify frozen evaluation data and public model weights.

Arguments:
  --model-manifest  Frozen model manifest JSON (required)
  --model-dir       Target model path, e.g. /mnt/rsibench/qwen3p8_27b_fp8 (required)
  --data-manifest   Frozen evaluation data manifest JSON (optional)
  --data-source     Bundled frozen data directory, e.g. /tests/data (optional)
  --data-mount      Mount destination for evaluation data, e.g. /mnt/rsibench/rsibench (optional)
  --skip-model      Skip model weight preparation

Staging evaluation data needs all three data arguments; a partial set is rejected instead of
silently leaving the data mount empty.

Environment variables:
  RSIBENCH_MODEL_CACHE_DIR  Optional persistent directory to cache verified model weights across runs
  RSIBENCH_OFFLINE          Set to 1/true to forbid network downloads and require pre-cached weights
  RSIBENCH_HF_WORKERS       Download concurrency for huggingface_hub (default: 8)
  RSIBENCH_VERIFY_WORKERS   SHA-256 verification concurrency, clamped to [1, file count] (default: 8)

The printed receipt reports how each asset was obtained: a model is "existing" (the mount already
matched the manifest), "cached" (verified weights came from RSIBENCH_MODEL_CACHE_DIR), or
"downloaded" (the pinned revision was fetched and then verified); evaluation data is "ready" (the
mount already matched) or "linked" (verified inputs were linked into the mount).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil


def sha256_file(path: Path) -> str:
    """Stream-compute the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_relative(rel: str) -> Path:
    path = Path(rel)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Manifest entry path must be safe and relative: {rel!r}")
    return path


def verify_manifest_dir(manifest: dict, directory: Path, *, label: str) -> None:
    """Verify file sizes and SHA-256 digests in a directory against a frozen manifest."""
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{label}: manifest has no files")

    def _verify_one(item: dict) -> Path:
        rel = _safe_relative(str(item["path"]))
        target = directory / rel
        if not target.is_file():
            raise FileNotFoundError(f"{label}: missing file {target}")
        expected_size = int(item["bytes"])
        actual_size = target.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"{label}: size mismatch for {rel}: expected {expected_size}, got {actual_size}"
            )
        actual_sha = sha256_file(target)
        if actual_sha != item["sha256"]:
            raise ValueError(
                f"{label}: SHA-256 mismatch for {rel}: expected {item['sha256']}, got {actual_sha}"
            )
        return rel

    workers = max(1, min(len(files), int(os.environ.get("RSIBENCH_VERIFY_WORKERS", "8"))))
    if workers == 1:
        for index, item in enumerate(files, 1):
            rel = _verify_one(item)
            if index == len(files) or index % 20 == 0:
                print(f"[{label}] verified {index}/{len(files)}: {rel}", flush=True)
        return

    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_verify_one, item) for item in files]
        for future in as_completed(futures):
            rel = future.result()
            completed += 1
            if completed == len(files) or completed % 20 == 0:
                print(f"[{label}] verified {completed}/{len(files)}: {rel}", flush=True)


def _dir_matches_manifest(manifest: dict, directory: Path) -> bool:
    """Check whether a readiness marker and file sizes already match the manifest."""
    marker = directory / ".rsibench-ready.json"
    expected_sha = manifest.get("_manifest_sha256")
    if marker.is_file() and expected_sha:
        try:
            info = json.loads(marker.read_text())
            if info.get("verified") is True and info.get("manifest_sha256") == expected_sha:
                for item in manifest["files"]:
                    target = directory / _safe_relative(str(item["path"]))
                    if not target.is_file() or target.stat().st_size != int(item["bytes"]):
                        return False
                return True
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            return False
    return False


def prepare_data(manifest_path: Path, source_dir: Path, mount_dir: Path) -> dict:
    """Verify bundled frozen evaluation data and link it to the expected mount path."""
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    manifest["_manifest_sha256"] = manifest_sha

    if _dir_matches_manifest(manifest, mount_dir):
        verify_manifest_dir(manifest, mount_dir, label="data")
        return {"status": "ready", "mount": str(mount_dir), "manifest_sha256": manifest_sha}

    verify_manifest_dir(manifest, source_dir, label="data-source")
    mount_dir.mkdir(parents=True, exist_ok=True)
    for item in manifest["files"]:
        rel = _safe_relative(str(item["path"]))
        src = (source_dir / rel).resolve(strict=True)
        dst = mount_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            if dst.resolve() == src:
                continue
            dst.unlink()
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    (mount_dir / ".rsibench-ready.json").write_text(
        json.dumps({"verified": True, "manifest_sha256": manifest_sha}, sort_keys=True) + "\n"
    )
    print(f"[data] linked {len(manifest['files'])} verified files into {mount_dir}", flush=True)
    return {"status": "linked", "mount": str(mount_dir), "manifest_sha256": manifest_sha}


def prepare_model(manifest_path: Path, target_dir: Path) -> dict:
    """Download or reuse cached weights for a pinned Hugging Face revision and verify SHA-256."""
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    manifest_sha = hashlib.sha256(raw).hexdigest()
    manifest["_manifest_sha256"] = manifest_sha
    repo_id = str(manifest["repository"])
    revision = str(manifest["revision"])
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"Model revision must be a 40-char commit SHA: {revision!r}")

    if target_dir.is_dir():
        try:
            verify_manifest_dir(manifest, target_dir, label="model-existing")
            print(f"[model] reusing verified existing weights at {target_dir}", flush=True)
            return {
                "status": "existing",
                "repository": repo_id,
                "revision": revision,
                "path": str(target_dir),
                "manifest_sha256": manifest_sha,
            }
        except (FileNotFoundError, ValueError):
            pass

    cache_root = os.environ.get("RSIBENCH_MODEL_CACHE_DIR", "").strip()
    if cache_root:
        cache_dir = Path(cache_root) / f"{repo_id.replace('/', '--')}--{revision[:12]}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        download_dir = cache_dir
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        download_dir = target_dir

    if not _dir_matches_manifest(manifest, download_dir):
        offline = os.environ.get("RSIBENCH_OFFLINE", "0").strip().lower() in {"1", "true", "yes"}
        if offline:
            raise RuntimeError(
                f"RSIBENCH_OFFLINE is enabled but verified weights for {repo_id}@{revision} "
                f"were not found at {target_dir} or {download_dir}"
            )
        from huggingface_hub import snapshot_download

        old_offline = os.environ.pop("HF_HUB_OFFLINE", None)
        old_tf_offline = os.environ.pop("TRANSFORMERS_OFFLINE", None)
        try:
            print(
                f"[model] downloading {repo_id}@{revision} ({len(manifest['files'])} files, "
                f"{manifest['total_bytes'] / 1e9:.2f} GB) -> {download_dir}",
                flush=True,
            )
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=str(download_dir),
                allow_patterns=[str(item["path"]) for item in manifest["files"]],
                max_workers=int(os.environ.get("RSIBENCH_HF_WORKERS", "8")),
            )
        finally:
            if old_offline is not None:
                os.environ["HF_HUB_OFFLINE"] = old_offline
            if old_tf_offline is not None:
                os.environ["TRANSFORMERS_OFFLINE"] = old_tf_offline
        status = "downloaded"
        verify_manifest_dir(manifest, download_dir, label="model")
        (download_dir / ".rsibench-ready.json").write_text(
            json.dumps(
                {
                    "verified": True,
                    "repository": repo_id,
                    "revision": revision,
                    "manifest_sha256": manifest_sha,
                    "file_count": len(manifest["files"]),
                    "total_bytes": manifest["total_bytes"],
                },
                sort_keys=True,
            )
            + "\n"
        )
    else:
        # Nothing was fetched: the cache already held weights matching the frozen manifest.
        status = "cached"
        verify_manifest_dir(manifest, download_dir, label="model-cache")

    if download_dir.resolve() != target_dir.resolve():
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        if target_dir.is_symlink() or target_dir.is_file():
            target_dir.unlink()
        elif target_dir.is_dir():
            shutil.rmtree(target_dir)
        os.symlink(download_dir.resolve(), target_dir)

    return {
        "status": status,
        "repository": repo_id,
        "revision": revision,
        "path": str(target_dir),
        "manifest_sha256": manifest_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--data-source", type=Path)
    parser.add_argument("--data-mount", type=Path)
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    data_arguments = {
        "--data-manifest": args.data_manifest,
        "--data-source": args.data_source,
        "--data-mount": args.data_mount,
    }
    given = [name for name, value in data_arguments.items() if value is not None]
    if given and len(given) != len(data_arguments):
        # A typo in one flag used to skip data staging silently and fail much later, inside the
        # evaluation, with a missing-input error that points nowhere near the command line.
        missing = ", ".join(name for name, value in data_arguments.items() if value is None)
        parser.error(
            "staging evaluation data needs --data-manifest, --data-source, and --data-mount; "
            f"missing: {missing}"
        )

    receipt: dict[str, object] = {}
    if given:
        receipt["data"] = prepare_data(args.data_manifest, args.data_source, args.data_mount)
    if not args.skip_model:
        receipt["model"] = prepare_model(args.model_manifest, args.model_dir)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
