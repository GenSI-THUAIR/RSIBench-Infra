"""Freeze file identities of a public Hugging Face model repository without downloading weights.

Args: repository ID, revision (branch or commit), and output JSON path; output pins the exact commit SHA.
Example: python3 scripts/prepare/freeze_hf_manifest.py inclusionAI/LLaDA2.1-mini main manifest.json
Reads LFS SHA-256 metadata for large files and verifies Git blob SHA-1 for files up to 32 MiB.
The written manifest is checked against the same rules the Modal publishers apply, so a listing
they would reject fails here instead of after the digest is pinned in a task contract.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests
from huggingface_hub import HfApi, hf_hub_url

from harbor_envs.modal.asset_verify import validate_manifest


def freeze(repository, revision):
    info = HfApi().model_info(repository, revision=revision, files_metadata=True)
    if not re.fullmatch(r'[0-9a-f]{40}', str(info.sha)):
        raise ValueError(f'Revision did not resolve to an immutable 40-digit commit: {info.sha!r}')
    files = []
    for entry in sorted(info.siblings, key=lambda item: item.rfilename):
        if type(entry.size) is not int or entry.size < 0:
            raise ValueError(f'Repository listing reports no usable file size: {entry.rfilename}')
        if entry.lfs is not None:
            digest = entry.lfs.sha256
        else:
            if entry.size > 32 * 1024 * 1024:
                raise ValueError(f'Git file too large for metadata preparation: {entry.rfilename}')
            response = requests.get(hf_hub_url(repository, entry.rfilename, revision=info.sha), timeout=90)
            response.raise_for_status()
            data = response.content
            blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            if len(data) != entry.size or blob != entry.blob_id:
                raise ValueError(f'Git blob identity mismatch: {entry.rfilename}')
            digest = hashlib.sha256(data).hexdigest()
        files.append({'path': entry.rfilename, 'bytes': entry.size, 'sha256': digest})
    if not files:
        raise ValueError('Empty model repository')
    manifest = {'repository': repository, 'revision': info.sha, 'files': files,
                'total_bytes': sum(item['bytes'] for item in files)}
    validate_manifest(manifest)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository')
    parser.add_argument('revision')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    manifest = freeze(args.repository, args.revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'revision': manifest['revision'], 'files': len(manifest['files']),
                      'manifest_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest()}))
