"""Scan public source files and optionally export a clean tar.gz archive without Git history or runtime artifacts.

Args: optional --output tar.gz path (scan-only when omitted).
Example: python scripts/release/export_source.py --output /tmp/rsibench-infra.tar.gz
Includes only tracked regular files from the Git index and rejects symlinks, credentials, or private paths.
The scan reports every file it can read, so one unreadable archive never hides the rest of the report.
The archive is byte-reproducible: entry order, permissions, ownership, and timestamps come from the index, not the checkout.
With --output the run also prints the archive size and SHA-256, so two exports of one commit compare without another tool.
Automated scanning complements, rather than replaces, manual review of new files and binaries.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED = {'.git', '.agents', '.venv', '.env', '.modal.toml', '__pycache__',
            '.pytest_cache', 'jobs', 'logs', 'runs'}
PATTERNS = {
    'credential token': re.compile(rb'\b(?:sk-|plat_|ghp_|github_pat_|AKIA|as-|ak-)[A-Za-z0-9_-]{20,}|\bhf_[A-Za-z0-9]{30,}\b'),
    'private key': re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----'),
    'credential URL': re.compile(rb'https?://[^\s/@:]+:[^\s/@]+@'),
    'literal credential': re.compile(rb'(?i)(?:api[_-]?key|token_secret|password)\s*[\"\x27]?\s*[:=]\s*[\"\x27]([A-Za-z0-9_+./~=!-]{24,})[\"\x27]'),
    'internal endpoint': re.compile(rb'(?:hub|bytedpypi|super-relay)\.byted\.org|suwen\.chatfold\.pro'),
    'removed platform integration': re.compile(rb'harbor_envs\.byted_merlin|HARBOR_MERLIN[_]|merlin[-]cli'),
    'private workspace or storage path': re.compile(rb'/(?:opt)/(?:tiger)/|/(?:remote_rootfs)/|hdfs[:]/[/]'),
}
DOC_PATTERNS = {
    'dated experiment documentation': re.compile(rb'\b20\d{2}[-/]\d{2}[-/]\d{2}\b|(?<![A-Za-z0-9])20\d{6}(?![A-Za-z0-9])'),
    'personal home path in documentation': re.compile(rb'/home/[^/\s`]+/|/Users/[^/\s`]+/'),
}


def cause_label(exc: BaseException) -> str:
    """Return the exception name qualified by its module, so a report names why a stream would not read.

    Compressed streams fail in ways that read alike but diagnose differently: bytes that were never
    gzip, a stream truncated before its end marker, a damaged deflate block deep inside one, and a
    checksum that disagrees with the bytes it covers surface as a gzip.BadGzipFile, an EOFError, a
    bare zlib 'error', and another gzip.BadGzipFile respectively, and the inner failures only once
    reading reaches them rather than when the file is opened.
    """
    kind = type(exc)
    return kind.__name__ if kind.__module__ == 'builtins' else f'{kind.__module__}.{kind.__name__}'


def findings(name: str, data: bytes) -> list[str]:
    """Return locations and categories, never matched credential values."""
    result = []
    patterns = dict(PATTERNS)
    if name.endswith(('.md', '.rst', '.md.tmpl')):
        patterns.update(DOC_PATTERNS)
    for category, pattern in patterns.items():
        for match in pattern.finditer(data):
            line = data[:match.start()].count(b'\n') + 1
            result.append(f'{name}:{line}: {category}')
    if name.endswith(('.json.gz', '.jsonl.gz', '.txt.gz')):
        try:
            result.extend(findings(f'{name}!decompressed', gzip.decompress(data)))
        except (OSError, EOFError, zlib.error) as exc:
            result.append(f'{name}: unreadable gzip stream ({cause_label(exc)})')
    elif name.endswith(('.tar.gz', '.tgz', '.tar')):
        try:
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                for member in archive.getmembers():
                    if member.isfile():
                        if member.size > 16 * 1024 * 1024:
                            result.append(f'{name}: oversized nested archive member requires review')
                        else:
                            result.extend(findings(f'{name}!{member.name}', archive.extractfile(member).read()))
        except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:
            # Keep the findings already collected: a corrupt archive is one more problem to review,
            # not a reason to abort the release scan and hide every other blocker in the checkout.
            result.append(f'{name}: unreadable archive stream ({cause_label(exc)})')
    return result


def index_entries(root: Path = ROOT) -> list[tuple[str, int]]:
    """Return indexed (path, index mode) pairs ordered by path, refusing an unmerged index."""
    records = subprocess.check_output(['git', 'ls-files', '--stage', '-z'], cwd=root).decode().split('\0')
    entries = {}
    for record in filter(None, records):
        meta, name = record.split('\t', 1)
        mode, _, stage = meta.split()
        if stage != '0':
            raise ValueError(f'Source export refuses unmerged index entry: {name}')
        entries[name] = int(mode, 8)
    return sorted(entries.items())


def source_files(root: Path = ROOT) -> list[tuple[Path, int]]:
    """Return indexed ordinary files paired with the archive permissions their index mode implies."""
    files = []
    for name, index_mode in index_entries(root):
        path = root / name
        if index_mode == 0o120000 or path.is_symlink():
            raise ValueError(f'Source export refuses symlink: {name}')
        if not path.exists():
            continue
        if set(PurePosixPath(name).parts) & EXCLUDED or Path(name).name.startswith('.env.'):
            raise ValueError(f'Private/runtime path tracked: {name}')
        if not path.is_file():
            raise ValueError(f'Source export requires ordinary files: {name}')
        files.append((path, 0o755 if index_mode & 0o111 else 0o644))
    if not files:
        raise ValueError('No indexed source files')
    return files


def export(output: Path | None = None, *, root: Path = ROOT) -> int:
    files = source_files(root)
    problems = [item for path, _ in files for item in findings(str(path.relative_to(root)), path.read_bytes())]
    if problems:
        raise ValueError('Release scan failed:\n' + '\n'.join(problems))
    if output is not None:
        if output.exists():
            raise FileExistsError(f'Source export refuses to overwrite an existing archive: {output}')
        output.parent.mkdir(parents=True, exist_ok=True)
        # Zero the gzip timestamp and name fields and take permissions from the index, so the same
        # index exports the same bytes from any checkout, output path, umask, or clock.
        with output.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for path, mode in files:
                    entry = tarfile.TarInfo(f'rsibench-lite/{path.relative_to(root)}')
                    entry.size = path.stat().st_size
                    entry.mode = mode
                    with path.open('rb') as stream:
                        archive.addfile(entry, stream)
    return len(files)


def report(count: int, output: Path | None = None) -> str:
    """Return the scan verdict, followed by the size and SHA-256 of the archive when one was written.

    The archive is byte-reproducible, so a publisher checks a release by exporting the same commit
    twice and comparing digests. Printing the digest of the archive just written keeps that check
    inside this command instead of requiring a separate hashing tool. The file is read in blocks
    because the archive carries every tracked source file.
    """
    lines = [f'PASS: scanned {count} source files; no detected release blockers']
    if output is not None:
        digest, size = hashlib.sha256(), 0
        with output.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
                size += len(block)
        lines.append(f'archive {output}: {size} bytes, sha256 {digest.hexdigest()}')
    return '\n'.join(lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    count = export(args.output)
    print(report(count, args.output))
