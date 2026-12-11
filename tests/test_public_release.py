"""Real local verification of the public source scan, the history-free export, and the complete Modal task statement."""
import io
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import zlib

import pytest
import yaml

from schemas.run_config import prepare_run
from schemas.build import load_yaml
from scripts.release.export_source import export, findings

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_lite_protocol_and_asset_identities():
    records = json.loads((ROOT / 'assets/lite-protocol-sha256.json').read_text())
    lite_cfg = yaml.safe_load((ROOT / 'configs/harbor-modal.yaml').read_text())
    lite_tasks = {Path(item['path']).name for item in lite_cfg['tasks']}
    assert set(records) == lite_tasks
    assert lite_tasks.issubset({p.parent.name for p in (ROOT / 'tasks').glob('*/task.yaml')})
    for name, record in records.items():
        source = ROOT / 'tasks' / name
        scoring = load_yaml(source / 'task.yaml')['verifier']['scoring']
        encoded = json.dumps(scoring, sort_keys=True, separators=(',', ':')).encode()
        assert hashlib.sha256(encoded).hexdigest() == record['scoring_sha256']
        for filename, digest in record['files'].items():
            assert hashlib.sha256((source / filename).read_bytes()).hexdigest() == digest


def test_scanner_checks_nested_archives_without_echoing_secret():
    secret = b'sk-' + b'0123456789abcdefghijklmnopqrstuvwxyz'
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w:gz') as archive:
        entry = tarfile.TarInfo('config.txt')
        entry.size = len(secret)
        archive.addfile(entry, io.BytesIO(secret))
    result = findings('fixture.tar.gz', stream.getvalue())
    assert result == ['fixture.tar.gz!config.txt:1: credential token']
    assert secret.decode() not in str(result)
    assert findings('source.py', b'from package.hf_transformers_monkey_patch import apply') == []
    assert findings('fixture.json.gz', gzip.compress(secret)) == ['fixture.json.gz!decompressed:1: credential token']


def test_scanner_reports_an_unreadable_nested_archive_beside_its_other_findings():
    secret = b'sk-' + b'0123456789abcdefghijklmnopqrstuvwxyz'
    plain, compressed = io.BytesIO(), io.BytesIO()
    for stream, mode in ((plain, 'w'), (compressed, 'w:gz')):
        with tarfile.open(fileobj=stream, mode=mode) as archive:
            entry = tarfile.TarInfo('config.txt')
            entry.size = len(secret)
            archive.addfile(entry, io.BytesIO(secret))
    # A damaged header hides the member listing, but the readable bytes of the same file are still scanned.
    damaged = b'X' * 511 + b'\n' + plain.getvalue()[512:]
    assert findings('corrupt.tar', damaged) == [
        'corrupt.tar:2: credential token',
        'corrupt.tar: unreadable archive stream (tarfile.ReadError)',
    ]
    whole = compressed.getvalue()
    assert findings('truncated.tar.gz', whole[:len(whole) // 2]) == [
        'truncated.tar.gz: unreadable archive stream (EOFError)']
    assert findings('empty.tgz', b'') == ['empty.tgz: unreadable archive stream (tarfile.ReadError)']
    assert findings('fixture.tar.gz', whole) == ['fixture.tar.gz!config.txt:1: credential token']


def test_scanner_reports_a_compressed_stream_that_breaks_after_it_opens():
    # A gzip header (deflate, no flags, zero timestamp, unknown OS) followed by a block whose type is
    # the reserved value 3: the bad block is reported by zlib itself, which raises neither OSError nor
    # tarfile.TarError, and only when reading reaches it rather than when the archive is opened.
    header, bad_block, trailer = b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff', b'\x07', bytes(8)
    assert findings('broken.json.gz', header + bad_block + trailer) == ['broken.json.gz: invalid gzip stream']
    body = b'public filler\n' * 2048
    entry = tarfile.TarInfo('notes.txt')
    entry.size = len(body)
    # One readable member and no end-of-archive blocks, so the member listing runs past the flushed
    # bytes into the bad block instead of stopping at a terminator.
    compressor = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    readable = entry.tobuf() + body + bytes(-len(body) % 512)
    deflated = compressor.compress(readable) + compressor.flush(zlib.Z_SYNC_FLUSH)
    assert findings('broken.tar.gz', header + deflated + bad_block + trailer) == [
        'broken.tar.gz: unreadable archive stream (zlib.error)']


def test_public_docs_reject_private_paths_and_dated_narratives():
    assert findings('README.md', b'Result: 642.288852 tokens/s.') == []
    assert findings('README.md', b'Updated 20' + b'26-11-16')
    assert findings('README.md', b'See evidence/sol-20' + b'261116/results.json')
    assert findings('README.md', b'/home/' + b'researcher/results.json')
    assert findings('receipt.json', b'/opt/' + b'tiger/private/result.json')
    # Protocol timestamp fixtures and public container paths remain valid code.
    assert findings('test_clock.py', b'timestamp = "20' + b'26-11-16"') == []
    assert findings('README.md', b'Submit /logs/submission/submit_oci.tar.gz') == []


def test_export_uses_index_without_git_history_or_untracked_credentials(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    (repo / 'README.md').write_text('public\n')
    (repo / '.env').write_text('private local authentication\n')
    subprocess.run(['git', 'add', 'README.md'], cwd=repo, check=True)
    output = tmp_path / 'release.tar.gz'
    assert export(output, root=repo) == 1
    with tarfile.open(output) as archive:
        assert archive.getnames() == ['rsibench-lite/README.md']
        assert archive.extractfile(archive.getmembers()[0]).read() == b'public\n'
    subprocess.run(['git', 'add', '.env'], cwd=repo, check=True)
    with pytest.raises(ValueError, match='Private/runtime path'):
        export(root=repo)


def test_export_archive_is_reproducible_from_the_index(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    (repo / 'README.md').write_text('public\n')
    (repo / 'run.sh').write_text('echo public\n')
    subprocess.run(['git', 'add', 'README.md', 'run.sh'], cwd=repo, check=True)
    subprocess.run(['git', 'update-index', '--chmod=+x', 'run.sh'], cwd=repo, check=True)
    first, second = tmp_path / 'first.tar.gz', tmp_path / 'second.tar.gz'
    assert export(first, root=repo) == 2
    (repo / 'README.md').chmod(0o600)
    (repo / 'run.sh').chmod(0o700)
    assert export(second, root=repo) == 2
    assert first.read_bytes() == second.read_bytes()
    header = first.read_bytes()[:8]
    assert header[3] == 0, 'the gzip header must not record the output file name'
    assert header[4:8] == b'\0\0\0\0', 'the gzip header must not record the export time'
    with tarfile.open(first) as archive:
        members = archive.getmembers()
        assert [member.name for member in members] == ['rsibench-lite/README.md', 'rsibench-lite/run.sh']
        assert [oct(member.mode) for member in members] == ['0o644', '0o755']
        for member in members:
            assert (member.mtime, member.uid, member.gid, member.uname, member.gname) == (0, 0, 0, '', '')


def test_export_refuses_an_unmerged_index(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    (repo / 'README.md').write_text('public\n')
    subprocess.run(['git', 'add', 'README.md'], cwd=repo, check=True)
    blob = subprocess.run(['git', 'hash-object', '-w', '--stdin'], cwd=repo, input=b'conflicted\n',
                          stdout=subprocess.PIPE, check=True).stdout.decode().strip()
    subprocess.run(['git', 'update-index', '--force-remove', 'README.md'], cwd=repo, check=True)
    subprocess.run(['git', 'update-index', '--index-info'], cwd=repo, check=True,
                   input=f'100644 {blob} 2\tREADME.md\n100644 {blob} 3\tREADME.md\n'.encode())
    with pytest.raises(ValueError, match='refuses unmerged index entry: README.md'):
        export(root=repo)


def test_modal_compilation_keeps_full_task_protocol(tmp_path):
    config = yaml.safe_load((ROOT / 'configs/harbor-modal-cpu.yaml').read_text())
    compiled = prepare_run(config, directory=tmp_path)
    assert len(compiled['tasks']) == 5
    for task in compiled['tasks']:
        text = (Path(task['path']) / 'instruction.md').read_text()
        assert len(text) > 5000
        assert 'NVIDIA H200' in text
        assert 'submit_oci.tar.gz' in text
        assert 'Merlin' not in text
        assert 'http://[::1]' not in text
