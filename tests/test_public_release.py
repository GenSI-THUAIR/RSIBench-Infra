"""Real local verification of the public source scan, the history-free export, and the complete Modal task statement.

The export is run by hand, once, by whoever publishes an archive of a commit, and what it refuses
is the last chance to keep a credential, a private path, or an unreviewable file out of a release
that cannot be recalled once it is downloaded. The sentence a refusal leads with is the whole of
what its publisher is given, so each one below is driven by a case named for the defect it plants,
asserted to leave no archive behind, and read back against the module so a reworded or newly added
refusal cannot ship undriven.
"""
import io
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zlib

import pytest
import yaml

from schemas.run_config import prepare_run
from schemas.build import load_yaml
from scripts.release.export_source import export, findings, index_entries, report
from tests.guide_tables import driven, named_cases, rejections, stem

ROOT = Path(__file__).resolve().parents[1]
EXPORT = 'scripts/release/export_source.py'
SUITE = 'tests/test_public_release.py'


def indexed(root: Path, files: dict[str, str]) -> Path:
    """Stage the given files in a fresh repository, which is the index an export reads its sources off.

    The export resolves everything through `git ls-files --stage`, so a case plants its defect by
    what it stages rather than by what the checkout happens to hold; a file written and left
    unstaged is the untracked case, and one staged and then changed on disk is the drifted one.
    """
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'init', '-q', '-b', 'main', str(root)], check=True)
    for name, body in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    if files:
        subprocess.run(['git', 'add', '--', *files], cwd=root, check=True)
    return root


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
    assert findings('broken.json.gz', header + bad_block + trailer) == [
        'broken.json.gz: unreadable gzip stream (zlib.error)']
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


def test_scanner_names_why_a_single_file_gzip_will_not_read():
    whole = gzip.compress(b'{"note": "public"}\n')
    # One cause per message, so a report tells bytes that were never gzip apart from a stream that
    # broke after it opened; the nested archive branch names its causes through the same helper.
    assert findings('plain.json.gz', b'{"note": "public"}\n') == [
        'plain.json.gz: unreadable gzip stream (gzip.BadGzipFile)']
    assert findings('truncated.jsonl.gz', whole[:len(whole) // 2]) == [
        'truncated.jsonl.gz: unreadable gzip stream (EOFError)']
    assert findings('header.txt.gz', b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff') == [
        'header.txt.gz: unreadable gzip stream (EOFError)']
    # A checksum that disagrees with the bytes it covers is the same exception class as bytes that
    # were never gzip, because the label names the class rather than the message behind it.
    assert findings('tampered.json.gz', whole[:-8] + bytes(4) + whole[-4:]) == [
        'tampered.json.gz: unreadable gzip stream (gzip.BadGzipFile)']
    # A readable member is still scanned, and an empty file holds no gzip member to fail on, so the
    # reader reports neither a stream error nor a finding for it.
    assert findings('fixture.json.gz', whole) == []
    assert findings('empty.json.gz', b'') == []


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
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n'})
    (repo / '.env').write_text('private local authentication\n')
    output = tmp_path / 'release.tar.gz'
    assert export(output, root=repo) == 1
    with tarfile.open(output) as archive:
        assert archive.getnames() == ['rsibench-lite/README.md']
        assert archive.extractfile(archive.getmembers()[0]).read() == b'public\n'


@pytest.mark.parametrize(
    'tracked',
    ('.env', 'jobs/run-1/result.json', '.env.staging'),
    ids=('a local credential file', 'a run directory the harness writes',
         'a per-environment credential file'),
)
def test_a_tracked_private_or_runtime_path_is_refused(tmp_path, tracked):
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n', tracked: 'private\n'})
    output = tmp_path / 'release.tar.gz'
    with pytest.raises(ValueError, match=re.escape(f'Private/runtime path tracked: {tracked}')):
        export(output, root=repo)
    assert not output.exists()


@pytest.mark.parametrize(
    'replaced', (False, True),
    ids=('the index records a symlink', 'a tracked file was replaced by a symlink'),
)
def test_a_tracked_symlink_is_refused(tmp_path, replaced):
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n'})
    link = repo / 'link.md'
    if replaced:
        # The index still records an ordinary file, so only the checkout says this is a symlink:
        # exporting it would copy the target's bytes under a name the index does not describe.
        link.write_text('public\n')
        subprocess.run(['git', 'add', '--', 'link.md'], cwd=repo, check=True)
        link.unlink()
    link.symlink_to('README.md')
    if not replaced:
        subprocess.run(['git', 'add', '--', 'link.md'], cwd=repo, check=True)
    assert dict(index_entries(repo))['link.md'] == (0o100644 if replaced else 0o120000)
    output = tmp_path / 'release.tar.gz'
    with pytest.raises(ValueError, match=re.escape('Source export refuses symlink: link.md')):
        export(output, root=repo)
    assert not output.exists()


def test_a_tracked_path_that_is_not_an_ordinary_file_is_refused(tmp_path):
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n', 'stream.txt': 'public\n'})
    # A named pipe left where a tracked file was is still a path that exists, and reading it would
    # block the scan with no output to show for it, so the export refuses it by shape instead.
    (repo / 'stream.txt').unlink()
    os.mkfifo(repo / 'stream.txt')
    output = tmp_path / 'release.tar.gz'
    with pytest.raises(ValueError, match=re.escape('Source export requires ordinary files: stream.txt')):
        export(output, root=repo)
    assert not output.exists()


@pytest.mark.parametrize(
    'staged', ({}, {'README.md': 'public\n'}),
    ids=('an index with nothing staged', 'every staged file deleted from the checkout'),
)
def test_an_index_with_no_source_files_to_scan_is_refused(tmp_path, staged):
    repo = indexed(tmp_path / 'repo', staged)
    for name in staged:
        (repo / name).unlink()
    output = tmp_path / 'release.tar.gz'
    with pytest.raises(ValueError, match=re.escape('No indexed source files')):
        export(output, root=repo)
    assert not output.exists()


def test_a_credential_in_a_tracked_file_blocks_the_release(tmp_path):
    secret = 'sk-' + '0123456789abcdefghijklmnopqrstuvwxyz'
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n', 'settings.py': f'TOKEN = "{secret}"\n'})
    output = tmp_path / 'release.tar.gz'
    with pytest.raises(ValueError, match=re.escape(
            'Release scan failed:\nsettings.py:1: credential token')) as raised:
        export(output, root=repo)
    assert secret not in str(raised.value), 'the refusal names the location, never the credential'
    assert not output.exists()


def test_an_existing_archive_is_never_overwritten(tmp_path):
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n'})
    output = tmp_path / 'release.tar.gz'
    output.write_bytes(b'an earlier export\n')
    with pytest.raises(FileExistsError, match=re.escape(
            f'Source export refuses to overwrite an existing archive: {output}')):
        export(output, root=repo)
    assert output.read_bytes() == b'an earlier export\n', 'the earlier archive is left as it was'


def test_export_archive_is_reproducible_from_the_index(tmp_path):
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n', 'run.sh': 'echo public\n'})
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


def test_an_index_entry_left_unmerged_is_refused(tmp_path):
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n'})
    blob = subprocess.run(['git', 'hash-object', '-w', '--stdin'], cwd=repo, input=b'conflicted\n',
                          stdout=subprocess.PIPE, check=True).stdout.decode().strip()
    subprocess.run(['git', 'update-index', '--force-remove', 'README.md'], cwd=repo, check=True)
    subprocess.run(['git', 'update-index', '--index-info'], cwd=repo, check=True,
                   input=f'100644 {blob} 2\tREADME.md\n100644 {blob} 3\tREADME.md\n'.encode())
    output = tmp_path / 'release.tar.gz'
    with pytest.raises(ValueError, match=re.escape(
            'Source export refuses unmerged index entry: README.md')):
        export(output, root=repo)
    assert not output.exists()


def test_every_refusal_of_the_source_export_is_driven_by_a_named_case():
    """A release cannot be recalled once it is downloaded, so each refusal the export spells must be
    driven here by a case whose name states the defect it plants in the index it reads."""
    found = driven(rejections(EXPORT), named_cases(SUITE))

    assert found.read, f'{EXPORT} must build the refusals this suite drives'
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}


def test_report_pairs_the_scan_verdict_with_the_archive_it_wrote(tmp_path):
    repo = indexed(tmp_path / 'repo', {'README.md': 'public\n'})
    output = tmp_path / 'release.tar.gz'
    count = export(output, root=repo)
    verdict = 'PASS: scanned 1 source files; no detected release blockers'
    assert report(count) == verdict, 'a scan-only run reports no archive'
    data = output.read_bytes()
    assert report(count, output).splitlines() == [
        verdict, f'archive {output}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}']
    # The digest is read in blocks, so an archive larger than one block still hashes as a whole file.
    large = tmp_path / 'large.tar.gz'
    large.write_bytes(b'public filler\n' * 300_000)
    body = large.read_bytes()
    assert len(body) > 1024 * 1024
    assert report(1, large).splitlines()[1] == (
        f'archive {large}: {len(body)} bytes, sha256 {hashlib.sha256(body).hexdigest()}')


def test_export_cli_prints_a_digest_that_matches_the_archive_it_wrote(tmp_path):
    # The command resolves its own repository root, so the scan covers this checkout from any
    # working directory and only the archive lands in the temporary directory.
    script = ROOT / 'scripts/release/export_source.py'
    output = tmp_path / 'rsibench-lite.tar.gz'
    written = subprocess.run([sys.executable, str(script), '--output', str(output)], cwd=tmp_path,
                             capture_output=True, text=True, check=True)
    data = output.read_bytes()
    verdict, digest_line = written.stdout.splitlines()
    assert verdict.startswith('PASS: scanned ')
    assert verdict.endswith(' source files; no detected release blockers')
    assert digest_line == f'archive {output}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}'
    scan_only = subprocess.run([sys.executable, str(script)], cwd=tmp_path,
                               capture_output=True, text=True, check=True)
    assert scan_only.stdout.splitlines() == [verdict], 'a scan-only run keeps its single-line report'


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
