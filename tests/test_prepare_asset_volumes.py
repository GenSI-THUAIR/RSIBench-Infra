"""The repository-side path that freezes public assets and publishes them to a Modal Volume.

Arguments: none. The three command line tools under test are loaded from their source files with
`modal`, `huggingface_hub`, and `requests` replaced by stub modules, so no case needs the `modal`
extra, a cloud credential, or a byte of network traffic; the two cases that import the real
packages only compare the stub surface against them and skip when they are absent.

Why this exists: `scripts/prepare/freeze_hf_manifest.py` writes the SHA-256 manifest a task
contract pins, and `scripts/prepare/prepare_modal_model.py` and
`scripts/prepare/prepare_modal_data.py` are the only writers of the readiness marker that every
later run trusts to mean "this volume holds exactly those bytes". A manifest that the publishers
cannot consume, a short or substituted input accepted as published, or a marker left behind for a
different manifest would let a scored run measure inputs nobody pinned, so each refusal is asserted
together with the absence of the marker that downstream steps read. All three are run by hand, once
per asset, so the sentence a refusal leads with is the whole of what their operator is given: each
one is driven by a case named for the listing, contract, or input defect it plants, and read back
against the module so a reworded or newly added refusal cannot ship undriven. The stream
verification that earns that marker lives in `harbor_envs/modal/asset_verify.py` and is held to the
same reading here, because the model publisher copies that one file into its sandbox and runs it
there against the frozen manifest: its refusals reach the same operator as one line of a captured
receipt, so each is driven by a case named for the manifest, marker, or staged-byte defect it
plants.

Example:
  python3 -m pytest tests/test_prepare_asset_volumes.py -q
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import subprocess
import sys
import textwrap
import types

import pytest

from tests.guide_tables import driven, named_cases, rejections, stem

ROOT = Path(__file__).resolve().parents[1]
FREEZE = "scripts/prepare/freeze_hf_manifest.py"
MODEL = "scripts/prepare/prepare_modal_model.py"
DATA = "scripts/prepare/prepare_modal_data.py"
VERIFY = "harbor_envs/modal/asset_verify.py"
SUITE = "tests/test_prepare_asset_volumes.py"
FREEZE_SOURCE = ROOT / FREEZE
MODEL_SOURCE = ROOT / MODEL
DATA_SOURCE = ROOT / DATA
VERIFY_SOURCE = ROOT / VERIFY
READY_FILE = ".rsibench-ready.json"
COMMIT = "a" * 40
ALLOWANCE = 128 * 1024 * 1024


def load_script(source: Path, name: str, stubs: dict[str, types.ModuleType], monkeypatch):
    """Load one preparation tool from its source file with its third-party imports stubbed."""
    for module_name, module in stubs.items():
        monkeypatch.setitem(sys.modules, module_name, module)
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def digest_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def frozen_manifest(files: dict[str, bytes], **overrides) -> dict:
    """Build a manifest the publishers accept for the given file contents."""
    entries = [{"path": path, "bytes": len(data), "sha256": digest_of(data)}
               for path, data in sorted(files.items())]
    manifest = {"repository": "org/model", "revision": COMMIT, "files": entries,
                "total_bytes": sum(entry["bytes"] for entry in entries)}
    manifest.update(overrides)
    return manifest


def write_contract(tmp_path: Path, section: str, manifest: dict, extra: dict | None = None) -> Path:
    """Write a `task.yaml` whose Modal section points at a frozen manifest beside it."""
    raw = json.dumps(manifest).encode()
    (tmp_path / f"{section}-manifest.json").write_bytes(raw)
    fields = {"manifest": f"{section}-manifest.json", "manifest_sha256": digest_of(raw),
              "volume": f"rsibench-test-{section}", **(extra or {})}
    body = ["platforms:", "  modal:", f"    {section}:"]
    body += [f"      {key}: {json.dumps(value)}" for key, value in fields.items()]
    task = tmp_path / "task.yaml"
    task.write_text("\n".join(body) + "\n")
    return task


def stage(tmp_path: Path, files: dict[str, bytes], name: str = "source") -> Path:
    """Materialize local input files for the data publisher to read."""
    root = tmp_path / name
    for path, data in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    root.mkdir(parents=True, exist_ok=True)
    return root


class StubReader:
    """`volume.read_file` with the `.aio` variant the asynchronous publisher calls."""

    def __init__(self, volume: "StubVolume"):
        self.volume = volume

    def _chunks(self, path: str):
        self.volume.reads.append(path)
        if path not in self.volume.files:
            raise FileNotFoundError(path)
        data = self.volume.files[path]
        return [data[index:index + 7] for index in range(0, len(data), 7)]

    def __call__(self, path: str):
        yield from self._chunks(path)

    async def aio(self, path: str):
        for chunk in self._chunks(path):
            yield chunk


class StubBatch:
    def __init__(self, volume: "StubVolume"):
        self.volume = volume

    def put_file(self, stream, path: str) -> None:
        data = stream.read()
        self.volume.files[path] = self.volume.rewrite(path, data) if self.volume.rewrite else data
        self.volume.writes.append(path)


class StubVolume:
    """In-memory stand-in for `modal.Volume`, recording every published and re-read path."""

    def __init__(self, name: str, files: dict[str, bytes] | None = None, rewrite=None):
        self.name = name
        self.files = dict(files or {})
        self.reads: list[str] = []
        self.writes: list[str] = []
        self.batches = 0
        self.rewrite = rewrite
        self.read_file = StubReader(self)

    @contextlib.contextmanager
    def batch_upload(self):
        self.batches += 1
        yield StubBatch(self)


def modal_stub(volume: StubVolume, created: list[dict] | None = None) -> types.ModuleType:
    """Install a `modal` module that hands out one stub volume and records the lookup."""
    module = types.ModuleType("modal")
    lookups = created if created is not None else []

    def from_name(name, create_if_missing=False):
        lookups.append({"name": name, "create_if_missing": create_if_missing})
        if name != volume.name:
            raise AssertionError(f"unexpected volume lookup: {name}")
        return volume

    module.Volume = types.SimpleNamespace(from_name=from_name)
    module.enable_output = contextlib.nullcontext
    module.lookups = lookups
    return module


# --- The frozen manifest a task contract pins ------------------------------------------------


class StubSibling:
    def __init__(self, rfilename, size, sha256=None, blob_id=None):
        self.rfilename = rfilename
        self.size = size
        self.lfs = types.SimpleNamespace(sha256=sha256) if sha256 is not None else None
        self.blob_id = blob_id


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


class StubHub:
    """Stand-in for the repository listing and raw file endpoints of `huggingface_hub`."""

    def __init__(self, siblings, contents=None, sha=COMMIT, status=None):
        self.siblings = siblings
        self.contents = contents or {}
        self.sha = sha
        self.status = status
        self.urls: list[str] = []
        self.listings: list[dict] = []

    def model_info(self, repository, revision=None, files_metadata=False):
        self.listings.append({"repository": repository, "revision": revision,
                              "files_metadata": files_metadata})
        return types.SimpleNamespace(sha=self.sha, siblings=self.siblings)

    def hf_hub_url(self, repository, filename, revision=None):
        return f"stub://{repository}@{revision}/{filename}"

    def get(self, url, timeout=None):
        self.urls.append(url)
        filename = url.rsplit("/", 1)[1]
        status = self.status
        content = self.contents.get(filename, b"")

        def raise_for_status():
            if status is not None:
                raise RuntimeError(f"HTTP {status} for {url}")

        return types.SimpleNamespace(content=content, raise_for_status=raise_for_status)


@pytest.fixture
def freeze(monkeypatch):
    """Load the freeze tool against a stub repository listing."""

    def install(hub: StubHub):
        hub_module = types.ModuleType("huggingface_hub")
        hub_module.HfApi = lambda: hub
        hub_module.hf_hub_url = hub.hf_hub_url
        requests_module = types.ModuleType("requests")
        requests_module.get = hub.get
        stubs = {"huggingface_hub": hub_module, "requests": requests_module}
        return load_script(FREEZE_SOURCE, "freeze_hf_manifest_under_test", stubs, monkeypatch)

    return install


def test_a_frozen_manifest_pins_the_commit_and_every_file_identity(freeze):
    small = b"config contents"
    hub = StubHub([StubSibling("model.safetensors", 4096, sha256="b" * 64),
                   StubSibling("config.json", len(small), blob_id=git_blob_id(small))],
                  contents={"config.json": small})
    manifest = freeze(hub).freeze("org/model", "main")
    assert manifest == {"repository": "org/model", "revision": COMMIT, "total_bytes": 4096 + len(small),
                        "files": [{"path": "config.json", "bytes": len(small), "sha256": digest_of(small)},
                                  {"path": "model.safetensors", "bytes": 4096, "sha256": "b" * 64}]}
    assert hub.listings == [{"repository": "org/model", "revision": "main", "files_metadata": True}]
    assert hub.urls == [f"stub://org/model@{COMMIT}/config.json"], "only the small Git file is fetched"


def test_a_frozen_manifest_is_accepted_by_the_rules_the_publishers_apply(freeze):
    from harbor_envs.modal.asset_verify import validate_manifest

    hub = StubHub([StubSibling("weights.bin", 32, sha256="c" * 64)])
    validate_manifest(freeze(hub).freeze("org/model", COMMIT))


@pytest.mark.parametrize(
    "siblings, contents, sha, message",
    [
        ([], None, COMMIT, "Empty model repository"),
        ([StubSibling("w.bin", 1, sha256="d" * 64)], None, "main",
         "Revision did not resolve to an immutable 40-digit commit"),
        ([StubSibling("w.bin", None, sha256="d" * 64)], None, COMMIT,
         "Repository listing reports no usable file size"),
        ([StubSibling("w.bin", True, sha256="d" * 64)], None, COMMIT,
         "Repository listing reports no usable file size"),
        ([StubSibling("w.bin", -1, sha256="d" * 64)], None, COMMIT,
         "Repository listing reports no usable file size"),
        ([StubSibling("w.bin", 4, sha256=None, blob_id=git_blob_id(b"xxxx"))], None, COMMIT,
         "Git blob identity mismatch"),
        ([StubSibling("w.bin", 33 * 1024 * 1024, blob_id="e" * 40)], None, COMMIT,
         "Git file too large for metadata preparation"),
        ([StubSibling("w.bin", 1, sha256="not-a-digest")], None, COMMIT,
         "Asset SHA-256 must contain 64 lowercase hex digits"),
        ([StubSibling("w.bin", 1, sha256="D" * 64)], None, COMMIT,
         "Asset SHA-256 must contain 64 lowercase hex digits"),
        ([StubSibling("../escape.bin", 1, sha256="d" * 64)], None, COMMIT, "Invalid asset path"),
        ([StubSibling("w.bin", 1, sha256="d" * 64), StubSibling("w.bin", 1, sha256="d" * 64)], None,
         COMMIT, "Duplicate asset"),
    ],
    ids=["a_repository_listing_no_file_at_all",
         "a_revision_that_resolved_to_no_immutable_commit",
         "a_file_the_listing_reports_no_size_for",
         "a_file_size_reported_as_a_boolean",
         "a_file_size_reported_as_negative",
         "a_small_git_file_the_endpoint_returned_no_bytes_for",
         "a_git_file_too_large_to_identify_from_metadata",
         "an_lfs_digest_that_is_not_a_sha_256",
         "an_lfs_digest_spelled_in_upper_case",
         "a_listed_path_that_escapes_the_repository_root",
         "one_path_the_listing_names_twice"],
)
def test_a_listing_the_publishers_would_reject_fails_at_freeze_time(freeze, siblings, contents, sha, message):
    with pytest.raises(ValueError, match=message):
        freeze(StubHub(siblings, contents=contents, sha=sha)).freeze("org/model", "main")


def test_a_small_git_file_is_rejected_when_its_bytes_do_not_match_the_listing(freeze):
    hub = StubHub([StubSibling("config.json", 5, blob_id=git_blob_id(b"other"))],
                  contents={"config.json": b"short"})
    with pytest.raises(ValueError, match="Git blob identity mismatch"):
        freeze(hub).freeze("org/model", "main")


def test_a_failed_raw_file_response_stops_the_freeze(freeze):
    hub = StubHub([StubSibling("config.json", 4, blob_id=git_blob_id(b"data"))],
                  contents={"config.json": b"data"}, status=503)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        freeze(hub).freeze("org/model", "main")


def freeze_cli(tmp_path: Path, siblings: str, output: Path) -> subprocess.CompletedProcess:
    """Run the freeze tool as its own process against stub packages on the import path."""
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "huggingface_hub.py").write_text(textwrap.dedent(f"""
        import types


        class HfApi:
            def model_info(self, repository, revision=None, files_metadata=False):
                return types.SimpleNamespace(sha={COMMIT!r}, siblings={siblings})


        def hf_hub_url(repository, filename, revision=None):
            return f"stub://{{repository}}/{{filename}}"
    """))
    (stubs / "requests.py").write_text(textwrap.dedent("""
        def get(url, timeout=None):
            raise AssertionError("no raw file fetch is expected")
    """))
    return subprocess.run(
        [sys.executable, str(FREEZE_SOURCE), "org/model", "main", str(output)],
        capture_output=True, text=True, cwd=tmp_path,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(stubs)},
    )


SIBLING_LITERAL = (f"[types.SimpleNamespace(rfilename='weights.bin', size=64, blob_id=None,"
                   f" lfs=types.SimpleNamespace(sha256={'f' * 64!r}))]")


def test_the_command_line_writes_the_manifest_and_reports_its_own_digest(tmp_path):
    output = tmp_path / "frozen" / "model-manifest.json"
    result = freeze_cli(tmp_path, SIBLING_LITERAL, output)
    assert result.returncode == 0, result.stderr
    raw = output.read_bytes()
    assert json.loads(raw) == {"repository": "org/model", "revision": COMMIT, "total_bytes": 64,
                               "files": [{"path": "weights.bin", "bytes": 64, "sha256": "f" * 64}]}
    assert raw.endswith(b"\n") and raw == (json.dumps(json.loads(raw), indent=2) + "\n").encode()
    assert json.loads(result.stdout) == {"revision": COMMIT, "files": 1, "manifest_sha256": digest_of(raw)}


def test_the_command_line_refuses_to_overwrite_an_existing_manifest(tmp_path):
    output = tmp_path / "model-manifest.json"
    output.write_text("keep me\n")
    result = freeze_cli(tmp_path, SIBLING_LITERAL, output)
    assert result.returncode != 0 and "FileExistsError" in result.stderr
    assert output.read_text() == "keep me\n", "an earlier freeze is never replaced in place"


def test_the_command_line_leaves_no_manifest_behind_when_the_listing_is_refused(tmp_path):
    output = tmp_path / "frozen" / "model-manifest.json"
    result = freeze_cli(tmp_path, "[]", output)
    assert result.returncode != 0 and "Empty model repository" in result.stderr
    assert not output.exists() and not output.parent.exists()


def test_the_stub_listing_matches_the_installed_hub_package():
    hub = pytest.importorskip("huggingface_hub", reason="huggingface_hub is not installed")
    listing = inspect.signature(hub.HfApi.model_info).parameters
    assert {"revision", "files_metadata"} <= set(listing)
    assert {"filename", "revision"} <= set(inspect.signature(hub.hf_hub_url).parameters)


# --- The readiness marker a later run trusts -------------------------------------------------


@pytest.mark.parametrize(
    "raw, message",
    [
        (b"", "Volume readiness marker is not valid JSON"),
        (b'{"verified": true', "Volume readiness marker is not valid JSON"),
        (b"[]", "Volume readiness marker must be a JSON object, got list"),
        (b"null", "Volume readiness marker must be a JSON object, got NoneType"),
        (b'"verified"', "Volume readiness marker must be a JSON object, got str"),
        (b'{"verified": false, "manifest_sha256": "x"}',
         "Volume readiness marker attests a different or unverified manifest"),
        (b'{"manifest_sha256": "x"}',
         "Volume readiness marker attests a different or unverified manifest"),
        (b'{"verified": 1, "manifest_sha256": "x"}',
         "Volume readiness marker attests a different or unverified manifest"),
        (b'{"verified": true, "manifest_sha256": "y"}',
         "Volume readiness marker attests a different or unverified manifest"),
        (b'{"verified": true}',
         "Volume readiness marker attests a different or unverified manifest"),
    ],
    ids=["a_marker_holding_no_bytes_at_all",
         "a_marker_truncated_part_way_through",
         "a_marker_published_as_a_list",
         "a_marker_published_as_a_json_null",
         "a_marker_published_as_a_bare_string",
         "a_marker_attesting_a_volume_it_calls_unverified",
         "a_marker_that_omits_the_verified_flag",
         "a_marker_whose_verified_flag_is_a_number",
         "a_marker_attesting_another_manifest",
         "a_marker_naming_no_manifest"],
)
def test_a_marker_that_does_not_attest_the_manifest_is_refused_by_name(raw, message):
    from harbor_envs.modal.asset_verify import validate_ready_marker

    with pytest.raises(ValueError, match=re.escape(message)):
        validate_ready_marker(raw, "x")


def test_a_marker_that_attests_the_manifest_is_returned_whole():
    from harbor_envs.modal.asset_verify import validate_ready_marker

    marker = {"verified": True, "manifest_sha256": "x", "file_count": 2, "total_bytes": 9}
    assert validate_ready_marker(json.dumps(marker).encode(), "x") == marker


# --- The stream verification that earns the marker -------------------------------------------


ASSETS = {"config.json": b"{}", "nested/tokenizer.json": b'{"model": 1}', "empty.bin": b"",
          "weights.bin": b"weight bytes"}


def test_every_asset_is_verified_in_manifest_order_before_readiness_is_returned(tmp_path):
    from harbor_envs.modal.asset_verify import verify_assets

    progress: list[tuple[int, str]] = []
    report = verify_assets(frozen_manifest(ASSETS), stage(tmp_path, ASSETS),
                           lambda index, path: progress.append((index, path)))
    assert report == {"verified": True, "file_count": 4,
                      "total_bytes": sum(len(data) for data in ASSETS.values())}
    assert progress == [(1, "config.json"), (2, "empty.bin"), (3, "nested/tokenizer.json"),
                        (4, "weights.bin")]


def test_an_asset_longer_than_one_read_chunk_is_digested_whole(tmp_path):
    from harbor_envs.modal.asset_verify import verify_assets

    files = {"weights.bin": bytes(range(256)) * 16384 + b"tail"}
    assert len(files["weights.bin"]) > 4 * 1024 * 1024, "the digest loop must run more than once"
    assert verify_assets(frozen_manifest(files), stage(tmp_path, files))["verified"] is True


def test_an_asset_whose_bytes_changed_under_the_same_size_is_refused(tmp_path):
    from harbor_envs.modal.asset_verify import verify_assets

    manifest = frozen_manifest({"weights.bin": b"weight bytes"})
    root = stage(tmp_path, {"weights.bin": b"weighT bytes"})
    with pytest.raises(ValueError, match=re.escape("Asset SHA-256 mismatch: weights.bin")):
        verify_assets(manifest, root)


@pytest.mark.parametrize(
    "substitute, message",
    [("truncate", "Asset size mismatch: weights.bin"),
     ("absent", "Asset is not a regular file inside root: weights.bin"),
     ("directory", "Asset is not a regular file inside root: weights.bin"),
     ("inside", "Asset is not a regular file inside root: weights.bin"),
     ("outside", "Asset is not a regular file inside root: weights.bin")],
    ids=["an_asset_truncated_to_fewer_bytes",
         "an_asset_the_root_does_not_hold_at_all",
         "a_directory_standing_where_the_asset_belongs",
         "a_symlink_to_another_asset_inside_the_root",
         "a_symlink_to_a_file_outside_the_root"],
)
def test_an_asset_that_is_not_the_frozen_regular_file_is_refused(tmp_path, substitute, message):
    from harbor_envs.modal.asset_verify import verify_assets

    manifest = frozen_manifest({"weights.bin": b"weight bytes"})
    root = stage(tmp_path, {"decoy.bin": b"weight bytes"})
    target = root / "weights.bin"
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"weight bytes")
    if substitute == "truncate":
        target.write_bytes(b"weight")
    elif substitute == "directory":
        target.mkdir()
    elif substitute == "inside":
        target.symlink_to(root / "decoy.bin")
    elif substitute == "outside":
        target.symlink_to(outside)
    with pytest.raises(ValueError, match=re.escape(message)):
        verify_assets(manifest, root)


def test_an_asset_root_that_does_not_exist_is_refused(tmp_path):
    from harbor_envs.modal.asset_verify import verify_assets

    with pytest.raises(FileNotFoundError):
        verify_assets(frozen_manifest({"weights.bin": b"weight bytes"}), tmp_path / "absent")


def test_a_manifest_the_publishers_would_reject_is_refused_before_any_asset_is_read(tmp_path):
    from harbor_envs.modal.asset_verify import verify_assets

    progress: list[tuple[int, str]] = []
    manifest = frozen_manifest(ASSETS, total_bytes=1)
    with pytest.raises(ValueError, match=re.escape("Asset total_bytes does not match the file list")):
        verify_assets(manifest, stage(tmp_path, ASSETS), lambda index, path: progress.append((index, path)))
    assert progress == []


@pytest.mark.parametrize(
    "files, total_bytes, message",
    [
        ([], 0, "Asset manifest must contain a nonempty files list"),
        ({"weights.bin": {"bytes": 1, "sha256": "a" * 64}}, 1,
         "Asset manifest must contain a nonempty files list"),
        ([{"path": "w.bin", "bytes": True, "sha256": "a" * 64}], 1,
         "Asset byte counts must be nonnegative integers"),
        ([{"path": "w.bin", "bytes": 1.0, "sha256": "a" * 64}], 1.0,
         "Asset byte counts must be nonnegative integers"),
        ([{"path": "w.bin", "bytes": -1, "sha256": "a" * 64}], -1,
         "Asset byte counts must be nonnegative integers"),
    ],
    ids=["a_manifest_listing_no_files_at_all",
         "a_file_list_written_as_a_mapping_of_paths",
         "a_byte_count_given_as_a_boolean",
         "a_byte_count_given_as_a_float",
         "a_negative_byte_count"],
)
def test_a_file_list_that_is_not_a_set_of_sized_assets_is_refused(files, total_bytes, message):
    from harbor_envs.modal.asset_verify import validate_manifest

    with pytest.raises(ValueError, match=re.escape(message)):
        validate_manifest({"files": files, "total_bytes": total_bytes})


def verify_cli(tmp_path: Path, manifest: dict, root: Path) -> subprocess.CompletedProcess:
    """Run the verifier from a copy outside the repository, as the sandbox runs it from /tmp."""
    copy = tmp_path / "asset_verify.py"
    copy.write_bytes(VERIFY_SOURCE.read_bytes())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return subprocess.run([sys.executable, str(copy), "manifest.json", str(root)],
                          capture_output=True, text=True, cwd=tmp_path, env={"PATH": "/usr/bin:/bin"})


def test_the_verifier_reports_readiness_from_a_copy_with_only_the_standard_library(tmp_path):
    result = verify_cli(tmp_path, frozen_manifest(ASSETS), stage(tmp_path, ASSETS))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"verified": True, "file_count": 4,
                                         "total_bytes": sum(len(data) for data in ASSETS.values())}


def test_the_verifier_names_the_asset_it_refused_and_exits_nonzero(tmp_path):
    files = dict(ASSETS, **{"weights.bin": b"other bytes!"})
    result = verify_cli(tmp_path, frozen_manifest(ASSETS), stage(tmp_path, files))
    assert result.returncode != 0 and result.stdout == ""
    assert "Asset SHA-256 mismatch: weights.bin" in result.stderr


# --- Publishing evaluation inputs ------------------------------------------------------------


@pytest.fixture
def data_publisher(monkeypatch):
    """Load the data publisher against one stub volume."""

    def install(volume: StubVolume):
        module = load_script(DATA_SOURCE, "prepare_modal_data_under_test",
                             {"modal": modal_stub(volume)}, monkeypatch)
        return module

    return install


def data_contract(tmp_path: Path, files: dict[str, bytes], **overrides) -> Path:
    return write_contract(tmp_path, "data", frozen_manifest(files, **overrides))


def test_published_inputs_are_verified_on_the_volume_before_readiness_is_recorded(tmp_path, data_publisher, capsys):
    files = {"questions.jsonl": b'{"q": 1}\n', "nested/tokenizer.json": b"{}", "empty.bin": b""}
    task = data_contract(tmp_path, files)
    volume = StubVolume("rsibench-test-data")
    module = data_publisher(volume)
    module.prepare(task, stage(tmp_path, files))
    assert {path: volume.files[path] for path in files} == files
    assert volume.writes == ["empty.bin", "nested/tokenizer.json", "questions.jsonl", READY_FILE]
    marker = json.loads(volume.files[READY_FILE])
    assert marker == {"verified": True, "manifest_sha256": digest_of((tmp_path / "data-manifest.json").read_bytes()),
                      "file_count": 3, "total_bytes": sum(len(data) for data in files.values())}
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"volume": "rsibench-test-data", **marker}


def test_an_already_prepared_volume_is_reported_without_uploading_again(tmp_path, data_publisher, capsys):
    files = {"questions.jsonl": b"one\n"}
    task = data_contract(tmp_path, files)
    digest = digest_of((tmp_path / "data-manifest.json").read_bytes())
    marker = {"verified": True, "manifest_sha256": digest, "file_count": 1, "total_bytes": 4}
    volume = StubVolume("rsibench-test-data", {READY_FILE: json.dumps(marker).encode()})
    data_publisher(volume).prepare(task, stage(tmp_path, files))
    assert volume.writes == [] and volume.batches == 0
    assert json.loads(capsys.readouterr().out) == {"volume": "rsibench-test-data", "status": "already prepared"}


@pytest.mark.parametrize(
    "existing, message",
    [
        (b'{"verified": true, "manifest_sha256": "' + b"0" * 64 + b'"}', "different or unverified"),
        (b'{"verified": false}', "different or unverified"),
        (b"", "not valid JSON"),
        (b"{broken", "not valid JSON"),
        (b"[]", "must be a JSON object"),
    ],
)
def test_a_volume_carrying_a_foreign_marker_is_refused_before_any_upload(tmp_path, data_publisher, existing, message):
    files = {"questions.jsonl": b"one\n"}
    task = data_contract(tmp_path, files)
    volume = StubVolume("rsibench-test-data", {READY_FILE: existing})
    with pytest.raises(ValueError, match=message):
        data_publisher(volume).prepare(task, stage(tmp_path, files))
    assert volume.writes == [] and volume.files[READY_FILE] == existing


def test_a_contract_and_manifest_that_disagree_stop_the_publisher(tmp_path, data_publisher):
    files = {"questions.jsonl": b"one\n"}
    task = data_contract(tmp_path, files)
    (tmp_path / "data-manifest.json").write_bytes(json.dumps(frozen_manifest({"questions.jsonl": b"two\n"})).encode())
    volume = StubVolume("rsibench-test-data")
    with pytest.raises(ValueError, match="Task and data manifest disagree"):
        data_publisher(volume).prepare(task, stage(tmp_path, files))
    assert volume.writes == [] and READY_FILE not in volume.files


def test_an_invalid_manifest_stops_the_publisher_before_the_volume_is_opened(tmp_path, data_publisher):
    files = {"questions.jsonl": b"one\n"}
    task = write_contract(tmp_path, "data", frozen_manifest(files, total_bytes=99))
    volume = StubVolume("rsibench-test-data")
    with pytest.raises(ValueError, match="total_bytes does not match"):
        data_publisher(volume).prepare(task, stage(tmp_path, files))
    assert volume.reads == [] and volume.writes == []


def test_a_manifest_beyond_the_bounded_transfer_allowance_is_refused(tmp_path, data_publisher):
    oversized = [{"path": "big.bin", "bytes": ALLOWANCE + 1, "sha256": "a" * 64}]
    manifest = {"repository": "org/data", "revision": COMMIT, "files": oversized,
                "total_bytes": ALLOWANCE + 1}
    task = write_contract(tmp_path, "data", manifest)
    volume = StubVolume("rsibench-test-data")
    with pytest.raises(ValueError, match="128 MiB transfer allowance"):
        data_publisher(volume).prepare(task, stage(tmp_path, {}))
    assert volume.writes == []


@pytest.mark.parametrize(
    "local, message",
    [
        (b"one", "Input identity mismatch"),
        (b"one\n\n", "Input exceeds frozen size"),
        (b"xne\n", "Input identity mismatch"),
    ],
    ids=["a_local_input_shorter_than_the_frozen_file",
         "a_local_input_longer_than_the_frozen_file",
         "a_local_input_of_the_frozen_size_holding_other_bytes"],
)
def test_a_local_input_that_is_not_the_frozen_file_is_never_published(tmp_path, data_publisher, local, message):
    task = data_contract(tmp_path, {"questions.jsonl": b"one\n"})
    volume = StubVolume("rsibench-test-data")
    with pytest.raises(ValueError, match=message):
        data_publisher(volume).prepare(task, stage(tmp_path, {"questions.jsonl": local}))
    assert volume.writes == [] and READY_FILE not in volume.files


def test_a_missing_local_input_is_refused_before_anything_is_published(tmp_path, data_publisher):
    task = data_contract(tmp_path, {"questions.jsonl": b"one\n"})
    volume = StubVolume("rsibench-test-data")
    with pytest.raises(FileNotFoundError):
        data_publisher(volume).prepare(task, stage(tmp_path, {}))
    assert volume.writes == []


def test_an_input_reached_through_a_symlink_out_of_the_source_tree_is_refused(tmp_path, data_publisher):
    task = data_contract(tmp_path, {"questions.jsonl": b"one\n"})
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(b"one\n")
    source = stage(tmp_path, {})
    (source / "questions.jsonl").symlink_to(outside)
    volume = StubVolume("rsibench-test-data")
    with pytest.raises(ValueError, match="Input escapes source directory"):
        data_publisher(volume).prepare(task, source)
    assert volume.writes == []


def test_a_volume_that_returns_other_bytes_than_it_was_given_fails_the_publish(tmp_path, data_publisher):
    files = {"questions.jsonl": b"one\n"}
    task = data_contract(tmp_path, files)
    volume = StubVolume("rsibench-test-data", rewrite=lambda path, data: data + b"extra")
    with pytest.raises(ValueError, match="Published data identity mismatch"):
        data_publisher(volume).prepare(task, stage(tmp_path, files))
    assert READY_FILE not in volume.files, "readiness is never recorded for unverified bytes"


def test_a_readiness_marker_that_does_not_survive_the_round_trip_fails_the_publish(tmp_path, data_publisher):
    files = {"questions.jsonl": b"one\n"}
    task = data_contract(tmp_path, files)
    volume = StubVolume("rsibench-test-data",
                        rewrite=lambda path, data: b'{"verified": true}' if path == READY_FILE else data)
    with pytest.raises(ValueError, match="Published readiness marker differs"):
        data_publisher(volume).prepare(task, stage(tmp_path, files))


def test_the_manifest_a_freeze_run_writes_is_what_the_data_publisher_accepts(tmp_path, freeze, data_publisher):
    contents = {"questions.jsonl": b'{"q": 2}\n'}
    hub = StubHub([StubSibling(path, len(data), sha256=digest_of(data)) for path, data in contents.items()])
    manifest = freeze(hub).freeze("org/data", "main")
    task = write_contract(tmp_path, "data", manifest)
    volume = StubVolume("rsibench-test-data")
    data_publisher(volume).prepare(task, stage(tmp_path, contents))
    assert json.loads(volume.files[READY_FILE])["verified"] is True


def test_the_data_command_line_requires_an_explicit_source(tmp_path):
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    (stubs / "modal.py").write_text("def enable_output():\n    raise AssertionError('no cloud call')\n")
    result = subprocess.run([sys.executable, str(DATA_SOURCE), "task.yaml"],
                            capture_output=True, text=True, cwd=tmp_path,
                            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(stubs)})
    assert result.returncode != 0 and "--source" in result.stderr


def test_the_stub_volume_matches_the_installed_modal_surface():
    modal = pytest.importorskip("modal", reason="the modal extra is not installed")
    for attribute in ("read_file", "batch_upload", "from_name"):
        assert hasattr(modal.Volume, attribute), attribute
    assert hasattr(modal.Volume.read_file, "aio"), "the model publisher reads the marker with .aio"
    assert "create_if_missing" in inspect.signature(modal.Volume.from_name).parameters


# --- Publishing model weights -----------------------------------------------------------------


class StubProcess:
    def __init__(self, stdout: list[str], stderr: list[str], returncode: int):
        self.stdout = self._lines(stdout)
        self.stderr = self._lines(stderr)
        self._returncode = returncode
        self.wait = types.SimpleNamespace(aio=self._wait)

    @staticmethod
    async def _lines(lines: list[str]):
        for line in lines:
            yield line

    async def _wait(self) -> int:
        return self._returncode


class StubSandbox:
    """Stand-in for `modal.Sandbox`, replaying one preparation run against the stub volume."""

    def __init__(self, behaviour, create_kwargs: dict):
        self.behaviour = behaviour
        self.create_kwargs = create_kwargs
        self.object_id = "sb-stub"
        self.copied: list[tuple[str, str]] = []
        self.commands: list[tuple] = []
        self.terminated = 0
        self.waited: list[bool] = []
        self.filesystem = types.SimpleNamespace(
            copy_from_local=types.SimpleNamespace(aio=self._copy_from_local))
        self.exec = types.SimpleNamespace(aio=self._exec)
        self.terminate = types.SimpleNamespace(aio=self._terminate)
        self.wait = types.SimpleNamespace(aio=self._wait)
        self.poll = types.SimpleNamespace(aio=self._poll)

    async def _copy_from_local(self, local, remote):
        self.copied.append((str(local), remote))

    async def _exec(self, *command, workdir=None):
        self.commands.append((command, workdir))
        return self.behaviour(self)

    async def _terminate(self):
        self.terminated += 1

    async def _wait(self, raise_on_termination=True):
        self.waited.append(raise_on_termination)

    async def _poll(self):
        return 0


def model_modal_stub(volume: StubVolume, behaviour) -> types.ModuleType:
    """Install a `modal` module whose sandbox replays one preparation attempt."""
    module = modal_stub(volume)
    sandboxes: list[StubSandbox] = []
    apps: list[dict] = []
    images: list[dict] = []

    async def lookup(name, create_if_missing=False):
        apps.append({"name": name, "create_if_missing": create_if_missing})
        return types.SimpleNamespace(name=name)

    async def create(*command, **kwargs):
        sandbox = StubSandbox(behaviour, {"command": command, **kwargs})
        sandboxes.append(sandbox)
        return sandbox

    def debian_slim(python_version=None):
        images.append({"python_version": python_version})

        def pip_install(*packages):
            images[-1]["packages"] = packages
            return "stub-image"

        return types.SimpleNamespace(pip_install=pip_install)

    module.App = types.SimpleNamespace(lookup=types.SimpleNamespace(aio=lookup))
    module.Sandbox = types.SimpleNamespace(create=types.SimpleNamespace(aio=create))
    module.Image = types.SimpleNamespace(debian_slim=debian_slim)
    module.sandboxes = sandboxes
    module.apps = apps
    module.images = images
    return module


def publishes(volume: StubVolume, marker: dict | bytes | None,
              stdout: tuple[str, ...] = ("verified 1/1: w.bin\n",), returncode: int = 0):
    """A sandbox behaviour that writes one readiness marker into the volume and exits."""
    if marker is None:
        payload = None
    else:
        payload = marker if isinstance(marker, bytes) else (json.dumps(marker) + "\n").encode()

    def behaviour(sandbox: StubSandbox) -> StubProcess:
        if payload is not None:
            volume.files[READY_FILE] = payload
        return StubProcess(list(stdout), [], returncode)

    return behaviour


@pytest.fixture
def model_publisher(monkeypatch):
    """Load the model publisher against one stub volume and sandbox behaviour."""

    def install(volume: StubVolume, behaviour, root: Path | None = None):
        modal_module = model_modal_stub(volume, behaviour)
        module = load_script(MODEL_SOURCE, "prepare_modal_model_under_test",
                             {"modal": modal_module}, monkeypatch)
        module.stub_modal = modal_module
        if root is not None:
            monkeypatch.setattr(module, "ROOT", root)
        return module

    return install


def model_contract(tmp_path: Path, manifest: dict, extra: dict | None = None) -> Path:
    """Write a model contract that agrees with the manifest unless `extra` overrides a field."""
    fields = {"repository": manifest["repository"], "revision": manifest["revision"], **(extra or {})}
    return write_contract(tmp_path, "model", manifest, fields)


def run_model(module, task: Path, output: Path | None):
    return asyncio.run(module.prepare(argparse.Namespace(runtime=task, output=output)))


def readiness_for(tmp_path: Path, files: dict[str, bytes]) -> dict:
    raw = (tmp_path / "model-manifest.json").read_bytes()
    return {"verified": True, "file_count": len(files), "total_bytes": sum(len(d) for d in files.values()),
            "manifest_sha256": digest_of(raw)}


WEIGHTS = {"w.bin": b"weights"}


def prepared_model(tmp_path: Path, model_publisher, marker, root: Path | None = None, **kwargs):
    """Freeze one weight file, agree the contract with it, and arm one sandbox attempt."""
    task = model_contract(tmp_path, frozen_manifest(WEIGHTS))
    volume = StubVolume("rsibench-test-model")
    resolved = readiness_for(tmp_path, WEIGHTS) if marker == "matching" else marker
    module = model_publisher(volume, publishes(volume, resolved, **kwargs), root=root)
    return task, volume, module


def test_weights_are_published_and_the_published_marker_is_read_back(tmp_path, model_publisher):
    task, volume, module = prepared_model(tmp_path, model_publisher, "matching")
    output = tmp_path / "receipts"
    run_model(module, task, output)
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["stage"] == "verified" and receipt["gpu"] is None and receipt["returncode"] == 0
    assert receipt["readiness"] == readiness_for(tmp_path, WEIGHTS)
    assert receipt["manifest_sha256"] == digest_of((tmp_path / "model-manifest.json").read_bytes())
    assert receipt["finished_at"] >= receipt["started_at"] and receipt["sandbox_id"] == "sb-stub"
    assert json.loads((output / "status.json").read_text())["volume"] == "rsibench-test-model"
    assert (output / "prepare.stdout").read_text() == "verified 1/1: w.bin\n"
    assert (output / "prepare.stderr").read_text() == ""
    assert volume.files[READY_FILE], "the marker the sandbox published stays on the volume"


def test_the_sandbox_requests_no_accelerator_and_carries_only_the_pinned_inputs(tmp_path, model_publisher):
    task, volume, module = prepared_model(tmp_path, model_publisher, "matching")
    run_model(module, task, tmp_path / "receipts")
    sandbox = module.stub_modal.sandboxes[0]
    assert "gpu" not in sandbox.create_kwargs and sandbox.create_kwargs["cpu"] == 2
    assert sandbox.create_kwargs["command"] == ("sleep", "infinity")
    assert sandbox.create_kwargs["volumes"] == {"/model": volume}
    assert sandbox.create_kwargs["name"].startswith("rsibench-model-prepare-")
    assert [remote for _, remote in sandbox.copied] == ["/tmp/model-manifest.json", "/tmp/asset_verify.py"]
    assert sandbox.copied[0][0] == str(tmp_path / "model-manifest.json")
    assert sandbox.copied[1][0].endswith("harbor_envs/modal/asset_verify.py")
    command, workdir = sandbox.commands[0]
    assert command[:3] == ("python3", "-u", "-c") and workdir == "/tmp"
    assert "snapshot_download" in command[3] and "verify_assets" in command[3]
    assert module.stub_modal.images == [{"python_version": "3.12", "packages": ("huggingface_hub==1.27.0",)}]
    assert module.stub_modal.lookups == [{"name": "rsibench-test-model", "create_if_missing": True}]
    assert sandbox.terminated == 1 and sandbox.waited == [False]


def test_the_receipt_lands_in_the_default_workdir_when_none_is_given(tmp_path, model_publisher):
    task, _, module = prepared_model(tmp_path, model_publisher, "matching", root=tmp_path / "home")
    run_model(module, task, None)
    receipt = tmp_path / "home/.agents/workdir/modal-model-preparation/rsibench-test-model/receipt.json"
    assert json.loads(receipt.read_text())["stage"] == "verified"


def test_an_already_prepared_volume_skips_the_sandbox_entirely(tmp_path, model_publisher):
    manifest = frozen_manifest(WEIGHTS)
    task = model_contract(tmp_path, manifest)
    marker = readiness_for(tmp_path, WEIGHTS)
    volume = StubVolume("rsibench-test-model", {READY_FILE: json.dumps(marker).encode()})
    module = model_publisher(volume, publishes(volume, None))
    output = tmp_path / "receipts"
    run_model(module, task, output)
    assert module.stub_modal.sandboxes == []
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["stage"] == "already prepared" and receipt["readiness"] == marker
    assert "finished_at" not in receipt and not (output / "prepare.stdout").exists()


@pytest.mark.parametrize(
    "existing, message",
    [
        (b'{"verified": true, "manifest_sha256": "0"}', "different or unverified"),
        (b'{"verified": "yes"}', "different or unverified"),
        (b"", "not valid JSON"),
        (b"{", "not valid JSON"),
        (b"[]", "must be a JSON object"),
    ],
)
def test_a_volume_holding_other_weights_is_refused_before_the_sandbox_starts(
        tmp_path, model_publisher, existing, message):
    manifest = frozen_manifest(WEIGHTS)
    task = model_contract(tmp_path, manifest)
    volume = StubVolume("rsibench-test-model", {READY_FILE: existing})
    module = model_publisher(volume, publishes(volume, None))
    with pytest.raises(ValueError, match=message):
        run_model(module, task, tmp_path / "receipts")
    assert module.stub_modal.sandboxes == [] and volume.files[READY_FILE] == existing


@pytest.mark.parametrize(
    "overrides, extra, message",
    [
        ({}, {"manifest_sha256": "0" * 64}, "Runtime and frozen model manifest disagree"),
        ({}, {"repository": "org/other"}, "Runtime and frozen model manifest disagree"),
        ({}, {"revision": "b" * 40}, "Runtime and frozen model manifest disagree"),
        # The whole sentence: the freeze tool refuses a branch with a message carrying the same
        # clause, and a fragment of it would go on passing whatever this publisher said instead.
        ({"revision": "main"}, {}, "Hugging Face revision must be an immutable 40-digit commit"),
        ({"total_bytes": 1}, {}, "total_bytes does not match"),
    ],
    ids=["a_contract_pinning_another_manifest_digest",
         "a_contract_naming_another_repository",
         "a_contract_naming_another_revision",
         "a_manifest_frozen_at_a_branch_rather_than_a_commit",
         "a_manifest_whose_total_contradicts_its_own_files"],
)
def test_a_model_contract_that_does_not_match_its_manifest_never_opens_a_sandbox(
        tmp_path, model_publisher, overrides, extra, message):
    manifest = frozen_manifest(WEIGHTS, **overrides)
    task = model_contract(tmp_path, manifest, extra)
    volume = StubVolume("rsibench-test-model")
    module = model_publisher(volume, publishes(volume, None))
    with pytest.raises(ValueError, match=message):
        run_model(module, task, tmp_path / "receipts")
    assert module.stub_modal.sandboxes == [] and module.stub_modal.lookups == []


def test_a_failed_preparation_terminates_the_sandbox_and_keeps_its_logs(tmp_path, model_publisher):
    task, volume, module = prepared_model(tmp_path, model_publisher, None,
                                          stdout=("downloading\n",), returncode=9)
    output = tmp_path / "receipts"
    with pytest.raises(RuntimeError, match="Model preparation failed"):
        run_model(module, task, output)
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["returncode"] == 9 and receipt["stage"] == "cleanup"
    assert (output / "prepare.stdout").read_text() == "downloading\n"
    assert module.stub_modal.sandboxes[0].terminated == 1
    assert READY_FILE not in volume.files


def test_a_sandbox_failure_before_the_exec_still_leaves_a_receipt(tmp_path, model_publisher):
    manifest = frozen_manifest(WEIGHTS)
    task = model_contract(tmp_path, manifest)
    volume = StubVolume("rsibench-test-model")

    def behaviour(sandbox):
        raise RuntimeError("sandbox exec refused")

    module = model_publisher(volume, behaviour)
    output = tmp_path / "receipts"
    with pytest.raises(RuntimeError, match="sandbox exec refused"):
        run_model(module, task, output)
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["stage"] == "cleanup" and "returncode" not in receipt
    assert module.stub_modal.sandboxes[0].terminated == 1


@pytest.mark.parametrize(
    "published",
    [b'{"verified": true, "manifest_sha256": "0"}', b'{"verified": false}', b"", b"[]"],
)
def test_a_published_marker_that_does_not_attest_the_manifest_fails_the_run(
        tmp_path, model_publisher, published):
    task, _, module = prepared_model(tmp_path, model_publisher, published)
    with pytest.raises(RuntimeError, match="Published volume readiness did not match"):
        run_model(module, task, tmp_path / "receipts")


def test_a_run_that_publishes_nothing_at_all_fails_the_run(tmp_path, model_publisher):
    task, _, module = prepared_model(tmp_path, model_publisher, None)
    with pytest.raises(FileNotFoundError):
        run_model(module, task, tmp_path / "receipts")


def test_the_model_command_line_drives_one_preparation_and_honours_the_output_option(
        tmp_path, model_publisher, monkeypatch):
    task, _, module = prepared_model(tmp_path, model_publisher, "matching")
    output = tmp_path / "cli-receipts"
    monkeypatch.setattr(sys, "argv", ["prepare_modal_model.py", str(task), "--output", str(output)])
    module.main()
    assert json.loads((output / "receipt.json").read_text())["stage"] == "verified"


# --- Every refusal on the asset path, read back against the modules --------------------------


@pytest.mark.parametrize("module", [FREEZE, DATA, MODEL, VERIFY],
                         ids=["the_manifest_freezer", "the_data_publisher", "the_model_publisher",
                              "the_asset_verifier"])
def test_every_refusal_on_the_asset_path_is_driven_by_a_named_case(module):
    """What these modules refuse is the last check before a digest is pinned in a task contract or a
    readiness marker tells every later run a volume holds exactly those bytes, and each of the three
    tools is run by hand, so the sentence a refusal leads with is all its operator gets. The
    verifier is read the same way for the same reason: the model publisher copies that one file into
    a sandbox and runs it there against the frozen manifest, so its refusals reach that operator as
    one line of a captured receipt, with no traceback anyone kept. Every refusal is therefore driven
    here by a case named for the defect it plants, and read back against the module so a reworded or
    newly added refusal cannot ship undriven."""
    found = driven(rejections(module), named_cases(SUITE))

    assert found.read, f"{module} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}
