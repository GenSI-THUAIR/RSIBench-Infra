"""First-run weight fetching and the command line of the standalone asset preparation script.

`verify/standalone/prepare_assets.py` is the first thing a self-hosted run executes: the standalone
bundle ships it as `/tests/prepare_assets.py` and the Harbor Hub task image as
`/opt/rsibench/prepare_assets.py`. The cache-reuse and refusal paths are covered by
`test_standalone_boundaries.py`; what is checked here is the branch that actually fetches a pinned
revision, and the entry point that drives both halves.

Everything runs offline. `huggingface_hub` is replaced by a stub module that materializes the
manifest files locally, so no case resolves a real repository or opens a socket; the only case that
imports the real package inspects its signature and skips when it is absent.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types
from unittest.mock import patch

import pytest

from tests.test_standalone_boundaries import (REPO_ID, REVISION, cache_dir_for, manifest_digest,
                                              model_manifest, ready_marker, sample_contents,
                                              staged_data)
from verify.standalone import prepare_assets

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "verify/standalone/prepare_assets.py"
HUB_SWITCHES = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


@pytest.fixture(autouse=True)
def clean_asset_environment(monkeypatch):
    """Keep every case independent of the asset knobs a developer may have exported."""
    for name in (
        "RSIBENCH_VERIFY_WORKERS",
        "RSIBENCH_MODEL_CACHE_DIR",
        "RSIBENCH_OFFLINE",
        "RSIBENCH_HF_WORKERS",
        *HUB_SWITCHES,
    ):
        monkeypatch.delenv(name, raising=False)


class FakeHub:
    """Stand-in for `huggingface_hub`, recording how the preparation script calls it."""

    def __init__(self, contents: dict[str, bytes] | None = None, failure: Exception | None = None):
        self.contents = contents
        self.failure = failure
        self.calls: list[dict] = []
        self.switches: list[dict[str, str | None]] = []

    def snapshot_download(self, **kwargs) -> str:
        self.calls.append(kwargs)
        self.switches.append({name: os.environ.get(name) for name in HUB_SWITCHES})
        if self.failure is not None:
            raise self.failure
        local_dir = Path(kwargs["local_dir"])
        for rel, data in (self.contents or {}).items():
            target = local_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return str(local_dir)


@pytest.fixture
def hub(monkeypatch):
    """Install a stub `huggingface_hub` for the module-local import of the download branch."""

    def install(contents: dict[str, bytes] | None = None, failure: Exception | None = None) -> FakeHub:
        stub = FakeHub(contents, failure)
        module = types.ModuleType("huggingface_hub")
        module.snapshot_download = stub.snapshot_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", module)
        return stub

    return install


def pending_model(tmp_path: Path, count: int = 3) -> tuple[Path, dict[str, bytes]]:
    """Freeze a manifest for weights that exist nowhere yet, so a run has to fetch them."""
    contents = sample_contents(count)
    manifest_path = model_manifest(tmp_path / "model-manifest.json", contents, tmp_path / "frozen")
    return manifest_path, contents


# --------------------------------------------------------------------------------------------
# Fetching a pinned revision
# --------------------------------------------------------------------------------------------


def test_a_first_run_fetches_the_pinned_revision_and_verifies_it(hub, tmp_path, capsys):
    manifest_path, contents = pending_model(tmp_path)
    stub = hub(contents)
    target = tmp_path / "mnt/model"

    receipt = prepare_assets.prepare_model(manifest_path, target)

    assert receipt == {
        "status": "downloaded",
        "repository": REPO_ID,
        "revision": REVISION,
        "path": str(target),
        "manifest_sha256": manifest_digest(manifest_path),
    }
    assert stub.calls == [
        {
            "repo_id": REPO_ID,
            "revision": REVISION,
            "local_dir": str(target),
            "allow_patterns": sorted(contents),
            "max_workers": 8,
        }
    ]
    out = capsys.readouterr().out
    # Verification runs on what the fetch produced, never on the promise that it ran.
    assert out.index("[model] downloading") < out.index("[model] verified 3/3")
    assert f"{REPO_ID}@{REVISION} (3 files, 0.00 GB) -> {target}" in out
    for rel, data in contents.items():
        assert (target / rel).read_bytes() == data


def test_the_readiness_marker_records_the_fetched_identity(hub, tmp_path):
    manifest_path, contents = pending_model(tmp_path)
    hub(contents)
    target = tmp_path / "mnt/model"

    prepare_assets.prepare_model(manifest_path, target)

    assert json.loads((target / ".rsibench-ready.json").read_text()) == {
        "verified": True,
        "repository": REPO_ID,
        "revision": REVISION,
        "manifest_sha256": manifest_digest(manifest_path),
        "file_count": 3,
        "total_bytes": sum(len(data) for data in contents.values()),
    }


def test_only_the_manifest_files_are_requested(hub, tmp_path):
    contents = {"config.json": b"{}", "weights/shard-00.bin": b"payload-00"}
    manifest_path = model_manifest(tmp_path / "model-manifest.json", contents, tmp_path / "frozen")
    stub = hub(contents)

    prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")

    assert stub.calls[0]["allow_patterns"] == ["config.json", "weights/shard-00.bin"]


@pytest.mark.parametrize(("configured", "expected"), [(None, 8), ("1", 1), ("16", 16)])
def test_the_fetch_concurrency_knob_is_forwarded(configured, expected, hub, monkeypatch, tmp_path):
    if configured is not None:
        monkeypatch.setenv("RSIBENCH_HF_WORKERS", configured)
    manifest_path, contents = pending_model(tmp_path)
    stub = hub(contents)

    prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")

    assert stub.calls[0]["max_workers"] == expected


def test_an_unusable_fetch_concurrency_value_stops_the_run(hub, monkeypatch, tmp_path):
    monkeypatch.setenv("RSIBENCH_HF_WORKERS", "many")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    manifest_path, contents = pending_model(tmp_path)
    stub = hub(contents)
    target = tmp_path / "mnt/model"

    with pytest.raises(ValueError, match="invalid literal for int"):
        prepare_assets.prepare_model(manifest_path, target)

    assert stub.calls == []
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert not (target / ".rsibench-ready.json").exists()


@pytest.mark.parametrize("damage", ["incomplete", "corrupt"])
def test_a_fetch_that_misses_the_manifest_is_not_marked_ready(damage, hub, tmp_path):
    manifest_path, contents = pending_model(tmp_path)
    delivered = dict(contents)
    if damage == "incomplete":
        delivered.pop("shard-01.bin")
        expected: type[Exception] = FileNotFoundError
        message = r"model: missing file .*shard-01.bin"
    else:
        # Same length, different bytes: only the digest can catch this.
        delivered["shard-01.bin"] = b"PAYLOAD-01"
        expected, message = ValueError, r"model: SHA-256 mismatch for shard-01.bin"
    hub(delivered)
    target = tmp_path / "mnt/model"

    with pytest.raises(expected, match=message):
        prepare_assets.prepare_model(manifest_path, target)

    assert not (target / ".rsibench-ready.json").exists()


def test_a_manifest_without_a_byte_total_stops_before_the_fetch(hub, tmp_path):
    manifest_path, contents = pending_model(tmp_path)
    manifest = json.loads(manifest_path.read_text())
    del manifest["total_bytes"]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    stub = hub(contents)

    with pytest.raises(KeyError, match="total_bytes"):
        prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")

    assert stub.calls == []


# --------------------------------------------------------------------------------------------
# The Hugging Face offline switches
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "yes"])
def test_the_hub_offline_switches_are_cleared_for_the_fetch_and_restored(
    value, hub, monkeypatch, tmp_path
):
    for name in HUB_SWITCHES:
        monkeypatch.setenv(name, value)
    manifest_path, contents = pending_model(tmp_path)
    stub = hub(contents)

    prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")

    # An exported hub switch must not turn a requested fetch into a confusing cache miss, and the
    # surrounding evaluation keeps the environment it started with.
    assert stub.switches == [{name: None for name in HUB_SWITCHES}]
    assert all(os.environ[name] == value for name in HUB_SWITCHES)


def test_the_hub_offline_switches_are_restored_after_a_failed_fetch(hub, monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    manifest_path, _ = pending_model(tmp_path)
    hub(failure=RuntimeError("connection reset"))

    with pytest.raises(RuntimeError, match="connection reset"):
        prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")

    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert "TRANSFORMERS_OFFLINE" not in os.environ


def test_absent_hub_offline_switches_are_not_invented(hub, tmp_path):
    manifest_path, contents = pending_model(tmp_path)
    hub(contents)

    prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")

    assert all(name not in os.environ for name in HUB_SWITCHES)


# --------------------------------------------------------------------------------------------
# The persistent cache
# --------------------------------------------------------------------------------------------


def test_a_fetch_into_the_cache_links_the_mount_and_keeps_the_marker_in_the_cache(
    hub, monkeypatch, tmp_path
):
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("RSIBENCH_MODEL_CACHE_DIR", str(cache_root))
    manifest_path, contents = pending_model(tmp_path)
    stub = hub(contents)
    target = tmp_path / "mnt/model"

    receipt = prepare_assets.prepare_model(manifest_path, target)

    cache_dir = cache_dir_for(cache_root)
    assert receipt["status"] == "downloaded"
    assert stub.calls[0]["local_dir"] == str(cache_dir)
    assert target.is_symlink() and target.resolve() == cache_dir.resolve()
    assert (cache_dir / ".rsibench-ready.json").is_file()


def test_the_cache_key_pins_the_repository_and_the_short_revision(hub, monkeypatch, tmp_path):
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("RSIBENCH_MODEL_CACHE_DIR", str(cache_root))
    other_revision = "b" * 40
    contents = sample_contents(2)
    first = model_manifest(tmp_path / "first.json", contents, tmp_path / "frozen")
    second = model_manifest(
        tmp_path / "second.json", contents, tmp_path / "frozen", revision=other_revision
    )
    stub = hub(contents)

    prepare_assets.prepare_model(first, tmp_path / "mnt/first")
    prepare_assets.prepare_model(second, tmp_path / "mnt/second")

    expected = [
        str(cache_root / f"rsibench--demo-model--{REVISION[:12]}"),
        str(cache_root / f"rsibench--demo-model--{other_revision[:12]}"),
    ]
    # A revision bump never reuses the weights of the revision it replaces.
    assert [call["local_dir"] for call in stub.calls] == expected
    assert sorted(path.name for path in cache_root.iterdir()) == sorted(
        Path(path).name for path in expected
    )


def test_a_second_run_reports_a_cache_hit_without_fetching(hub, monkeypatch, tmp_path, capsys):
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("RSIBENCH_MODEL_CACHE_DIR", str(cache_root))
    manifest_path, contents = pending_model(tmp_path)
    hub(contents)
    prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/first")
    capsys.readouterr()
    refusing = hub(failure=AssertionError("a verified cache must not be fetched again"))

    receipt = prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/second")

    # The receipt is the only record of whether a scored run reached the network.
    assert receipt["status"] == "cached"
    assert refusing.calls == []
    assert "[model-cache] verified 3/3" in capsys.readouterr().out


def test_a_cache_hit_does_not_need_the_hub_package(monkeypatch, tmp_path):
    cache_root = tmp_path / "cache"
    cache_dir = cache_dir_for(cache_root)
    manifest_path = model_manifest(tmp_path / "model-manifest.json", sample_contents(3), cache_dir)
    ready_marker(cache_dir, manifest_path)
    monkeypatch.setenv("RSIBENCH_MODEL_CACHE_DIR", str(cache_root))

    with patch.dict(sys.modules, {"huggingface_hub": None}):
        receipt = prepare_assets.prepare_model(manifest_path, tmp_path / "mnt/model")

    assert receipt["status"] == "cached"


def test_a_fetch_without_the_hub_package_fails_before_marking_anything_ready(tmp_path):
    manifest_path, _ = pending_model(tmp_path)
    target = tmp_path / "mnt/model"

    with patch.dict(sys.modules, {"huggingface_hub": None}):
        with pytest.raises(ImportError):
            prepare_assets.prepare_model(manifest_path, target)

    assert not (target / ".rsibench-ready.json").exists()


def test_the_hub_entry_point_accepts_the_forwarded_arguments():
    hub_module = pytest.importorskip(
        "huggingface_hub", reason="the fetch argument names are checked against the real package"
    )

    import inspect

    parameters = inspect.signature(hub_module.snapshot_download).parameters
    assert {"repo_id", "revision", "local_dir", "allow_patterns", "max_workers"} <= set(parameters)


# --------------------------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------------------------


def run_cli(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["prepare_assets.py", *argv])
    prepare_assets.main()


def printed_receipt(printed: str) -> dict:
    """Return the receipt object that follows the progress lines on standard output."""
    return json.loads(printed[printed.index("{\n"):])


def test_the_command_line_prepares_data_and_model_and_prints_one_receipt(
    hub, monkeypatch, tmp_path, capsys
):
    data_manifest, data_source, data_mount = staged_data(tmp_path)
    weights = tmp_path / "mnt/model"
    manifest_path, contents = pending_model(tmp_path, count=2)
    hub(contents)

    run_cli(
        monkeypatch,
        "--model-manifest", str(manifest_path),
        "--model-dir", str(weights),
        "--data-manifest", str(data_manifest),
        "--data-source", str(data_source),
        "--data-mount", str(data_mount),
    )

    receipt = printed_receipt(capsys.readouterr().out)
    assert list(receipt) == ["data", "model"]
    assert receipt["data"] == {
        "status": "linked",
        "mount": str(data_mount),
        "manifest_sha256": manifest_digest(data_manifest),
    }
    assert receipt["model"]["status"] == "downloaded"
    assert receipt["model"]["path"] == str(weights)


def test_the_command_line_skips_the_model_on_request(monkeypatch, tmp_path, capsys):
    data_manifest, data_source, data_mount = staged_data(tmp_path)

    def refuse(*args, **kwargs):
        raise AssertionError("--skip-model must not prepare weights")

    monkeypatch.setattr(prepare_assets, "prepare_model", refuse)

    run_cli(
        monkeypatch,
        "--model-manifest", str(tmp_path / "absent-manifest.json"),
        "--model-dir", str(tmp_path / "mnt/model"),
        "--data-manifest", str(data_manifest),
        "--data-source", str(data_source),
        "--data-mount", str(data_mount),
        "--skip-model",
    )

    receipt = printed_receipt(capsys.readouterr().out)
    assert list(receipt) == ["data"]
    assert receipt["data"]["status"] == "linked"


def test_the_command_line_prepares_only_the_model_when_no_data_argument_is_given(
    monkeypatch, tmp_path, capsys
):
    weights = tmp_path / "mnt/model"
    manifest_path = model_manifest(tmp_path / "model-manifest.json", sample_contents(2), weights)

    def refuse(*args, **kwargs):
        raise AssertionError("a model-only invocation must not touch the data mount")

    monkeypatch.setattr(prepare_assets, "prepare_data", refuse)

    # The shape the Harbor Hub image wraps as `rsibench-prepare-model`.
    run_cli(monkeypatch, "--model-manifest", str(manifest_path), "--model-dir", str(weights))

    receipt = printed_receipt(capsys.readouterr().out)
    assert list(receipt) == ["model"]
    assert receipt["model"]["status"] == "existing"


@pytest.mark.parametrize(
    "given",
    [
        ("--data-manifest",),
        ("--data-source",),
        ("--data-mount",),
        ("--data-manifest", "--data-source"),
        ("--data-manifest", "--data-mount"),
        ("--data-source", "--data-mount"),
    ],
)
def test_the_command_line_rejects_a_partial_data_argument_set(given, monkeypatch, tmp_path, capsys):
    data_manifest, data_source, data_mount = staged_data(tmp_path)
    values = {
        "--data-manifest": str(data_manifest),
        "--data-source": str(data_source),
        "--data-mount": str(data_mount),
    }
    argv = ["--model-manifest", str(tmp_path / "model-manifest.json"), "--model-dir", str(tmp_path / "mnt/model")]
    for name in given:
        argv += [name, values[name]]

    def refuse(*args, **kwargs):
        raise AssertionError("a partial data argument set must be rejected before staging")

    monkeypatch.setattr(prepare_assets, "prepare_data", refuse)
    monkeypatch.setattr(prepare_assets, "prepare_model", refuse)

    with pytest.raises(SystemExit) as exit_status:
        run_cli(monkeypatch, *argv)

    assert exit_status.value.code == 2
    error = capsys.readouterr().err
    assert "staging evaluation data needs --data-manifest, --data-source, and --data-mount" in error
    for name in values:
        assert (name in error.rsplit("missing:", 1)[-1]) is (name not in given)
    assert not data_mount.exists()


@pytest.mark.parametrize("omitted", ["--model-manifest", "--model-dir"])
def test_the_command_line_requires_both_model_arguments(omitted, monkeypatch, tmp_path, capsys):
    argv = {
        "--model-manifest": str(tmp_path / "model-manifest.json"),
        "--model-dir": str(tmp_path / "mnt/model"),
    }
    del argv[omitted]

    with pytest.raises(SystemExit) as exit_status:
        run_cli(monkeypatch, *[part for item in argv.items() for part in item])

    assert exit_status.value.code == 2
    assert omitted in capsys.readouterr().err


# --------------------------------------------------------------------------------------------
# The bundled script
# --------------------------------------------------------------------------------------------


def run_script(*argv: str) -> subprocess.CompletedProcess:
    """Run the file the bundle ships, without the repository on the import path."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("RSIBENCH_")}
    environment.pop("PYTHONPATH", None)
    return subprocess.run(
        [sys.executable, str(SOURCE), *argv],
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
    )


def test_the_bundled_script_stages_data_on_its_own(tmp_path):
    data_manifest, data_source, data_mount = staged_data(tmp_path)

    done = run_script(
        "--model-manifest", str(tmp_path / "never-read.json"),
        "--model-dir", str(tmp_path / "mnt/model"),
        "--data-manifest", str(data_manifest),
        "--data-source", str(data_source),
        "--data-mount", str(data_mount),
        "--skip-model",
    )

    assert done.returncode == 0, done.stderr
    assert printed_receipt(done.stdout)["data"]["status"] == "linked"
    assert (data_mount / ".rsibench-ready.json").is_file()


def test_the_bundled_script_reports_a_partial_data_argument_set(tmp_path):
    data_manifest, _, _ = staged_data(tmp_path)

    done = run_script(
        "--model-manifest", str(tmp_path / "never-read.json"),
        "--model-dir", str(tmp_path / "mnt/model"),
        "--data-manifest", str(data_manifest),
        "--skip-model",
    )

    assert done.returncode == 2
    assert "missing: --data-source, --data-mount" in done.stderr


# --------------------------------------------------------------------------------------------
# The documented receipt
# --------------------------------------------------------------------------------------------


def test_the_documented_receipt_statuses_match_the_script():
    source = SOURCE.read_text()
    emitted = set(re.findall(r'"status": "([a-z]+)"', source))
    emitted |= set(re.findall(r'^\s+status = "([a-z]+)"', source, re.MULTILINE))
    guide = (ROOT / "docs/standalone.md").read_text()
    table = guide.split("| Receipt `status` |", 1)[1].split("\n\n", 1)[0]
    documented = set(re.findall(r"^\| `([a-z]+)` \|", table, re.MULTILINE))

    assert emitted == {"existing", "cached", "downloaded", "ready", "linked"}
    assert documented == emitted
