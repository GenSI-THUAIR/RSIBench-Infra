"""Targeted checks of verify/delivery/modal_inputs.py, the frozen input identity gate.

Arguments: none. A stub volume replaces `modal.Volume`, so the cases need neither the `modal` extra
nor a cloud credential; one case compares the stub surface against the installed `modal` and skips
when that extra is absent, and one runs the script as a subprocess against a stub `modal` module on
`PYTHONPATH` to cover the command line the verifier step actually invokes.

Why this exists: this script is the only place where evaluation data and tokenizer metadata are
bound to the SHA-256 manifest frozen in `tasks/<task>/runtimes/*.json` before a benchmark reads
them. A readiness marker that does not match the manifest, a short or substituted file, or a
silently skipped entry would let a scored run measure inputs that nobody pinned, so every refusal
is asserted together with the absence of the receipt that downstream steps trust.

Example:
  python3 -m pytest tests/test_modal_input_identity.py -q
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import types
from types import ModuleType
from unittest import mock

import pytest

from verify.resources import payload_file

SCRIPT = payload_file('modal_inputs.py')
ALLOWANCE = 128 * 1024 * 1024


class StubVolume:
    """Stream recorded file bytes the way `modal.Volume.read_file.aio` does."""

    def __init__(self, files: dict[str, bytes], *, chunk: int = 7) -> None:
        self.files = files
        self.chunk = chunk
        self.reads: list[str] = []
        self.read_file = types.SimpleNamespace(aio=self._stream)

    async def _stream(self, path: str):
        self.reads.append(path)
        if path not in self.files:
            raise FileNotFoundError(f"file not found on volume: {path}")
        data = self.files[path]
        for offset in range(0, len(data), self.chunk):
            yield data[offset:offset + self.chunk]


def stub_modal(volumes: dict[str, StubVolume]) -> ModuleType:
    module = ModuleType("modal")
    module.Volume = types.SimpleNamespace(from_name=lambda name: volumes[name])
    return module


def load_module(volumes: dict[str, StubVolume]) -> ModuleType:
    """Execute the payload with the stub bound to its `modal` import."""
    spec = importlib.util.spec_from_file_location("modal_inputs_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"modal": stub_modal(volumes)}):
        spec.loader.exec_module(module)
    return module


def marker(manifest: str, *, verified: bool = True) -> bytes:
    return json.dumps({"verified": verified, "manifest_sha256": manifest}).encode()


def listing(files: dict[str, bytes], declared: dict[str, int] | None = None) -> list[dict]:
    """Describe volume files the way a task runtime manifest does."""
    return [
        {
            "path": path,
            "bytes": (declared or {}).get(path, len(data)),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        for path, data in files.items()
    ]


def group(kind: str, volume: str, mount: Path, files: list[dict], manifest: str = "m1") -> dict:
    return {
        "kind": kind,
        "volume": volume,
        "mount": str(mount),
        "manifest_sha256": manifest,
        "files": files,
    }


def prepare(module: ModuleType, groups: list[dict], output: Path) -> None:
    asyncio.run(module.prepare({"inputs": groups}, output))


def test_receipt_records_the_identity_of_every_transferred_file(tmp_path, capsys):
    data = {
        ".rsibench-ready.json": marker("manifest-a"),
        "gsm8k/test.jsonl": b'{"q": 1}\n\n{"q": 2}\n',
        "nested/dir/config.json": b'{"model_type": "qwen3"}',
    }
    volume = StubVolume(data)
    module = load_module({"rsibench-data": volume})
    mount = tmp_path / "mnt/rsibench/data"
    files = listing({k: v for k, v in data.items() if k != ".rsibench-ready.json"})
    output = tmp_path / "inputs.json"

    prepare(module, [group("data", "rsibench-data", mount, files, "manifest-a")], output)

    assert (mount / "gsm8k/test.jsonl").read_bytes() == data["gsm8k/test.jsonl"]
    assert (mount / "nested/dir/config.json").read_bytes() == data["nested/dir/config.json"]
    receipt = json.loads(output.read_text())
    assert receipt["verified"] is True
    assert receipt["files"] == [
        {
            "path": str(mount / "gsm8k/test.jsonl"),
            "bytes": len(data["gsm8k/test.jsonl"]),
            "sha256": hashlib.sha256(data["gsm8k/test.jsonl"]).hexdigest(),
            "records": 2,  # the blank line is not a record
        },
        {
            "path": str(mount / "nested/dir/config.json"),
            "bytes": len(data["nested/dir/config.json"]),
            "sha256": hashlib.sha256(data["nested/dir/config.json"]).hexdigest(),
        },
    ]
    assert volume.reads[0] == ".rsibench-ready.json", "readiness is checked before any transfer"
    assert capsys.readouterr().out.count("verified ") == 2


def test_model_group_leaves_weight_files_on_the_volume(tmp_path):
    """Only metadata crosses into the CPU verifier step; weights stay on the mounted volume."""
    weights = {f"model-0000{index}{suffix}": b"W" * 32
               for index, suffix in enumerate((".safetensors", ".bin", ".pt", ".pth"))}
    data = {".rsibench-ready.json": marker("m1"), "tokenizer.json": b'{"vocab": {}}', **weights}
    volume = StubVolume(data)
    module = load_module({"rsibench-model": volume})
    mount = tmp_path / "model"
    files = listing({k: v for k, v in data.items() if k != ".rsibench-ready.json"})
    output = tmp_path / "inputs.json"

    prepare(module, [group("model", "rsibench-model", mount, files)], output)

    assert [record["path"] for record in json.loads(output.read_text())["files"]] == \
        [str(mount / "tokenizer.json")]
    assert volume.reads == [".rsibench-ready.json", "tokenizer.json"]
    assert sorted(path.name for path in mount.iterdir()) == ["tokenizer.json"]


def test_data_group_transfers_a_file_whose_suffix_looks_like_a_weight(tmp_path):
    """The weight filter is scoped to model groups, so evaluation data is never skipped by name."""
    data = {".rsibench-ready.json": marker("m1"), "frames/clip.bin": b"\x00\x01\x02\x03"}
    volume = StubVolume(data)
    module = load_module({"rsibench-data": volume})
    mount = tmp_path / "data"
    output = tmp_path / "inputs.json"

    prepare(module, [group("data", "rsibench-data", mount, listing({"frames/clip.bin": data["frames/clip.bin"]}))], output)

    assert (mount / "frames/clip.bin").read_bytes() == data["frames/clip.bin"]
    assert len(json.loads(output.read_text())["files"]) == 1


@pytest.mark.parametrize("readiness", [
    pytest.param(marker("m1", verified=False), id="not-verified"),
    pytest.param(json.dumps({"manifest_sha256": "m1"}).encode(), id="verified-flag-absent"),
    pytest.param(json.dumps({"verified": "true", "manifest_sha256": "m1"}).encode(), id="verified-is-a-string"),
    pytest.param(marker("stale-manifest"), id="manifest-digest-mismatch"),
])
def test_readiness_marker_must_match_the_frozen_manifest(tmp_path, readiness):
    payload = b'{"q": 1}\n'
    volume = StubVolume({".rsibench-ready.json": readiness, "test.jsonl": payload})
    module = load_module({"rsibench-data": volume})
    mount = tmp_path / "data"
    output = tmp_path / "inputs.json"

    with pytest.raises(ValueError, match="readiness does not match frozen manifest"):
        prepare(module, [group("data", "rsibench-data", mount, listing({"test.jsonl": payload}))], output)

    assert volume.reads == [".rsibench-ready.json"], "no file is transferred before readiness holds"
    assert not output.exists()
    assert not mount.exists()


def test_transfer_allowance_is_bounded_for_a_data_group(tmp_path):
    """A manifest that claims more than the metadata allowance is refused before any read."""
    volume = StubVolume({".rsibench-ready.json": marker("m1"), "huge.jsonl": b"x"})
    module = load_module({"rsibench-data": volume})
    files = [{"path": "huge.jsonl", "bytes": ALLOWANCE + 1, "sha256": "0" * 64}]
    output = tmp_path / "inputs.json"

    with pytest.raises(ValueError, match="exceeds the bounded metadata/data allowance"):
        prepare(module, [group("data", "rsibench-data", tmp_path / "data", files)], output)

    assert volume.reads == [".rsibench-ready.json"]
    assert not output.exists()


def test_allowance_is_measured_after_the_weight_filter(tmp_path):
    """A model group stays inside the allowance because its weights are never transferred."""
    metadata = b'{"vocab": {}}'
    volume = StubVolume({".rsibench-ready.json": marker("m1"), "tokenizer.json": metadata})
    module = load_module({"rsibench-model": volume})
    files = [
        {"path": "model-00001.safetensors", "bytes": 64 * 1024 ** 3, "sha256": "0" * 64},
        *listing({"tokenizer.json": metadata}),
    ]
    output = tmp_path / "inputs.json"

    prepare(module, [group("model", "rsibench-model", tmp_path / "model", files)], output)

    assert [record["bytes"] for record in json.loads(output.read_text())["files"]] == [len(metadata)]


@pytest.mark.parametrize("corruption", ["substituted-content", "short-declaration"])
def test_content_that_does_not_match_the_manifest_is_rejected(tmp_path, corruption):
    payload = b'{"q": "frozen question"}\n'
    files = listing({"test.jsonl": payload})
    if corruption == "substituted-content":
        volume = StubVolume({".rsibench-ready.json": marker("m1"), "test.jsonl": b'{"q": "other"}\n' + b" " * 10})
    else:
        volume = StubVolume({".rsibench-ready.json": marker("m1"), "test.jsonl": payload})
        files[0]["bytes"] = len(payload) - 1
    module = load_module({"rsibench-data": volume})
    mount = tmp_path / "data"
    output = tmp_path / "inputs.json"

    with pytest.raises(ValueError, match="Input content mismatch: test.jsonl"):
        prepare(module, [group("data", "rsibench-data", mount, files)], output)

    assert not output.exists(), "a receipt is never written for an unverified input set"
    assert (mount / "test.jsonl").exists(), "the refusal leaves the transferred bytes in place"


def test_file_absent_from_the_volume_is_not_silently_skipped(tmp_path):
    volume = StubVolume({".rsibench-ready.json": marker("m1")})
    module = load_module({"rsibench-data": volume})
    output = tmp_path / "inputs.json"
    files = [{"path": "test.jsonl", "bytes": 9, "sha256": "0" * 64}]

    with pytest.raises(FileNotFoundError):
        prepare(module, [group("data", "rsibench-data", tmp_path / "data", files)], output)

    assert not output.exists()


def test_receipt_is_withheld_until_every_group_is_verified(tmp_path):
    """One bad group voids the whole receipt, even when an earlier group verified cleanly."""
    good = {".rsibench-ready.json": marker("m1"), "test.jsonl": b'{"q": 1}\n'}
    volumes = {
        "rsibench-data": StubVolume(good),
        "rsibench-model": StubVolume({".rsibench-ready.json": marker("rotated")}),
    }
    module = load_module(volumes)
    mount = tmp_path / "data"
    output = tmp_path / "inputs.json"
    groups = [
        group("data", "rsibench-data", mount, listing({"test.jsonl": good["test.jsonl"]})),
        group("model", "rsibench-model", tmp_path / "model", listing({})),
    ]

    with pytest.raises(ValueError, match="readiness does not match frozen manifest"):
        prepare(module, groups, output)

    assert (mount / "test.jsonl").exists(), "the first group did transfer"
    assert not output.exists(), "but nothing downstream may read a partial receipt"


def test_command_line_writes_the_receipt_for_a_runtime_manifest(tmp_path):
    """Cover the entry point the verifier step runs: `python3 modal_inputs.py runtime.json out.json`."""
    payload = b'{"q": 1}\n'
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "modal.py").write_text(textwrap.dedent(f'''
        """Stub of the modal volume surface for an offline command-line check."""
        import types


        class _Volume:
            @staticmethod
            def from_name(name):
                assert name == "rsibench-data", name
                return _Instance()


        class _Instance:
            def __init__(self):
                self.read_file = types.SimpleNamespace(aio=self._stream)

            async def _stream(self, path):
                files = {{
                    ".rsibench-ready.json": {marker("m1")!r},
                    "test.jsonl": {payload!r},
                }}
                yield files[path]


        Volume = _Volume
    ''').lstrip())
    runtime = tmp_path / "runtime.json"
    mount = tmp_path / "data"
    runtime.write_text(json.dumps({
        "inputs": [group("data", "rsibench-data", mount, listing({"test.jsonl": payload}))],
    }))
    output = tmp_path / "inputs.json"

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(runtime), str(output)],
        capture_output=True, text=True, check=False,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(stub), "HOME": str(tmp_path)},
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert (mount / "test.jsonl").read_bytes() == payload


def test_stub_matches_the_installed_modal_volume_surface():
    """The stub may only promise what the real client offers, or these checks prove nothing."""
    modal = pytest.importorskip("modal", reason="the modal extra is not installed")
    assert callable(modal.Volume.from_name)
    assert hasattr(modal.Volume.read_file, "aio"), "the payload streams through the async variant"
    stub = StubVolume({})
    assert hasattr(stub.read_file, "aio")
