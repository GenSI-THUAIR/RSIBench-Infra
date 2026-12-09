"""Offline checks for chunked, resumable trajectory transfers over the exec channel.

A single whole-file base64 command stops fitting the exec channel response once an agent log
passes a few megabytes, which made live collection of long sessions fail permanently. These
tests pin the bounded per-command payload, boundary-aligned resume, partial-read recovery, and
the status measurement that keeps a growing log stable during a multi-request transfer.

Fixtures are temporary files only; no remote platform, GPU, or network access is involved.

Example:
    python -m pytest tests/test_trajectory_chunked_transfer.py -q
"""

from __future__ import annotations

import hashlib
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harbor.environments.base import ExecResult
from harbor_envs.abstract_mlplat import trajectory as trajectory_module
from harbor_envs.abstract_mlplat.trajectory import (
    _RawArchive,
    _archived_origin_bytes,
    _decode_chunk,
    _parse_remote_status,
    _remote_status_command,
)
from tests.test_agent_trajectory_collectors import (
    LocalSyncEnvironment,
    _codex_lines,
    _jsonl,
    transfer_target,
)

_REMOTE = "/tmp/codex-home/sessions/2026/09/01/rollout-0.jsonl"
# Modal rejects oversized exec responses well before a megabyte of base64 text.
_CHANNEL_PAYLOAD_LIMIT = 1024 * 1024


def _codex_log(padding: int = 0) -> bytes:
    """Build one native codex rollout, padding the tool output to reach a target file size."""
    lines = _codex_lines(0)
    lines[-1]["payload"]["output"] += "x" * padding
    return _jsonl(lines)


def _chunk_index(command: str) -> int:
    """Return the chunk index a transfer command reads."""
    return int(shlex.split(command)[3].removeprefix("skip="))


def _is_status(command: str) -> bool:
    """Report whether a command measures a remote source instead of transferring a chunk."""
    return command.startswith("size=$(")


class LimitedChannelEnvironment(LocalSyncEnvironment):
    """Exec channel that rejects any response above the platform payload limit."""

    def __init__(self, root: Path) -> None:
        """Track every transfer response size so the test can assert the bound directly."""
        super().__init__(root)
        self.payloads: list[int] = []

    async def _exec_cmd_platform(self, command: str, **kwargs: object) -> ExecResult:
        """Run the command locally, then drop the response when it exceeds the limit."""
        result = await super()._exec_cmd_platform(command, **kwargs)
        if transfer_target(command) is not None:
            self.payloads.append(len(result.stdout or ""))
        if len(result.stdout or "") > _CHANNEL_PAYLOAD_LIMIT:
            return ExecResult(return_code=1, stderr="response payload too large")
        return result


class FlakyChunkEnvironment(LocalSyncEnvironment):
    """Exec channel that drops specific chunk requests once, then behaves normally."""

    def __init__(self, root: Path, *, drop_chunks: set[int]) -> None:
        """Record which chunk indices fail on their first request."""
        super().__init__(root)
        self.drop_chunks = set(drop_chunks)

    async def _exec_cmd_platform(self, command: str, **kwargs: object) -> ExecResult:
        """Fail the configured chunk requests once before delegating to the local shell."""
        if transfer_target(command) is not None:
            index = _chunk_index(command)
            if index in self.drop_chunks:
                self.drop_chunks.discard(index)
                return ExecResult(return_code=1, stderr=f"chunk {index} dropped")
        return await super()._exec_cmd_platform(command, **kwargs)


class GrowingSourceEnvironment(LocalSyncEnvironment):
    """Exec channel that appends to the remote log right after it has been measured."""

    def __init__(self, root: Path, *, growth: bytes) -> None:
        """Append *growth* exactly once, after the first status measurement."""
        super().__init__(root)
        self.growth = growth

    async def _exec_cmd_platform(self, command: str, **kwargs: object) -> ExecResult:
        """Simulate an agent that keeps writing while the transfer is in flight."""
        result = await super()._exec_cmd_platform(command, **kwargs)
        if _is_status(command) and self.growth:
            path = self.pod / _REMOTE.lstrip("/")
            with path.open("ab") as handle:
                handle.write(self.growth)
            self.growth = b""
        return result


class TransferCommandTest(unittest.TestCase):
    """Command text and response parsing, verified against real coreutils behaviour."""

    def test_status_command_reports_measured_prefix_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rollout.jsonl"
            path.write_bytes(b"a" * 100)
            for growth in (b"", b"b" * 50):
                with self.subTest(growth=len(growth)):
                    with path.open("ab") as handle:
                        handle.write(growth)
                    completed = subprocess.run(
                        ["bash", "-c", _remote_status_command(str(path))],
                        capture_output=True,
                        check=True,
                        text=True,
                    )
                    digest, size = _parse_remote_status(str(path), completed.stdout)
                    expected = path.read_bytes()
                    self.assertEqual(size, len(expected))
                    self.assertEqual(digest, hashlib.sha256(expected).hexdigest())

    def test_status_command_fails_for_missing_source(self) -> None:
        completed = subprocess.run(
            ["bash", "-c", _remote_status_command("/nonexistent/rollout.jsonl")],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(completed.returncode, 0)

    def test_status_parsing_ignores_transport_noise(self) -> None:
        digest = hashlib.sha256(b"payload").hexdigest()
        stdout = f"transport chatter\n\n4096\n{digest}  -\n\n"
        self.assertEqual(_parse_remote_status(_REMOTE, stdout), (digest, 4096))

    def test_status_parsing_rejects_incomplete_response(self) -> None:
        digest = hashlib.sha256(b"payload").hexdigest()
        for stdout in ("", "4096\n", f"{digest}  -\n", "4096\nnot-a-digest  -\n"):
            with (
                self.subTest(stdout=repr(stdout)),
                self.assertRaisesRegex(RuntimeError, "Invalid trajectory status"),
            ):
                _parse_remote_status(_REMOTE, stdout)

    def test_chunk_payload_decoding_and_missing_payload(self) -> None:
        self.assertEqual(_decode_chunk(_REMOTE, 0, "aGVsbG8=\n"), b"hello")
        self.assertEqual(_decode_chunk(_REMOTE, 0, "banner line\naGVsbG8=\n"), b"hello")
        for stdout in ("", "\n", "banner line\n"):
            with (
                self.subTest(stdout=repr(stdout)),
                self.assertRaisesRegex(RuntimeError, "no payload"),
            ):
                _decode_chunk(_REMOTE, 3, stdout)


class ArchivedPrefixTest(unittest.TestCase):
    """Only bytes an origin itself contributed may seed an incremental transfer."""

    def test_prefix_is_scoped_to_the_contributing_origin(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = _RawArchive(Path(directory), "trial")
            archive.store("codex", "rollout.jsonl", b"first\n", "live")
            self.assertEqual(
                _archived_origin_bytes(archive, "codex:rollout.jsonl", "live"), b"first\n"
            )
            self.assertEqual(
                _archived_origin_bytes(archive, "codex:rollout.jsonl", "download:x"), b""
            )
            self.assertEqual(_archived_origin_bytes(archive, "codex:absent", "live"), b"")
            # A newer origin owns the archived bytes; the older origin must transfer in full.
            archive.store("codex", "rollout.jsonl", b"first\nsecond\n", "download:x")
            self.assertEqual(
                _archived_origin_bytes(archive, "codex:rollout.jsonl", "live"), b""
            )

    def test_corrupted_archive_file_is_not_reused_as_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = _RawArchive(Path(directory), "trial")
            archive.store("codex", "rollout.jsonl", b"first\n", "live")
            (archive.root / "codex/rollout.jsonl").write_bytes(b"tampered\n")
            self.assertEqual(
                _archived_origin_bytes(archive, "codex:rollout.jsonl", "live"), b""
            )


class ChunkedTransferTest(unittest.IsolatedAsyncioTestCase):
    """Large logs must sync over bounded requests and resume on the chunk boundary."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def _archived(self, environment: LocalSyncEnvironment) -> bytes:
        """Read back the single archived raw source for assertions."""
        manifest = environment.manifest()
        entry = next(iter(manifest["sources"].values()))
        path = (
            environment.trial_paths.agent_dir / "trajectory-raw" / entry["raw_path"]
        )
        raw = path.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])
        return raw

    async def test_multi_megabyte_log_syncs_within_the_payload_limit(self) -> None:
        raw = _codex_log(padding=3 * 1024 * 1024)
        environment = LimitedChannelEnvironment(self.root)
        environment.remote_file(_REMOTE, raw)

        await environment.finalize_trajectory_sync(strict=True)

        self.assertEqual(self._archived(environment), raw)
        self.assertEqual(len(environment.trajectory().steps), 2)
        chunks = [
            _chunk_index(command)
            for command in environment.commands
            if transfer_target(command) == _REMOTE
        ]
        expected = -(-len(raw) // trajectory_module._TRANSFER_CHUNK_BYTES)
        self.assertEqual(chunks, list(range(expected)))
        self.assertGreater(expected, 1)
        self.assertLessEqual(max(environment.payloads), _CHANNEL_PAYLOAD_LIMIT)
        # The whole-file transfer that the limited channel rejects must be gone for good.
        self.assertFalse(
            [
                command
                for command in environment.commands
                if command.startswith("base64 -w0")
            ]
        )

    async def test_appended_log_transfers_only_the_new_chunks(self) -> None:
        with patch.object(trajectory_module, "_TRANSFER_CHUNK_BYTES", 512):
            first = _codex_log(padding=1200)
            environment = LocalSyncEnvironment(self.root)
            environment.remote_file(_REMOTE, first)
            await environment.finalize_trajectory_sync(strict=True)
            baseline = len(environment.commands)

            grown = first + _jsonl(
                [{"type": "event_msg", "payload": {"type": "task_complete"}}]
            )
            environment.remote_file(_REMOTE, grown)
            await environment.finalize_trajectory_sync(strict=True)

            self.assertEqual(self._archived(environment), grown)
            resumed = [
                _chunk_index(command)
                for command in environment.commands[baseline:]
                if transfer_target(command) == _REMOTE
            ]
            boundary = len(first) // 512
            self.assertEqual(resumed, list(range(boundary, -(-len(grown) // 512))))
            self.assertGreater(boundary, 1)

    async def test_unchanged_log_is_not_transferred_again(self) -> None:
        with patch.object(trajectory_module, "_TRANSFER_CHUNK_BYTES", 512):
            environment = LocalSyncEnvironment(self.root)
            environment.remote_file(_REMOTE, _codex_log(padding=1200))
            await environment.finalize_trajectory_sync(strict=True)
            baseline = len(environment.commands)

            await environment.finalize_trajectory_sync(strict=True)

            self.assertFalse(
                [
                    command
                    for command in environment.commands[baseline:]
                    if transfer_target(command) is not None
                ]
            )

    async def test_rewritten_log_is_transferred_from_the_first_chunk(self) -> None:
        with patch.object(trajectory_module, "_TRANSFER_CHUNK_BYTES", 512):
            environment = LocalSyncEnvironment(self.root)
            environment.remote_file(_REMOTE, _codex_log(padding=1200))
            await environment.finalize_trajectory_sync(strict=True)
            baseline = len(environment.commands)

            rewritten = _jsonl(_codex_lines(1))
            environment.remote_file(_REMOTE, rewritten)
            # A non-append rewrite is archived as a conflict, so the projection reports it.
            await environment.finalize_trajectory_sync()

            self.assertEqual(self._archived(environment), rewritten)
            resumed = [
                _chunk_index(command)
                for command in environment.commands[baseline:]
                if transfer_target(command) == _REMOTE
            ]
            self.assertEqual(min(resumed), 0)
            entry = next(iter(environment.manifest()["sources"].values()))
            self.assertEqual(
                [issue["kind"] for issue in entry["issues"]], ["non_append_rewrite"]
            )

    async def test_dropped_chunk_keeps_the_prefix_for_the_next_poll(self) -> None:
        with patch.object(trajectory_module, "_TRANSFER_CHUNK_BYTES", 512):
            raw = _codex_log(padding=1200)
            environment = FlakyChunkEnvironment(self.root, drop_chunks={2})
            environment.remote_file(_REMOTE, raw)

            with self.assertRaisesRegex(RuntimeError, "transfer failed"):
                await environment.finalize_trajectory_sync(strict=True)
            self.assertEqual(len(environment._trajectory_partial_reads[_REMOTE]), 1024)
            baseline = len(environment.commands)

            await environment.finalize_trajectory_sync(strict=True)

            self.assertEqual(self._archived(environment), raw)
            self.assertFalse(environment._trajectory_partial_reads)
            resumed = [
                _chunk_index(command)
                for command in environment.commands[baseline:]
                if transfer_target(command) == _REMOTE
            ]
            self.assertEqual(resumed, list(range(2, -(-len(raw) // 512))))

    async def test_growth_during_transfer_archives_the_measured_prefix(self) -> None:
        with patch.object(trajectory_module, "_TRANSFER_CHUNK_BYTES", 512):
            raw = _codex_log(padding=1200)
            tail = _jsonl(
                [{"type": "event_msg", "payload": {"type": "task_complete"}}]
            )
            environment = GrowingSourceEnvironment(self.root, growth=tail)
            environment.remote_file(_REMOTE, raw)

            await environment.finalize_trajectory_sync(strict=True)

            # The transfer is bounded by the measured length, so no unstable copy is retained.
            self.assertEqual(self._archived(environment), raw)
            self.assertFalse(
                list(
                    (
                        environment.trial_paths.agent_dir / "trajectory-raw/unstable"
                    ).glob("*/*")
                )
            )

            await environment.finalize_trajectory_sync(strict=True)
            self.assertEqual(self._archived(environment), raw + tail)


if __name__ == "__main__":
    unittest.main()
