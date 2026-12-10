"""Offline checks for tolerating a broken-pipe agent exit that already produced a submission.

A Node-based agent CLI can exit non-zero on its final stdout write after the submission is
complete, which makes Harbor attach ``exception_info`` to an otherwise scoreable trial. These
tests pin the tolerance gates (exception type, failure family, submission evidence), the
read-only shell probe that measures the submitted layer, and the audit record every ruling
leaves behind.

Fixtures are temporary directories and a local shell; no remote platform, GPU, agent CLI, or
network access is involved.

Example:
    python -m pytest tests/test_agent_exit_tolerance.py -q
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from harbor.agents.installed.base import (
    ApiRateLimitError,
    AgentAuthenticationError,
    NonZeroAgentExitCodeError,
)
from harbor.agents.installed.opencode import OpenCode
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext
from harbor.utils.import_path import import_class

from harbor_envs.agents import (
    GZIP_MAGIC,
    LAYER_ARTIFACT,
    METADATA_KEY,
    OUTPUT_DIR_ENV,
    RECORD_FILENAME,
    SUBMISSION_DIR,
    ExitToleranceMixin,
    ExitTolerantOpenCode,
    failure_families,
    matched_signatures,
    parse_probe,
    probe_command,
    submission_rejection,
)

# The exit-stage failure this tolerance exists for, as the installed agent reports it.
_EPIPE_DETAIL = (
    "Command failed (exit 1): . ~/.nvm/nvm.sh; opencode --model=provider/model run\n"
    "stdout: {\"type\": \"step_finish\"}\n"
    "stderr: node:internal/process/promises:391\n"
    "Error: write EPIPE\n    at afterWriteDispatched (node:internal/stream_base_commons:161:15)\n"
)


class StubAgent:
    """Minimal stand-in for an installed Harbor agent that fails with a configured exception."""

    def __init__(self, *, logs_dir: Path, failure: BaseException | None = None, **kwargs) -> None:
        """Record the configured failure and the arguments a real agent base would consume."""
        self.logs_dir = logs_dir
        self.logger = MagicMock(spec=logging.Logger)
        self.failure = failure
        self.runs: list[str] = []
        self.kwargs = kwargs

    @staticmethod
    def name() -> str:
        return "stub"

    async def run(self, instruction: str, environment: object, context: object) -> None:
        """Mimic an agent that edits, submits, and only then fails on its last write."""
        self.runs.append(instruction)
        if self.failure is not None:
            raise self.failure


class TolerantStubAgent(ExitToleranceMixin, StubAgent):
    """The tolerance mixin composed over the stub agent, mirroring ExitTolerantOpenCode."""


class ShellEnvironment:
    """Executes probe commands with a local shell against a temporary submission directory."""

    def __init__(self, submission_dir: Path) -> None:
        """Expose the temporary directory through the override the collect hook also honors."""
        self.submission_dir = submission_dir
        self.commands: list[dict[str, object]] = []

    async def exec(self, command: str, user: str | None = None, timeout_sec: int | None = None,
                   **kwargs: object) -> ExecResult:
        """Run the command locally, keeping every artifact inside the temporary directory."""
        self.commands.append({"command": command, "user": user, "timeout_sec": timeout_sec})
        completed = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            env={**os.environ, OUTPUT_DIR_ENV: str(self.submission_dir)},
        )
        return ExecResult(
            stdout=completed.stdout, stderr=completed.stderr, return_code=completed.returncode
        )


class BrokenEnvironment:
    """Exec channel that fails every command the same way a lost sandbox would."""

    def __init__(self, *, return_code: int | None = None, stdout: str | None = None) -> None:
        """Either return a failing result or raise, depending on the configured mode."""
        self.return_code = return_code
        self.stdout = stdout

    async def exec(self, command: str, **kwargs: object) -> ExecResult:
        """Return the configured failure, raising when no return code is configured."""
        if self.return_code is None:
            raise ConnectionError("sandbox is gone")
        return ExecResult(stdout=self.stdout, stderr="probe stderr", return_code=self.return_code)


class SignatureTest(unittest.TestCase):
    """Classification of agent failure text into recognized families."""

    def test_pipe_signatures_are_recognized_on_their_own(self):
        for message in (
            _EPIPE_DETAIL,
            "OpenCode emitted error event(s): write EPIPE",
            "Error [ERR_STREAM_DESTROYED]: Cannot call write after a stream was destroyed",
            "tee: /logs/agent/opencode.txt: Broken pipe",
            "child terminated by SIGPIPE",
        ):
            with self.subTest(message=message[:40]):
                self.assertEqual(failure_families(message), frozenset({"pipe"}))

    def test_other_families_are_recognized_and_reported_with_matched_text(self):
        cases = {
            "API Error: rate limit exceeded": "provider",
            "You've hit your usage limit": "provider",
            "write failed: ENOSPC no space left on device": "resource",
            "fetch failed: ECONNREFUSED 127.0.0.1:443": "network",
            "request timed out after 600s": "timeout",
        }
        for message, family in cases.items():
            with self.subTest(message=message):
                self.assertEqual(failure_families(message), frozenset({family}))
                self.assertTrue(matched_signatures(message)[0].startswith(f"{family}:"))

    def test_unrecognized_and_mixed_messages_are_distinguishable(self):
        self.assertEqual(failure_families("Command failed (exit 2): opencode run"), frozenset())
        mixed = "Error: write EPIPE\nAPI Error: rate limit exceeded"
        self.assertEqual(failure_families(mixed), frozenset({"pipe", "provider"}))
        self.assertEqual(
            matched_signatures(mixed), ("pipe:EPIPE", "provider:rate limit")
        )

    def test_unused_env_substring_does_not_fake_a_pipe_match(self):
        self.assertEqual(failure_families("the plan has no pipeline step"), frozenset())


class ProbeCommandTest(unittest.TestCase):
    """The read-only submission probe, executed by a real shell against real files."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.submission = Path(self.temporary.name) / "submission"
        self.submission.mkdir()
        self.environment = ShellEnvironment(self.submission)

    def probe(self) -> dict[str, object]:
        result = asyncio.run(self.environment.exec(probe_command(), user="root"))
        self.assertEqual(result.return_code, 0, result.stderr)
        return parse_probe(result.stdout)

    def test_complete_layer_is_measured_with_its_digest(self):
        payload = gzip.compress(b"layer bytes")
        (self.submission / LAYER_ARTIFACT).write_bytes(payload)
        record = self.probe()
        self.assertTrue(record["present"])
        self.assertEqual(record["size_bytes"], len(payload))
        self.assertEqual(record["magic"], GZIP_MAGIC)
        self.assertEqual(record["path"], str(self.submission / LAYER_ARTIFACT))
        self.assertIsNone(submission_rejection(record))
        digest = subprocess.check_output(
            ["sha256sum", str(self.submission / LAYER_ARTIFACT)], text=True
        ).split()[0]
        self.assertEqual(record["sha256"], digest)

    def test_absent_empty_and_non_gzip_layers_are_each_rejected(self):
        self.assertIn("absent", submission_rejection(self.probe()))
        (self.submission / LAYER_ARTIFACT).write_bytes(b"")
        self.assertIn("no measured size", submission_rejection(self.probe()))
        (self.submission / LAYER_ARTIFACT).write_bytes(b"PK\x03\x04 not gzip")
        self.assertIn("not gzip-framed", submission_rejection(self.probe()))

    def test_a_directory_in_place_of_the_layer_is_not_accepted(self):
        (self.submission / LAYER_ARTIFACT).mkdir()
        self.assertIn("absent", submission_rejection(self.probe()))

    def test_command_defaults_match_the_collect_hook_contract(self):
        command = probe_command()
        self.assertIn(f'DIR="${{{OUTPUT_DIR_ENV}:-{SUBMISSION_DIR}}}"', command)
        self.assertIn(f'LAYER="$DIR/{LAYER_ARTIFACT}"', command)
        for writer in ("rm ", "mv ", "chmod", "tee ", ">>"):
            self.assertNotIn(writer, command)

    def test_unsafe_submission_paths_are_refused(self):
        for directory, artifact in (
            ("relative/dir", LAYER_ARTIFACT),
            ('/logs/"; rm -rf /', LAYER_ARTIFACT),
            ("/logs/submission", "nested/submit_oci.tar.gz"),
            ("/logs/submission", 'submit$(id).tar.gz'),
        ):
            with self.subTest(directory=directory, artifact=artifact):
                with self.assertRaises(ValueError):
                    probe_command(directory, artifact)

    def test_parse_probe_ignores_noise_and_rejects_missing_records(self):
        noisy = "bash: warning: setlocale failed\n{\"path\": \"/x\", \"present\": false}\n"
        self.assertEqual(parse_probe(noisy)["path"], "/x")
        for stdout in (None, "", "not json", "{\"present\"", "[1, 2]", "{\"size_bytes\": 1}"):
            with self.subTest(stdout=stdout):
                with self.assertRaises(ValueError):
                    parse_probe(stdout)

    def test_probe_record_errors_are_surfaced_as_rejections(self):
        self.assertEqual(submission_rejection({"error": "probe exited 127"}), "probe exited 127")


class ExitToleranceTest(unittest.IsolatedAsyncioTestCase):
    """End-to-end rulings of the mixin over a stub agent and a real shell probe."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.logs_dir = root / "trial" / "agent"
        self.submission = root / "submission"
        self.submission.mkdir()
        self.environment = ShellEnvironment(self.submission)
        self.context = AgentContext()

    def submit(self, payload: bytes = b"layer bytes") -> None:
        """Place a well-formed OCI layer in the submission directory."""
        (self.submission / LAYER_ARTIFACT).write_bytes(gzip.compress(payload))

    def agent(self, failure: BaseException | None, **kwargs) -> TolerantStubAgent:
        return TolerantStubAgent(logs_dir=self.logs_dir, failure=failure, **kwargs)

    def record(self) -> dict:
        return json.loads((self.logs_dir / RECORD_FILENAME).read_text())

    async def run_agent(self, agent: TolerantStubAgent, environment: object | None = None) -> None:
        await agent.run(
            instruction="optimize the engine",
            environment=environment or self.environment,
            context=self.context,
        )

    async def test_broken_pipe_with_complete_submission_is_tolerated(self):
        self.submit()
        agent = self.agent(NonZeroAgentExitCodeError(_EPIPE_DETAIL))

        await self.run_agent(agent)

        record = self.record()
        self.assertTrue(record["tolerated"])
        self.assertEqual(record["failure_families"], ["pipe"])
        self.assertEqual(record["matched_signatures"], ["pipe:EPIPE"])
        self.assertEqual(record["exception_type"], "NonZeroAgentExitCodeError")
        self.assertEqual(record["agent"], "stub")
        self.assertEqual(record["submission"]["magic"], GZIP_MAGIC)
        self.assertEqual(self.context.metadata[METADATA_KEY], record)
        agent.logger.warning.assert_called_once()
        self.assertEqual(
            [entry["user"] for entry in self.environment.commands], ["root"]
        )

    async def test_missing_submission_keeps_the_original_failure(self):
        agent = self.agent(NonZeroAgentExitCodeError(_EPIPE_DETAIL))

        with self.assertRaises(NonZeroAgentExitCodeError) as caught:
            await self.run_agent(agent)

        self.assertEqual(str(caught.exception), _EPIPE_DETAIL)
        record = self.record()
        self.assertFalse(record["tolerated"])
        self.assertIn("absent", record["reason"])
        self.assertEqual(self.context.metadata[METADATA_KEY]["tolerated"], False)
        agent.logger.warning.assert_not_called()

    async def test_truncated_submission_keeps_the_original_failure(self):
        (self.submission / LAYER_ARTIFACT).write_bytes(b"")
        agent = self.agent(NonZeroAgentExitCodeError(_EPIPE_DETAIL))

        with self.assertRaises(NonZeroAgentExitCodeError):
            await self.run_agent(agent)

        self.assertIn("no measured size", self.record()["reason"])

    async def test_classified_subclass_failures_are_never_tolerated(self):
        self.submit()
        for failure in (
            ApiRateLimitError(f"{_EPIPE_DETAIL}\nAPI Error: please retry"),
            AgentAuthenticationError(_EPIPE_DETAIL),
        ):
            with self.subTest(failure=type(failure).__name__):
                agent = self.agent(failure)
                with self.assertRaises(NonZeroAgentExitCodeError):
                    await self.run_agent(agent)
                record = self.record()
                self.assertFalse(record["tolerated"])
                self.assertIn("specific failure cause", record["reason"])
                self.assertIsNone(record["submission"])

    async def test_other_failure_families_in_the_text_are_not_tolerated(self):
        self.submit()
        agent = self.agent(
            NonZeroAgentExitCodeError(f"{_EPIPE_DETAIL}\nAPI Error: rate limit exceeded")
        )

        with self.assertRaises(NonZeroAgentExitCodeError):
            await self.run_agent(agent)

        record = self.record()
        self.assertIn("other failure families: provider", record["reason"])
        self.assertIsNone(record["submission"])
        self.assertEqual(self.environment.commands, [])

    async def test_unrecognized_failures_are_not_tolerated_and_are_recorded(self):
        self.submit()
        agent = self.agent(NonZeroAgentExitCodeError("Command failed (exit 2): opencode run"))

        with self.assertRaises(NonZeroAgentExitCodeError):
            await self.run_agent(agent)

        record = self.record()
        self.assertEqual(record["reason"], "failure text has no broken-pipe signature")
        self.assertEqual(record["failure_families"], [])

    async def test_probe_transport_failures_keep_the_agent_failure_as_the_cause(self):
        self.submit()
        for environment, expected in (
            (BrokenEnvironment(return_code=127), "probe exited 127"),
            (BrokenEnvironment(return_code=0, stdout="bash: od: not found"), "no JSON record"),
            (BrokenEnvironment(), "ConnectionError"),
        ):
            with self.subTest(expected=expected):
                agent = self.agent(NonZeroAgentExitCodeError(_EPIPE_DETAIL))
                with self.assertRaises(NonZeroAgentExitCodeError) as caught:
                    await self.run_agent(agent, environment)
                self.assertEqual(str(caught.exception), _EPIPE_DETAIL)
                self.assertIn(expected, self.record()["reason"])

    async def test_tolerance_can_be_disabled_without_probing(self):
        self.submit()
        agent = self.agent(NonZeroAgentExitCodeError(_EPIPE_DETAIL), tolerate_pipe_exit=False)

        with self.assertRaises(NonZeroAgentExitCodeError):
            await self.run_agent(agent)

        self.assertEqual(self.record()["reason"], "exit tolerance is disabled for this agent")
        self.assertEqual(self.environment.commands, [])

    async def test_successful_runs_leave_no_record_and_no_metadata(self):
        agent = self.agent(None)

        await self.run_agent(agent)

        self.assertEqual(agent.runs, ["optimize the engine"])
        self.assertFalse((self.logs_dir / RECORD_FILENAME).exists())
        self.assertIsNone(self.context.metadata)

    async def test_recorded_message_is_bounded(self):
        self.submit()
        agent = self.agent(NonZeroAgentExitCodeError("write EPIPE " + "x" * 5000))

        await self.run_agent(agent)

        self.assertEqual(len(self.record()["message"]), 2000)

    async def test_an_unwritable_record_path_is_logged_without_masking_the_ruling(self):
        self.submit()
        blocked = Path(self.temporary.name) / "occupied"
        blocked.write_text("not a directory\n")
        agent = TolerantStubAgent(
            logs_dir=blocked / "agent", failure=NonZeroAgentExitCodeError(_EPIPE_DETAIL)
        )

        await self.run_agent(agent)

        agent.logger.error.assert_called_once()
        self.assertTrue(self.context.metadata[METADATA_KEY]["tolerated"])

    async def test_non_boolean_tolerance_flag_is_refused(self):
        with self.assertRaises(TypeError):
            self.agent(None, tolerate_pipe_exit="yes")


class OpenCodeIntegrationTest(unittest.TestCase):
    """Wiring of the shipped OpenCode subclass that run configurations reference by import path."""

    def test_import_path_resolves_to_a_tolerant_opencode_agent(self):
        resolved = import_class("harbor_envs.agents:ExitTolerantOpenCode", label="agent")
        self.assertIs(resolved, ExitTolerantOpenCode)
        self.assertTrue(issubclass(resolved, OpenCode))
        self.assertTrue(issubclass(resolved, ExitToleranceMixin))
        self.assertEqual(resolved.import_path(), "harbor_envs.agents:ExitTolerantOpenCode")

    def test_identity_and_capabilities_match_upstream_opencode(self):
        self.assertEqual(ExitTolerantOpenCode.name(), OpenCode.name())
        self.assertEqual(ExitTolerantOpenCode.SUPPORTS_ATIF, OpenCode.SUPPORTS_ATIF)
        self.assertEqual(ExitTolerantOpenCode.SUPPORTS_RESUME, OpenCode.SUPPORTS_RESUME)
        self.assertIs(ExitTolerantOpenCode.run, ExitToleranceMixin.run)

    def test_mixin_runs_before_the_agent_in_the_method_resolution_order(self):
        order = ExitTolerantOpenCode.__mro__
        self.assertLess(order.index(ExitToleranceMixin), order.index(OpenCode))

    def test_construction_accepts_submission_overrides_and_validates_them(self):
        with tempfile.TemporaryDirectory() as temporary:
            agent = ExitTolerantOpenCode(
                logs_dir=Path(temporary),
                model_name="provider/model",
                submission_dir="/logs/alt-submission",
                layer_artifact="submit_oci.tar.gz",
            )
            self.assertIn('DIR="${HARBOR_PATCH_OUTPUT_DIR:-/logs/alt-submission}"',
                          agent._probe_command)
            with self.assertRaises(ValueError):
                ExitTolerantOpenCode(
                    logs_dir=Path(temporary),
                    model_name="provider/model",
                    submission_dir="../escape",
                )

    def test_upstream_still_raises_the_unclassified_error_for_pipe_text(self):
        # The type gate only holds while upstream leaves broken-pipe output unclassified.
        with tempfile.TemporaryDirectory() as temporary:
            agent = ExitTolerantOpenCode(logs_dir=Path(temporary), model_name="provider/model")
            classified = agent._classify_exec_error(
                "opencode run", ExecResult(stdout="Error: write EPIPE", stderr="", return_code=1)
            )
            self.assertIs(type(classified), NonZeroAgentExitCodeError)


if __name__ == "__main__":
    unittest.main()
