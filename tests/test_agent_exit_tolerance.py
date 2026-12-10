"""Offline checks for tolerating a broken-pipe agent exit that already produced a submission.

A Node-based agent CLI can exit non-zero on its final stdout write after the submission is
complete, which makes Harbor attach ``exception_info`` to an otherwise scoreable trial. These
tests pin the tolerance gates (exception type, failure family, submission evidence), the
read-only shell probe that measures the submitted layer, and the audit record every ruling
leaves behind. They also pin how a run selects the tolerance: the tolerant subclass stays an
explicit opt-in, so the launcher only reminds an operator who selected the strict upstream agent.

Fixtures are temporary directories, a local shell, and a stub launcher target; no remote
platform, GPU, agent CLI, or network access is involved.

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
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import yaml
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
    STRICT_EXIT_NOTICE,
    SUBMISSION_DIR,
    TOLERANT_IMPORT_PATH,
    ExitToleranceMixin,
    ExitTolerantOpenCode,
    effective_agent_selections,
    failure_families,
    matched_signatures,
    parse_probe,
    probe_command,
    resolve_agent_class,
    selects_strict_opencode,
    strict_opencode_notice,
    submission_rejection,
)

REPO = Path(__file__).resolve().parents[1]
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


class AgentSelectionTest(unittest.TestCase):
    """Which agent a run resolves to, and when that resolution deserves a reminder."""

    def test_the_opt_in_constant_matches_the_shipped_class(self):
        self.assertEqual(TOLERANT_IMPORT_PATH, ExitTolerantOpenCode.import_path())
        self.assertIs(resolve_agent_class(None, TOLERANT_IMPORT_PATH), ExitTolerantOpenCode)

    def test_the_registered_name_resolves_to_the_strict_upstream_agent(self):
        self.assertIs(resolve_agent_class("opencode", None), OpenCode)
        self.assertTrue(selects_strict_opencode("opencode", None))
        self.assertFalse(selects_strict_opencode(None, TOLERANT_IMPORT_PATH))

    def test_a_name_carrying_an_import_path_is_resolved_as_one(self):
        # Harbor unified --agent, so both spellings of the subclass have to be recognized.
        self.assertFalse(selects_strict_opencode(TOLERANT_IMPORT_PATH, None))
        self.assertTrue(selects_strict_opencode("harbor.agents.installed.opencode:OpenCode", None))

    def test_other_agents_are_never_reported_as_strict_opencode(self):
        for name in ("oracle", "nop", "codex", "claude-code", "terminus-2"):
            with self.subTest(name=name):
                self.assertFalse(selects_strict_opencode(name, None))

    def test_an_acp_registry_shorthand_is_left_to_harbor(self):
        # An ACP shorthand runs the ACP agent, which this tolerance does not wrap.
        self.assertIsNone(resolve_agent_class("acp:opencode@1.3.9", None))
        self.assertFalse(selects_strict_opencode("acp:opencode@1.3.9", None))

    def test_unresolvable_selections_are_ignored_rather_than_guessed(self):
        for name, import_path in (
            ("not-a-registered-agent", None),
            (None, "harbor_envs.agents:NoSuchAgent"),
            (None, "harbor_envs.no_such_module:Agent"),
            (None, "missing-separator"),
            (None, None),
        ):
            with self.subTest(name=name, import_path=import_path):
                self.assertIsNone(resolve_agent_class(name, import_path))
                self.assertFalse(selects_strict_opencode(name, import_path))

    def test_a_command_line_selection_replaces_the_configured_agents(self):
        config = {"agents": [{"name": "oracle"}]}
        self.assertEqual(
            effective_agent_selections(config, "opencode", None), (("opencode", None),)
        )
        self.assertEqual(strict_opencode_notice(config, "opencode", None), STRICT_EXIT_NOTICE)
        strict = {"agents": [{"name": "opencode"}]}
        self.assertEqual(effective_agent_selections(strict, "oracle", None), (("oracle", None),))
        self.assertIsNone(strict_opencode_notice(strict, "oracle", None))

    def test_the_deprecated_import_path_option_loses_to_a_name(self):
        # Harbor drops --agent-import-path as soon as --agent carries a name.
        self.assertEqual(
            effective_agent_selections({}, "oracle", TOLERANT_IMPORT_PATH), (("oracle", None),)
        )
        self.assertEqual(
            effective_agent_selections({}, None, TOLERANT_IMPORT_PATH),
            ((None, TOLERANT_IMPORT_PATH),),
        )
        self.assertEqual(
            strict_opencode_notice({}, None, "harbor.agents.installed.opencode:OpenCode"),
            STRICT_EXIT_NOTICE,
        )

    def test_configured_agents_are_read_without_a_command_line_selection(self):
        self.assertEqual(
            effective_agent_selections({"agents": [{"import_path": TOLERANT_IMPORT_PATH}]}),
            ((None, TOLERANT_IMPORT_PATH),),
        )
        self.assertIsNone(
            strict_opencode_notice({"agents": [{"import_path": TOLERANT_IMPORT_PATH}]})
        )
        self.assertEqual(
            strict_opencode_notice({"agents": [{"name": "oracle"}, {"name": "opencode"}]}),
            STRICT_EXIT_NOTICE,
        )

    def test_missing_or_malformed_agent_lists_do_not_raise(self):
        for config in ({}, {"agents": None}, {"agents": []}, {"agents": ["opencode"]}):
            with self.subTest(config=config):
                self.assertEqual(effective_agent_selections(config), ())
                self.assertIsNone(strict_opencode_notice(config))

    def test_the_notice_points_at_the_opt_in_and_at_a_real_documentation_heading(self):
        self.assertIn(f"--agent {TOLERANT_IMPORT_PATH}", STRICT_EXIT_NOTICE)
        self.assertIn("docs/running.md", STRICT_EXIT_NOTICE)
        headings = {
            line.lstrip("#").strip()
            for line in (REPO / "docs/running.md").read_text().splitlines()
            if line.startswith("#")
        }
        self.assertIn("Tolerate a broken-pipe agent exit", headings)
        self.assertIn('"Tolerate a broken-pipe agent exit"', STRICT_EXIT_NOTICE)


class RunConfigurationAgentTest(unittest.TestCase):
    """The shipped run configurations keep the reference agent, so tolerance stays per-run."""

    def test_every_run_configuration_selects_the_reference_agent(self):
        configurations = sorted((REPO / "configs").glob("harbor-*.yaml"))
        self.assertTrue(configurations, "no run configurations were found")
        for path in configurations:
            with self.subTest(configuration=path.name):
                config = yaml.safe_load(path.read_text())
                self.assertEqual(
                    [entry.get("name") for entry in config["agents"]],
                    ["oracle"],
                    "a run configuration must select the oracle reference agent",
                )
                self.assertIsNone(strict_opencode_notice(config))


class LauncherNoticeTest(unittest.TestCase):
    """End-to-end behavior of the launcher reminder, with a stub standing in for `harbor run`."""

    def launch(self, *arguments: str) -> tuple[int, str, list[str]]:
        """Run the launcher against a stub `harbor` binary and report what each side observed."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            forwarded = directory / "forwarded.txt"
            stub = directory / "harbor"
            stub.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > {forwarded}\n')
            stub.chmod(0o755)
            config = directory / "run.yaml"
            config.write_text("jobs_dir: jobs\nagents:\n- name: opencode\ntasks: []\n")
            completed = subprocess.run(
                [sys.executable, str(REPO / "scripts/run/run_task_model.py"), str(stub),
                 "--config", str(config), *arguments],
                capture_output=True, text=True, cwd=REPO,
                env={**os.environ, "PYTHONPATH": str(REPO)},
            )
            observed = forwarded.read_text().splitlines() if forwarded.is_file() else []
            return completed.returncode, completed.stderr, observed

    def test_a_configured_strict_agent_is_reported_before_the_run_starts(self):
        code, stderr, forwarded = self.launch()
        self.assertEqual(code, 0)
        self.assertIn(STRICT_EXIT_NOTICE, " ".join(stderr.split()))
        self.assertEqual(forwarded[:2], ["run", "--config"])

    def test_selecting_the_tolerant_agent_keeps_the_launcher_quiet(self):
        code, stderr, forwarded = self.launch(
            "--agent", TOLERANT_IMPORT_PATH, "--model", "provider/model"
        )
        self.assertEqual(code, 0)
        self.assertNotIn("notice:", stderr)
        self.assertIn(TOLERANT_IMPORT_PATH, forwarded)


if __name__ == "__main__":
    unittest.main()
