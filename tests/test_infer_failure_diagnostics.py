"""A diagnostic in the inference verifier may annotate a verdict, never replace it.

`verify/inference/infer_verifier.py` holds every verdict before it explains it: a launch rc file, a
port-ownership probe, a benchmark exit code. Each one then reads a remote log tail, or the output of
the command that failed, only to say why - and those reads are what these checks hold in place:

* the `clean-benchmark.log` tail is archived for every run, before the exit code is examined, so a
  fetch that fails on a pod recycled between the two steps may neither void a run that had already
  passed nor discard a nonzero benchmark code;
* both serve-log tails are derived from `SERVE_LOG_PATH` through `_serve_log_tail`, which notes an
  absent tail instead of raising in place of the launch code or the port-ownership verdict, and that
  verdict keeps its own class so the deployment branch still routes it;
* a failed remote exec is described by whichever stream spoke, else by its exit code, so a silent
  shell never leaves an operator with the literal word `None` where the failure reason belongs.

The tail protocol itself is covered in `test_patch_eval.py`; here each verifier call site is driven.

Arguments: none. Example: python -m pytest tests/test_infer_failure_diagnostics.py -q
Everything runs offline against doubles: no pod, service, or model is started.
"""
from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from harbor.environments.base import ExecResult

from verify.delivery.patch_eval import ForeignPortOwner, ServiceNotListening
from verify.inference import infer_verifier
from verify.inference.infer_verifier import (
    SERVE_LOG_PATH,
    DeploymentFailed,
    InferVerifier,
    _serve_log_tail,
)

GATE = {"accuracy": 1.0, "passed": True, "count": 8}
SUMMARY = {"gate": GATE, "performance": {"output_throughput": 420.0}}
PLAIN_CONFIG = SimpleNamespace(gate_kind="gsm8k-openai-chat", collect_video_outputs=False)
SERVE_CONFIG = SimpleNamespace(
    serve_launch_mode="default",
    serve_node_count=1,
    patch_artifact="submission.tar.gz",
    python="/usr/bin/python3",
)


@dataclass(frozen=True)
class Call:
    """One recorded remote command."""

    command: str
    cwd: str | None
    timeout_sec: float | None
    pod_name: str | None


class PodEnvironment:
    """A recording stand-in for a verifier-facing pod: answers execs and serves published files.

    Commands are answered by the first handler whose needle appears in the command, so a check
    programs only the evidence it cares about and every other command exits clean. A handler value
    is returned as-is, or called with the command when it is callable - the way `raising` answers.
    """

    service_port = 30000

    def __init__(self) -> None:
        self.calls: list[Call] = []
        self.uploads: list[str] = []
        self.downloads: list[str] = []
        self._handlers: list[tuple[str, Any]] = []
        self._files: dict[str, str] = {}

    def respond(self, needle: str, result: Any) -> None:
        """Answer every exec containing *needle* with an `ExecResult` or a raising callable."""
        self._handlers.append((needle, result))

    def publish(self, name: str, payload: object) -> None:
        """Register the JSON a downloaded artifact of that file name hands back."""
        self._files[name] = json.dumps(payload)

    def commands(self, needle: str) -> list[Call]:
        return [call for call in self.calls if needle in call.command]

    async def exec(self, command, cwd=None, timeout_sec=None, user=None, pod_name=None):
        self.calls.append(Call(command, cwd, timeout_sec, pod_name))
        for needle, result in self._handlers:
            if needle in command:
                return result(command) if callable(result) else result
        return ExecResult(return_code=0, stdout="", stderr="")

    async def upload_file(self, source, destination, pod_name=None):
        self.uploads.append(str(destination))

    async def download_file(self, remote, local, pod_name=None):
        self.downloads.append(str(remote))
        name = PurePosixPath(str(remote)).name
        if name not in self._files:
            raise FileNotFoundError(remote)
        Path(local).parent.mkdir(parents=True, exist_ok=True)
        Path(local).write_text(self._files[name])

    async def service_endpoint(self, port):
        return f"http://serve-pod-0.cluster:{port}"


def raising(error: BaseException):
    """Answer an exec by raising, the way a dropped transport or a deleted pod would."""

    def answer(command: str) -> ExecResult:
        raise error

    return answer


def host(environment: PodEnvironment, root: Path, **extra: Any) -> SimpleNamespace:
    """Build the verifier attributes the diagnostics paths read, plus any method a check replaces."""
    return SimpleNamespace(
        environment=environment,
        trial_paths=SimpleNamespace(verifier_dir=root),
        logger=logging.getLogger(__name__),
        _verifier_config_path=root / "verifier-config.json",
        **extra,
    )


class CleanBenchmarkTailTest(unittest.IsolatedAsyncioTestCase):
    """The archived benchmark tail is a diagnostic, so its fetch decides nothing about the run."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = PodEnvironment()

    async def collect(self, benchmark_rc: int) -> Any:
        return await InferVerifier._collect_clean_benchmark(
            host(self.environment, self.root), benchmark_rc, {}, PLAIN_CONFIG
        )

    def archived(self) -> str:
        return (self.root / "clean-benchmark.tail.log").read_text()

    def publish_artifacts(self) -> None:
        self.environment.publish("gate-result.json", GATE)
        self.environment.publish("benchmark-summary.json", SUMMARY)

    async def test_a_tail_fetch_that_cannot_run_does_not_void_a_passing_run(self) -> None:
        """Regression: the tail was fetched with a raising exec before the exit code was read, so a
        pod recycled right after a clean benchmark failed the trial on its own diagnostics."""
        self.environment.respond("tail -c", raising(RuntimeError("pod already deleted")))
        self.publish_artifacts()

        self.assertEqual(await self.collect(0), SUMMARY)
        self.assertEqual(
            self.archived(), "<log tail unavailable: RuntimeError: pod already deleted>"
        )

    async def test_a_tail_fetch_that_cannot_run_keeps_the_nonzero_benchmark_verdict(self) -> None:
        self.environment.respond("tail -c", raising(TimeoutError("exec deadline")))

        with self.assertRaises(RuntimeError) as raised:
            await self.collect(7)

        message = str(raised.exception)
        self.assertIn("Clean Benchmark job failed (rc=7)", message)
        self.assertIn("<log tail unavailable: TimeoutError: exec deadline>", message)
        # The verdict is already held, so nothing downstream of it may be attempted.
        self.assertEqual(self.environment.downloads, [])

    async def test_a_benchmark_that_logged_nothing_is_archived_and_reported_as_such(self) -> None:
        self.environment.respond("tail -c", ExecResult(return_code=0, stdout=None, stderr=None))

        with self.assertRaises(RuntimeError) as raised:
            await self.collect(9)

        self.assertEqual(
            str(raised.exception), "Clean Benchmark job failed (rc=9): <no log output>"
        )
        self.assertEqual(self.archived(), "<no log output>")

    async def test_the_archived_tail_names_the_benchmark_log_and_is_bounded(self) -> None:
        self.environment.respond(
            "tail -c", ExecResult(return_code=0, stdout="  output_throughput 420\n")
        )
        self.publish_artifacts()

        await self.collect(0)

        self.assertEqual(self.archived(), "output_throughput 420")
        call = self.environment.commands("tail -c")[0]
        self.assertEqual(call.command, "tail -c 3000 /logs/verifier/clean-benchmark.log")
        self.assertEqual((call.cwd, call.timeout_sec), ("/tmp", 120))

    async def test_cancellation_during_the_tail_fetch_is_not_absorbed(self) -> None:
        """Collection runs under a phase budget: a cancelled step must end, not report a verdict."""
        self.environment.respond("tail -c", raising(asyncio.CancelledError()))

        with self.assertRaises(asyncio.CancelledError):
            await self.collect(0)


class ServeLogTailTest(unittest.IsolatedAsyncioTestCase):
    """The rank-0 serve tail explains a launch exit code; it never becomes the verdict."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = PodEnvironment()
        # The rc file the detached launch wrapper leaves behind, read before the tail.
        self.environment.respond("rank-0.rc", ExecResult(return_code=0, stdout="1\n"))

    async def fail_fast(self) -> str:
        with self.assertRaises(RuntimeError) as raised:
            await InferVerifier._raise_if_launch_exited(
                host(self.environment, self.root), self.environment
            )
        return str(raised.exception)

    async def test_the_tail_is_derived_from_the_shared_serve_log_constant(self) -> None:
        self.environment.respond("tail -c", ExecResult(return_code=0, stdout="engine ready\n"))

        self.assertEqual(await _serve_log_tail(self.environment), "engine ready")
        call = self.environment.commands("tail -c")[0]
        self.assertEqual(call.command, f"tail -c 3000 {SERVE_LOG_PATH}")
        self.assertEqual(call.timeout_sec, 120)

    async def test_a_launch_exit_code_survives_a_tail_fetch_that_cannot_run(self) -> None:
        """Regression: the tail was awaited inside the message, so a failed fetch reported a
        transport error where the launch code belonged and triage blamed the verifier."""
        self.environment.respond("tail -c", raising(OSError("transport closed")))

        message = await self.fail_fast()

        self.assertIn("Patched service launch exited (rc=1)", message)
        self.assertIn("<log tail unavailable: OSError: transport closed>", message)

    async def test_a_launch_that_logged_nothing_never_reports_the_word_none(self) -> None:
        self.environment.respond("tail -c", ExecResult(return_code=1, stdout=None, stderr=None))

        message = await self.fail_fast()

        self.assertEqual(
            message,
            "Patched service launch exited (rc=1), failing fast; "
            "rank-0 log tail: <no log output>",
        )
        self.assertEqual(
            self.environment.commands("tail -c")[0].command, f"tail -c 3000 {SERVE_LOG_PATH}"
        )


class PortOwnershipTailTest(unittest.IsolatedAsyncioTestCase):
    """A service that does not own its port is already a verdict: only the tail may be added."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = PodEnvironment()

    async def start(self, ownership_error: BaseException) -> BaseException:
        """Start a patched service whose readiness passes and whose port probe raises."""
        with patch.object(infer_verifier, "assert_port_owned", AsyncMock(side_effect=ownership_error)):
            with self.assertRaises(type(ownership_error)) as raised:
                await InferVerifier._start_patched_service(
                    host(self.environment, self.root, _wait_for_health=AsyncMock()),
                    self.environment,
                    self.root / "submission.tar.gz",
                    self.root / "metadata.json",
                    SERVE_CONFIG,
                )
        return raised.exception

    async def test_the_verdict_keeps_its_class_when_the_tail_fetch_cannot_run(self) -> None:
        self.environment.respond("tail -c", raising(RuntimeError("pod already deleted")))

        error = await self.start(ForeignPortOwner("port 30000 is held by pid 41 outside this trial"))

        self.assertIsInstance(error, ForeignPortOwner)
        self.assertIn("port 30000 is held by pid 41 outside this trial", str(error))
        self.assertIn("<log tail unavailable: RuntimeError: pod already deleted>", str(error))

    async def test_the_verdict_carries_the_rank_zero_tail_that_explains_it(self) -> None:
        self.environment.respond(
            "tail -c", ExecResult(return_code=0, stdout="CUDA error: out of memory\n")
        )

        error = await self.start(ServiceNotListening("service stopped listening on 30000"))

        self.assertEqual(
            str(error),
            "service stopped listening on 30000; rank-0 log tail: CUDA error: out of memory",
        )
        self.assertEqual(
            self.environment.commands("tail -c")[0].command, f"tail -c 3000 {SERVE_LOG_PATH}"
        )


class SilentExecVerdictTest(unittest.IsolatedAsyncioTestCase):
    """A remote command that failed without printing must still name why the step failed."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = PodEnvironment()

    async def start(self, **extra: Any) -> BaseException:
        with self.assertRaises(DeploymentFailed) as raised:
            await InferVerifier._start_patched_service(
                host(self.environment, self.root, **extra),
                self.environment,
                self.root / "submission.tar.gz",
                self.root / "metadata.json",
                SERVE_CONFIG,
            )
        return raised.exception

    async def test_a_silent_controller_start_is_named_by_its_exit_code(self) -> None:
        self.environment.respond(
            "serve_controller.py", ExecResult(return_code=3, stdout=None, stderr=None)
        )

        error = await self.start(_wait_for_health=AsyncMock())

        self.assertEqual(
            str(error), "Patched Serve job failed to start controller: rc=3, no output"
        )

    async def test_a_controller_that_printed_is_named_by_the_stream_that_spoke(self) -> None:
        self.environment.respond(
            "serve_controller.py",
            ExecResult(return_code=1, stdout="", stderr="  no such file: launch.sh\n"),
        )

        error = await self.start(_wait_for_health=AsyncMock())

        self.assertEqual(
            str(error), "Patched Serve job failed to start controller: no such file: launch.sh"
        )

    async def test_a_silent_relaunch_is_named_by_its_exit_code(self) -> None:
        """The one in-place retry is reached only after readiness failed, and may not hide why."""
        self.environment.respond("--relaunch", ExecResult(return_code=4, stdout=None, stderr=None))

        error = await self.start(
            _wait_for_health=AsyncMock(side_effect=DeploymentFailed("not ready in time"))
        )

        self.assertEqual(
            str(error), "Patched Serve job failed to relaunch controller: rc=4, no output"
        )
        self.assertEqual(len(self.environment.commands("--relaunch")), 1)

    async def probe_per_pod_launch(self) -> BaseException:
        """Probe rank states on the single-pod topology, where rank 0 carries no pod name."""
        with self.assertRaises(RuntimeError) as raised:
            await InferVerifier._raise_if_per_pod_launch_exited(
                host(
                    self.environment,
                    self.root,
                    _per_pod_targets=InferVerifier._per_pod_targets,
                ),
                self.environment,
                SERVE_CONFIG,
            )
        return raised.exception

    async def test_a_silent_per_pod_launch_probe_is_named_by_its_exit_code(self) -> None:
        """An unreadable rank state is an infrastructure verdict, not a candidate crash."""
        self.environment.respond("rank-0.rc", ExecResult(return_code=2, stdout=None, stderr=None))

        self.assertEqual(
            str(await self.probe_per_pod_launch()),
            "Unable to confirm per-pod rank-0 (None) launch state: rc=2, no output",
        )

    async def test_a_per_pod_launch_probe_that_printed_is_named_by_the_stream(self) -> None:
        self.environment.respond(
            "rank-0.rc", ExecResult(return_code=1, stdout=None, stderr="pod not found")
        )

        self.assertIn("pod not found", str(await self.probe_per_pod_launch()))


if __name__ == "__main__":
    unittest.main()
