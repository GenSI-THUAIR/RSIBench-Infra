"""A diagnostic in the inference verifier may annotate a verdict, never replace it.

`verify/inference/infer_verifier.py` holds every verdict before it explains it: a launch rc file, a
port-ownership probe, a benchmark exit code. Each one then reads a remote log tail, or the output of
the command that failed, only to say why - and those reads are what these checks hold in place:

* the `clean-benchmark.log` tail is archived for every run, before the exit code is examined, so a
  fetch that fails on a pod recycled between the two steps may neither void a run that had already
  passed nor discard a nonzero benchmark code;
* a nonzero benchmark code also copies that whole log off the pod, under a budget small enough that
  the clean-artifact phase can still raise the code it holds; a copy that fails, stalls, or was
  never needed because the run passed leaves the verdict and the artifacts behind it untouched;
* both serve-log tails are derived from `SERVE_LOG_PATH` through `_serve_log_tail`, which notes an
  absent tail instead of raising in place of the launch code or the port-ownership verdict, and that
  verdict keeps its own class so the deployment branch still routes it;
* a failed remote exec is described by whichever stream spoke, else by its exit code, so a silent
  shell never leaves an operator with the literal word `None` where the failure reason belongs;
* the two best-effort collection paths - the fixed-window evidence files, and the per-pod log tails
  and OCI evidence gathered while the Serve job is stopped - each emit one routable warning naming
  the artifact, the pod it was read from, and why the read failed. Neither may stop the artifacts
  behind it, replace the verdict they illustrate, or absorb a cancelled phase. A pod that carries
  no name is the job's default pod, not `None`.

The tail protocol itself is covered in `test_patch_eval.py`; here each verifier call site is driven.
The pod they are driven against is `tests/verifier_pod.py`, so a programmed failure - a tail that
cannot be fetched, an artifact that was never published - fails the way the real transport does.

Arguments: none. Example: python -m pytest tests/test_infer_failure_diagnostics.py -q
Everything runs offline against doubles: no pod, service, or model is started.
"""
from __future__ import annotations

import asyncio
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from harbor.environments.base import ExecResult

from tests.verifier_pod import VerifierPod, raising
from verify.delivery import patch_eval
from verify.delivery.patch_eval import ForeignPortOwner, ServiceNotListening
from verify.inference import infer_verifier
from verify.inference.infer_verifier import (
    SERVE_LOG_PATH,
    WINDOW_EVIDENCE_FILES,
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


def stage_submission(root: Path) -> None:
    """Write the three local files the deployment path uploads beside the trusted controller.

    The pod refuses a source it cannot read, the way the real environment refuses one, so a check
    that reaches an upload has to have written what the agent and the contract contribute.
    """
    root.mkdir(parents=True, exist_ok=True)
    (root / "submission.tar.gz").write_bytes(b"submission-layer")
    (root / "metadata.json").write_text('{"layer_sha256": "%s"}' % ("c" * 64))
    (root / "verifier-config.json").write_text('{"gate_kind": "gsm8k-openai-chat"}')


def host(environment: VerifierPod, root: Path, **extra: Any) -> SimpleNamespace:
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
        self.environment = VerifierPod()

    async def collect(self, benchmark_rc: int) -> Any:
        return await InferVerifier._collect_clean_benchmark(
            host(self.environment, self.root), benchmark_rc, {}, PLAIN_CONFIG
        )

    def archived(self) -> str:
        return (self.root / "clean-benchmark.tail.log").read_text()

    def publish_artifacts(self) -> None:
        """Publish what the driver leaves behind: the summary and the gate copy beside it."""
        self.environment.publish_benchmark(SUMMARY)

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
        # The verdict is already held: the only transfer behind it copies the log that explains
        # the code, and no artifact of a run that never passed is collected.
        self.assertEqual(self.environment.downloads, ["/logs/verifier/clean-benchmark.log"])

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


class BenchmarkLogArchiveTest(unittest.IsolatedAsyncioTestCase):
    """A failed benchmark driver's whole log is copied off the pod, and never speaks over the rc."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = VerifierPod()
        self.environment.respond(
            "tail -c", ExecResult(return_code=0, stdout="ValueError: gate payload truncated\n")
        )

    async def collect(self, benchmark_rc: int, environment: Any = None) -> Any:
        return await InferVerifier._collect_clean_benchmark(
            host(environment or self.environment, self.root), benchmark_rc, {}, PLAIN_CONFIG
        )

    def archive(self) -> Path:
        return self.root / "clean-benchmark.log"

    async def test_a_failed_benchmark_leaves_the_whole_log_beside_the_quoted_tail(self) -> None:
        """Regression: only the last 3000 bytes reached the host, and teardown then deleted the
        pod holding the rest, so whatever the tail cut off was gone by the time anyone read it."""
        whole = b"request 1 ok\n" * 2000 + b"ValueError: gate payload truncated\n"
        self.environment.publish("clean-benchmark.log", whole)

        with self.assertRaises(RuntimeError) as raised:
            await self.collect(5)

        self.assertIn("Clean Benchmark job failed (rc=5)", str(raised.exception))
        self.assertEqual(self.archive().read_bytes(), whole)
        self.assertEqual(
            (self.root / "clean-benchmark.tail.log").read_text(),
            "ValueError: gate payload truncated",
        )
        self.assertEqual(self.environment.downloads, ["/logs/verifier/clean-benchmark.log"])

    async def test_a_nonzero_benchmark_survives_a_log_that_cannot_be_archived(self) -> None:
        """The copy is evidence, not a verdict: a pod that dropped the log keeps the exit code."""
        with self.assertLogs(patch_eval.__name__, level=logging.WARNING) as logs:
            with self.assertRaises(RuntimeError) as raised:
                await self.collect(4)

        self.assertEqual(
            str(raised.exception),
            "Clean Benchmark job failed (rc=4): ValueError: gate payload truncated",
        )
        self.assertFalse(self.archive().exists())
        self.assertIn("clean-benchmark", logs.output[0])

    async def test_a_passing_benchmark_does_not_pay_for_the_archive(self) -> None:
        """Only a held failure has use for the bytes behind the tail, and the transfer is
        unbounded in size, so a run that passed must not spend its artifact budget on one."""
        self.environment.publish("clean-benchmark.log", b"request 1 ok\n")
        self.environment.publish_benchmark(SUMMARY)

        self.assertEqual(await self.collect(0), SUMMARY)

        self.assertFalse(self.archive().exists())
        self.assertNotIn("/logs/verifier/clean-benchmark.log", self.environment.downloads)

    async def test_the_archive_is_bounded_well_inside_the_phase_that_raises(self) -> None:
        """The copy runs inside the clean-artifact phase: one that spent the whole budget would
        turn a held exit code into a timeout, so the call site hands it a budget of its own."""
        with patch.object(infer_verifier, "archive_detached_log", AsyncMock()) as archive:
            with self.assertRaises(RuntimeError):
                await self.collect(3)

        archive.assert_awaited_once_with(
            self.environment,
            "clean-benchmark",
            "/logs/verifier",
            self.root,
            timeout_sec=infer_verifier.BENCHMARK_LOG_ARCHIVE_SEC,
        )
        self.assertLessEqual(
            infer_verifier.BENCHMARK_LOG_ARCHIVE_SEC * 2,
            infer_verifier.CLEAN_ARTIFACT_BUDGET_SEC,
        )

    async def test_an_archive_that_outlasts_its_budget_keeps_the_benchmark_verdict(self) -> None:
        class SlowPod(VerifierPod):
            async def download_file(self, remote, local, pod_name=None):
                await asyncio.sleep(30)

        slow = SlowPod()
        slow.respond("tail -c", ExecResult(return_code=0, stdout="rank 0 aborted\n"))

        with patch.object(infer_verifier, "BENCHMARK_LOG_ARCHIVE_SEC", 0.05):
            with self.assertRaises(RuntimeError) as raised:
                await self.collect(6, slow)

        self.assertEqual(str(raised.exception), "Clean Benchmark job failed (rc=6): rank 0 aborted")
        self.assertFalse(self.archive().exists())

    async def test_cancellation_during_the_archive_is_not_absorbed(self) -> None:
        """A verifier that lost its own deadline has no verdict left for this copy to protect."""

        class CancelledPod(VerifierPod):
            async def download_file(self, remote, local, pod_name=None):
                raise asyncio.CancelledError()

        cancelled = CancelledPod()
        cancelled.respond("tail -c", ExecResult(return_code=0, stdout="rank 0 aborted\n"))

        with self.assertRaises(asyncio.CancelledError):
            await self.collect(8, cancelled)


class ServeLogTailTest(unittest.IsolatedAsyncioTestCase):
    """The rank-0 serve tail explains a launch exit code; it never becomes the verdict."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = VerifierPod()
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
        self.environment = VerifierPod()
        stage_submission(self.root)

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
        self.environment = VerifierPod()
        stage_submission(self.root)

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
            "Unable to confirm per-pod rank-0 (default pod) launch state: rc=2, no output",
        )

    async def test_a_per_pod_launch_probe_that_printed_is_named_by_the_stream(self) -> None:
        self.environment.respond(
            "rank-0.rc", ExecResult(return_code=1, stdout=None, stderr="pod not found")
        )

        self.assertIn("pod not found", str(await self.probe_per_pod_launch()))


class WindowEvidenceCollectionTest(unittest.IsolatedAsyncioTestCase):
    """Window evidence is collected after the verdict is held, so a failed read may only warn."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = VerifierPod()

    async def collect(self) -> list[str]:
        """Collect the fixed-window evidence files and return the warnings that were emitted."""
        with self.assertLogs(__name__, "WARNING") as captured:
            await InferVerifier._download_window_evidence(host(self.environment, self.root))
        return [record.getMessage() for record in captured.records]

    async def test_a_silent_probe_is_named_by_its_exit_code_for_every_artifact(self) -> None:
        """Regression: the probe's bare streams were interpolated, so a silent `test -f` - an
        unreachable pod, a shell killed with the job - warned `Failed to collect ...: None`."""
        self.environment.respond("test -f", ExecResult(return_code=2, stdout=None, stderr=None))

        warnings = await self.collect()

        self.assertEqual(
            warnings,
            [
                f"Failed to collect window artifact {name}: rc=2, no output"
                for name in WINDOW_EVIDENCE_FILES
            ],
        )
        self.assertEqual(self.environment.downloads, [])

    async def test_a_probe_that_printed_is_named_by_the_stream_that_spoke(self) -> None:
        self.environment.respond(
            "test -f", ExecResult(return_code=2, stdout="", stderr="  permission denied\n")
        )

        warnings = await self.collect()

        self.assertEqual(len(warnings), len(WINDOW_EVIDENCE_FILES))
        for warning in warnings:
            self.assertTrue(warning.endswith(": permission denied"), warning)

    async def test_one_unpublished_artifact_does_not_hold_back_the_others(self) -> None:
        """Every file exists for the probe; the one the driver never wrote fails on download."""
        missing = WINDOW_EVIDENCE_FILES[0]
        for name in WINDOW_EVIDENCE_FILES[1:]:
            self.environment.publish(name, b"window evidence")

        warnings = await self.collect()

        self.assertEqual(len(warnings), 1)
        self.assertIn(f"Failed to collect window artifact {missing}:", warnings[0])
        self.assertIn("No such file or directory", warnings[0])
        self.assertFalse((self.root / missing).exists())
        for name in WINDOW_EVIDENCE_FILES[1:]:
            self.assertEqual((self.root / name).read_bytes(), b"window evidence")

    async def test_cancellation_during_collection_is_not_absorbed(self) -> None:
        """Collection runs under a phase budget: a cancelled step ends, it does not keep probing."""
        self.environment.respond("test -f", raising(asyncio.CancelledError()))

        with self.assertRaises(asyncio.CancelledError):
            await InferVerifier._download_window_evidence(host(self.environment, self.root))

        self.assertEqual(len(self.environment.commands("test -f")), 1)


class PerPodLogCollectionTest(unittest.IsolatedAsyncioTestCase):
    """Per-pod tails and OCI evidence are gathered while the Serve job stops: nothing may block it."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "verifier"
        self.addCleanup(self._tmp.cleanup)
        self.environment = VerifierPod()

    async def collect(self, node_count: int = 1) -> list[str]:
        """Collect from *node_count* pods and return the warnings that were emitted."""
        with self.assertLogs(__name__, "WARNING") as captured:
            await self.gather(node_count)
        return [record.getMessage() for record in captured.records]

    async def gather(self, node_count: int = 1) -> None:
        await InferVerifier._download_per_pod_serve_logs(
            host(self.environment, self.root),
            self.environment,
            SimpleNamespace(serve_node_count=node_count),
        )

    def name_pods(self, *pods: str) -> None:
        """Answer the role listing the per-pod topology is read from, as the platform answers it."""
        self.environment.role_pod_names = lambda: list(pods)

    async def test_every_rank_contributes_its_tail_and_oci_evidence_from_its_own_pod(self) -> None:
        self.name_pods("serve-head", "serve-worker-1")
        self.environment.respond("tail -c 65536", ExecResult(return_code=0, stdout="engine ready"))
        self.environment.respond("cat /workspace/deploy/oci-layer", ExecResult(
            return_code=0, stdout='{"layer_sha256": "%s"}' % ("c" * 64)
        ))

        with self.assertNoLogs(__name__, "WARNING"):
            await self.gather(2)

        for rank, pod in enumerate(("serve-head", "serve-worker-1")):
            self.assertEqual((self.root / f"serve-rank-{rank}.tail.log").read_text(), "engine ready")
            self.assertIn("layer_sha256", (self.root / f"oci-layer-rank-{rank}.json").read_text())
            for call in self.environment.commands(f"rank-{rank}"):
                self.assertEqual((call.cwd, call.timeout_sec, call.pod_name), ("/tmp", 30, pod))

    async def test_a_silent_collection_is_named_by_its_exit_code_and_its_default_pod(self) -> None:
        """Regression: the failed exec's bare streams reached the warning, and the single-pod
        topology carries no pod name, so a silent tail logged `Failed to collect ... (None): None`."""
        self.environment.respond("tail -c 65536", ExecResult(return_code=2, stdout=None, stderr=None))

        warnings = await self.collect()

        self.assertEqual(
            warnings,
            ["Failed to collect serve-rank-0.tail.log from default pod: rc=2, no output"],
        )
        # The tail failed; the OCI evidence behind it is still collected.
        self.assertEqual((self.root / "oci-layer-rank-0.json").read_text(), "")

    async def test_a_collection_that_printed_is_named_by_the_stream_and_its_pod(self) -> None:
        self.name_pods("serve-head", "serve-worker-1")
        self.environment.respond(
            "oci-layer-rank-1", ExecResult(return_code=1, stdout="", stderr="cat: no such file\n")
        )

        warnings = await self.collect(2)

        self.assertEqual(
            warnings,
            ["Failed to collect oci-layer-rank-1.json from serve-worker-1: cat: no such file"],
        )

    async def test_an_unreadable_topology_is_reported_once_and_probes_no_pod(self) -> None:
        def refuse() -> list[str]:
            raise RuntimeError("job gone")

        self.environment.role_pod_names = refuse

        warnings = await self.collect(2)

        self.assertEqual(warnings, ["Failed to prepare per-pod log collection: job gone"])
        self.assertEqual(self.environment.calls, [])

    async def test_cancellation_during_collection_is_not_absorbed(self) -> None:
        """Teardown runs under the verifier deadline: a cancelled stop ends, it does not warn on."""
        self.environment.respond("tail -c 65536", raising(asyncio.CancelledError()))

        with self.assertRaises(asyncio.CancelledError):
            await self.gather()

        self.assertEqual(len(self.environment.calls), 1)


if __name__ == "__main__":
    unittest.main()
