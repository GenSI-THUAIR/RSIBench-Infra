"""The shared liveness check names the rank, the pod, and the stream behind every rejection.

`verify/grading/service_liveness.py` is the one liveness check both routes drive: the inference
verifier watches a Serve job through it, and the training verifier watches each experiment profile
through it. Its three rejections are the only account an operator gets of a rank that stopped
answering, and two things used to make them unroutable:

* the signature takes one pod per rank and a single-node topology addresses its only pod without
  naming it, so `pods=[None]` rendered the literal word `None` where a pod name belongs - every
  single-node task, which is most of them, reported the pod that way;
* a probe that exits nonzero without printing left `status unconfirmed:` with nothing after it, so
  a silent shell carried no verdict at all.

A third reading was inconsistent rather than unroutable: the log tail that explains an exited rank
was fetched here by hand, so an empty log read as `log unavailable` - which sounds like a fetch that
never ran - while the same empty log read as `<no log output>` everywhere a verifier reported one.

All three are now named through the helpers of `verify/delivery/patch_eval.py`, which the verifiers
already use for the same questions: `pod_label` for the pod a per-pod command was sent to,
`exec_detail` for whichever stream spoke, else the exit code, and `failure_log_tail` for the tail
itself, read on the rank's own pod and on this check's own budget. The pod the rejections are driven
against is `tests/verifier_pod.py`, so a programmed failure - a probe that cannot be reached, a log
tail that cannot be fetched - fails the way the real transport does. A diagnostic may still only
explain the verdict: an unfetchable log tail keeps the exit code that was already decided.

Arguments: none. Example: python -m pytest tests/test_service_liveness_diagnostics.py -q
Everything runs offline against doubles: no pod, service, or model is started.
"""
from __future__ import annotations

import unittest
from pathlib import Path, PurePosixPath

from harbor.environments.base import ExecResult

from tests.verifier_pod import VerifierPod, raising
from verify.delivery import patch_eval
from verify.grading import service_liveness
from verify.grading.service_liveness import (
    ServiceExitedError,
    ServiceProbeError,
    check_launches,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNING = ExecResult(return_code=0, stdout="RUNNING\n", stderr="")


def state(rank: int) -> str:
    """Return the needle of the rc/PID state probe of one rank.

    The state command reads `rank-<n>.rc` and `rank-<n>.pid`; the log tail that follows an exited
    rank reads `rank-<n>.log`, so the two commands of one rank are programmed apart.
    """
    return f"rank-{rank}.rc"


def log(rank: int) -> str:
    return f"rank-{rank}.log"


class PodLabelHomeTest(unittest.TestCase):
    """One label, in one module: a second copy is how two routes start disagreeing."""

    def test_both_routes_label_a_pod_through_the_same_helper(self) -> None:
        from verify.inference import infer_verifier

        self.assertIs(service_liveness.pod_label, patch_eval.pod_label)
        self.assertIs(infer_verifier.pod_label, patch_eval.pod_label)

    def test_only_one_module_spells_the_name_of_an_unnamed_pod(self) -> None:
        """The fallback text is a contract between the modules that read these messages."""
        spelled = sorted(
            path.relative_to(REPO_ROOT).as_posix()
            for path in (REPO_ROOT / "verify").rglob("*.py")
            if "default pod" in path.read_text()
        )

        self.assertEqual(spelled, ["verify/delivery/patch_eval.py"])

    def test_a_pod_that_carries_no_name_is_the_jobs_only_pod(self) -> None:
        self.assertEqual(patch_eval.pod_label(None), "default pod")
        self.assertEqual(patch_eval.pod_label(""), "default pod")
        self.assertEqual(patch_eval.pod_label("serve-pod-1"), "serve-pod-1")


class ProbeFailureTest(unittest.IsolatedAsyncioTestCase):
    """A probe that never reached its pod is infrastructure evidence, so it has to name the pod."""

    def setUp(self) -> None:
        self.environment = VerifierPod()

    async def test_an_unreachable_single_pod_is_named_as_the_jobs_only_pod(self) -> None:
        self.environment.respond(state(0), raising(TimeoutError("exec channel closed")))

        with self.assertRaises(ServiceProbeError) as raised:
            await check_launches(self.environment, [None], label="infer")

        self.assertEqual(
            str(raised.exception),
            "infer rank-0 (default pod) probe failed: exec channel closed",
        )
        self.assertEqual([call.pod_name for call in self.environment.calls], [None])

    async def test_an_unreachable_worker_is_named_by_its_own_pod(self) -> None:
        """Head health must not stand in for a worker, so the message names the rank probed."""
        self.environment.respond(state(0), RUNNING)
        self.environment.respond(state(1), raising(OSError("no route to pod")))

        with self.assertRaises(ServiceProbeError) as raised:
            await check_launches(
                self.environment, ["serve-pod-0", "serve-pod-1"], label="infer"
            )

        self.assertEqual(
            str(raised.exception),
            "infer rank-1 (serve-pod-1) probe failed: no route to pod",
        )

    async def test_a_silent_probe_is_named_by_its_exit_code(self) -> None:
        """A shell that printed nothing still has a verdict: the code it exited with."""
        self.environment.respond(state(0), ExecResult(return_code=7, stdout=None, stderr=None))

        with self.assertRaises(ServiceProbeError) as raised:
            await check_launches(self.environment, [None], label="train/sft-fp8")

        self.assertEqual(
            str(raised.exception),
            "train/sft-fp8 rank-0 (default pod) status unconfirmed: rc=7, no output",
        )

    async def test_a_probe_that_printed_is_named_by_the_stream_that_spoke(self) -> None:
        self.environment.respond(
            state(0), ExecResult(return_code=1, stdout="", stderr="  pod not found\n")
        )

        with self.assertRaises(ServiceProbeError) as raised:
            await check_launches(self.environment, ["serve-pod-0"], label="infer")

        self.assertEqual(
            str(raised.exception),
            "infer rank-0 (serve-pod-0) status unconfirmed: pod not found",
        )

    async def test_an_unusable_marker_is_quoted_as_the_probe_wrote_it(self) -> None:
        """`UNKNOWN` means neither rc nor PID file was there; the answer itself is the evidence."""
        self.environment.respond(
            state(0), ExecResult(return_code=0, stdout="UNKNOWN\n", stderr=None)
        )

        with self.assertRaises(ServiceProbeError) as raised:
            await check_launches(self.environment, [None], label="infer")

        self.assertEqual(
            str(raised.exception),
            "infer rank-0 (default pod) status unconfirmed: UNKNOWN",
        )

    async def test_a_live_rank_is_not_reported_at_all(self) -> None:
        """The watch runs on every interval, so a healthy topology may raise nothing."""
        self.environment.respond(state(0), RUNNING)
        self.environment.respond(state(1), ExecResult(return_code=0, stdout="0\n", stderr=""))

        await check_launches(self.environment, ["serve-pod-0", "serve-pod-1"], label="infer")

        self.assertEqual(len(self.environment.calls), 2)

    async def test_an_unusable_topology_is_refused_before_any_pod_is_probed(self) -> None:
        for pods in ([], [None, None], ["serve-pod-0", "serve-pod-0"]):
            with self.subTest(pods=pods):
                with self.assertRaisesRegex(ValueError, "Invalid service topology"):
                    await check_launches(self.environment, pods, label="infer")
                self.assertEqual(self.environment.calls, [])


class ServiceExitTest(unittest.IsolatedAsyncioTestCase):
    """A confirmed exit is the verdict; the log tail beside it only explains it."""

    def setUp(self) -> None:
        self.environment = VerifierPod()

    async def exited(self, pods: list[str | None], label: str = "infer") -> BaseException:
        with self.assertRaises(ServiceExitedError) as raised:
            await check_launches(self.environment, pods, label=label)
        return raised.exception

    async def test_an_exited_single_rank_names_the_pod_the_code_and_the_tail(self) -> None:
        self.environment.respond(state(0), ExecResult(return_code=0, stdout="9\n", stderr=""))
        self.environment.respond(
            log(0), ExecResult(return_code=0, stdout="CUDA out of memory", stderr="")
        )

        error = await self.exited([None], label="train/sft-fp8")

        self.assertEqual(
            str(error),
            "train/sft-fp8 rank-0 (default pod) service_failed rc=9: CUDA out of memory",
        )
        self.assertEqual([call.pod_name for call in self.environment.calls], [None, None])

    async def test_an_exited_worker_reads_its_own_log_on_its_own_pod(self) -> None:
        self.environment.respond(state(0), RUNNING)
        self.environment.respond(state(1), ExecResult(return_code=0, stdout="-9\n", stderr=""))
        self.environment.respond(
            log(1), ExecResult(return_code=0, stdout="killed by signal", stderr="")
        )

        error = await self.exited(["serve-pod-0", "serve-pod-1"])

        self.assertEqual(
            str(error),
            "infer rank-1 (serve-pod-1) service_failed rc=-9: killed by signal",
        )
        self.assertEqual(self.environment.commands(log(1))[0].pod_name, "serve-pod-1")

    async def test_a_dead_pid_is_reported_with_the_marker_the_probe_returned(self) -> None:
        """No rc file and a pid nothing answers to is an exit, with the marker as its code."""
        self.environment.respond(state(0), ExecResult(return_code=0, stdout="DEAD\n", stderr=""))
        self.environment.respond(log(0), ExecResult(return_code=0, stdout="", stderr=""))

        error = await self.exited([None])

        self.assertEqual(
            str(error), "infer rank-0 (default pod) service_failed rc=DEAD: <no log output>"
        )

    async def test_an_unfetchable_tail_does_not_replace_the_exit_code(self) -> None:
        """The pod may be gone by the time the tail is read; the code is already the verdict."""
        self.environment.respond(state(0), ExecResult(return_code=0, stdout="4\n", stderr=""))
        self.environment.respond(log(0), raising(RuntimeError("pod was recycled")))

        error = await self.exited([None])

        self.assertEqual(
            str(error),
            "infer rank-0 (default pod) service_failed rc=4: "
            "<log tail unavailable: RuntimeError: pod was recycled>",
        )

    async def test_a_tail_failure_of_any_kind_is_noted_rather_than_raised(self) -> None:
        """A transport may fail in ways no exception list anticipates; the verdict still stands."""
        errors = (
            ValueError("platform client refused the request"),
            TimeoutError("exec deadline"),
            OSError("transport closed"),
        )
        for error in errors:
            with self.subTest(error=type(error).__name__):
                self.environment = VerifierPod()
                self.environment.respond(
                    state(0), ExecResult(return_code=0, stdout="1\n", stderr="")
                )
                self.environment.respond(log(0), raising(error))

                raised = await self.exited([None])

                self.assertEqual(
                    str(raised),
                    "infer rank-0 (default pod) service_failed rc=1: "
                    f"<log tail unavailable: {type(error).__name__}: {error}>",
                )

    async def test_the_tail_is_read_on_this_checks_own_budget(self) -> None:
        """The watch runs beside a driver, so explaining an exit may not cost a phase deadline."""
        self.environment.respond(state(0), ExecResult(return_code=0, stdout="2\n", stderr=""))
        self.environment.respond(log(0), ExecResult(return_code=0, stdout="assertion failed"))

        await self.exited([None])

        tail = self.environment.commands(log(0))[0]
        self.assertEqual(tail.command, "tail -c 3000 /workspace/deploy/rank-0.log")
        self.assertEqual(tail.timeout_sec, service_liveness.LAUNCH_LOG_TAIL_SEC)
        self.assertLess(service_liveness.LAUNCH_LOG_TAIL_SEC, 30)


class TailNoteHomeTest(unittest.TestCase):
    """The notes an absent log leaves live in one module, the way the pod label does."""

    def test_the_tail_is_fetched_through_the_shared_helper(self) -> None:
        self.assertIs(service_liveness.failure_log_tail, patch_eval.failure_log_tail)

    def test_the_launch_directory_is_the_one_the_controller_writes(self) -> None:
        """A tail read from another directory would explain an exit with somebody else's log."""
        self.assertEqual(
            service_liveness.LAUNCH_DIR,
            PurePosixPath(patch_eval.SERVE_HEAD_LOG_PATH).parent.as_posix(),
        )

    def test_only_one_module_spells_the_notes_an_absent_log_leaves(self) -> None:
        """A second spelling is how an empty log starts reading as a fetch that never ran."""
        for note in ("<no log output>", "<log tail unavailable"):
            with self.subTest(note=note):
                spelled = sorted(
                    path.relative_to(REPO_ROOT).as_posix()
                    for path in (REPO_ROOT / "verify").rglob("*.py")
                    if note in path.read_text()
                )
                self.assertEqual(spelled, ["verify/delivery/patch_eval.py"])


if __name__ == "__main__":
    unittest.main()
