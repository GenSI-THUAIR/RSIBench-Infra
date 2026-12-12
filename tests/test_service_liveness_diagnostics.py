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

Two further readings were inconsistent rather than unroutable, both about the log tail that explains
an exited rank:

* the per-pod check fetched that tail by hand, so an empty log read as `log unavailable` - which
  sounds like a fetch that never ran - while the same empty log read as `<no log output>` everywhere
  a verifier reported one;
* the Ray-namespace check never fetches it at all, because the rank's own actor returns it inside
  the status. That text was interpolated bare, so a rank that died before its first write left the
  message ending at the colon where its explanation belongs.

All four are now named through the helpers of `verify/delivery/patch_eval.py`, which the verifiers
already use for the same questions: `pod_label` for the pod a per-pod command was sent to,
`exec_detail` for whichever stream spoke, else the exit code, `failure_log_tail` for the tail
itself, read on the rank's own pod and on this check's own budget, and `log_note` for the text
either branch ends up with. The pod the rejections are driven against is `tests/verifier_pod.py`,
so a programmed failure - a probe that cannot be reached, a log tail that cannot be fetched - fails
the way the real transport does. A diagnostic may still only explain the verdict: an unfetchable
log tail, and a reply carrying no tail, both keep the exit code that was already decided.

The Ray-namespace branch attests a whole topology out of a single reply, so it carries six further
rejections of its own: a probe that could not be run at all, a reply that is not exactly one status
line, one that does not parse, one that is not a record per declared rank, one that does not cover
every rank exactly once, and one that states a rank's process evidence in some other shape. Each is
tabulated in `docs/evaluation.md`, and an operator who meets one has no pod to go to, only the
reply that was refused, so each text is asserted whole here.

Arguments: none. Example: python -m pytest tests/test_service_liveness_diagnostics.py -q
Everything runs offline against doubles: no pod, service, or model is started.
"""
from __future__ import annotations

import json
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
    check_ray_launches,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNING = ExecResult(return_code=0, stdout="RUNNING\n", stderr="")
# The trusted payload the Ray-namespace check runs; see verify/delivery/ray_service_probe.py.
RAY_PROBE = "ray_service_probe.py"


def state(rank: int) -> str:
    """Return the needle of the rc/PID state probe of one rank.

    The state command reads `rank-<n>.rc` and `rank-<n>.pid`; the log tail that follows an exited
    rank reads `rank-<n>.log`, so the two commands of one rank are programmed apart.
    """
    return f"rank-{rank}.rc"


def log(rank: int) -> str:
    return f"rank-{rank}.log"


def ray_status(*rows: dict[str, object]) -> ExecResult:
    """Answer the Ray probe the way its payload does: one HARBOR_RAY_STATUS line on stdout."""
    return ExecResult(
        return_code=0, stdout=f"HARBOR_RAY_STATUS={json.dumps(list(rows))}\n", stderr=""
    )


def ray_row(rank: int, **fields: object) -> dict[str, object]:
    """Describe one rank the way `serve_controller.diagnostics` reports it, exited by default.

    The real reply always carries a `tail` key, empty when the actor found no log or an empty one;
    a check that omits it here is asking what an operator reads when a reply is less complete than
    the controller promises.
    """
    return {
        "rank": rank, "host": f"serve-pod-{rank}", "running": False, "launch_rc": 17, **fields,
    }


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


class RayStatusExitTest(unittest.IsolatedAsyncioTestCase):
    """The Ray-namespace check reads a rank's tail out of a trusted reply, not off a pod.

    There is no fetch here that could fail, so the only way this tail goes missing is a reply that
    carries nothing in it - which is exactly what a rank that died before its first write leaves.
    """

    def setUp(self) -> None:
        self.environment = VerifierPod()

    async def exited(self, *rows: dict[str, object]) -> str:
        self.environment.respond(RAY_PROBE, ray_status(*rows))
        with self.assertRaises(ServiceExitedError) as raised:
            await check_ray_launches(self.environment, "python3", len(rows))
        return str(raised.exception)

    async def test_the_tail_the_actor_read_is_quoted_as_the_explanation(self) -> None:
        message = await self.exited(ray_row(0, tail="  CUDA out of memory\n"))

        self.assertEqual(
            message, "Ray rank-0 (serve-pod-0) service_failed rc=17: CUDA out of memory"
        )

    async def test_an_empty_tail_reads_as_the_note_rather_than_as_nothing(self) -> None:
        """A message ending at its colon says less than one saying the log was empty."""
        message = await self.exited(ray_row(0, tail=""))

        self.assertEqual(
            message, "Ray rank-0 (serve-pod-0) service_failed rc=17: <no log output>"
        )

    async def test_a_reply_that_carried_no_tail_at_all_reads_the_same(self) -> None:
        self.assertEqual(
            await self.exited(ray_row(0)),
            "Ray rank-0 (serve-pod-0) service_failed rc=17: <no log output>",
        )

    async def test_a_tail_that_is_not_text_does_not_replace_the_exit_code(self) -> None:
        """The reply is decoded from JSON, and the exit code in it is already the verdict."""
        for tail in (None, 0, ["worker failed"]):
            with self.subTest(tail=tail):
                self.environment = VerifierPod()
                self.assertEqual(
                    await self.exited(ray_row(0, tail=tail)),
                    "Ray rank-0 (serve-pod-0) service_failed rc=17: <no log output>",
                )

    async def test_an_exited_worker_is_reported_beside_a_healthy_head(self) -> None:
        """Rank 0 answering is not an attestation of the cluster, so every rank is read."""
        message = await self.exited(
            {"rank": 0, "host": "serve-pod-0", "running": True, "launch_rc": None},
            ray_row(1, tail="killed by signal"),
        )

        self.assertEqual(
            message, "Ray rank-1 (serve-pod-1) service_failed rc=17: killed by signal"
        )

    async def test_a_rank_that_stopped_without_a_code_still_names_its_state(self) -> None:
        """No wrapper rc and nothing running is an exit the actor could not put a code on."""
        message = await self.exited(ray_row(0, launch_rc=None, tail=""))

        self.assertEqual(
            message, "Ray rank-0 (serve-pod-0) service_failed rc=None: <no log output>"
        )

    async def test_a_live_topology_is_not_reported_at_all(self) -> None:
        rows = [
            {"rank": rank, "host": f"serve-pod-{rank}", "running": True, "launch_rc": None}
            for rank in range(2)
        ]
        self.environment.respond(RAY_PROBE, ray_status(*rows))

        await check_ray_launches(self.environment, "python3", 2)

        self.assertEqual(len(self.environment.commands(RAY_PROBE)), 1)


class RayStatusRejectionTest(unittest.IsolatedAsyncioTestCase):
    """Every rank of a Ray deployment is attested out of one reply, so each way that reply can fail
    to attest the topology is its own rejection - and every one of them is a row of
    `docs/evaluation.md`, which is the only account an operator gets of a probe that answered with
    something other than the state of every rank. None of them names a pod: this probe is run once,
    from the head, and asks each rank's actor, so there is no pod the rejection could be routed to.
    """

    def setUp(self) -> None:
        self.environment = VerifierPod()

    async def rejected(self, answer: object, count: int = 1) -> str:
        """Answer the probe with *answer* and return the text the check rejects the reply with."""
        self.environment.respond(RAY_PROBE, answer)
        with self.assertRaises(ServiceProbeError) as raised:
            await check_ray_launches(self.environment, "python3", count)
        return str(raised.exception)

    async def test_a_probe_that_could_not_be_run_reports_the_transport_error(self) -> None:
        """No rank was queried, so the rejection is about the probe rather than about a service."""
        error = RuntimeError("exec channel closed")

        self.assertEqual(
            await self.rejected(raising(error)), f"Ray status probe failed: {error}"
        )

    async def test_a_probe_that_exited_nonzero_is_quoted_by_the_stream_that_spoke(self) -> None:
        self.assertEqual(
            await self.rejected(
                ExecResult(return_code=1, stdout="", stderr="  ray client could not attach\n")
            ),
            "Ray status missing:   ray client could not attach\n",
        )

    async def test_a_probe_that_printed_no_status_line_is_reported_as_missing(self) -> None:
        """A clean exit is not an attestation: the status line is the only thing that attests."""
        for stdout in ("", "attaching to the cluster\n"):
            with self.subTest(stdout=stdout):
                self.environment = VerifierPod()
                self.assertEqual(
                    await self.rejected(ExecResult(return_code=0, stdout=stdout, stderr="")),
                    f"Ray status missing: {stdout}",
                )

    async def test_two_status_lines_are_refused_rather_than_read(self) -> None:
        """Two replies in one stream leave no way to say which one describes this topology."""
        rows = json.dumps([ray_row(0, running=True, launch_rc=None)])

        message = await self.rejected(ExecResult(
            return_code=0,
            stdout=f"HARBOR_RAY_STATUS={rows}\nHARBOR_RAY_STATUS={rows}\n",
            stderr="",
        ))

        self.assertTrue(message.startswith("Ray status missing:"), message)

    async def test_a_status_line_that_is_not_json_is_refused(self) -> None:
        message = await self.rejected(
            ExecResult(return_code=0, stdout="HARBOR_RAY_STATUS={rank: 0\n", stderr="")
        )

        self.assertEqual(message, "Malformed Ray status")

    async def test_a_reply_that_is_not_a_record_per_rank_is_a_topology_mismatch(self) -> None:
        """The reply has to be one record per declared rank before any rank's state is read."""
        healthy = ray_row(0, running=True, launch_rc=None)
        for rows in ([], [healthy], [healthy, "rank-1 is up"], healthy):
            with self.subTest(rows=rows):
                self.environment = VerifierPod()
                answer = ExecResult(
                    return_code=0, stdout=f"HARBOR_RAY_STATUS={json.dumps(rows)}\n", stderr=""
                )

                self.assertEqual(
                    await self.rejected(answer, count=2), "Ray status topology mismatch"
                )

    async def test_records_that_do_not_cover_every_rank_once_are_refused(self) -> None:
        """A duplicated or absent rank leaves one rank's state unread, which is how a dead worker
        would pass as attested; the count alone cannot catch that."""
        for ranks in ((0, 0), (1, 0), (0, 2)):
            with self.subTest(ranks=ranks):
                self.environment = VerifierPod()
                rows = [ray_row(rank, running=True, launch_rc=None) for rank in ranks]

                self.assertEqual(
                    await self.rejected(ray_status(*rows), count=2), "Ray status rank mismatch"
                )

    async def test_a_record_that_does_not_type_its_process_evidence_is_refused(self) -> None:
        """The exit verdict is read from these two fields, so a reply that states them in some
        other shape is unconfirmed rather than healthy - `'0'` is not an exit code of zero."""
        for fields in ({"running": "yes"}, {"running": None}, {"launch_rc": "0"},
                       {"launch_rc": 0.0}, {"launch_rc": True}):
            with self.subTest(fields=fields):
                self.environment = VerifierPod()
                row = ray_row(0, **{"running": True, "launch_rc": None, **fields})

                self.assertEqual(
                    await self.rejected(ray_status(row)), "Ray status invalid process evidence"
                )


class TailNoteHomeTest(unittest.TestCase):
    """The notes an absent log leaves live in one module, the way the pod label does."""

    def test_the_tail_is_fetched_through_the_shared_helper(self) -> None:
        self.assertIs(service_liveness.failure_log_tail, patch_eval.failure_log_tail)

    def test_both_branches_render_their_tail_through_the_shared_helper(self) -> None:
        """One branch fetches its tail and one is handed it; the rendering has to be one rule."""
        self.assertIs(service_liveness.log_note, patch_eval.log_note)
        self.assertEqual(patch_eval.log_note(""), "<no log output>")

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
