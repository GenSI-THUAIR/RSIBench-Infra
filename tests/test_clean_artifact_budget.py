"""The clean-artifact phase is sized before it opens, and only the media a run returns raises it.

`verify/inference/infer_verifier.py` collects a finished benchmark inside a `clean-artifact` phase,
and a phase budget is what aborts an evaluation - so the number handed to it decides whether a run
that measured correctly is still allowed to bring its evidence home. Every task collects under one
shared floor; a video-only task that also returns its generated MP4 files is the one case where the
collection is large and serial, and there the floor is raised from what the platform estimates that
transfer will take. These checks hold that sizing rule in place:

* the floor is what a task collects under unless it both returns media and runs on a platform that
  can price a transfer - `completed_files_budget` is an optional environment capability, so the
  branch has to survive its absence rather than assume it;
* an estimate may only raise the floor. It is multiplied, because the estimator is sized for a
  conservative transfer rate, and then capped, because one slow transfer may not outlive the
  verifier's own deadline; a small estimate therefore leaves the floor alone rather than shortening
  the phase that the rest of the collection step still has to finish inside;
* what the estimate is asked about is what a media-collecting run actually moves: the evidence
  manifest, the summary, and one file per declared case. A priced path the collection step never
  requests would tune the multiplier and the ceiling against a transfer that does not happen.

The estimator here is a double. The real one exists only on the platform environment, so the branch
is unreachable offline through a published contract: the one video task collects summary-only, while
the module default for `collect_video_outputs` is to return the media.

Arguments: none. Example: python -m pytest tests/test_clean_artifact_budget.py -q
Everything runs offline against doubles: no pod, platform, service, or model is reached.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tests.verifier_pod import VerifierPod
from verify.inference import infer_verifier
from verify.inference.infer_verifier import (
    BENCHMARK_LOG_ARCHIVE_SEC,
    CLEAN_ARTIFACT_BUDGET_CEILING_SEC,
    CLEAN_ARTIFACT_BUDGET_SEC,
    CLEAN_ARTIFACT_TRANSFER_MULTIPLIER,
    InferVerifier,
    _clean_artifact_budget,
    _video_evidence_transfer,
)

CASE_IDS = ["case-1", "case-2"]
VIDEO_ONLY: dict[str, Any] = {"video_benchmark": {"mode": "video-only", "case_ids": CASE_IDS}}
PLAIN_CFG: dict[str, Any] = {"bench_serving": {"bench_timeout_sec": 5400}}
COLLECTS_MEDIA = SimpleNamespace(gate_kind="video-reference", collect_video_outputs=True)
SUMMARY_ONLY = SimpleNamespace(gate_kind="video-reference", collect_video_outputs=False)
PLAIN_CONFIG = SimpleNamespace(gate_kind="gsm8k-openai-chat", collect_video_outputs=False)


class Estimator:
    """A platform that can price a transfer, recording what it was asked about."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.asked: list[list[str]] = []

    async def completed_files_budget(self, remote_files: list[str]) -> float:
        self.asked.append(list(remote_files))
        return self.seconds


def budget(environment: object, raw_cfg: dict, config: Any) -> int:
    """Size one clean-artifact phase the way `_run_clean_benchmark` sizes it before entering it."""
    return asyncio.run(_clean_artifact_budget(environment, raw_cfg, config))


class SharedFloorTest(unittest.TestCase):
    """Only a media-collecting video run on a platform that can price a transfer leaves the floor."""

    def test_a_task_that_returns_no_media_collects_under_the_floor(self) -> None:
        """The estimator is left untouched: pricing a transfer that is not about to happen would
        size the phase against the small documents every task collects anyway."""
        platform = Estimator(10_000)

        self.assertEqual(budget(platform, PLAIN_CFG, PLAIN_CONFIG), CLEAN_ARTIFACT_BUDGET_SEC)
        self.assertEqual(platform.asked, [])

    def test_a_summary_only_video_run_collects_under_the_floor(self) -> None:
        """Declining the MP4 files is what keeps the collection small, so the contract field
        decides this and not the gate kind."""
        platform = Estimator(10_000)

        self.assertEqual(budget(platform, VIDEO_ONLY, SUMMARY_ONLY), CLEAN_ARTIFACT_BUDGET_SEC)
        self.assertEqual(platform.asked, [])

    def test_a_mode_other_than_video_only_collects_under_the_floor(self) -> None:
        """A single-output video run brings back one optional file, not a file per case."""
        platform = Estimator(10_000)
        raw_cfg = {"video_benchmark": {"mode": "video-and-text", "case_ids": CASE_IDS}}

        self.assertEqual(budget(platform, raw_cfg, COLLECTS_MEDIA), CLEAN_ARTIFACT_BUDGET_SEC)
        self.assertEqual(platform.asked, [])

    def test_a_platform_that_cannot_price_a_transfer_collects_under_the_floor(self) -> None:
        """`completed_files_budget` is optional, so a platform without it has to be sized rather
        than fail on a capability the verifier only ever asks for."""
        pod = VerifierPod()
        self.assertFalse(hasattr(pod, "completed_files_budget"))

        self.assertEqual(budget(pod, VIDEO_ONLY, COLLECTS_MEDIA), CLEAN_ARTIFACT_BUDGET_SEC)


class RaisedBudgetTest(unittest.TestCase):
    """An estimate is multiplied, then capped, and may never shorten the phase."""

    def test_the_estimate_is_multiplied_for_a_large_serial_transfer(self) -> None:
        platform = Estimator(900)

        self.assertEqual(
            budget(platform, VIDEO_ONLY, COLLECTS_MEDIA),
            900 * CLEAN_ARTIFACT_TRANSFER_MULTIPLIER,
        )

    def test_an_estimate_under_the_floor_leaves_the_floor_alone(self) -> None:
        """The floor covers the rest of the collection step - the archived tail, the gate copies,
        the optional performance files - so a cheap media transfer may not shorten the phase."""
        platform = Estimator(1)

        self.assertEqual(budget(platform, VIDEO_ONLY, COLLECTS_MEDIA), CLEAN_ARTIFACT_BUDGET_SEC)

    def test_a_slow_transfer_is_capped_so_it_cannot_outlive_the_verifier(self) -> None:
        """The verifier's own phase is the outer deadline: an estimate is evidence about one
        transfer, never a licence to spend the whole trial on it."""
        platform = Estimator(1_000_000)

        self.assertEqual(
            budget(platform, VIDEO_ONLY, COLLECTS_MEDIA), CLEAN_ARTIFACT_BUDGET_CEILING_SEC
        )

    def test_a_fractional_estimate_is_rounded_up_to_whole_seconds(self) -> None:
        """A phase budget is whole seconds, so rounding down would hand the transfer less time
        than the estimate it was derived from."""
        platform = Estimator(300.4)

        sized = budget(platform, VIDEO_ONLY, COLLECTS_MEDIA)

        self.assertEqual(sized, math.ceil(300.4 * CLEAN_ARTIFACT_TRANSFER_MULTIPLIER))
        self.assertIsInstance(sized, int)
        self.assertGreaterEqual(sized, 300.4 * CLEAN_ARTIFACT_TRANSFER_MULTIPLIER)

    def test_the_sizing_rule_stays_between_its_own_bounds(self) -> None:
        """A multiplier below one, or a ceiling under the floor, would let the branch shorten a
        phase it exists only to lengthen. The archive copy is held to half the same floor, so a
        failing run can still pay for its log and raise the exit code inside one budget."""
        self.assertGreaterEqual(CLEAN_ARTIFACT_TRANSFER_MULTIPLIER, 1)
        self.assertLess(CLEAN_ARTIFACT_BUDGET_SEC, CLEAN_ARTIFACT_BUDGET_CEILING_SEC)
        self.assertLessEqual(BENCHMARK_LOG_ARCHIVE_SEC * 2, CLEAN_ARTIFACT_BUDGET_SEC)


class PricedTransferTest(unittest.IsolatedAsyncioTestCase):
    """What the estimate is asked about has to be what a media-collecting run moves."""

    def test_the_priced_list_names_the_documents_and_one_file_per_case(self) -> None:
        platform = Estimator(900)

        budget(platform, VIDEO_ONLY, COLLECTS_MEDIA)

        self.assertEqual(
            platform.asked,
            [
                [
                    "/logs/verifier/video-evidence.json",
                    "/logs/verifier/benchmark-summary.json",
                    "/logs/verifier/video-outputs/case-1.mp4",
                    "/logs/verifier/video-outputs/case-2.mp4",
                ]
            ],
        )

    def test_the_published_video_contract_prices_every_case_it_declares(self) -> None:
        """The case list is contract data: a task that declares more cases returns more files, so
        the estimate has to grow with the contract rather than with a count written here."""
        tests = Path(__file__).resolve().parents[1] / "tasks/infer-wan2p2ti2v-5b/tests"
        video_benchmark = json.loads((tests / "verifier-config.json").read_text())[
            "video_benchmark"
        ]

        priced = _video_evidence_transfer(video_benchmark)

        self.assertEqual(len(priced), len(video_benchmark["case_ids"]) + 2)
        for case_id in video_benchmark["case_ids"]:
            self.assertIn(f"/logs/verifier/video-outputs/{case_id}.mp4", priced)

    async def test_a_media_collecting_run_requests_every_path_it_was_priced_for(self) -> None:
        """Driven against the pod double, which records the two download contracts separately: a
        priced path the collection step never asks for would tune the multiplier and the ceiling
        against a transfer that does not happen."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            media = {case_id: f"video-{case_id}".encode() for case_id in CASE_IDS}
            cases = [
                {
                    "id": case_id,
                    "file": f"video-outputs/{case_id}.mp4",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
                for case_id, payload in media.items()
            ]
            pod = VerifierPod()
            pod.publish_benchmark({"gate": {"accuracy": 1.0, "passed": True, "cases": cases}})
            pod.publish("video-evidence.json", {"cases": cases})
            for case_id, payload in media.items():
                pod.publish(f"video-outputs/{case_id}.mp4", payload)
            verifier = SimpleNamespace(
                environment=pod,
                trial_paths=SimpleNamespace(verifier_dir=root),
                logger=SimpleNamespace(info=lambda *args: None),
            )

            async def collect(ids: list[str], **kwargs: Any) -> dict:
                return await InferVerifier._download_video_evidence(verifier, ids, **kwargs)

            verifier._download_video_evidence = collect

            await InferVerifier._collect_clean_benchmark(verifier, 0, VIDEO_ONLY, COLLECTS_MEDIA)

            requested = set(pod.downloads) | set(pod.completed_downloads)
            priced = set(_video_evidence_transfer(VIDEO_ONLY["video_benchmark"]))
            self.assertEqual(priced - requested, set())


if __name__ == "__main__":
    unittest.main()
