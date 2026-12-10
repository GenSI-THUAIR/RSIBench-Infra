"""Tests for the pure-function protocol of the generic video-reference evaluator."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from verify.resources import payload_module
video = payload_module("video_eval.py")
from verify.resources import payload_module
_form_value = payload_module("video_eval.py")._form_value
_media_contract = payload_module("video_eval.py")._media_contract


def synthetic_benchmark() -> dict:
    """A synthetic protocol for CPU unit tests only; these numbers and receipts must never admit a real model."""
    return {
        "mode": "video-only", "case_ids": ["a-42", "a-43", "b-42", "b-43"],
        "endpoint_path": "/v1/videos/sync", "timeout_sec": 5,
        "warmup_num_inference_steps": 1, "reference_manifest_sha256": "a" * 64,
        "warmup": {"prompt": "public synthetic warmup only", "seed": 0},
        "request": {"width": 32, "height": 32, "num_frames": 5, "fps": 24,
                    "num_inference_steps": 4, "guidance_scale": 5, "flow_shift": 5,
                    "negative_prompt": "synthetic only", "extra_params": {"sample_solver": "unipc"}},
        "identity": {"model_revision": "synthetic", "weights_manifest_sha256": "synthetic",
                     "engine_commit": "synthetic", "image_digest": "synthetic",
                     "sampling": {"dtype": "float32", "fixture": True},
                     "metric_identity": {"name": "synthetic-test-not-lpips"}},
        "quality": {"expected_video_codec": "h264", "expected_fps": 24,
                    "expected_frame_count": 5, "duration_tolerance_sec": 0.001,
                    "timestamp_tolerance_sec": 0.0001,
                    "lpips_max": 0.01, "lpips_worst_frame_max": 0.02,
                    "temporal_delta_mae_max": 0.01, "temporal_delta_worst_max": 0.02,
                    "motion_ratio_min": 0.9, "motion_ratio_max": 1.1},
        "calibration": {"status": "admitted", "path": "/synthetic/receipt.json", "sha256": "b" * 64},
    }


def synthetic_metrics() -> dict:
    """Return positive-control metrics for protocol unit tests only."""
    return {"frame_count": 5, "lpips": 0.0, "lpips_worst_frame": 0.0,
            "temporal_delta_mae": 0.0, "temporal_delta_worst": 0.0, "motion_ratio": 1.0}


def write_pool(root: Path, benchmark: dict, payload: bytes = b"synthetic-not-mp4") -> Path:
    """Build a synthetic pool and receipt bound to trusted assets; this is not a GPU calibration."""
    cases = []
    for i, case_id in enumerate(benchmark["case_ids"]):
        path = root / f"{case_id}.mp4"
        path.write_bytes(payload)
        cases.append({"id": case_id, "prompt": "scene-a" if i < 2 else "scene-b",
                      "seed": 42 + i % 2, "reference": path.name, "sha256": video._sha256(path)})
    path = root / "pool.json"
    path.write_text(json.dumps({"schema": "video-reference-pool/1", "identity": benchmark["identity"],
                                "request": benchmark["request"], "cases": cases}))
    benchmark["reference_manifest_sha256"] = video._sha256(path)
    protocol_hash = video._json_sha256({k: v for k, v in benchmark.items() if k != "calibration"})
    runs = []
    families = ["baseline"] * 3 + ["known-good"] + sorted(video.VIDEO_NEGATIVE_FAMILIES)
    for i, family in enumerate(families):
        metrics = synthetic_metrics()
        if family in video.VIDEO_NEGATIVE_FAMILIES:
            metrics["temporal_delta_mae"] = 0.8
        report_path = root / f"run-{i}.json"
        report_path.write_text(json.dumps({"protocol_sha256": protocol_hash, "cases": [
            {"id": c["id"], "contract": {"passed": True}, "video": metrics} for c in cases
        ]}))
        runs.append({"run_id": f"synthetic-{i}", "family": family,
                     "report": report_path.name, "sha256": video._sha256(report_path)})
    receipt_path = root / "receipt.json"
    receipt_path.write_text(json.dumps({"schema": "video-calibration/1", "protocol_sha256": protocol_hash, "runs": runs}))
    benchmark["calibration"] = {"status": "admitted", "path": str(receipt_path), "sha256": video._sha256(receipt_path)}
    return path


def patch_manifest(benchmark: dict, pool: Path, mutate) -> None:
    """Apply one change to the reference manifest and rebind its hash, as a trusted publisher would."""
    manifest = json.loads(pool.read_text())
    mutate(manifest)
    pool.write_text(json.dumps(manifest))
    benchmark["reference_manifest_sha256"] = video._sha256(pool)


def patch_receipt(benchmark: dict, mutate) -> None:
    """Apply one change to the calibration receipt and rebind its hash."""
    path = Path(benchmark["calibration"]["path"])
    receipt = json.loads(path.read_text())
    mutate(receipt)
    path.write_text(json.dumps(receipt))
    benchmark["calibration"]["sha256"] = video._sha256(path)


def patch_report(benchmark: dict, index: int, mutate) -> None:
    """Apply one change to a single calibration run report and rebind the report and receipt hashes."""
    receipt_path = Path(benchmark["calibration"]["path"])
    runs = json.loads(receipt_path.read_text())["runs"]
    report_path = receipt_path.parent / runs[index]["report"]
    report = json.loads(report_path.read_text())
    mutate(report)
    report_path.write_text(json.dumps(report))
    digest = video._sha256(report_path)
    patch_receipt(benchmark, lambda receipt: receipt["runs"][index].update({"sha256": digest}))


def fail_every_case(report: dict) -> None:
    """Make every case of one calibration report fail the temporal quality threshold."""
    for case in report["cases"]:
        case["video"]["temporal_delta_mae"] = 0.8


class VideoEvalTest(unittest.TestCase):
    def test_form_value_encodes_nested_extra_params(self) -> None:
        self.assertEqual(
            _form_value({"task": "t2va", "audio_flow_shift": 3.0}),
            '{"task":"t2va","audio_flow_shift":3.0}',
        )
        self.assertEqual(_form_value(True), "true")

    def test_media_contract_accepts_h3_output(self) -> None:
        probe = {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 672,
                    "height": 384,
                    "r_frame_rate": "24/1",
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "32000",
                    "channels": 2,
                },
            ],
            "format": {"duration": "4.458"},
        }
        request = {"width": 672, "height": 384}
        quality = {
            "expected_video_codec": "h264",
            "expected_audio_codec": "aac",
            "expected_fps": 24,
            "expected_audio_sample_rate": 32000,
            "expected_audio_channels": 2,
        }
        result = _media_contract(probe, request, quality)
        self.assertTrue(result["passed"])
        self.assertTrue(all(result["checks"].values()))


class VideoOnlyProtocolTest(unittest.TestCase):
    def test_audio_video_still_requires_audio(self) -> None:
        """The legacy mode must fail on missing audio instead of degrading to video only."""
        with self.assertRaisesRegex(ValueError, "audio"):
            _media_contract({"streams": [{"codec_type": "video"}]}, {}, {})

    def test_unadmitted_or_incomplete_config_rejected(self) -> None:
        """Video-only must not be scored with the default thresholds or with a pending receipt."""
        benchmark = synthetic_benchmark()
        video.validate_video_only(benchmark)
        for key in video.VIDEO_ONLY_THRESHOLDS:
            broken = copy.deepcopy(benchmark)
            del broken["quality"][key]
            with self.subTest(key=key), self.assertRaises(KeyError):
                video.validate_video_only(broken)
        benchmark["calibration"]["status"] = "pending"
        with self.assertRaisesRegex(ValueError, "pending"):
            video.validate_video_only(benchmark)

    def test_unknown_mode_rejected(self) -> None:
        """A misspelled mode must not fall through to the default audio-video path."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text(json.dumps({"video_benchmark": {"mode": "video-olny"}}))
            with self.assertRaisesRegex(ValueError, "mode"):
                video.evaluate("unused", root, root, config)

    def test_pool_requires_every_calibration_family(self) -> None:
        """A synthetic receipt validates the full path and proves a missing negative control cannot be admitted."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            path = write_pool(root, benchmark)
            self.assertEqual(len(video._load_video_pool(path, benchmark)), 4)
            receipt_path = Path(benchmark["calibration"]["path"])
            receipt = json.loads(receipt_path.read_text())
            receipt["runs"].pop()
            receipt_path.write_text(json.dumps(receipt))
            benchmark["calibration"]["sha256"] = video._sha256(receipt_path)
            with self.assertRaisesRegex(ValueError, "Missing repeated baseline"):
                video._load_video_pool(path, benchmark)

    def test_timed_pool_cannot_reuse_warmup_input(self) -> None:
        """Even with a different step count, the timed input may not reuse the warmup prompt or seed."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            benchmark["warmup"] = {"prompt": "scene-a", "seed": 42}
            pool = write_pool(root, benchmark)
            with self.assertRaisesRegex(ValueError, "cannot reuse warmup"):
                video._load_video_pool(pool, benchmark)

    def test_negative_label_cannot_force_failure(self) -> None:
        """A negative control must be rejected by the actual metrics, not trusted because of its family label."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            path = write_pool(root, benchmark)
            receipt_path = Path(benchmark["calibration"]["path"])
            receipt = json.loads(receipt_path.read_text())
            run = receipt["runs"][-1]
            report_path = root / run["report"]
            report = json.loads(report_path.read_text())
            for record in report["cases"]:
                record["video"] = synthetic_metrics()
            report_path.write_text(json.dumps(report))
            run["sha256"] = video._sha256(report_path)
            receipt_path.write_text(json.dumps(receipt))
            benchmark["calibration"]["sha256"] = video._sha256(receipt_path)
            with self.assertRaisesRegex(ValueError, "not rejected by quality metrics"):
                video._load_video_pool(path, benchmark)

    def test_reference_or_protocol_drift_rejected(self) -> None:
        """Reference content, the full sampling parameters, and threshold drift all invalidate an old receipt."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            path = write_pool(root, benchmark)
            benchmark["quality"]["lpips_max"] = 0.8
            with self.assertRaisesRegex(ValueError, "Calibration is not bound"):
                video._load_video_pool(path, benchmark)
            benchmark["quality"]["lpips_max"] = 0.01
            (root / "a-42.mp4").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "content drift"):
                video._load_video_pool(path, benchmark)

    def test_exact_reference_quality_is_not_execution_proof(self) -> None:
        """Identical correct output passes numeric quality; pre-recording is left to the OCI layer check."""
        self.assertTrue(all(video._quality_checks(synthetic_metrics(), synthetic_benchmark()["quality"]).values()))

    def test_nonfinite_metric_fails_closed(self) -> None:
        """NaN/Inf and static high consistency must both fail the temporal quality gate."""
        quality = synthetic_benchmark()["quality"]
        for key in synthetic_metrics():
            if key == "frame_count":
                continue
            metrics = synthetic_metrics()
            metrics[key] = float("nan")
            self.assertFalse(all(video._quality_checks(metrics, quality).values()))
        metrics = synthetic_metrics()
        metrics["motion_ratio"] = 0
        self.assertFalse(all(video._quality_checks(metrics, quality).values()))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_real_temporal_arrays_reject_repeat_padding_and_resize(self) -> None:
        """Real array negative controls: static repeated frames, frame padding, and rescaling; not a threshold calibration."""
        import numpy as np

        rng = np.random.default_rng(42)
        reference = rng.random((5, 32, 32, 3), dtype=np.float32)
        quality = synthetic_benchmark()["quality"]
        known_good = video._temporal_metrics(reference, reference.copy())
        self.assertEqual(known_good["temporal_delta_mae"], 0)
        self.assertEqual(known_good["motion_ratio"], 1)
        negatives = [np.repeat(reference[:1], 5, axis=0),
                     np.concatenate([reference[:2], np.repeat(reference[1:2], 3, axis=0)]),
                     np.repeat(np.repeat(reference[:, ::2, ::2], 2, axis=1), 2, axis=2)]
        for candidate in negatives:
            metrics = {**synthetic_metrics(), **video._temporal_metrics(reference, candidate)}
            self.assertFalse(all(video._quality_checks(metrics, quality).values()))
        with self.assertRaisesRegex(ValueError, "non-zero motion"):
            video._temporal_metrics(negatives[0], negatives[0])

    @unittest.skipUnless(importlib.util.find_spec("av"), "requires PyAV")
    def test_real_mp4_decode_and_workload_contract(self) -> None:
        """Really encode and fully decode an MP4 to verify frame count, duration, and timeline without fake metadata."""
        import av
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            path = root / "moving.mp4"
            container = av.open(str(path), mode="w")
            stream = container.add_stream("libx264", rate=24)
            stream.width = stream.height = 32
            stream.pix_fmt = "yuv420p"
            for i in range(5):
                pixels = np.zeros((32, 32, 3), dtype=np.uint8)
                pixels[:, i * 4:i * 4 + 4, :] = 255
                for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            container.close()
            result = video._video_only_contract(path, benchmark["request"], benchmark["quality"])
            self.assertTrue(result["passed"], result)
            self.assertEqual(video._decode_video(path).shape, (5, 32, 32, 3))
            bad_quality = {**benchmark["quality"], "expected_frame_count": 6}
            self.assertFalse(video._video_only_contract(path, benchmark["request"], bad_quality)["passed"])
            mkv = root / "not-mp4.mkv"
            container = av.open(str(mkv), mode="w")
            stream = container.add_stream("libx264", rate=24)
            stream.width = stream.height = 32
            stream.pix_fmt = "yuv420p"
            for pixels in video._decode_video(path):
                for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
            container.close()
            result = video._video_only_contract(mkv, benchmark["request"], benchmark["quality"])
            self.assertFalse(result["checks"]["mp4_container"])
            self.assertFalse(result["passed"])

    def test_media_failure_keeps_all_evidence_and_negative_gate(self) -> None:
        """A wrong media workload is not padded; the whole work set is still reclaimed and forms a negative gate."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            pool = write_pool(root, benchmark)
            config = root / "config.json"
            config.write_text(json.dumps({"video_benchmark": benchmark}))

            def generate(endpoint, endpoint_path, request, output, timeout):
                """Generate synthetic negative-control evidence, with media metadata from a separate mock."""
                output.write_bytes(b"synthetic-short-video")
                return 0.5

            with patch.object(video, "_run_request", side_effect=generate), patch.object(
                video, "_video_only_contract", side_effect=[{"passed": True}] * 4 + [{"passed": False}] * 4
            ), patch.object(video, "_video_metrics") as metrics:
                summary = video.evaluate("unused", pool, root / "output", config)
            metrics.assert_not_called()
            self.assertFalse(summary["gate"]["passed"])
            self.assertEqual(summary["gate"]["accuracy"], 0.0)
            self.assertEqual(len(summary["gate"]["cases"]), 4)
            self.assertEqual(len(list((root / "output/video-outputs").glob("*.mp4"))), 4)
            self.assertTrue((root / "output/video-evidence.json").is_file())

    def test_full_workset_timing_evidence_and_gate(self) -> None:
        """Really run the evaluator orchestration with a fixed synthetic generator and metrics, isolating protocol from model quality."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            pool = write_pool(root, benchmark)
            config = root / "config.json"
            config.write_text(json.dumps({"video_benchmark": benchmark}))
            requests = []

            def generate(endpoint, endpoint_path, request, output, timeout):
                """A synthetic request writes a small evidence file and records every request."""
                requests.append(request)
                output.write_bytes(b"synthetic-generated")
                return 0.5

            with patch.object(video, "_run_request", side_effect=generate), patch.object(
                video, "_video_only_contract", return_value={"passed": True}
            ), patch.object(video, "_video_metrics", return_value=synthetic_metrics()), patch.object(
                video.time, "perf_counter", side_effect=[100.0, 104.0]
            ):
                summary = video.evaluate("unused", pool, root / "output", config)
            self.assertEqual(len(requests), 5)
            self.assertEqual(requests[0]["num_inference_steps"], 1)
            self.assertTrue(all(r["num_inference_steps"] == 4 for r in requests[1:]))
            self.assertEqual(summary["performance"]["output_throughput"], 3600)
            self.assertEqual(summary["performance"]["wall_time_sec"], 4)
            self.assertTrue(summary["gate"]["passed"])
            evidence = json.loads((root / "output/video-evidence.json").read_text())
            self.assertEqual([r["id"] for r in evidence["cases"]], benchmark["case_ids"])
            self.assertEqual(len(list((root / "output/video-outputs").glob("*.mp4"))), 4)

    def test_corrupt_trusted_reference_fails_before_timing(self) -> None:
        """A reference that breaks the media contract stops the run instead of becoming the quality target."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            pool = write_pool(root, benchmark)
            with patch.object(video, "_run_request") as request, patch.object(
                video, "_video_only_contract", return_value={"passed": False}
            ):
                with self.assertRaisesRegex(ValueError, "Reference failed media contract: a-42"):
                    video._evaluate_video_only("unused", pool, root / "output", benchmark)
            request.assert_not_called()

    def test_non_positive_elapsed_time_cannot_be_scored(self) -> None:
        """A clock that does not advance would divide by zero videos/hour, so the run fails instead."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            pool = write_pool(root, benchmark)

            def generate(endpoint, endpoint_path, request, output, timeout):
                """A synthetic request writes a small evidence file so only the timing is under test."""
                output.write_bytes(b"synthetic-generated")
                return 0.5

            with patch.object(video, "_run_request", side_effect=generate), patch.object(
                video, "_video_only_contract", return_value={"passed": True}
            ), patch.object(video.time, "perf_counter", side_effect=[100.0, 100.0]):
                with self.assertRaisesRegex(ValueError, "Invalid elapsed time"):
                    video._evaluate_video_only("unused", pool, root / "output", benchmark)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
    def test_temporal_metrics_require_comparable_frame_stacks(self) -> None:
        """Temporal quality compares consecutive frame deltas, so mismatched or single-frame stacks fail."""
        import numpy as np

        reference = np.zeros((5, 8, 8, 3), dtype=np.float32)
        for candidate in (np.zeros((4, 8, 8, 3), dtype=np.float32), np.zeros((5, 4, 4, 3), dtype=np.float32)):
            with self.subTest(shape=candidate.shape), self.assertRaisesRegex(ValueError, "matching shapes"):
                video._temporal_metrics(reference, candidate)
        single = np.zeros((1, 8, 8, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "at least 2 frames"):
            video._temporal_metrics(single, single)


class VideoOnlyAdmissionTest(unittest.TestCase):
    """Each admission rule of the video-only protocol must reject its own kind of unadmitted configuration."""

    def test_every_admission_rule_rejects_its_own_violation(self) -> None:
        """One field changes per case, so each rule is proven by the message it raises instead of a neighbour."""
        rules = (
            ("mode falls back to audio-video", lambda b: b.update({"mode": "audio-video"}),
             ValueError, "explicit mode=video-only"),
            ("case_ids is not a list", lambda b: b.update({"case_ids": "a-42"}),
             ValueError, "at least 4 unique safe request IDs"),
            ("case_ids is too small to be diverse", lambda b: b.update({"case_ids": b["case_ids"][:3]}),
             ValueError, "at least 4 unique safe request IDs"),
            ("a case ID is not filesystem safe", lambda b: b.update({"case_ids": ["a 42", "a-43", "b-42", "b-43"]}),
             ValueError, "at least 4 unique safe request IDs"),
            ("a case ID is repeated", lambda b: b.update({"case_ids": ["a-42", "a-42", "b-42", "b-43"]}),
             ValueError, "at least 4 unique safe request IDs"),
            ("the manifest digest is not a hash", lambda b: b.update({"reference_manifest_sha256": "pending"}),
             ValueError, "reference_manifest_sha256 must be a valid SHA256 hex digest"),
            ("the calibration digest is not a hash", lambda b: b["calibration"].update({"sha256": "pending"}),
             ValueError, "calibration.sha256 must be a valid SHA256 hex digest"),
            ("the calibration path is relative", lambda b: b["calibration"].update({"path": "receipt.json"}),
             ValueError, "calibration.path must be an absolute path"),
            ("identity is not an object", lambda b: b.update({"identity": ["synthetic"]}),
             TypeError, "video identity must be a JSON object"),
            ("an identity field is blank", lambda b: b["identity"].update({"engine_commit": ""}),
             ValueError, "identity.engine_commit cannot be empty"),
            ("a threshold is a boolean", lambda b: b["quality"].update({"lpips_max": True}),
             TypeError, "quality.lpips_max must be a calibrated numeric threshold"),
            ("a threshold is a string", lambda b: b["quality"].update({"lpips_max": "0.01"}),
             TypeError, "quality.lpips_max must be a calibrated numeric threshold"),
            ("a threshold is not finite", lambda b: b["quality"].update({"lpips_max": float("nan")}),
             ValueError, "quality.lpips_max must be a finite non-negative number"),
            ("a threshold is negative", lambda b: b["quality"].update({"lpips_max": -0.01}),
             ValueError, "quality.lpips_max must be a finite non-negative number"),
            ("static videos are admitted", lambda b: b["quality"].update({"motion_ratio_min": 0.0}),
             ValueError, "Motion ratio bounds"),
            ("the motion bounds are inverted", lambda b: b["quality"].update({"motion_ratio_min": 1.2}),
             ValueError, "Motion ratio bounds"),
            ("the frame rate is zero", lambda b: b["quality"].update({"expected_fps": 0}),
             ValueError, "quality.expected_fps must be a finite positive number"),
            ("a tolerance is not finite", lambda b: b["quality"].update({"timestamp_tolerance_sec": float("inf")}),
             ValueError, "quality.timestamp_tolerance_sec must be a finite positive number"),
            ("a single frame is requested", lambda b: b["quality"].update({"expected_frame_count": 1}),
             ValueError, "at least 2 frames"),
            ("the video codec is not frozen", lambda b: b["quality"].update({"expected_video_codec": ""}),
             ValueError, "expected_video_codec must be frozen"),
            ("an audio gate parameter leaks in", lambda b: b["quality"].update({"audio_rms_ratio_min": 0.5}),
             ValueError, "does not accept audio gate parameters"),
            ("the shared request carries a prompt", lambda b: b["request"].update({"prompt": "shared"}),
             ValueError, "cannot include per-case prompt or seed"),
            ("the shared request carries a seed", lambda b: b["request"].update({"seed": 42}),
             ValueError, "cannot include per-case prompt or seed"),
            ("the warmup carries extra parameters", lambda b: b["warmup"].update({"num_frames": 5}),
             ValueError, "explicit independent prompt and integer seed"),
            ("the warmup prompt is blank", lambda b: b["warmup"].update({"prompt": "   "}),
             ValueError, "explicit independent prompt and integer seed"),
            ("the warmup seed is a boolean", lambda b: b["warmup"].update({"seed": True}),
             ValueError, "explicit independent prompt and integer seed"),
            ("a request dimension is zero", lambda b: b["request"].update({"width": 0}),
             ValueError, "video request.width must be positive"),
            ("the request frame rate disagrees", lambda b: b["request"].update({"fps": 30}),
             ValueError, "disagree with media quality contract"),
            ("the request frame count disagrees", lambda b: b["request"].update({"num_frames": 7}),
             ValueError, "disagree with media quality contract"),
            ("the request timeout is zero", lambda b: b.update({"timeout_sec": 0}),
             ValueError, "timeout_sec and warmup_num_inference_steps must be positive"),
            ("the warmup step count is zero", lambda b: b.update({"warmup_num_inference_steps": 0}),
             ValueError, "timeout_sec and warmup_num_inference_steps must be positive"),
        )
        self.assertIsNone(video.validate_video_only(synthetic_benchmark()))
        for label, mutate, error, pattern in rules:
            benchmark = synthetic_benchmark()
            mutate(benchmark)
            with self.subTest(rule=label), self.assertRaisesRegex(error, pattern):
                video.validate_video_only(benchmark)


class VideoOnlyPoolBindingTest(unittest.TestCase):
    """The frozen pool and its receipt must stay bound to the protocol and controls they were admitted with."""

    def test_every_pool_and_receipt_rule_rejects_its_own_violation(self) -> None:
        """Each case rebinds the hashes it did not mean to break, so the targeted rule is the one that fires."""
        rules = (
            ("the manifest content drifted", lambda b, pool: b.update({"reference_manifest_sha256": "a" * 64}),
             "Reference manifest hash mismatch"),
            ("the manifest schema is unknown",
             lambda b, pool: patch_manifest(b, pool, lambda m: m.update({"schema": "video-reference-pool/2"})),
             "Reference pool is not bound"),
            ("the manifest sampling drifted",
             lambda b, pool: patch_manifest(b, pool, lambda m: m["request"].update({"num_inference_steps": 8})),
             "Reference pool is not bound"),
            ("the pool is not a list",
             lambda b, pool: patch_manifest(b, pool, lambda m: m.update({"cases": {}})),
             "at least 4 cases"),
            ("the pool is too small",
             lambda b, pool: patch_manifest(b, pool, lambda m: m.update({"cases": m["cases"][:3]})),
             "at least 4 cases"),
            ("a case ID is not filesystem safe",
             lambda b, pool: patch_manifest(b, pool, lambda m: m["cases"][0].update({"id": "a 42"})),
             "Invalid or duplicate reference case ID"),
            ("a case ID is repeated",
             lambda b, pool: patch_manifest(b, pool, lambda m: m["cases"][1].update({"id": m["cases"][0]["id"]})),
             "Invalid or duplicate reference case ID"),
            ("a case prompt is blank",
             lambda b, pool: patch_manifest(b, pool, lambda m: m["cases"][0].update({"prompt": "  "})),
             "Invalid reference case prompt or seed"),
            ("a case seed is a boolean",
             lambda b, pool: patch_manifest(b, pool, lambda m: m["cases"][0].update({"seed": True})),
             "Invalid reference case prompt or seed"),
            ("the pool order disagrees with the protocol",
             lambda b, pool: patch_manifest(b, pool, lambda m: m.update({"cases": m["cases"][::-1]})),
             "case IDs or ordering disagree"),
            ("the pool repeats one input",
             lambda b, pool: patch_manifest(b, pool, lambda m: [
                 case.update({"prompt": "scene-a", "seed": 42}) for case in m["cases"]]),
             "Frozen pool must have unique"),
            ("the pool uses a single prompt",
             lambda b, pool: patch_manifest(b, pool, lambda m: [
                 case.update({"prompt": "scene-a", "seed": 40 + index}) for index, case in enumerate(m["cases"])]),
             "Frozen pool must have unique"),
            ("the receipt content drifted", lambda b, pool: b["calibration"].update({"sha256": "b" * 64}),
             "Calibration receipt hash mismatch"),
            ("a run ID is blank",
             lambda b, pool: patch_receipt(b, lambda r: r["runs"][0].update({"run_id": ""})),
             "run_id must be non-empty and unique"),
            ("a run ID is repeated",
             lambda b, pool: patch_receipt(b, lambda r: r["runs"][1].update({"run_id": r["runs"][0]["run_id"]})),
             "run_id must be non-empty and unique"),
            ("a report was measured under another protocol",
             lambda b, pool: patch_report(b, 0, lambda report: report.update({"protocol_sha256": "c" * 64})),
             "report protocol hash mismatch"),
            ("a report is not a list of cases",
             lambda b, pool: patch_report(b, 0, lambda report: report.update({"cases": {}})),
             "must cover the entire reference pool"),
            ("a report skipped a case",
             lambda b, pool: patch_report(b, 0, lambda report: report["cases"].pop()),
             "must cover the entire reference pool"),
            ("a baseline control missed the thresholds",
             lambda b, pool: patch_report(b, 0, fail_every_case),
             "Positive calibration control failed"),
            ("a baseline control broke the media contract",
             lambda b, pool: patch_report(b, 0, lambda report: report["cases"][0]["contract"].update({"passed": False})),
             "Positive calibration control failed"),
            ("a run claims an unknown family",
             lambda b, pool: patch_receipt(b, lambda r: r["runs"][0].update({"family": "hand-tuned"})),
             "Unknown calibration family"),
        )
        for label, mutate, pattern in rules:
            with tempfile.TemporaryDirectory() as directory, self.subTest(rule=label):
                benchmark = synthetic_benchmark()
                pool = write_pool(Path(directory), benchmark)
                self.assertEqual(len(video._load_video_pool(pool, benchmark)), 4)
                mutate(benchmark, pool)
                with self.assertRaisesRegex(ValueError, pattern):
                    video._load_video_pool(pool, benchmark)


class CompiledVideoReceiptTest(unittest.TestCase):
    """Real compiler to task-local receipt to production loader regression; media is a small byte fixture, not a calibration."""

    def test_compiled_float_protocol_and_all_reports_round_trip(self) -> None:
        """A repeated build stays float and the 13-file real hash chain passes;
        an integerized intermediate JSON or a bad report is rejected."""
        from schemas.build import load_yaml

        repo = Path(__file__).resolve().parents[1]
        source = repo / "tasks/infer-wan2p2ti2v-5b/prepare/package_calibration.py"
        spec = importlib.util.spec_from_file_location("wan22_receipt_test", source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"video_eval": video}):
            spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = synthetic_benchmark()
            benchmark["request"]["guidance_scale"] = 5.0
            benchmark["request"]["flow_shift"] = 5.0
            pool = write_pool(root, benchmark)
            cfg = load_yaml(repo / "tasks/infer-wan2p2ti2v-5b/task.yaml")
            cfg["verifier"]["scoring"]["video_benchmark"] = benchmark
            cfg["verifier"]["scoring"]["gate"]["data"] = str(pool)
            task = root / "task"
            task.mkdir()
            (task / "task.yaml").write_text(json.dumps(cfg))
            generated = task / "tests/verifier-config.json"
            command = [sys.executable, "-m", "schemas.build", str(task)]
            subprocess.run(command, cwd=repo, check=True, capture_output=True)
            first = generated.read_bytes()
            subprocess.run(command, cwd=repo, check=True, capture_output=True)
            self.assertEqual(first, generated.read_bytes())
            compiled = json.loads(first)["video_benchmark"]
            self.assertIs(type(compiled["request"]["guidance_scale"]), float)
            common = {key: compiled[key] for key in ("identity", "request", "warmup", "case_ids",
                       "warmup_num_inference_steps", "endpoint_path", "timeout_sec")}
            common["media_contract"] = {key: value for key, value in compiled["quality"].items()
                                         if key.startswith("expected_") or key in ("duration_tolerance_sec", "timestamp_tolerance_sec")}
            for run_id in module.RUNS:
                family = "baseline" if run_id.startswith("baseline-") else run_id
                metrics = synthetic_metrics()
                if family in video.VIDEO_NEGATIVE_FAMILIES:
                    metrics["temporal_delta_mae"] = 0.8
                measurement = {"run_id": run_id, "family": family, "measurement_protocol": common,
                               "measurement_protocol_sha256": video._json_sha256(common),
                               "reference_manifest_sha256": compiled["reference_manifest_sha256"],
                               "performance": {"completed": 4, "request_success_rate": 1.0},
                               "cases": [{"id": case_id, "contract": {"passed": True}, "video": metrics}
                                         for case_id in compiled["case_ids"]]}
                path = root / "measurements" / run_id
                path.mkdir(parents=True)
                (path / "measurement.json").write_text(json.dumps(measurement))
            output = root / "published"
            result = module.package(generated, root / "measurements", output)
            self.assertEqual(result["reports"], 12)
            compiled["calibration"] = {"status": "admitted", "path": str(output / "calibration.json"),
                                        "sha256": result["receipt_sha256"]}
            self.assertEqual(len(video._load_video_pool(pool, compiled)), 4)
            wrong = copy.deepcopy(compiled)
            wrong["request"]["guidance_scale"] = 5
            with self.assertRaisesRegex(ValueError, "Calibration is not bound"):
                video._load_video_pool(pool, wrong)
            report = output / "baseline-2/report.json"
            report.write_text(report.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "report.*hash"):
                video._load_video_pool(pool, compiled)


if __name__ == "__main__":
    unittest.main()
