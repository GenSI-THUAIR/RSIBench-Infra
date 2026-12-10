"""Tests for the task-local preparation and profiling command line tools.

The bounded-window profiler is covered through its pure aggregation helpers on a synthetic chrome
trace, and the Wan preparation scripts are covered through the guards that refuse to calibrate or
publish from inconsistent inputs. No GPU, no server, and no model weights are involved.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from verify.resources import payload_dir, payload_module

REPO = Path(__file__).resolve().parents[1]
WAN_PREPARE = REPO / "tasks/infer-wan2p2ti2v-5b/prepare"
PROFILE_SCRIPT = REPO / "tasks/infer-qwen3p8-27b/profile/profile_sglang.py"


def load_script(path: Path, name: str):
    """Load one task-local script as a module, sharing the trusted video_eval payload."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"video_eval": payload_module("video_eval.py")}):
        spec.loader.exec_module(module)
    return module


def device_event(name: str, cat: str, ts: float, dur: float, correlation: int, tid: int) -> dict:
    """One complete device-side chrome trace event."""
    return {"ph": "X", "cat": cat, "name": name, "pid": 1, "tid": tid, "ts": ts, "dur": dur,
            "args": {"correlation": correlation}}


def synthetic_trace() -> dict:
    """A trace with one eager launch, one CUDA graph replay, a copy, and two events to filter out."""
    return {"traceEvents": [
        {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 0.0, "dur": 100.0},
        device_event("cudaLaunchKernel", "cuda_runtime", 10.0, 5.0, 1, 1),
        device_event("cudaGraphLaunch", "cuda_runtime", 150.0, 2.0, 2, 1),
        device_event("gemm_kernel", "kernel", 200.0, 100.0, 1, 7),
        device_event("replay_kernel", "kernel", 350.0, 50.0, 2, 7),
        device_event("Memcpy HtoD", "gpu_memcpy", 420.0, 10.0, 2, 8),
        {"ph": "i", "cat": "kernel", "name": "instant_marker", "pid": 1, "tid": 7, "ts": 500.0},
        {"ph": "X", "cat": "kernel", "name": "no_duration", "pid": 1, "tid": 7, "ts": 600.0},
    ]}


def write_trace(path: Path, doc: dict) -> Path:
    """Write a gzipped chrome trace exactly as the server flushes it."""
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(doc, stream)
    return path


class ProfileWindowAggregationTest(unittest.TestCase):
    """The bounded-window profiler turns a chrome trace into occupancy, bubbles, and host attribution."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.profile = load_script(PROFILE_SCRIPT, "profile_sglang_under_test")

    def test_merge_busy_unions_overlapping_streams(self) -> None:
        """Concurrent streams are a union, so busy time never exceeds the wall clock."""
        self.assertEqual(self.profile.merge_busy([(0.0, 10.0), (5.0, 12.0), (20.0, 25.0)]), 17.0)
        self.assertEqual(self.profile.merge_busy([(0.0, 10.0), (2.0, 4.0)]), 10.0)
        self.assertEqual(self.profile.merge_busy([(3.0, 7.5)]), 4.5)

    def test_top_gaps_ranks_the_largest_device_bubbles(self) -> None:
        """Idle bubbles are ranked by length and truncated to the requested limit."""
        spans = [(0.0, 10.0), (15.0, 20.0), (21.0, 22.0), (40.0, 41.0)]
        self.assertEqual(self.profile.top_gaps(spans, limit=2),
                         [{"start_us": 22.0, "gap_us": 18.0}, {"start_us": 10.0, "gap_us": 5.0}])
        self.assertEqual(self.profile.top_gaps([(0.0, 10.0), (4.0, 8.0)]), [])

    def test_host_attribution_uses_the_innermost_operator_per_thread(self) -> None:
        """A launch inside an operator is attributed to it; a launch on another thread is not."""
        events = [
            {"ph": "X", "cat": "cpu_op", "name": "aten::matmul", "pid": 1, "tid": 1, "ts": 0.0, "dur": 100.0},
            {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 10.0, "dur": 50.0},
            device_event("cudaLaunchKernel", "cuda_runtime", 20.0, 1.0, 11, 1),
            device_event("cudaLaunchKernel", "cuda_runtime", 70.0, 1.0, 12, 1),
            device_event("cudaLaunchKernel", "cuda_runtime", 20.0, 1.0, 13, 2),
        ]
        mapping = self.profile.host_op_by_correlation(events)
        self.assertEqual(mapping[11], "aten::mm")
        self.assertEqual(mapping[12], "aten::matmul")
        self.assertEqual(mapping[13], "<cudaLaunchKernel>")

    def test_host_attribution_falls_back_to_the_graph_launch_api(self) -> None:
        """CUDA graph replays carry no aten:: scope, so the launch API itself is recorded."""
        mapping = self.profile.host_op_by_correlation(synthetic_trace()["traceEvents"])
        self.assertEqual(mapping, {1: "aten::mm", 2: "<cudaGraphLaunch>"})

    def test_analyze_reports_occupancy_bubbles_and_hotspots(self) -> None:
        """One rank's trace aggregates into the window, the largest bubbles, and the ranked kernels."""
        with tempfile.TemporaryDirectory() as directory:
            path = write_trace(Path(directory) / "rank0.trace.json.gz", synthetic_trace())
            rank = self.profile.analyze(path)
        self.assertEqual(rank["trace_file"], "rank0.trace.json.gz")
        self.assertEqual(rank["window"], {"span_us": 230.0, "gpu_busy_us": 160.0, "gpu_idle_us": 70.0,
                                          "gpu_busy_pct": 69.57, "device_event_count": 3,
                                          "distinct_kernels": 3, "memcpy_memset_us": 10.0})
        self.assertEqual(rank["top_gaps"], [{"start_us": 300.0, "gap_us": 50.0},
                                            {"start_us": 400.0, "gap_us": 20.0}])
        self.assertEqual([(item["kernel"], item["pct_of_gpu_busy"], item["host_ops"])
                          for item in rank["hotspots"]],
                         [("gemm_kernel", 62.5, ["aten::mm"]),
                          ("replay_kernel", 31.25, ["<cudaGraphLaunch>"]),
                          ("Memcpy HtoD", 6.25, ["<cudaGraphLaunch>"])])
        summary = self.profile.render({"ranks": [rank]})
        self.assertIn("GPU busy 69.57%", summary)
        self.assertIn("max device bubble: 0.05 ms", summary)
        self.assertIn("`gemm_kernel`", summary)

    def test_analyze_rejects_a_window_without_device_events(self) -> None:
        """A window that missed the forward pass is an error, not an empty report."""
        with tempfile.TemporaryDirectory() as directory:
            path = write_trace(Path(directory) / "host-only.trace.json.gz", {"traceEvents": [
                {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 0.0, "dur": 1.0}]})
            with self.assertRaisesRegex(RuntimeError, "no device-side event"):
                self.profile.analyze(path)

    def test_load_trace_keeps_only_complete_events_carrying_a_duration(self) -> None:
        """Instant events and events without a duration cannot be aggregated, so they are dropped."""
        with tempfile.TemporaryDirectory() as directory:
            path = write_trace(Path(directory) / "mixed.trace.json.gz", synthetic_trace())
            names = [event["name"] for event in self.profile.load_trace(path)]
        self.assertNotIn("instant_marker", names)
        self.assertNotIn("no_duration", names)
        self.assertEqual(len(names), 6)

    def test_base_url_pins_the_ipv6_loopback_of_the_harbor_port(self) -> None:
        """The server binds IPv6 inside the pod, and a missing port is a hard error."""
        with patch.dict(os.environ, {"HARBOR_SERVICE_PORT": "31234"}):
            self.assertEqual(self.profile.base_url(), "http://[::1]:31234")
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(KeyError):
            self.profile.base_url()


class WanPreparationGuardTest(unittest.TestCase):
    """The Wan preparation scripts refuse inconsistent calibration inputs before writing anything."""

    def test_calibrate_rejects_a_drifted_calibration_plan(self) -> None:
        """A layout that is not bound to the frozen policy cannot propose thresholds."""
        module = load_script(WAN_PREPARE / "calibrate_thresholds.py", "wan_calibrate_under_test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            layout = root / "layout.json"
            layout.write_text(json.dumps({"calibration_plan_sha256": "b" * 64, "experiments": []}))
            with self.assertRaisesRegex(ValueError, "calibration plan hash drifted"):
                module.calibrate(layout, root, root / "proposal.json")
            self.assertFalse((root / "proposal.json").exists())

    def test_calibrate_rejects_a_new_hardware_plan_that_drops_controls(self) -> None:
        """New hardware inherits the original method, repeat count, and every negative control."""
        module = load_script(WAN_PREPARE / "calibrate_thresholds.py", "wan_calibrate_plan_under_test")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            layout = root / "layout.json"
            layout.write_text(json.dumps({"calibration_plan_sha256": "b" * 64, "experiments": []}))
            plan = root / "plan.json"
            plan.write_text(json.dumps({"inherits_calibration_policy_sha256": "c" * 64,
                                        "baseline_runs": 1, "negative_families": {}}))
            with self.assertRaisesRegex(ValueError, "every negative control"):
                module.calibrate(layout, root, root / "proposal.json", plan)

    def test_package_rejects_a_measurement_from_another_run(self) -> None:
        """A receipt only binds the measurement recorded under its own frozen run identifier."""
        module = load_script(WAN_PREPARE / "package_calibration.py", "wan_package_under_test")
        benchmark = {"identity": {"engine_commit": "synthetic"}, "request": {"num_frames": 5},
                     "warmup": {"prompt": "synthetic", "seed": 0}, "case_ids": ["a-42"],
                     "warmup_num_inference_steps": 1, "endpoint_path": "/v1/videos/sync",
                     "timeout_sec": 5, "reference_manifest_sha256": "a" * 64,
                     "quality": {"expected_fps": 24, "lpips_max": 0.01}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "verifier-config.json"
            config.write_text(json.dumps({"video_benchmark": benchmark}))
            measurement = root / "measurements/baseline-1"
            measurement.mkdir(parents=True)
            (measurement / "measurement.json").write_text(json.dumps(
                {"run_id": "baseline-9", "family": "baseline", "cases": [],
                 "measurement_protocol": {}, "measurement_protocol_sha256": "d" * 64,
                 "reference_manifest_sha256": "a" * 64,
                 "performance": {"completed": 1, "request_success_rate": 1}}))
            with self.assertRaisesRegex(ValueError, "does not match the frozen mapping: baseline-1"):
                module.package(config, root / "measurements", root / "receipt")
            self.assertFalse((root / "receipt").exists())

    def test_publish_reference_refuses_partial_runs_and_overwrites(self) -> None:
        """Publishing requires all four cases to pass and never replaces a published directory."""
        script = WAN_PREPARE / "publish_reference.py"
        environment = {**os.environ, "PYTHONPATH": str(payload_dir())}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "reference"
            source.mkdir()
            cases = [{"id": f"case-{index}", "reference": f"case-{index}.mp4", "sha256": "e" * 64}
                     for index in range(4)]
            measurement = {"cases": [{"id": case["id"], "contract": {"passed": True}} for case in cases]}
            (source / "measurement.json").write_text(json.dumps(measurement))
            (source / "reference-manifest.json").write_text(json.dumps({"cases": cases[:3]}))
            target = root / "published"
            partial = subprocess.run([sys.executable, str(script), str(source), str(target)],
                                     capture_output=True, text=True, env=environment)
            self.assertEqual(partial.returncode, 1, partial.stderr)
            self.assertIn("media contract on all four cases", partial.stderr)
            self.assertFalse(target.exists())

            (source / "reference-manifest.json").write_text(json.dumps({"cases": cases}))
            target.mkdir()
            overwrite = subprocess.run([sys.executable, str(script), str(source), str(target)],
                                       capture_output=True, text=True, env=environment)
            self.assertEqual(overwrite.returncode, 1, overwrite.stderr)
            self.assertIn("refusing to overwrite an already published reference", overwrite.stderr)
            self.assertEqual(list(target.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
