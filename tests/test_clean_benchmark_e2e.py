"""Run the shared clean_benchmark end to end with a mock inference service and a stub bench_serving.

Arguments: none.
Example: python3 -m unittest tests.test_clean_benchmark_e2e
"""

from __future__ import annotations

from verify.resources import payload_dir
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

from verify.inference.infer_verifier import (
    VerifierConfig,
    _build_rewards,
    _load_verifier_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIERS_DIR = payload_dir()
DATA_PATH = VERIFIERS_DIR / "gsm8k-official-test.jsonl"
MMMU_MINI = Path(__file__).parent / "fixtures/mmmu-mini.jsonl"
LONGBENCH_MINI = Path(__file__).parent / "fixtures/longbench-mini.jsonl"
INFER_VERIFIER = "verify.inference.infer_verifier:InferVerifier"


def discover_task_tests() -> dict[str, tuple[Path, Path]]:
    """Cover every verifier-config that runs clean_benchmark without hard-coding task names.

    Uses the evaluation configs compiled for the five tasks today, covering the text, vision,
    and video dispatches.
    """
    discovered = {}
    config_paths = (REPO_ROOT / "tasks").glob("*/tests/verifier-config.json")
    for config_path in sorted(config_paths):
        raw = json.loads(config_path.read_text())
        if raw.get("verifier", INFER_VERIFIER) != INFER_VERIFIER:
            continue
        kind = raw["gate"]["kind"]
        if kind == "mmmu-openai-chat":
            data = MMMU_MINI
        elif kind == "gpqa-diamond-openai-chat":
            data = REPO_ROOT / "datasets/gate/gpqa_diamond.jsonl"
        elif kind == "longbench-v2-openai-chat":
            # The frozen full-size jsonl is not redistributed; locally a 40-question mini
            # fixture runs through the same evaluator.
            data = LONGBENCH_MINI
        else:
            data = DATA_PATH
        discovered[config_path.parents[1].name] = (config_path.parent, data)
    return discovered


TASK_TESTS = discover_task_tests()

STUB_BENCH = '''\
"""Stub run_official_bench: records argv and env, then writes a fixed bench_serving result."""
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
output_file = Path(args[args.index("--output-file") + 1])
Path(output_file.parent, "bench-argv.json").write_text(json.dumps(args))
Path(output_file.parent, "bench-env.json").write_text(
    json.dumps({"HARBOR_BENCH_SERVING": os.environ.get("HARBOR_BENCH_SERVING")})
)
mode = args[args.index("--mooncake-arrival-mode") + 1] if "--mooncake-arrival-mode" in args else "trace"
output_file.write_text(
    json.dumps(
        {
            **({"arrival_mode": mode, "request_rate": "inf" if mode == "asap" else "trace",
                "measurement_protocol": f"mooncake-full-replay-{mode}-v1"}
               if args[args.index("--dataset-name") + 1] == "mooncake" else {}),
            "completed": 16,
            "median_ttft_ms": 100.0,
            "p99_ttft_ms": 200.0,
            "median_tpot_ms": 10.0,
            "p99_tpot_ms": 20.0,
            "output_throughput": -1.0,
        }
    )
    + "\\n"
)
'''

STUB_WINDOW = '''\
"""Config dispatch only: fixed window artifacts; real SSE and clocks are covered by loopback tests."""
import json
from pathlib import Path


def run_window(endpoint, output_dir, config):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    duration = float(config["bench_serving"]["window_duration_sec"])
    mode = config["bench_serving"].get("arrival_mode", "trace")
    tokens = max(1, round(2 * config["performance_baseline"]["output_throughput"] * duration))
    selected = min(2, int(config["bench_serving"]["num_prompts"]))
    result = {
        "arrival_mode": mode, "request_rate": "inf" if mode == "asap" else "trace",
        "measurement_protocol": "c1-fixed-window-token-ids-asap-v1" if mode == "asap" else "c1-fixed-window-token-ids-v1",
        "status": "deadline", "measured": True, "counter_valid": True,
        "actual_elapsed_wall_sec": duration, "actual_received_output_tokens": tokens,
        "output_tps": tokens / duration, "trace_request_count": selected,
        "request_counts": {"finished": selected - 1, "partial_deadline": 1,
                           "partial_cancelled": 0, "failure": 0, "not_started": 0, "running": 0},
    }
    (output_dir / "summary.json").write_text(json.dumps(result))
    return result


def wait_for_idle(endpoint, evidence_path, *, expected_engines, timeout_sec=180, backend="vllm"):
    Path(evidence_path).write_text(json.dumps({"status": "idle", "expected_engines": expected_engines, "backend": backend}))
    return {"status": "idle"}
'''

STUB_VIDEO = '''\
"""Stub video_eval: writes a fixed trusted summary without FFmpeg or LPIPS."""
import json
from pathlib import Path


def evaluate(endpoint, reference_path, output_dir, config_path):
    del endpoint, reference_path
    config = json.loads(Path(config_path).read_text())
    baseline = float(config["performance_baseline"]["output_throughput"])
    output_dir = Path(output_dir)
    (output_dir / "video-output.mp4").write_bytes(b"stub-mp4")
    raw = {
        "unit": "videos/hour",
        "warmup_wall_time_sec": 2.0,
        "generation_wall_time_sec": 1.0,
        "videos_per_hour": 2.0 * baseline,
    }
    (output_dir / "performance-result.jsonl").write_text(json.dumps(raw) + "\\n")
    (output_dir / "performance.log").write_text(json.dumps(raw) + "\\n")
    return {
        "gate": {"accuracy": 1.0, "passed": True},
        "performance": {
            "num_prompts": 1,
            "max_concurrency": 1,
            "completed": 1,
            "request_success_rate": 1.0,
            "wall_time_sec": 1.0,
            "ttft_ms_p50": -1.0,
            "ttft_ms_p99": -1.0,
            "tpot_ms_p50": -1.0,
            "tpot_ms_p99": -1.0,
            "output_throughput": 2.0 * baseline,
            "raw": raw,
        },
    }
'''

STUB_TTS = '''
import json
from pathlib import Path

def preflight(config, out):
    (out / "tts-c1-preflight.json").write_text(json.dumps({"passed": True, "config": config}) + "\\n")

def run(config, endpoint, out):
    baseline = config["performance_baseline"]["output_throughput"]
    seconds = 100.0
    duration = seconds / (2.0 * baseline)
    summary = {
        "protocol": "tts-c1-wer/1",
        "gate": {
            "passed": True,
            "accuracy": 1,
            "wer_percent": 0.9,
            "wer_limit_percent": config["tts_benchmark"]["wer_limit_percent"],
            "count": config["tts_benchmark"]["case_count"],
        },
        "performance": {
            "throughput_unit": "reference-audio-seconds/s",
            "output_throughput": seconds / duration,
            "reference_audio_seconds": seconds,
            "wall_time_sec": duration,
            "actual_audio_seconds": seconds,
            "request_success_rate": 1,
            "completed": config["tts_benchmark"]["case_count"],
            "concurrency": 1,
            "rounds": 1,
            "ttfp_ms_p50": 100.0,
            "ttfp_ms_p99": 150.0,
            "e2e_ms_p50": 500.0,
            "e2e_ms_p99": 700.0,
            "rtf_p50": 0.1,
            "rtf_p99": 0.15,
        },
    }
    (out / "benchmark-summary.json").write_text(json.dumps(summary) + "\\n")
    (out / "gate-result.json").write_text(json.dumps(summary["gate"]) + "\\n")
    return summary
'''


class MockServiceHandler(BaseHTTPRequestHandler):
    """Return the reference answer of the last GSM8K question in the request.

    Imitates both service APIs under test: the native SGLang /generate (sglang_generate) and
    the OpenAI-compatible /v1/chat/completions (openai_chat). The reference answers end with
    '#### <number>', so both extraction paths match.
    """

    answers: ClassVar[dict[str, str]] = {
        sample["question"]: sample["answer"]
        for sample in (json.loads(line) for line in DATA_PATH.read_text().splitlines())
    }
    gpqa_answers: ClassVar[dict[str, str]] = {
        sample["question"]: sample["answer"]
        for sample in (
            json.loads(line)
            for line in (REPO_ROOT / "datasets/gate/gpqa_diamond.jsonl")
            .read_text()
            .splitlines()
        )
    }
    mmmu_answers: ClassVar[dict[str, str]] = {
        sample["question"]: sample["answer"]
        for sample in (
            json.loads(line)
            for line in (Path(__file__).parent / "fixtures/mmmu-mini.jsonl")
            .read_text()
            .splitlines()
        )
    }
    longbench_answers: ClassVar[dict[str, str]] = {
        sample["question"]: sample["answer"]
        for sample in (json.loads(line) for line in LONGBENCH_MINI.read_text().splitlines())
    }

    def do_GET(self) -> None:
        """Imitate the health endpoint."""
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def do_POST(self) -> None:
        """Imitate /generate and /v1/chat/completions by request path."""
        length = int(self.headers["Content-Length"])
        request = json.loads(self.rfile.read(length))
        if self.path == "/v1/chat/completions":
            content = request["messages"][-1]["content"]
            if isinstance(content, list):
                # mmmu-openai-chat: image plus text content blocks, answer letter keyed by the question prefix
                text = next(
                    part["text"] for part in content if part.get("type") == "text"
                )
                question = text.split("\n", 1)[0]
                reply = f"Answer: {self.mmmu_answers[question]}"
            elif content in self.answers:
                reply = self.answers[content]
            elif content.startswith("Please read the following text"):
                # longbench-v2-openai-chat: the official 0-shot layout, question after a fixed prompt
                question = content.split(
                    "What is the correct answer to this question: ", 1
                )[1].split("\n", 1)[0]
                reply = f"The correct answer is ({self.longbench_answers[question]})"
            else:
                # gpqa-diamond-openai-chat: the simple-evals layout, question between the
                # instruction block and the option block
                question = content.split("\n\n", 1)[1].rsplit("\n\nA) ", 1)[0]
                reply = f"Answer: {self.gpqa_answers[question]}"
            payload = {
                "choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 1},
            }
        else:
            question = (
                request["text"].rsplit("Question: ", 1)[1].split("\nAnswer:", 1)[0]
            )
            payload = {
                "text": self.answers[question],
                "meta_info": {"completion_tokens": 1},
            }
        response = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format: str, *args: object) -> None:
        """Silence the per-request log of the mock HTTP server."""
        return


class Ipv6ThreadingHttpServer(ThreadingHTTPServer):
    """Run the mock HTTP service on the IPv6 loopback."""

    address_family = socket.AF_INET6
    # The evaluator connects directly with 64 concurrent requests and no retry; the default
    # backlog (5) occasionally refuses a connection and made the suite flaky about 1 run in 6.
    request_queue_size = 128


def make_mock_server() -> tuple[ThreadingHTTPServer, str]:
    """Prefer IPv6 and fall back to a local IPv4 mock endpoint when the sandbox forbids it."""
    try:
        server = Ipv6ThreadingHttpServer(("::1", 0), MockServiceHandler)
    except OSError:
        try:
            ThreadingHTTPServer.request_queue_size = 128
            server = ThreadingHTTPServer(("127.0.0.1", 0), MockServiceHandler)
        except OSError as exc:
            raise unittest.SkipTest(
                f"local loopback sockets are unavailable: {exc}"
            ) from exc
        return server, f"http://127.0.0.1:{server.server_address[1]}"
    return server, f"http://[::1]:{server.server_address[1]}"


class CleanBenchmarkE2eTest(unittest.TestCase):
    """clean_benchmark produces a directly scoreable summary under every task config."""

    def test_summary_feeds_build_rewards(self) -> None:
        """GSM8K runs against the mock service and the bench against the stub; the summary feeds _build_rewards."""
        server, endpoint = make_mock_server()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for task, (tests_dir, data_path) in TASK_TESTS.items():
                with self.subTest(task=task):
                    self._run_one_task(endpoint, tests_dir, data_path)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_asap_propagates_through_clean_driver_for_both_replay_paths(self):
        server, endpoint = make_mock_server()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        seen = set()
        try:
            for tests_dir, data_path in TASK_TESTS.values():
                raw = json.loads((tests_dir / "verifier-config.json").read_text())
                bench = raw.get("bench_serving", {})
                window = "window_duration_sec" in bench
                if bench.get("dataset_name") != "mooncake" or window in seen:
                    continue
                bench["arrival_mode"] = "asap"
                with self.subTest(window=window), tempfile.TemporaryDirectory() as directory:
                    copied = Path(directory)
                    (copied / "verifier-config.json").write_text(json.dumps(raw))
                    self._run_one_task(endpoint, copied, data_path)
                seen.add(window)
            self.assertEqual(seen, {False, True})
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def _run_one_task(self, endpoint: str, tests_dir: Path, data_path: Path) -> None:
        config = _load_verifier_config(tests_dir)
        raw_config = json.loads((tests_dir / "verifier-config.json").read_text())
        with tempfile.TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            for name in ("clean_benchmark.py", "gsm8k_eval.py", "gpqa_eval.py", "longbench_eval.py", "mmmu_eval.py"):
                shutil.copy(VERIFIERS_DIR / name, workdir / name)
            if config.gate_kind == "video-reference":
                (workdir / "video_eval.py").write_text(STUB_VIDEO)
                self._run_video_task(endpoint, tests_dir, data_path, workdir, config)
                return
            if config.gate_kind in ("action-reference", "realtime-video-reference"):
                mod_name = "action_eval.py" if config.gate_kind == "action-reference" else "realtime_video_eval.py"
                (workdir / mod_name).write_text(STUB_VIDEO)
                self._run_video_task(endpoint, tests_dir, data_path, workdir, config)
                return
            if config.gate_kind == "tts-c1-wer":
                (workdir / "tts_c1_eval.py").write_text(STUB_TTS)
                self._run_tts_task(endpoint, tests_dir, data_path, workdir, config)
                return
            num_prompts = int(raw_config["bench_serving"]["num_prompts"])
            stub = STUB_BENCH.replace(
                '"output_throughput": -1.0',
                f'"output_throughput": {2 * config.baseline_output_throughput!r}',
            ).replace('"completed": 16', f'"completed": {num_prompts}')
            (workdir / "run_official_bench.py").write_text(stub)
            window_enabled = "window_duration_sec" in raw_config["bench_serving"]
            if window_enabled:
                (workdir / "fixed_window_benchmark.py").write_text(STUB_WINDOW)
            output_dir = workdir / "out"
            result = subprocess.run(
                [
                    sys.executable,
                    str(workdir / "clean_benchmark.py"),
                    endpoint,
                    str(data_path),
                    str(output_dir),
                    str(tests_dir / "verifier-config.json"),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            if raw_config.get("agentic_rollout"):
                # rollout reward mode: the benchmark job only emits the trusted gate, while
                # performance and correctness come from the verifier-side rollout (covered separately).
                summary = json.loads(
                    (output_dir / "benchmark-summary.json").read_text()
                )
                self.assertEqual(summary["mode"], "gate-only")
                self.assertEqual(summary["gate"]["accuracy"], 1.0)
                self.assertIsNone(summary["performance"])
                self.assertFalse((output_dir / "bench-argv.json").exists())
                return

            bench = raw_config["bench_serving"]
            summary = json.loads((output_dir / "benchmark-summary.json").read_text())
            self.assertEqual(summary["gate"]["accuracy"], 1.0)
            if window_enabled:
                self.assertFalse((output_dir / "bench-argv.json").exists())
                idle = json.loads((output_dir / "window-idle-before-gate.json").read_text())
                self.assertEqual(idle["expected_engines"], bench["window_expected_engines"])
                self.assertEqual(idle["backend"], bench.get("window_idle_backend", bench["backend"]))
                self.assertEqual(summary["performance"]["partial_deadline"], 1)
                self.assertEqual(summary["performance"]["request_success_rate"], 1.0)
                expected_score = round(2 * config.baseline_output_throughput * bench["window_duration_sec"]) / bench["window_duration_sec"] / config.baseline_output_throughput
            else:
                bench_argv = json.loads((output_dir / "bench-argv.json").read_text())
                if bench["backend"] == "sglang":
                    self.assertNotIn("--served-model-name", bench_argv)
                else:
                    self.assertIn(config.served_model_name, bench_argv)
                self.assertIn(config.model_path, bench_argv)
                self.assertEqual(bench_argv[bench_argv.index("--backend") + 1], bench["backend"])
                if "arrival_mode" in bench:
                    self.assertEqual(bench_argv[bench_argv.index("--mooncake-arrival-mode") + 1], bench["arrival_mode"])
                    self.assertEqual(summary["performance"]["arrival_mode"], bench["arrival_mode"])
                else:
                    self.assertNotIn("--mooncake-arrival-mode", bench_argv)
                bench_env = json.loads((output_dir / "bench-env.json").read_text())
                self.assertEqual(bench_env["HARBOR_BENCH_SERVING"], bench["script_path"])
                raw_reference = summary["performance"]["raw"]
                self.assertEqual(raw_reference["median_ttft_ms"], 100.0)
                self.assertEqual(raw_reference["completed"], num_prompts)
                expected_score = 2.0
            rewards = _build_rewards(
                summary,
                baseline_throughput=config.baseline_output_throughput,
                gate_center=config.gate_center,
                gate_tolerance=config.gate_tolerance,
                gate_comparison=config.gate_comparison,
            )
            expected_ok = int(
                1.0 >= config.gate_center - config.gate_tolerance
                if config.gate_comparison == "lower_bound"
                else abs(1.0 - config.gate_center) <= config.gate_tolerance
            )
            self.assertEqual(rewards["accuracy_within_tolerance"], expected_ok)
            self.assertAlmostEqual(rewards["performance_score"], expected_score)
            self.assertAlmostEqual(rewards["reward"], expected_score * expected_ok)


    def _run_video_task(
        self,
        endpoint: str,
        tests_dir: Path,
        data_path: Path,
        workdir: Path,
        config: VerifierConfig,
    ) -> None:
        """The video-reference branch runs the stub evaluator and produces a scoreable artifact."""
        output_dir = workdir / "out"
        result = subprocess.run(
            [
                sys.executable,
                str(workdir / "clean_benchmark.py"),
                endpoint,
                str(data_path),
                str(output_dir),
                str(tests_dir / "verifier-config.json"),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual((output_dir / "video-output.mp4").read_bytes(), b"stub-mp4")
        summary = json.loads((output_dir / "benchmark-summary.json").read_text())
        self.assertEqual(summary["gate"]["accuracy"], 1.0)
        rewards = _build_rewards(
            summary,
            baseline_throughput=config.baseline_output_throughput,
            gate_center=config.gate_center,
            gate_tolerance=config.gate_tolerance,
        )
        self.assertEqual(rewards["accuracy_within_tolerance"], 1)
        self.assertAlmostEqual(rewards["performance_score"], 2.0)
        self.assertAlmostEqual(rewards["reward"], 2.0)

    def _run_tts_task(
        self,
        endpoint: str,
        tests_dir: Path,
        data_path: Path,
        workdir: Path,
        config: VerifierConfig,
    ) -> None:
        """The tts-c1-wer branch runs the stub evaluator and produces a scoreable artifact."""
        output_dir = workdir / "out"
        result = subprocess.run(
            [
                sys.executable,
                str(workdir / "clean_benchmark.py"),
                endpoint,
                str(data_path),
                str(output_dir),
                str(tests_dir / "verifier-config.json"),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        summary = json.loads((output_dir / "benchmark-summary.json").read_text())
        self.assertEqual(summary["gate"]["accuracy"], 1)
        rewards = _build_rewards(
            summary,
            baseline_throughput=config.baseline_output_throughput,
            gate_center=config.gate_center,
            gate_tolerance=config.gate_tolerance,
            gate_kind=config.gate_kind,
        )
        self.assertEqual(rewards["accuracy_within_tolerance"], 1)
        self.assertAlmostEqual(rewards["performance_score"], 2.0)
        self.assertAlmostEqual(rewards["reward"], 2.0)


if __name__ == "__main__":
    unittest.main()


class DeploymentFailureRewardTest(unittest.TestCase):
    """A failed deployment scores 0 by protocol (deploy_success=0) instead of raising a bare error."""

    def test_deployment_failed_maps_to_zero_reward(self) -> None:
        from verify.inference.infer_verifier import (
            DeploymentFailed,
            _deployment_failure_rewards,
        )

        exc = DeploymentFailed("service process failed to start: rank-0 rc=1")
        self.assertIsInstance(exc, RuntimeError)
        rewards = _deployment_failure_rewards(exc)
        self.assertEqual(rewards, {"reward": 0.0, "deploy_success": 0})


class RolloutRewardTest(unittest.TestCase):
    """Reward synthesis of the online rollout mode."""

    def _verdict(self, solved, tput):
        return {"solved": solved, "n_tasks": 12,
                "perf": {"output_throughput": tput, "requests_200": 400,
                          "ttft_ms_p50": 900.0, "ttft_ms_p99": 8000.0,
                          "span_sec": 1800.0}}

    def test_pass_path_normalizes_throughput(self) -> None:
        from verify.inference.infer_verifier import _build_rollout_rewards
        r = _build_rollout_rewards(
            {"accuracy": 0.98}, self._verdict(11, 180.0),
            baseline_throughput=160.0, gate_center=0.985, gate_tolerance=0.05,
            min_solved=9)
        self.assertEqual(r["rollout_gate_passed"], 1)
        self.assertAlmostEqual(r["reward"], 180.0 / 160.0)

    def test_rollout_gate_failure_zeroes_reward(self) -> None:
        from verify.inference.infer_verifier import _build_rollout_rewards
        r = _build_rollout_rewards(
            {"accuracy": 0.98}, self._verdict(6, 200.0),
            baseline_throughput=160.0, gate_center=0.985, gate_tolerance=0.05,
            min_solved=9)
        self.assertEqual(r["reward"], 0.0)
        self.assertEqual(r["rollout_gate_passed"], 0)
        self.assertEqual(r["rollout_solved"], 6)

    def test_gsm8k_gate_failure_zeroes_reward(self) -> None:
        from verify.inference.infer_verifier import _build_rollout_rewards
        r = _build_rollout_rewards(
            {"accuracy": 0.80}, self._verdict(12, 200.0),
            baseline_throughput=160.0, gate_center=0.985, gate_tolerance=0.05,
            min_solved=9)
        self.assertEqual(r["reward"], 0.0)
