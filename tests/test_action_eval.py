"""Exercise the trusted Pi0.5 action-generation gate offline against a loopback action service.

Only the VLA server is replaced. The reference-pool loader, the request encoding, the sampled
reference-action gate, the sequential concurrency-1 timing loop, and every persisted receipt come
from `verify/action/action_eval.py` itself. The stub service answers each request with the committed
chunk that belongs to the posted observation, so a reply taken from a different observation — what
an exact-match prefix cache would return — changes the measured difference instead of passing
unnoticed.

Reference chunks and the synthetic thresholds are exact binary fractions, so the boundary of each
comparison (`max_abs_diff <= max_abs_diff_max`, `mean_abs_diff <= mean_abs_diff_max`) is decided by
the gate rule rather than by float32 rounding. Two cases additionally replay the real thresholds of
the compiled task contract.

Example: python -m pytest tests/test_action_eval.py -q
"""
from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error

import pytest

from verify.inference.infer_verifier import _build_rewards
from verify.resources import payload_module

# The evaluator loads its reference pool and computes its differences with numpy, so every case here
# needs it; the default development environment installs it.
np = pytest.importorskip("numpy", reason="the action evaluator needs numpy")

driver = payload_module("action_eval.py")

REPO = Path(__file__).resolve().parents[1]
TASK_TESTS = REPO / "tasks/infer-pi0p5libero-3p3b/tests"

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb")
POOL = 6
HEIGHT, WIDTH = 2, 3
STATE_DIM = 4
HORIZON, ACTION_DIM = 5, 7
CHUNK_VALUES = HORIZON * ACTION_DIM
ENDPOINT_PATH = "/v1/actions/generations"
# Exact binary fractions: 2 ** -4 and 2 ** -6.
MAX_LIMIT = 0.0625
MEAN_LIMIT = 0.015625
TIMINGS = {"queue_sec": 0.001, "denoise_sec": 0.002}
RUNTIME = {"prefix_cache": False, "response_format": "envelope", "return_timing": True}


def reference_arrays(pool: int = POOL) -> dict[str, np.ndarray]:
    """Build a deterministic reference pool whose observations and chunks differ per row.

    Every float is a quarter integer, so adding a threshold-sized deviation stays exact in float32.
    Row index is carried in the first state component, which is how the stub service recovers which
    observation a request belongs to.
    """
    rng = np.random.default_rng(31)
    quarters = rng.integers(-8, 9, size=(HORIZON, ACTION_DIM)).astype(np.float32) / 4.0
    states = rng.integers(-8, 9, size=(pool, STATE_DIM)).astype(np.float32) / 4.0
    states[:, 0] = np.arange(pool, dtype=np.float32)
    return {
        "instructions": np.array([f"pick up object {index} and place it on the plate" for index in range(pool)]),
        "camera_names": np.array(CAMERAS),
        "images": rng.integers(0, 256, size=(pool, len(CAMERAS), HEIGHT, WIDTH, 3), dtype=np.uint8),
        "states": states,
        "noise": rng.integers(-8, 9, size=(pool, HORIZON, ACTION_DIM)).astype(np.float32) / 4.0,
        "actions": np.stack([quarters + index for index in range(pool)]).astype(np.float32),
    }


@dataclass(frozen=True)
class Pool:
    """A reference pool held both in memory and as the npz the evaluator loads."""

    data: dict[str, np.ndarray]
    path: Path

    def chunk(self, index: int) -> np.ndarray:
        return np.asarray(self.data["actions"][index], dtype=np.float32)


def write_pool(root: Path, pool: int = POOL) -> Pool:
    data = reference_arrays(pool)
    path = root / "pi05_libero_gate.npz"
    np.savez(path, **data)
    return Pool(data, path)


@pytest.fixture
def pool(tmp_path) -> Pool:
    return write_pool(tmp_path)


def action_benchmark(**overrides) -> dict:
    """Return a synthetic action_benchmark block shaped like the compiled task contract."""
    block = {
        "endpoint_path": ENDPOINT_PATH,
        "num_inference_steps": 2,
        "sample_size": POOL,
        "warmup_requests": 1,
        "timed_rounds": 2,
        "request_timeout_sec": 5,
        "quality": {"max_abs_diff_max": MAX_LIMIT, "mean_abs_diff_max": MEAN_LIMIT},
    }
    block.update(overrides)
    return block


def write_config(path: Path, benchmark: dict | None = None, **overrides) -> Path:
    body: dict[str, object] = {"gate": {"kind": "action-reference", "center": 1.0, "tolerance": 0.0}}
    body["action_benchmark"] = benchmark if benchmark is not None else action_benchmark(**overrides)
    path.write_text(json.dumps(body))
    return path


def task_contract() -> dict:
    """Return the compiled verifier configuration of the public action task."""
    config = json.loads((TASK_TESTS / "verifier-config.json").read_text())
    assert config["gate"]["kind"] == "action-reference"
    return config


@dataclass
class Reply:
    """One scripted service answer."""

    body: bytes
    status: int = 200
    content_type: str = "application/json"
    delay_sec: float = 0.0


def requested_row(request: dict) -> int:
    """Recover which reference row a request carries from its proprioceptive state."""
    return int(round(request["input"]["observation"]["state"][0]))


def envelope(values, timings: dict | None = TIMINGS) -> bytes:
    """Encode an action chunk the way the engine envelope response does."""
    body: dict[str, object] = {"data": [{"action": {"values": np.asarray(values, dtype=np.float32).tolist()}}]}
    if timings is not None:
        body["timings"] = timings
    return json.dumps(body).encode()


def faithful(pool: Pool, timings: dict | None = TIMINGS):
    """Answer with exactly the committed chunk of the posted observation."""

    def reply(request: dict, call: int) -> Reply:
        return Reply(envelope(pool.chunk(requested_row(request)), timings))

    return reply


def perturbed(pool: Pool, *, offset: float = 0.0, spike: float = 0.0, rows: set[int] | None = None):
    """Answer with the committed chunk plus an exactly representable deviation."""

    def reply(request: dict, call: int) -> Reply:
        row = requested_row(request)
        chunk = pool.chunk(row).copy()
        if rows is None or row in rows:
            chunk += np.float32(offset)
            chunk[0, 0] += np.float32(spike)
        return Reply(envelope(chunk))

    return reply


def truncated(pool: Pool, rows: set[int]):
    """Answer with a chunk one step shorter than the horizon for the listed rows."""

    def reply(request: dict, call: int) -> Reply:
        row = requested_row(request)
        chunk = pool.chunk(row)
        return Reply(envelope(chunk[:-1] if row in rows else chunk))

    return reply


def shifted(pool: Pool, size: int = POOL):
    """Answer with the next row's chunk, the way an exact-match cache hit would."""

    def reply(request: dict, call: int) -> Reply:
        return Reply(envelope(pool.chunk((requested_row(request) + 1) % size)))

    return reply


def constant(body: bytes, **kwargs):
    def reply(request: dict, call: int) -> Reply:
        return Reply(body, **kwargs)

    return reply


class ActionService:
    """A loopback action-generation stub that records every request it answers."""

    def __init__(self, reply) -> None:
        self.reply = reply
        self.requests: list[dict] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                service.requests.append(
                    {"path": self.path, "method": self.command, "headers": dict(self.headers), "body": body}
                )
                reply = service.reply(body, len(service.requests) - 1)
                self.send_response(reply.status)
                self.send_header("Content-Type", reply.content_type)
                self.send_header("Content-Length", str(len(reply.body)))
                self.end_headers()
                if reply.delay_sec:
                    time.sleep(reply.delay_sec)
                self.wfile.write(reply.body)
                self.wfile.flush()

            def log_message(self, *args) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address) -> None:
                """Stay quiet when the evaluator abandons a request it has already given up on."""

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> ActionService:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def bodies(self) -> list[dict]:
        return [record["body"] for record in self.requests]

    def rows(self) -> list[int]:
        return [requested_row(record["body"]) for record in self.requests]


@dataclass(frozen=True)
class Run:
    """The summary, receipts, and recorded traffic of one evaluator run."""

    summary: dict
    output_dir: Path
    service: ActionService

    @property
    def gate(self) -> dict:
        return self.summary["gate"]

    @property
    def performance(self) -> dict:
        return self.summary["performance"]

    def receipt(self, name: str) -> dict:
        return json.loads((self.output_dir / name).read_text())

    def records(self) -> list[dict]:
        lines = (self.output_dir / "performance-result.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]


def run_gate(pool: Pool, root: Path, reply=None, *, subdir: str = "out", benchmark: dict | None = None, **overrides) -> Run:
    """Run the real evaluator against the loopback stub and return its summary and receipts."""
    config_path = write_config(root / "verifier-config.json", benchmark, **overrides)
    output_dir = root / subdir
    with ActionService(reply or faithful(pool)) as service:
        summary = driver.evaluate(service.url, pool.path, output_dir, config_path)
    return Run(summary, output_dir, service)


# --- Reference pool loading -------------------------------------------------------------------


def test_load_reference_returns_every_committed_array(pool):
    data = driver.load_reference(pool.path)
    assert sorted(data) == ["actions", "camera_names", "images", "instructions", "noise", "states"]
    assert data["images"].shape == (POOL, len(CAMERAS), HEIGHT, WIDTH, 3)
    assert data["images"].dtype == np.uint8
    assert data["actions"].shape == (POOL, HORIZON, ACTION_DIM)
    assert [str(name) for name in data["camera_names"]] == list(CAMERAS)
    for key, expected in pool.data.items():
        assert np.array_equal(data[key], expected), key


def test_load_reference_reports_a_missing_dataset(tmp_path):
    with pytest.raises(FileNotFoundError, match="Reference observation/action dataset not found"):
        driver.load_reference(tmp_path / "absent.npz")


@pytest.mark.parametrize("key", ["instructions", "camera_names", "images", "states", "noise", "actions"])
def test_load_reference_requires_every_array(tmp_path, key):
    data = {name: value for name, value in reference_arrays().items() if name != key}
    path = tmp_path / "incomplete.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match=f"missing required array {key}"):
        driver.load_reference(path)


@pytest.mark.parametrize(
    "images",
    [
        np.zeros((POOL, len(CAMERAS), HEIGHT, WIDTH, 3), dtype=np.float32),
        np.zeros((POOL, len(CAMERAS), HEIGHT, WIDTH), dtype=np.uint8),
        np.zeros((POOL, len(CAMERAS), HEIGHT, WIDTH, 3, 1), dtype=np.uint8),
    ],
)
def test_load_reference_requires_uint8_camera_frames(tmp_path, images):
    data = {**reference_arrays(), "images": images}
    path = tmp_path / "frames.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match=r"images must be uint8 \[N,C,H,W,3\]"):
        driver.load_reference(path)


@pytest.mark.parametrize("key", ["instructions", "states", "noise", "actions"])
def test_load_reference_requires_one_row_per_observation(tmp_path, key):
    data = reference_arrays()
    data[key] = data[key][:-1]
    path = tmp_path / "ragged.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match=f"{key} leading dim {POOL - 1} disagrees with images N={POOL}"):
        driver.load_reference(path)


def test_load_reference_requires_one_camera_name_per_frame(tmp_path):
    data = {**reference_arrays(), "camera_names": np.array(CAMERAS[:1])}
    path = tmp_path / "cameras.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match="camera_names count disagrees with images camera dimension"):
        driver.load_reference(path)


def test_load_reference_refuses_a_pickled_payload(tmp_path):
    """A reference file is public evaluation data, never a channel for executable objects."""
    data = {**reference_arrays(), "instructions": np.array([{"task": "pickled"}] * POOL, dtype=object)}
    path = tmp_path / "pickled.npz"
    np.savez(path, **data)
    with pytest.raises(ValueError, match="allow_pickle=False"):
        driver.load_reference(path)


# --- Request encoding ------------------------------------------------------------------------


def test_build_request_encodes_the_observation_for_the_vla_protocol(pool):
    payload = driver.build_request(pool.data, 3, 10)
    observation = payload["input"]["observation"]
    assert payload["input"]["task"] == str(pool.data["instructions"][3])
    assert list(observation["images"]) == list(CAMERAS)
    for position, camera in enumerate(CAMERAS):
        assert observation["images"][camera] == pool.data["images"][3][position].tolist()
    assert observation["state"] == pool.data["states"][3].astype(float).tolist()
    assert observation["noise"] == pool.data["noise"][3].astype(float).tolist()
    assert payload["parameters"] == {"num_inference_steps": 10}
    assert payload["runtime"] == RUNTIME


def test_build_request_keeps_camera_frames_in_hwc_order(pool):
    frame = driver.build_request(pool.data, 0, 1)["input"]["observation"]["images"][CAMERAS[1]]
    assert (len(frame), len(frame[0]), len(frame[0][0])) == (HEIGHT, WIDTH, 3)


def test_build_request_carries_only_json_scalars(pool):
    payload = driver.build_request(pool.data, 1, 4)
    assert json.loads(json.dumps(payload)) == payload
    frame = payload["input"]["observation"]["images"][CAMERAS[0]]
    assert {type(value) for row in frame for pixel in row for value in pixel} == {int}
    assert {type(value) for value in payload["input"]["observation"]["state"]} == {float}
    assert isinstance(payload["input"]["task"], str)
    assert isinstance(payload["parameters"]["num_inference_steps"], int)


def test_build_request_coerces_the_denoising_step_count_to_an_integer(pool):
    payload = driver.build_request(pool.data, 0, 7.0)
    assert payload["parameters"]["num_inference_steps"] == 7
    assert isinstance(payload["parameters"]["num_inference_steps"], int)


def test_build_request_distinguishes_the_rows_of_the_pool(pool):
    assert driver.build_request(pool.data, 0, 1) != driver.build_request(pool.data, 1, 1)


# --- Request transport -----------------------------------------------------------------------


def test_post_action_request_rejects_a_path_without_a_leading_slash():
    with pytest.raises(ValueError, match="action_benchmark.endpoint_path must start with /"):
        driver.post_action_request("http://127.0.0.1:1", "v1/actions/generations", {}, 1)


def test_post_action_request_posts_json_and_times_the_body_read():
    chunk = np.zeros((2, 3), dtype=np.float32)
    with ActionService(constant(envelope(chunk), delay_sec=0.3)) as service:
        response, elapsed = driver.post_action_request(service.url, ENDPOINT_PATH, {"input": 1}, 5)
    assert response["data"][0]["action"]["values"] == chunk.tolist()
    assert elapsed >= 0.3
    assert service.bodies() == [{"input": 1}]
    assert service.requests[0]["path"] == ENDPOINT_PATH
    assert service.requests[0]["method"] == "POST"
    assert service.requests[0]["headers"]["Content-Type"] == "application/json"


@pytest.mark.parametrize("body", [b"[]", b'"text"', b"5", b"null"])
def test_post_action_request_refuses_a_response_that_is_not_an_object(body):
    with ActionService(constant(body)) as service:
        with pytest.raises(TypeError, match="Action response must be a JSON object"):
            driver.post_action_request(service.url, ENDPOINT_PATH, {}, 5)


def test_post_action_request_refuses_a_response_that_is_not_json():
    with ActionService(constant(b"<html>gateway</html>")) as service:
        with pytest.raises(json.JSONDecodeError):
            driver.post_action_request(service.url, ENDPOINT_PATH, {}, 5)


def test_post_action_request_surfaces_a_service_error():
    with ActionService(constant(b'{"error": "engine crashed"}', status=503)) as service:
        with pytest.raises(urllib.error.HTTPError):
            driver.post_action_request(service.url, ENDPOINT_PATH, {}, 5)


def test_post_action_request_refuses_a_success_status_other_than_200():
    with ActionService(constant(b"", status=204)) as service:
        with pytest.raises(RuntimeError, match=r"Action request failed \(HTTP 204\)"):
            driver.post_action_request(service.url, ENDPOINT_PATH, {}, 5)


def test_post_action_request_stops_waiting_at_the_configured_timeout():
    with ActionService(constant(b"{}", delay_sec=3)) as service:
        with pytest.raises((TimeoutError, urllib.error.URLError)):
            driver.post_action_request(service.url, ENDPOINT_PATH, {}, 1)


def test_post_action_request_ignores_a_proxy_from_the_environment(monkeypatch):
    """The in-sandbox service is reached directly; an inherited proxy must not intercept it."""
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    with ActionService(constant(envelope(np.zeros((1, 2), dtype=np.float32)))) as service:
        response, _ = driver.post_action_request(service.url, ENDPOINT_PATH, {}, 5)
    assert response["data"][0]["action"]["values"] == [[0.0, 0.0]]


# --- Response decoding -----------------------------------------------------------------------


def test_extract_actions_reads_a_float32_chunk_from_the_envelope():
    array = driver.extract_actions({"data": [{"action": {"values": [[1, 2], [3, 4]]}}], "timings": TIMINGS})
    assert (array.dtype, array.shape) == (np.float32, (2, 2))
    assert array.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_extract_actions_narrows_a_double_precision_chunk_to_the_compared_precision():
    array = driver.extract_actions({"data": [{"action": {"values": [[1 / 3]]}}]})
    assert array.dtype == np.float32
    assert array[0, 0] == np.float32(1 / 3)


@pytest.mark.parametrize(
    "response, error, match",
    [
        ({}, ValueError, "Action response missing data array"),
        ({"data": []}, ValueError, "Action response missing data array"),
        ({"data": {}}, ValueError, "Action response missing data array"),
        ({"data": None}, ValueError, "Action response missing data array"),
        ({"data": [[]]}, TypeError, r"data\[0\] must be a JSON object"),
        ({"data": ["chunk"]}, TypeError, r"data\[0\] must be a JSON object"),
        ({"data": [{}]}, TypeError, r"data\[0\]\.action must be a JSON object"),
        ({"data": [{"action": []}]}, TypeError, r"data\[0\]\.action must be a JSON object"),
        ({"data": [{"action": {"values": [1, 2]}}]}, ValueError, r"must be 2D \[horizon, dim\]"),
        ({"data": [{"action": {"values": [[[1]]]}}]}, ValueError, r"must be 2D \[horizon, dim\]"),
    ],
)
def test_extract_actions_refuses_a_malformed_envelope(response, error, match):
    with pytest.raises(error, match=match):
        driver.extract_actions(response)


@pytest.mark.parametrize("values", [None, [["left"]], [[{"value": 1}]]])
def test_extract_actions_refuses_values_that_are_not_numbers(values):
    with pytest.raises((TypeError, ValueError)):
        driver.extract_actions({"data": [{"action": {"values": values}}]})


def test_extract_actions_turns_a_null_value_into_a_non_finite_number():
    """A null entry becomes NaN, which the gate comparison then refuses rather than passes."""
    array = driver.extract_actions({"data": [{"action": {"values": [[None, 1.0]]}}]})
    assert math.isnan(float(array[0, 0]))
    assert float(array[0, 1]) == 1.0


# --- Latency statistics ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "values, fraction, expected",
    [
        ([0.5], 0.0, 0.5),
        ([0.5], 0.99, 0.5),
        ([1.0, 2.0], 0.5, 1.0),
        ([1.0, 2.0, 3.0, 4.0], 0.5, 3.0),
        ([1.0, 2.0, 3.0, 4.0], 0.99, 4.0),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0.0, 1.0),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0.5, 3.0),
        ([1.0, 2.0, 3.0, 4.0, 5.0], 0.99, 5.0),
        (list(range(100)), 0.99, 98),
        (list(range(100)), 1.0, 99),
    ],
)
def test_percentile_picks_the_nearest_rank(values, fraction, expected):
    assert driver._percentile(values, fraction) == expected


# --- End-to-end evaluation -------------------------------------------------------------------


def test_a_faithful_service_passes_the_gate_and_is_timed_sequentially(pool, tmp_path):
    run = run_gate(pool, tmp_path)
    gate, performance = run.gate, run.performance

    assert gate["passed"] is True
    assert gate["accuracy"] == 1.0
    assert gate["num_samples"] == POOL
    assert gate["sample_indices"] == list(range(POOL))
    assert gate["max_abs_diff_worst"] == 0.0
    assert gate["mean_abs_diff_worst"] == 0.0
    assert gate["thresholds"] == {"max_abs_diff_max": MAX_LIMIT, "mean_abs_diff_max": MEAN_LIMIT}
    assert gate["num_inference_steps"] == 2
    assert [sample["index"] for sample in gate["samples"]] == list(range(POOL))
    assert all(sample["passed"] for sample in gate["samples"])

    # Gate pass, untimed warmup on the first sampled row, then one timed pass per round.
    assert run.service.rows() == list(range(POOL)) + [0] + list(range(POOL)) * 2
    records = run.records()
    assert len(records) == POOL * 2
    assert [record["round"] for record in records] == [0] * POOL + [1] * POOL
    assert [record["index"] for record in records] == list(range(POOL)) * 2
    assert all(record["timings"] == TIMINGS for record in records)

    latencies = sorted(record["latency_sec"] for record in records)
    raw = performance["raw"]
    assert performance["completed"] == performance["num_prompts"] == POOL * 2
    assert performance["max_concurrency"] == 1
    assert performance["request_success_rate"] == 1.0
    assert [performance[key] for key in ("ttft_ms_p50", "ttft_ms_p99", "tpot_ms_p50", "tpot_ms_p99")] == [-1.0] * 4
    assert performance["wall_time_sec"] >= max(latencies)
    assert performance["output_throughput"] == performance["completed"] / performance["wall_time_sec"]
    assert raw["unit"] == "action_chunks/sec"
    assert raw["action_chunks_per_sec"] == performance["output_throughput"]
    assert (raw["sample_size"], raw["timed_rounds"], raw["warmup_requests"]) == (POOL, 2, 1)
    assert raw["latency_sec_mean"] == pytest.approx(sum(latencies) / len(latencies))
    assert raw["latency_sec_p50"] == driver._percentile(latencies, 0.50)
    assert raw["latency_sec_p99"] == driver._percentile(latencies, 0.99)

    assert run.receipt("action-diff.json") == gate
    assert run.receipt("performance.log") == {"gate": gate, "performance": performance}


def test_every_request_opts_out_of_the_prefix_cache_and_carries_the_fixed_noise(pool, tmp_path):
    run = run_gate(pool, tmp_path)
    bodies = run.service.bodies()
    assert len(bodies) == POOL + 1 + POOL * 2
    assert all(body["runtime"] == RUNTIME for body in bodies)
    assert all(body["parameters"] == {"num_inference_steps": 2} for body in bodies)
    for body in bodies:
        row = requested_row(body)
        assert body["input"]["task"] == str(pool.data["instructions"][row])
        assert body["input"]["observation"]["noise"] == pool.data["noise"][row].astype(float).tolist()
    assert {record["path"] for record in run.service.requests} == {ENDPOINT_PATH}


def test_the_gate_samples_without_replacement_from_the_whole_pool(pool, tmp_path):
    drawn: set[int] = set()
    for attempt in range(6):
        run = run_gate(pool, tmp_path, subdir=f"out-{attempt}", sample_size=3)
        indices = run.gate["sample_indices"]
        assert indices == sorted(set(indices))
        assert len(indices) == 3
        assert set(indices) <= set(range(POOL))
        # The gate asks for exactly the sampled rows, warms up on the first, then times each round.
        assert run.service.rows() == indices + [indices[0]] + indices * 2
        drawn.update(indices)
    assert len(drawn) > 3, "the sample is drawn per run, not frozen to a slice of the pool"


@pytest.mark.parametrize(
    "deviation, expected_max, expected_mean, passed",
    [
        ({"offset": MEAN_LIMIT}, MEAN_LIMIT, MEAN_LIMIT, True),
        ({"offset": 2 * MEAN_LIMIT}, 2 * MEAN_LIMIT, 2 * MEAN_LIMIT, False),
        ({"spike": MAX_LIMIT}, MAX_LIMIT, MAX_LIMIT / CHUNK_VALUES, True),
        ({"spike": 2 * MAX_LIMIT}, 2 * MAX_LIMIT, 2 * MAX_LIMIT / CHUNK_VALUES, False),
    ],
    ids=["mean-at-limit", "mean-above-limit", "max-at-limit", "max-above-limit"],
)
def test_each_difference_threshold_decides_a_sample_at_its_boundary(
    pool, tmp_path, deviation, expected_max, expected_mean, passed
):
    """A spread deviation is caught by the mean limit and a localized one by the max limit."""
    run = run_gate(pool, tmp_path, perturbed(pool, **deviation))
    sample = run.gate["samples"][0]
    assert sample["max_abs_diff"] == pytest.approx(expected_max)
    assert sample["mean_abs_diff"] == pytest.approx(expected_mean)
    assert sample["passed"] is passed
    assert run.gate["passed"] is passed
    assert run.gate["accuracy"] == (1.0 if passed else 0.0)


def test_one_deviating_observation_lowers_the_accuracy_without_stopping_the_timing(pool, tmp_path):
    run = run_gate(pool, tmp_path, perturbed(pool, spike=1.0, rows={2}))
    gate = run.gate
    assert gate["accuracy"] == (POOL - 1) / POOL
    assert gate["passed"] is False
    assert [sample["passed"] for sample in gate["samples"]] == [index != 2 for index in range(POOL)]
    assert gate["max_abs_diff_worst"] == pytest.approx(1.0)
    assert run.performance["completed"] == POOL * 2
    assert run.performance["request_success_rate"] == 1.0
    assert run.receipt("performance.log")["gate"]["accuracy"] == gate["accuracy"]


def test_a_chunk_of_the_wrong_shape_is_recorded_as_an_infinite_difference(pool, tmp_path):
    run = run_gate(pool, tmp_path, truncated(pool, rows={1, 4}))
    gate = run.gate
    assert gate["accuracy"] == (POOL - 2) / POOL
    assert gate["passed"] is False
    assert math.isinf(gate["max_abs_diff_worst"])
    assert math.isinf(gate["mean_abs_diff_worst"])
    mismatched = [sample for sample in gate["samples"] if sample["index"] in (1, 4)]
    assert [sample["shape"] for sample in mismatched] == [[HORIZON - 1, ACTION_DIM]] * 2
    assert [sample["expected_shape"] for sample in mismatched] == [[HORIZON, ACTION_DIM]] * 2
    assert all(math.isinf(sample["max_abs_diff"]) and not sample["passed"] for sample in mismatched)
    assert math.isinf(run.receipt("action-diff.json")["max_abs_diff_worst"])


def test_a_reply_taken_from_another_observation_fails_the_gate(pool, tmp_path):
    """Pairing is proven per observation, so a cached chunk from a neighbouring row cannot pass."""
    run = run_gate(pool, tmp_path, shifted(pool))
    assert run.gate["accuracy"] == 0.0
    assert run.gate["passed"] is False
    assert run.gate["max_abs_diff_worst"] >= 1.0
    assert not any(sample["passed"] for sample in run.gate["samples"])


def test_a_chunk_with_a_non_finite_value_fails_the_gate(pool, tmp_path):
    """A NaN difference compares false against both limits, so it can never be scored as a pass."""

    def reply(request: dict, call: int) -> Reply:
        chunk = pool.chunk(requested_row(request)).copy()
        chunk[1, 2] = np.float32("nan")
        return Reply(envelope(chunk))

    run = run_gate(pool, tmp_path, reply)
    assert run.gate["accuracy"] == 0.0
    assert run.gate["passed"] is False
    assert all(math.isnan(sample["max_abs_diff"]) for sample in run.gate["samples"])
    assert not any(sample["passed"] for sample in run.gate["samples"])


def test_the_output_directory_is_created_on_demand(pool, tmp_path):
    run = run_gate(pool, tmp_path, subdir="logs/verifier/action")
    assert sorted(path.name for path in run.output_dir.iterdir()) == [
        "action-diff.json",
        "performance-result.jsonl",
        "performance.log",
    ]


def test_a_service_failure_during_timing_aborts_instead_of_reporting_a_partial_run(pool, tmp_path):
    answer = faithful(pool)

    def reply(request: dict, call: int) -> Reply:
        if call < POOL:
            return answer(request, call)
        return Reply(b'{"error": "engine crashed"}', status=500)

    config_path = write_config(tmp_path / "verifier-config.json")
    output_dir = tmp_path / "out"
    with ActionService(reply) as service:
        with pytest.raises(urllib.error.HTTPError):
            driver.evaluate(service.url, pool.path, output_dir, config_path)
    assert json.loads((output_dir / "action-diff.json").read_text())["passed"] is True
    assert not (output_dir / "performance.log").exists()
    assert not (output_dir / "performance-result.jsonl").exists()


# --- Contract validation ---------------------------------------------------------------------


@pytest.mark.parametrize("field", ["sample_size", "warmup_requests", "timed_rounds", "request_timeout_sec"])
@pytest.mark.parametrize("value", [0, -1])
def test_a_non_positive_benchmark_field_is_refused_before_any_request(pool, tmp_path, field, value):
    config_path = write_config(tmp_path / "verifier-config.json", **{field: value})
    with pytest.raises(ValueError, match="action_benchmark numeric fields must be positive"):
        driver.evaluate("http://127.0.0.1:1", pool.path, tmp_path / "out", config_path)
    assert not (tmp_path / "out").exists()


def test_a_sample_size_beyond_the_reference_pool_is_refused(pool, tmp_path):
    config_path = write_config(tmp_path / "verifier-config.json", sample_size=POOL + 1)
    with pytest.raises(ValueError, match=f"sample_size={POOL + 1} exceeds reference pool N={POOL}"):
        driver.evaluate("http://127.0.0.1:1", pool.path, tmp_path / "out", config_path)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "body, error, match",
    [
        ([], TypeError, "verifier config must be a JSON object"),
        ({"gate": {}}, KeyError, "action_benchmark"),
        ({"action_benchmark": []}, TypeError, "action_benchmark must be a JSON object"),
        ({"action_benchmark": {"quality": []}}, TypeError, "action_benchmark.quality must be a JSON object"),
    ],
)
def test_a_malformed_benchmark_block_is_refused(pool, tmp_path, body, error, match):
    config_path = tmp_path / "verifier-config.json"
    config_path.write_text(json.dumps(body))
    with pytest.raises(error, match=match):
        driver.evaluate("http://127.0.0.1:1", pool.path, tmp_path / "out", config_path)


def test_an_endpoint_path_without_a_leading_slash_is_refused_at_the_first_request(pool, tmp_path):
    config_path = write_config(tmp_path / "verifier-config.json", endpoint_path="v1/actions/generations")
    with pytest.raises(ValueError, match="endpoint_path must start with /"):
        driver.evaluate("http://127.0.0.1:1", pool.path, tmp_path / "out", config_path)
    assert not (tmp_path / "out" / "action-diff.json").exists()


# --- Published contract and scoring ----------------------------------------------------------


def test_the_compiled_task_contract_runs_end_to_end(tmp_path):
    """Drive the evaluator with the published action_benchmark block instead of synthetic numbers."""
    benchmark = task_contract()["action_benchmark"]
    sample_size = int(benchmark["sample_size"])
    pool = write_pool(tmp_path, pool=sample_size + 4)
    run = run_gate(pool, tmp_path, benchmark=benchmark)

    warmup, rounds = int(benchmark["warmup_requests"]), int(benchmark["timed_rounds"])
    indices = run.gate["sample_indices"]
    assert indices == sorted(set(indices))
    assert len(indices) == sample_size
    assert set(indices) <= set(range(sample_size + 4))
    assert run.service.rows() == indices + [indices[0]] * warmup + indices * rounds
    assert len(run.service.requests) == sample_size * (1 + rounds) + warmup
    assert run.gate["passed"] is True
    assert run.gate["thresholds"] == dict(benchmark["quality"])
    assert {body["parameters"]["num_inference_steps"] for body in run.service.bodies()} == {
        int(benchmark["num_inference_steps"])
    }
    assert {record["path"] for record in run.service.requests} == {benchmark["endpoint_path"]}
    assert run.performance["output_throughput"] > 0
    assert len(run.records()) == sample_size * rounds


def test_the_published_thresholds_reject_a_spread_deviation(tmp_path):
    benchmark = task_contract()["action_benchmark"]
    quality = benchmark["quality"]
    pool = write_pool(tmp_path, pool=int(benchmark["sample_size"]))
    # 2 ** -6 sits under the published max limit and above the published mean limit.
    assert quality["mean_abs_diff_max"] < MEAN_LIMIT < quality["max_abs_diff_max"]
    run = run_gate(pool, tmp_path, perturbed(pool, offset=MEAN_LIMIT), benchmark=benchmark)
    assert run.gate["accuracy"] == 0.0
    assert run.gate["passed"] is False
    assert run.gate["max_abs_diff_worst"] == pytest.approx(MEAN_LIMIT)


def test_the_summary_scores_through_the_verifier_reward_contract(pool, tmp_path):
    contract = task_contract()
    baseline = float(contract["performance_baseline"]["output_throughput"])
    run = run_gate(pool, tmp_path)
    rewards = _build_rewards(
        run.summary,
        baseline,
        float(contract["gate"]["center"]),
        float(contract["gate"]["tolerance"]),
        gate_kind="action-reference",
    )
    assert rewards["gate_accuracy"] == 1.0
    assert rewards["accuracy_within_tolerance"] == 1
    assert rewards["request_success_rate"] == 1.0
    assert rewards["output_throughput"] == run.performance["output_throughput"]
    assert rewards["benchmark_wall_time_sec"] == run.performance["wall_time_sec"]
    assert rewards["reward"] == pytest.approx(run.performance["output_throughput"] / baseline)


def test_a_failed_gate_zeroes_the_reward_even_when_the_run_was_fast(pool, tmp_path):
    """center=1.0 with tolerance=0.0 requires every sampled observation to pass."""
    contract = task_contract()
    baseline = float(contract["performance_baseline"]["output_throughput"])
    run = run_gate(pool, tmp_path, perturbed(pool, spike=1.0, rows={0}))
    rewards = _build_rewards(
        run.summary,
        baseline,
        float(contract["gate"]["center"]),
        float(contract["gate"]["tolerance"]),
        gate_kind="action-reference",
    )
    assert run.gate["accuracy"] == (POOL - 1) / POOL
    assert rewards["accuracy_within_tolerance"] == 0
    assert rewards["performance_score"] > 0
    assert rewards["reward"] == 0.0


# --- Command line ----------------------------------------------------------------------------


def test_main_prints_the_summary_for_the_four_argument_contract(pool, tmp_path, capsys, monkeypatch):
    config_path = write_config(tmp_path / "verifier-config.json")
    output_dir = tmp_path / "out"
    with ActionService(faithful(pool)) as service:
        monkeypatch.setattr(
            sys,
            "argv",
            ["action_eval.py", service.url, str(pool.path), str(output_dir), str(config_path)],
        )
        driver.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["gate"]["passed"] is True
    assert summary["performance"]["completed"] == POOL * 2
    assert json.loads((output_dir / "action-diff.json").read_text()) == summary["gate"]


@pytest.mark.parametrize("arguments", [[], ["endpoint"], ["endpoint", "npz", "out"], ["a", "b", "c", "d", "e"]])
def test_main_refuses_an_argument_count_other_than_four(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["action_eval.py", *arguments])
    with pytest.raises(SystemExit, match="usage: action_eval.py"):
        driver.main()


def test_the_published_payload_runs_as_a_standalone_command(pool, tmp_path):
    """Run the payload the way the Benchmark job does: a subprocess with four positional arguments."""
    config_path = write_config(tmp_path / "verifier-config.json")
    output_dir = tmp_path / "out"
    with ActionService(faithful(pool)) as service:
        completed = subprocess.run(
            [
                sys.executable,
                str(Path(driver.__file__)),
                service.url,
                str(pool.path),
                str(output_dir),
                str(config_path),
            ],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            timeout=300,
            check=False,
        )
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout)
    assert summary["gate"]["accuracy"] == 1.0
    assert json.loads((output_dir / "performance.log").read_text())["performance"]["completed"] == POOL * 2


def test_the_published_payload_is_the_repository_source():
    assert Path(driver.__file__).name == "action_eval.py"
    assert Path(driver.__file__).read_bytes() == (REPO / "verify/action/action_eval.py").read_bytes()
