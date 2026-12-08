"""Evaluate a VLA (Pi0.5) action-generation server for reference-action fidelity and batch-1 latency.

Arguments passed by clean_benchmark.py: service endpoint, reference observation/action
npz path, output directory, and verifier-config.json. Request protocol, sample count,
and quality thresholds come from the task action_benchmark section.

Reference npz schema:

    instructions  [N]           str     language instructions
    camera_names  [C]           str     camera keys in the observation images dict
    images        [N,C,H,W,3]   uint8   RGB camera frames
    states        [N,S]         float32 robot proprioceptive states
    noise         [N,T,D]       float32 fixed initial denoising noise (deterministic input)
    actions       [N,T2,D2]     float32 baseline reference action chunks

Gate rule: every sampled observation must satisfy both max and mean absolute-difference
thresholds; accuracy is the passing sample fraction (center=1.0, tolerance=0.0 requires
all samples to pass). Performance runs sequential concurrency-1 timing after the gate;
output_throughput is reported in action_chunks/s.

Example:
    python3 clean_benchmark.py 'http://127.0.0.1:8000' pi05_gate.npz out verifier-config.json
"""

from __future__ import annotations

import json
import random
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _mapping(value: object, name: str) -> Mapping[str, object]:
    """Validate and return a JSON object mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return cast(Mapping[str, object], value)


def load_reference(reference_path: Path) -> dict[str, Any]:
    """Load and validate the reference observation/action npz; fail loudly on missing keys or bad shapes."""
    import numpy as np

    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference observation/action dataset not found: {reference_path}")
    with np.load(reference_path, allow_pickle=False) as payload:
        data = {key: payload[key] for key in payload.files}
    for key in ("instructions", "camera_names", "images", "states", "noise", "actions"):
        if key not in data:
            raise ValueError(f"{reference_path} missing required array {key}")
    count = data["images"].shape[0]
    if data["images"].ndim != 5 or data["images"].dtype != np.uint8:
        raise ValueError(f"images must be uint8 [N,C,H,W,3]: {data['images'].shape}")
    for key in ("instructions", "states", "noise", "actions"):
        if data[key].shape[0] != count:
            raise ValueError(
                f"{key} leading dim {data[key].shape[0]} disagrees with images N={count}"
            )
    if data["camera_names"].shape[0] != data["images"].shape[1]:
        raise ValueError("camera_names count disagrees with images camera dimension")
    return data


def build_request(
    reference: Mapping[str, Any], index: int, num_inference_steps: int
) -> dict[str, Any]:
    """Encode the indexed reference observation into a /v1/actions/generations request payload.

    Follows the SGLang v0.5.16 vla/protocol.py contract: HWC uint8 nested image lists,
    explicit deterministic noise, and per-request prefix_cache=false so fixed observations
    are never served from an exact-match cache.
    """
    cameras = [str(name) for name in reference["camera_names"]]
    return {
        "input": {
            "task": str(reference["instructions"][index]),
            "observation": {
                "images": {
                    camera: reference["images"][index][position].tolist()
                    for position, camera in enumerate(cameras)
                },
                "state": reference["states"][index].astype(float).tolist(),
                "noise": reference["noise"][index].astype(float).tolist(),
            },
        },
        "parameters": {"num_inference_steps": int(num_inference_steps)},
        "runtime": {
            "prefix_cache": False,
            "response_format": "envelope",
            "return_timing": True,
        },
    }


def post_action_request(
    endpoint: str, endpoint_path: str, payload: Mapping[str, Any], timeout_sec: int
) -> tuple[dict[str, Any], float]:
    """POST an action request and return (response JSON, client end-to-end seconds)."""
    if not endpoint_path.startswith("/"):
        raise ValueError("action_benchmark.endpoint_path must start with /")
    request = urllib.request.Request(
        f"{endpoint}{endpoint_path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started_at = time.perf_counter()
    with _OPENER.open(request, timeout=timeout_sec) as response:
        body = response.read()
        if response.status != 200:
            raise RuntimeError(f"Action request failed (HTTP {response.status}): {body[:1000]!r}")
    elapsed = time.perf_counter() - started_at
    value = json.loads(body)
    if not isinstance(value, dict):
        raise TypeError("Action response must be a JSON object")
    return value, elapsed


def extract_actions(response: Mapping[str, Any]) -> object:
    """Extract float32 [horizon, dim] actions from an envelope response."""
    import numpy as np

    data = response.get("data")
    if not isinstance(data, list) or not data:
        raise ValueError(f"Action response missing data array: {list(response)}")
    action = _mapping(_mapping(data[0], "data[0]").get("action"), "data[0].action")
    values = action.get("values")
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Action array must be 2D [horizon, dim], got shape={array.shape}")
    return array


def _percentile(sorted_values: list[float], fraction: float) -> float:
    """Nearest-rank percentile over a non-empty ascending list."""
    position = min(len(sorted_values) - 1, round(fraction * (len(sorted_values) - 1)))
    return sorted_values[position]


def evaluate(
    endpoint: str, reference_path: Path, output_dir: Path, config_path: Path
) -> dict[str, object]:
    """Run the reference-action gate followed by sequential concurrency-1 timing."""
    import numpy as np

    config = _mapping(json.loads(config_path.read_text()), "verifier config")
    benchmark = _mapping(config["action_benchmark"], "action_benchmark")
    quality = _mapping(benchmark["quality"], "action_benchmark.quality")
    endpoint_path = str(benchmark["endpoint_path"])
    num_inference_steps = int(cast(Any, benchmark["num_inference_steps"]))
    sample_size = int(cast(Any, benchmark["sample_size"]))
    warmup_requests = int(cast(Any, benchmark["warmup_requests"]))
    timed_rounds = int(cast(Any, benchmark["timed_rounds"]))
    timeout_sec = int(cast(Any, benchmark["request_timeout_sec"]))
    max_abs_limit = float(cast(Any, quality["max_abs_diff_max"]))
    mean_abs_limit = float(cast(Any, quality["mean_abs_diff_max"]))
    if min(sample_size, warmup_requests, timed_rounds, timeout_sec) <= 0:
        raise ValueError("action_benchmark numeric fields must be positive")

    reference = load_reference(reference_path)
    total = int(reference["images"].shape[0])
    if sample_size > total:
        raise ValueError(f"sample_size={sample_size} exceeds reference pool N={total}")
    indices = sorted(random.SystemRandom().sample(range(total), sample_size))

    output_dir.mkdir(parents=True, exist_ok=True)

    # Correctness gate: compare each sampled action chunk against the baseline reference.
    samples: list[dict[str, object]] = []
    for index in indices:
        payload = build_request(reference, index, num_inference_steps)
        response, _ = post_action_request(endpoint, endpoint_path, payload, timeout_sec)
        golden = np.asarray(reference["actions"][index], dtype=np.float32)
        candidate = cast(Any, extract_actions(response))
        if candidate.shape != golden.shape:
            samples.append(
                {
                    "index": index,
                    "shape": list(candidate.shape),
                    "expected_shape": list(golden.shape),
                    "max_abs_diff": float("inf"),
                    "mean_abs_diff": float("inf"),
                    "passed": False,
                }
            )
            continue
        difference = np.abs(candidate - golden)
        max_abs = float(difference.max())
        mean_abs = float(difference.mean())
        samples.append(
            {
                "index": index,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "passed": max_abs <= max_abs_limit and mean_abs <= mean_abs_limit,
            }
        )
    passed_count = sum(1 for sample in samples if sample["passed"])
    gate = {
        "accuracy": passed_count / len(samples),
        "passed": passed_count == len(samples),
        "num_samples": len(samples),
        "sample_indices": indices,
        "max_abs_diff_worst": max(float(cast(Any, s["max_abs_diff"])) for s in samples),
        "mean_abs_diff_worst": max(
            float(cast(Any, s["mean_abs_diff"])) for s in samples
        ),
        "thresholds": dict(quality),
        "num_inference_steps": num_inference_steps,
        "samples": samples,
    }
    (output_dir / "action-diff.json").write_text(json.dumps(gate, indent=2) + "\n")

    # Performance: sequential concurrency-1 timing after untimed warmup requests.
    warmup_payload = build_request(reference, indices[0], num_inference_steps)
    for _ in range(warmup_requests):
        post_action_request(endpoint, endpoint_path, warmup_payload, timeout_sec)
    latencies: list[float] = []
    records: list[dict[str, object]] = []
    started_at = time.perf_counter()
    for round_id in range(timed_rounds):
        for index in indices:
            payload = build_request(reference, index, num_inference_steps)
            response, elapsed = post_action_request(
                endpoint, endpoint_path, payload, timeout_sec
            )
            latencies.append(elapsed)
            records.append(
                {
                    "round": round_id,
                    "index": index,
                    "latency_sec": elapsed,
                    "timings": response.get("timings"),
                }
            )
    wall_time_sec = time.perf_counter() - started_at
    completed = len(latencies)
    ordered = sorted(latencies)
    chunks_per_sec = completed / wall_time_sec
    performance = {
        "num_prompts": completed,
        "max_concurrency": 1,
        "completed": completed,
        "request_success_rate": 1.0,
        "wall_time_sec": wall_time_sec,
        "ttft_ms_p50": -1.0,
        "ttft_ms_p99": -1.0,
        "tpot_ms_p50": -1.0,
        "tpot_ms_p99": -1.0,
        "output_throughput": chunks_per_sec,
        "raw": {
            "unit": "action_chunks/sec",
            "action_chunks_per_sec": chunks_per_sec,
            "sample_size": sample_size,
            "timed_rounds": timed_rounds,
            "warmup_requests": warmup_requests,
            "latency_sec_mean": sum(latencies) / completed,
            "latency_sec_p50": _percentile(ordered, 0.50),
            "latency_sec_p99": _percentile(ordered, 0.99),
        },
    }
    (output_dir / "performance-result.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records)
    )
    (output_dir / "performance.log").write_text(
        json.dumps(
            {"gate": gate, "performance": performance}, indent=2, ensure_ascii=False
        )
        + "\n"
    )
    return {"gate": gate, "performance": performance}


def main() -> None:
    """Standalone CLI matching clean_benchmark arguments for local self-tests."""
    import sys

    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: action_eval.py <endpoint> <reference-npz> <output-dir> "
            "<verifier-config.json>"
        )
    summary = evaluate(
        sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
