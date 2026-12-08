"""Evaluate a stateful real-time video session server (WebSocket + MessagePack) for reference fidelity and throughput.

Matches SGLang Diffusion realtime /v1/realtime_video/generate and its upstream consistency
harness (multimodal_gen/test/server/realtime_consistency.py): the client sends an init
message, then injects events at chunk boundaries (after_chunk = k sends immediately after
receiving the final frame batch of chunk k; -1 sends right after init). The server streams
back frame_batch (raw RGB frames) and chunk_stats per chunk. Each chunk header echoes the
effective event_id, which must match the recorded baseline reference.

Reference npz schema (recorded against the baseline server via build_reference):

    first_frame         [H,W,3]     uint8  initial reference image (PNG-encoded into init)
    frames              [N*3,H,W,3] uint8  key frames per chunk (first/middle/last)
    chunk_frame_counts  [N]         int64  frame count per chunk
    chunk_event_ids     [N]         int64  echoed event_id per chunk (-1 if none)
    protocol_sha256     str                canonical JSON sha256 of init + events + num_chunks

Example:
    python3 clean_benchmark.py 'http://127.0.0.1:8000' lingbot_gate.npz out verifier-config.json
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import msgspec.msgpack
from websockets.sync.client import connect

RAW_RGB_CONTENT_TYPE = "application/x-raw-rgb"
RAW_RGB_DELTA_GZIP_CONTENT_TYPE = "application/x-raw-rgb-delta-gzip"
RAW_RGBA_DELTA_GZIP_CONTENT_TYPE = "application/x-raw-rgba-delta-gzip"
RAW_CONTENT_TYPES = (
    RAW_RGB_CONTENT_TYPE,
    RAW_RGB_DELTA_GZIP_CONTENT_TYPE,
    RAW_RGBA_DELTA_GZIP_CONTENT_TYPE,
)
RESERVED_INIT_KEYS = ("type", "first_frame", "max_chunks", "realtime_output_format")
POSTPROCESS_KEYS = ("enable_upscaling", "enable_frame_interpolation")
SESSION_GAP_SEC = 2.0
KEY_FRAMES_PER_CHUNK = 3


def select_key_frames(frames: Sequence[Any]) -> list[Any]:
    """Select the first, middle, and last frames of a chunk."""
    if not frames:
        raise ValueError("Empty frame chunk has no key frames")
    return [frames[0], frames[len(frames) // 2], frames[-1]]


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return cast(Mapping[str, object], value)


def protocol_fingerprint(
    init: Mapping[str, object], events: Sequence[Mapping[str, object]], num_chunks: int
) -> str:
    """Return canonical JSON sha256 binding a reference npz to its task protocol."""
    canonical = json.dumps(
        {"init": init, "events": list(events), "num_chunks": num_chunks},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_benchmark_config(config: Mapping[str, object]) -> dict[str, Any]:
    """Load and validate realtime_video_benchmark; fail loudly on missing or reserved keys."""
    benchmark = _mapping(config["realtime_video_benchmark"], "realtime_video_benchmark")
    init = dict(_mapping(benchmark["init"], "realtime_video_benchmark.init"))
    for key in RESERVED_INIT_KEYS:
        if key in init:
            raise ValueError(f"realtime_video_benchmark.init cannot set reserved key {key}")
    for key in POSTPROCESS_KEYS:
        if init.get(key) is not False:
            raise ValueError(f"realtime_video_benchmark.init.{key} must be explicitly false")
    if "prompt" not in init or "size" not in init or "num_frames" not in init:
        raise ValueError("realtime_video_benchmark.init requires prompt, size, and num_frames")
    events = [dict(_mapping(e, "realtime_video_benchmark.events[]")) for e in
              cast(Sequence[object], benchmark["events"])]
    num_chunks = int(cast(Any, benchmark["num_chunks"]))
    warmup_chunks = int(cast(Any, benchmark["warmup_chunks"]))
    timeout_sec = int(cast(Any, benchmark["timeout_sec"]))
    if num_chunks <= 0 or warmup_chunks <= 0 or timeout_sec <= 0:
        raise ValueError("num_chunks, warmup_chunks, and timeout_sec must be positive")
    seen_ids: set[int] = set()
    for event in events:
        for key in ("after_chunk", "kind", "payload", "event_id"):
            if key not in event:
                raise ValueError(f"realtime_video_benchmark.events[] missing {key}: {event}")
        after_chunk = int(cast(Any, event["after_chunk"]))
        if after_chunk < -1 or after_chunk >= num_chunks - 1:
            raise ValueError(f"after_chunk={after_chunk} out of range [-1, num_chunks-2]")
        event_id = int(cast(Any, event["event_id"]))
        if event_id < 0 or event_id in seen_ids:
            raise ValueError(f"event_id must be non-negative and unique: {event_id}")
        seen_ids.add(event_id)
    quality = _mapping(benchmark["quality"], "realtime_video_benchmark.quality")
    return {
        "endpoint_path": str(benchmark["endpoint_path"]),
        "init": init,
        "events": events,
        "num_chunks": num_chunks,
        "warmup_chunks": warmup_chunks,
        "timeout_sec": timeout_sec,
        "quality": {
            "mean_abs_diff_max": float(cast(Any, quality["mean_abs_diff_max"])),
            "psnr_db_min": float(cast(Any, quality["psnr_db_min"])),
        },
    }


def load_reference(reference_path: Path) -> dict[str, Any]:
    """Load and validate the recorded reference session npz."""
    import numpy as np

    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference session data not found: {reference_path}")
    with np.load(reference_path, allow_pickle=False) as payload:
        data = {key: payload[key] for key in payload.files}
    for key in ("first_frame", "frames", "chunk_frame_counts", "chunk_event_ids",
                "protocol_sha256"):
        if key not in data:
            raise ValueError(f"{reference_path} missing required array {key}")
    frames = data["frames"]
    if frames.ndim != 4 or frames.dtype != np.uint8 or frames.shape[-1] != 3:
        raise ValueError(f"frames must be uint8 [T,H,W,3]: {frames.shape} {frames.dtype}")
    first = data["first_frame"]
    if first.ndim != 3 or first.dtype != np.uint8 or first.shape[-1] != 3:
        raise ValueError(f"first_frame must be uint8 [H,W,3]: {first.shape}")
    counts = data["chunk_frame_counts"]
    if counts.ndim != 1 or counts.shape[0] * KEY_FRAMES_PER_CHUNK != frames.shape[0]:
        raise ValueError("frames must contain exactly 3 key frames per chunk")
    if data["chunk_event_ids"].shape != counts.shape:
        raise ValueError("chunk_event_ids must match chunk_frame_counts length")
    data["protocol_sha256"] = str(data["protocol_sha256"])
    return data


def encode_png(frame: Any) -> bytes:
    """Encode a uint8 [H,W,3] RGB frame losslessly as PNG bytes."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(frame, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def build_init_message(
    init: Mapping[str, object], first_frame_png: bytes, num_chunks: int
) -> dict[str, Any]:
    """Build the WebSocket init message with enforced raw transport and chunk limit."""
    return {
        **init,
        "type": "init",
        "first_frame": first_frame_png,
        "max_chunks": int(num_chunks),
        "realtime_output_format": "raw",
    }


def build_event_message(event: Mapping[str, object]) -> dict[str, Any]:
    """Build a WebSocket event message without the client-side after_chunk key."""
    return {
        "type": "event",
        "kind": str(event["kind"]),
        "payload": event["payload"],
        "event_id": int(cast(Any, event["event_id"])),
    }


def restore_delta_gzip(
    payload: bytes, *, bytes_per_frame: int, num_frames: int, reference_frame: bytes | None
) -> bytes:
    """Restore a delta-gzip raw frame payload (per-frame XOR with the previous frame)."""
    import numpy as np

    delta = zlib.decompress(payload, wbits=31)
    expected = bytes_per_frame * num_frames
    if len(delta) != expected:
        raise ValueError(f"delta gzip payload size mismatch: expected {expected}, got {len(delta)}")
    restored = bytearray(delta)
    previous = (
        np.frombuffer(reference_frame, dtype=np.uint8) if reference_frame is not None else None
    )
    for index in range(num_frames):
        current = np.frombuffer(
            restored, dtype=np.uint8, count=bytes_per_frame, offset=index * bytes_per_frame
        )
        if previous is not None:
            current ^= previous
        previous = current
    return bytes(restored)


def decode_frame_batch(
    header: Mapping[str, Any], payload: bytes, previous_frame: bytes | None
) -> list[Any]:
    """Decode a raw frame batch into contiguous uint8 [H,W,3] arrays (dropping alpha if RGBA)."""
    import numpy as np

    content_type = header.get("content_type")
    if content_type not in RAW_CONTENT_TYPES:
        raise ValueError(f"Evaluation requires raw frame transport, got content_type={content_type}")
    width = int(header["width"])
    height = int(header["height"])
    channels = int(header["channels"])
    num_frames = int(header["num_frames"])
    bytes_per_frame = int(header["bytes_per_frame"])
    if content_type != RAW_RGB_CONTENT_TYPE:
        if header.get("delta_reference") != "previous-frame":
            previous_frame = None
        payload = restore_delta_gzip(
            payload,
            bytes_per_frame=bytes_per_frame,
            num_frames=num_frames,
            reference_frame=previous_frame,
        )
    if len(payload) != num_frames * bytes_per_frame:
        raise ValueError(
            f"Raw frame payload size mismatch: expected {num_frames * bytes_per_frame}, got {len(payload)}"
        )
    frames = []
    for index in range(num_frames):
        view = np.frombuffer(payload, dtype=np.uint8, count=bytes_per_frame,
                             offset=index * bytes_per_frame)
        frame = view.reshape(height, width, channels)
        frames.append(np.ascontiguousarray(frame[:, :, :3]))
    return frames


@dataclass
class SessionResult:
    """Observed frames, server chunk_stats, and client perf_counter timestamps for one session."""

    chunk_frames: list[list[Any]] = field(default_factory=list)
    chunk_stats: list[dict[str, Any]] = field(default_factory=list)
    chunk_event_ids: list[int] = field(default_factory=list)
    started_at: float = 0.0
    chunk_done_at: list[float] = field(default_factory=list)
    event_sent_at: dict[int, float] = field(default_factory=dict)
    event_first_frame_at: dict[int, float] = field(default_factory=dict)

    @property
    def total_frames(self) -> int:
        return sum(len(frames) for frames in self.chunk_frames)

    @property
    def trace_wall_time_sec(self) -> float:
        return self.chunk_done_at[-1] - self.started_at


def ws_url(endpoint: str, endpoint_path: str) -> str:
    """Convert an HTTP(S) base endpoint into a WebSocket URL on the same host and port."""
    if not endpoint_path.startswith("/"):
        raise ValueError("realtime_video_benchmark.endpoint_path must start with /")
    if endpoint.startswith("http://"):
        return "ws://" + endpoint[len("http://"):].rstrip("/") + endpoint_path
    if endpoint.startswith("https://"):
        return "wss://" + endpoint[len("https://"):].rstrip("/") + endpoint_path
    raise ValueError(f"Unsupported endpoint: {endpoint}")


def run_session(
    url: str,
    init_message: Mapping[str, Any],
    events: Sequence[Mapping[str, object]],
    num_chunks: int,
    timeout_sec: int,
) -> SessionResult:
    """Execute one complete real-time session and collect num_chunks chunks and stats."""
    result = SessionResult()
    pending = sorted(events, key=lambda e: int(cast(Any, e["after_chunk"])))
    boundary_events: dict[int, list[Mapping[str, object]]] = {}
    for event in pending:
        boundary_events.setdefault(int(cast(Any, event["after_chunk"])), []).append(event)

    def send_boundary(ws: Any, completed_chunk: int) -> None:
        for event in boundary_events.get(completed_chunk, []):
            ws.send(msgspec.msgpack.encode(build_event_message(event)))
            result.event_sent_at[int(cast(Any, event["event_id"]))] = time.perf_counter()

    with connect(url, max_size=None, open_timeout=timeout_sec, close_timeout=10) as ws:
        result.started_at = time.perf_counter()
        ws.send(msgspec.msgpack.encode(dict(init_message)))
        send_boundary(ws, -1)
        current_chunk: int | None = None
        current_frames: list[Any] = []
        current_event_id = -1
        previous_frame: bytes | None = None
        while len(result.chunk_done_at) < num_chunks or len(result.chunk_stats) < num_chunks:
            message = ws.recv(timeout=timeout_sec)
            if not isinstance(message, bytes):
                raise TypeError(f"Real-time server sent non-binary message: {message!r}")
            header = msgspec.msgpack.decode(message)
            if not isinstance(header, dict):
                raise TypeError(f"Real-time server message is not a map: {header!r}")
            kind = header.get("type")
            if kind == "error":
                raise RuntimeError(f"Real-time server error: {header.get('content')}")
            if kind == "chunk_stats":
                result.chunk_stats.append(header)
                continue
            if kind == "frame_batch":
                payload = header.pop("payload")
            elif kind == "frame_batch_header":
                payload = ws.recv(timeout=timeout_sec)
            else:
                raise RuntimeError(f"Unknown real-time server message type: {kind}")
            if not isinstance(payload, bytes):
                raise TypeError("frame_batch payload must be binary")
            arrived_at = time.perf_counter()
            chunk_index = int(header["chunk_index"])
            if current_chunk is None:
                current_chunk = chunk_index
            if chunk_index != current_chunk:
                raise RuntimeError(f"Out-of-order chunk: expected {current_chunk}, got {chunk_index}")
            frames = decode_frame_batch(header, payload, previous_frame)
            if frames:
                previous_frame = frames[-1].tobytes()
            current_frames.extend(frames)
            event_id = header.get("event_id")
            if event_id is not None:
                current_event_id = int(event_id)
                result.event_first_frame_at.setdefault(current_event_id, arrived_at)
            if header.get("is_final_frame_batch", True):
                if chunk_index != len(result.chunk_done_at):
                    raise RuntimeError(
                        f"Non-contiguous chunk index: expected {len(result.chunk_done_at)}, got {chunk_index}"
                    )
                result.chunk_frames.append(current_frames)
                result.chunk_event_ids.append(current_event_id)
                result.chunk_done_at.append(arrived_at)
                current_frames = []
                current_chunk = None
                current_event_id = -1
                send_boundary(ws, chunk_index)
    return result


def build_reference(
    path: Path,
    first_frame: Any,
    session: SessionResult,
    init: Mapping[str, object],
    events: Sequence[Mapping[str, object]],
    num_chunks: int,
) -> None:
    """Record a baseline session as a reference npz bound to the protocol fingerprint."""
    import numpy as np

    if len(session.chunk_frames) != num_chunks:
        raise ValueError(f"Session produced {len(session.chunk_frames)} chunks, expected {num_chunks}")
    np.savez_compressed(
        path,
        first_frame=np.asarray(first_frame, dtype=np.uint8),
        frames=np.stack(
            [frame for chunk in session.chunk_frames for frame in select_key_frames(chunk)]
        ),
        chunk_frame_counts=np.asarray([len(c) for c in session.chunk_frames], dtype=np.int64),
        chunk_event_ids=np.asarray(session.chunk_event_ids, dtype=np.int64),
        protocol_sha256=np.asarray(protocol_fingerprint(init, events, num_chunks)),
    )


def chunk_metrics(reference: Any, candidate: Any) -> dict[str, float]:
    """Compute mean|delta| (0-255 scale) and PSNR (dB, capped at 100 for identical pixels)."""
    import numpy as np

    difference = candidate.astype(np.float64) - reference.astype(np.float64)
    mean_abs = float(np.mean(np.abs(difference)))
    mse = float(np.mean(np.square(difference)))
    psnr = 100.0 if mse == 0 else min(100.0, 10.0 * math.log10(255.0**2 / mse))
    return {"mean_abs_diff": mean_abs, "psnr_db": psnr}


def compare_session(
    reference: Mapping[str, Any], session: SessionResult, quality: Mapping[str, float]
) -> dict[str, Any]:
    """Compare every candidate chunk against the reference on shape, event_id, and pixel thresholds."""
    import numpy as np

    counts = [int(c) for c in reference["chunk_frame_counts"]]
    expected_event_ids = [int(e) for e in reference["chunk_event_ids"]]
    frames = reference["frames"]
    chunks: list[dict[str, Any]] = []
    for index, count in enumerate(counts):
        record: dict[str, Any] = {
            "chunk_index": index,
            "expected_frames": count,
            "expected_event_id": expected_event_ids[index],
        }
        if index >= len(session.chunk_frames):
            record.update({"frames": 0, "passed": False, "reason": "missing"})
            chunks.append(record)
            continue
        candidate = session.chunk_frames[index]
        record["frames"] = len(candidate)
        record["event_id"] = session.chunk_event_ids[index]
        golden = frames[index * KEY_FRAMES_PER_CHUNK:(index + 1) * KEY_FRAMES_PER_CHUNK]
        if len(candidate) != count or any(f.shape != golden.shape[1:] for f in candidate):
            record.update({"passed": False, "reason": "shape"})
            chunks.append(record)
            continue
        metrics = chunk_metrics(golden, np.stack(select_key_frames(candidate)))
        record.update(metrics)
        record["passed"] = (
            metrics["mean_abs_diff"] <= quality["mean_abs_diff_max"]
            and metrics["psnr_db"] >= quality["psnr_db_min"]
            and session.chunk_event_ids[index] == expected_event_ids[index]
        )
        if not record["passed"]:
            record["reason"] = (
                "event" if session.chunk_event_ids[index] != expected_event_ids[index]
                else "pixels"
            )
        chunks.append(record)
    passed_count = sum(1 for c in chunks if c["passed"])
    measured = [c for c in chunks if "mean_abs_diff" in c]
    return {
        "accuracy": passed_count / len(chunks),
        "passed": passed_count == len(chunks) and len(session.chunk_frames) == len(chunks),
        "num_chunks": len(chunks),
        "total_frames": session.total_frames,
        "expected_total_frames": int(sum(counts)),
        "mean_abs_diff_worst": max((c["mean_abs_diff"] for c in measured), default=math.inf),
        "psnr_db_worst": min((c["psnr_db"] for c in measured), default=0.0),
        "thresholds": dict(quality),
        "chunks": chunks,
    }


def _percentile(values: Sequence[float], fraction: float) -> float:
    ordered = sorted(values)
    position = min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))
    return ordered[position]


def summarize_performance(
    session: SessionResult, warmup: SessionResult, events: Sequence[Mapping[str, object]]
) -> dict[str, Any]:
    """Summarize session performance: output_throughput = native frames / trace wall time."""
    wall = session.trace_wall_time_sec
    total_frames = session.total_frames
    first_chunk = session.chunk_done_at[0] - session.started_at
    intervals = [b - a for a, b in zip(session.chunk_done_at, session.chunk_done_at[1:])]
    steady_frames = total_frames - len(session.chunk_frames[0])
    steady_sec = session.chunk_done_at[-1] - session.chunk_done_at[0]
    event_latency = {}
    for event in events:
        event_id = int(cast(Any, event["event_id"]))
        sent = session.event_sent_at.get(event_id)
        seen = session.event_first_frame_at.get(event_id)
        event_latency[str(event_id)] = None if sent is None or seen is None else seen - sent
    server_total = [float(s["chunk_total_ms"]) for s in session.chunk_stats]
    server_forward = [float(s["scheduler_forward_ms"]) for s in session.chunk_stats]
    frames_per_sec = total_frames / wall
    return {
        "num_prompts": 1,
        "max_concurrency": 1,
        "completed": 1,
        "request_success_rate": 1.0,
        "wall_time_sec": wall,
        "ttft_ms_p50": first_chunk * 1000.0,
        "ttft_ms_p99": first_chunk * 1000.0,
        "tpot_ms_p50": _percentile(intervals, 0.50) * 1000.0 if intervals else -1.0,
        "tpot_ms_p99": _percentile(intervals, 0.99) * 1000.0 if intervals else -1.0,
        "output_throughput": frames_per_sec,
        "raw": {
            "unit": "frames/sec",
            "trace_wall_time_sec": wall,
            "total_frames": total_frames,
            "num_chunks": len(session.chunk_frames),
            "native_fps": frames_per_sec,
            "steady_state_fps": steady_frames / steady_sec if steady_sec > 0 else -1.0,
            "first_chunk_latency_sec": first_chunk,
            "chunk_interval_sec_p50": _percentile(intervals, 0.50) if intervals else -1.0,
            "chunk_interval_sec_p95": _percentile(intervals, 0.95) if intervals else -1.0,
            "chunk_interval_sec_max": max(intervals) if intervals else -1.0,
            "server_chunk_total_ms_p50": _percentile(server_total, 0.50),
            "server_chunk_total_ms_p95": _percentile(server_total, 0.95),
            "server_scheduler_forward_ms_p50": _percentile(server_forward, 0.50),
            "server_scheduler_forward_ms_p95": _percentile(server_forward, 0.95),
            "event_to_frame_latency_sec": event_latency,
            "warmup_chunks": len(warmup.chunk_frames),
            "warmup_wall_time_sec": warmup.trace_wall_time_sec,
        },
    }


def evaluate(
    endpoint: str, reference_path: Path, output_dir: Path, config_path: Path
) -> dict[str, object]:
    """Run the warmup session and full fixed-trace session, returning {gate, performance}."""
    config = _mapping(json.loads(config_path.read_text()), "verifier config")
    benchmark = load_benchmark_config(config)
    reference = load_reference(reference_path)
    expected = protocol_fingerprint(
        benchmark["init"], benchmark["events"], benchmark["num_chunks"]
    )
    if reference["protocol_sha256"] != expected:
        raise ValueError(
            "Reference npz protocol fingerprint disagrees with task config: "
            f"{reference['protocol_sha256']} != {expected}"
        )
    url = ws_url(endpoint, benchmark["endpoint_path"])
    first_frame_png = encode_png(reference["first_frame"])
    output_dir.mkdir(parents=True, exist_ok=True)

    warmup_chunks = benchmark["warmup_chunks"]
    warmup_events = [e for e in benchmark["events"]
                     if int(cast(Any, e["after_chunk"])) < warmup_chunks - 1]
    warmup = run_session(
        url,
        build_init_message(benchmark["init"], first_frame_png, warmup_chunks),
        warmup_events,
        warmup_chunks,
        benchmark["timeout_sec"],
    )
    time.sleep(SESSION_GAP_SEC)
    session = run_session(
        url,
        build_init_message(benchmark["init"], first_frame_png, benchmark["num_chunks"]),
        benchmark["events"],
        benchmark["num_chunks"],
        benchmark["timeout_sec"],
    )
    gate = compare_session(reference, session, benchmark["quality"])
    performance = summarize_performance(session, warmup, benchmark["events"])
    (output_dir / "realtime-chunks.json").write_text(
        json.dumps(
            {
                "chunks": gate["chunks"],
                "chunk_stats": session.chunk_stats,
                "chunk_done_offset_sec": [t - session.started_at for t in session.chunk_done_at],
            },
            indent=2,
        )
        + "\n"
    )
    (output_dir / "performance-result.jsonl").write_text(
        "".join(json.dumps(stat) + "\n" for stat in session.chunk_stats)
    )
    (output_dir / "performance.log").write_text(
        json.dumps({"gate": gate, "performance": performance}, indent=2, ensure_ascii=False)
        + "\n"
    )
    return {"gate": gate, "performance": performance}


def main() -> None:
    """Standalone CLI matching clean_benchmark arguments for local self-tests."""
    import sys

    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: realtime_video_eval.py <endpoint> <reference-npz> <output-dir> "
            "<verifier-config.json>"
        )
    summary = evaluate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
