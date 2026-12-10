"""Exercise the trusted real-time video session gate offline against a loopback WebSocket engine.

Only the engine is replaced. The protocol fingerprint, the contract validation, the reference npz
reader and writer, the raw frame transports, the stateful session loop, the per-chunk comparison and
every persisted receipt come from `verify/video/realtime_video_eval.py` itself, and the client half
of the transport is the same `websockets` package the task image installs.

Two packages the task image provides are absent from a CPU test environment, so this module installs
stand-ins for them while its own cases run:

* `msgspec.msgpack` is stood in by `cbor2`, a binary codec over the same value subset the protocol
  uses (maps with string keys, byte strings, integers, floats, strings, lists, null). Both halves of
  the loopback session encode with the stand-in, so the session logic is exercised end to end; the
  msgpack wire format itself stays msgspec's responsibility.
* `PIL.Image` is stood in by a minimal writer for non-interlaced 8-bit RGB PNG, so the init message
  still carries a real PNG that the engine decodes back to the reference first frame.

The engine answers each chunk with content derived from the chunk index, the frame index and the
event that is in effect, so a late event or a mis-echoed event id changes the compared pixels instead
of passing unnoticed. Candidate deviations are a constant bias over every pixel, which makes
`mean_abs_diff` exactly the bias and the mean squared error exactly its square, so both quality
boundaries are decided by the gate rule rather than by floating-point rounding.

Example: python -m pytest tests/test_realtime_video_eval.py -q
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import sys
import threading
import time
import types
import zlib

import pytest

from verify.inference.infer_verifier import _build_rewards
from verify.resources import payload_module

np = pytest.importorskip("numpy", reason="the real-time video evaluator compares frames with it")
# A CPU test environment reaches `websockets` through the harness requirements and `cbor2` through
# the modal extra, so neither is guaranteed; the whole module skips instead of failing to import.
cbor2 = pytest.importorskip("cbor2", reason="the msgpack stand-in of this module encodes with it")
serve = pytest.importorskip(
    "websockets.sync.server", reason="the loopback engine of this module serves with it"
).serve

REPO = Path(__file__).resolve().parents[1]
REAL_CONFIG = REPO / "tasks/infer-lingbotworld2p0-14b/tests/verifier-config.json"

ENDPOINT_PATH = "/v1/realtime_video/generate"
HEIGHT, WIDTH = 3, 4
FRAMES_PER_CHUNK = 3
NUM_CHUNKS = 4
WARMUP_CHUNKS = 2
TIMEOUT_SEC = 10
INIT = {
    "prompt": "a lone tree standing in a calm lake",
    "size": f"{WIDTH}x{HEIGHT}",
    "num_frames": FRAMES_PER_CHUNK,
    "seed": 42,
    "num_inference_steps": 4,
    "enable_upscaling": False,
    "enable_frame_interpolation": False,
}
EVENTS = (
    {"after_chunk": -1, "kind": "camera_actions", "event_id": 7,
     "payload": {"mode": "state", "transitions": [{"actions": ["w"], "client_ts_ms": 0}]}},
    {"after_chunk": 1, "kind": "prompt", "event_id": 9, "payload": "the same lake as snow begins to fall"},
)
# The echoed event id of each reference chunk: event 7 takes effect before chunk 0 and event 9
# arrives at the boundary of chunk 1, so it governs chunks 2 and 3.
REFERENCE_EVENT_IDS = (7, 7, 9, 9)
QUALITY = {"mean_abs_diff_max": 2.0, "psnr_db_min": 30.0}
# The exact peak signal-to-noise ratio of a constant deviation of two levels; `chunk_metrics`
# evaluates the same expression over a mean squared error that is exactly 4.0.
PSNR_AT_BIAS_TWO = 10.0 * math.log10(255.0**2 / 4.0)


# --------------------------------------------------------------------------------------------------
# Stand-ins for the two packages the task image installs
# --------------------------------------------------------------------------------------------------

PNG_CALLS: list[dict[str, object]] = []


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    body = tag + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def encode_png_bytes(array) -> bytes:
    """Write a uint8 [H,W,3] array as a non-interlaced 8-bit RGB PNG with no row filtering."""
    height, width = int(array.shape[0]), int(array.shape[1])
    rows = np.ascontiguousarray(array, dtype=np.uint8).reshape(height, width * 3)
    raw = b"".join(b"\x00" + row.tobytes() for row in rows)
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )


def decode_png_bytes(blob: bytes):
    """Decode the PNG subset written above back into a uint8 [H,W,3] array."""
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG stream")
    offset, compressed, header = 8, b"", None
    while offset < len(blob):
        length = struct.unpack(">I", blob[offset:offset + 4])[0]
        tag = blob[offset + 4:offset + 8]
        body = blob[offset + 8:offset + 8 + length]
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            compressed += body
        offset += 12 + length
    assert header is not None
    width, height, depth, colour, compression, filtering, interlace = header
    if (depth, colour, compression, filtering, interlace) != (8, 2, 0, 0, 0):
        raise ValueError(f"unsupported PNG variant: {header}")
    raw = zlib.decompress(compressed)
    stride = width * 3 + 1
    rows = []
    for index in range(height):
        row = raw[index * stride:(index + 1) * stride]
        if row[0] != 0:
            raise ValueError(f"unsupported row filter {row[0]}")
        rows.append(np.frombuffer(row[1:], dtype=np.uint8).reshape(width, 3))
    return np.stack(rows)


class StandInImage:
    """The slice of the Pillow surface `encode_png` uses."""

    def __init__(self, array, mode) -> None:
        self.array, self.mode = array, mode

    def save(self, buffer, format) -> None:  # noqa: A002 - Pillow names the keyword this way
        PNG_CALLS.append({"mode": self.mode, "array": np.array(self.array), "format": format})
        if format != "PNG":
            raise ValueError(f"the stand-in writes PNG only, got {format}")
        buffer.write(encode_png_bytes(self.array))


def stand_in_modules() -> dict[str, types.ModuleType]:
    """Build the stand-in modules for `msgspec.msgpack` and `PIL.Image`."""
    msgpack = types.ModuleType("msgspec.msgpack")
    msgpack.encode, msgpack.decode = cbor2.dumps, cbor2.loads
    msgspec = types.ModuleType("msgspec")
    msgspec.msgpack = msgpack
    image = types.ModuleType("PIL.Image")
    image.fromarray = lambda array, mode=None: StandInImage(array, mode)
    pil = types.ModuleType("PIL")
    pil.Image = image
    return {"msgspec": msgspec, "msgspec.msgpack": msgpack, "PIL": pil, "PIL.Image": image}


@contextlib.contextmanager
def stand_ins():
    """Install the stand-ins and restore whatever the environment had afterwards.

    Single entries of sys.modules are replaced rather than the whole mapping, so modules the
    evaluator imports lazily inside the block (numpy) survive the restore.
    """
    modules = stand_in_modules()
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield modules
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


with stand_ins():
    driver = payload_module("realtime_video_eval.py")


@pytest.fixture(autouse=True)
def lazy_dependencies():
    """Keep the stand-ins visible to lazy imports while this module's cases run, and only then."""
    PNG_CALLS.clear()
    with stand_ins():
        yield


# --------------------------------------------------------------------------------------------------
# Deterministic engine content
# --------------------------------------------------------------------------------------------------


def engine_frame(chunk_index: int, frame_index: int, event_id: int, *, channels: int = 3,
                 bias: int = 0, height: int = HEIGHT, width: int = WIDTH):
    """Return frame content that differs per chunk, per frame and per event in effect.

    Values stay inside 100..163 so a small constant bias cannot wrap around the uint8 range.
    """
    span = height * width * channels
    seed = 11 * chunk_index + 3 * frame_index + 5 * (event_id + 1)
    values = (np.arange(span, dtype=np.int64) * 7 + seed) % 64 + 100 + bias
    return values.astype(np.uint8).reshape(height, width, channels)


def first_frame():
    """The initial reference image the init message carries as a PNG."""
    values = (np.arange(HEIGHT * WIDTH * 3, dtype=np.int64) * 13) % 251
    return values.astype(np.uint8).reshape(HEIGHT, WIDTH, 3)


def pack_frames(frames, content_type: str, previous: bytes | None = None) -> bytes:
    """Encode frames for one of the three raw transports the evaluator accepts."""
    payloads = [np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in frames]
    if content_type == driver.RAW_RGB_CONTENT_TYPE:
        return b"".join(payloads)
    body = bytearray()
    prior = previous
    for raw in payloads:
        if prior is None:
            body += raw
        else:
            body += (
                np.frombuffer(raw, dtype=np.uint8) ^ np.frombuffer(prior, dtype=np.uint8)
            ).tobytes()
        prior = raw
    compressor = zlib.compressobj(9, zlib.DEFLATED, 31)
    return compressor.compress(bytes(body)) + compressor.flush()


def batch_header(frames, *, chunk_index: int = 0, content_type: str = driver.RAW_RGB_CONTENT_TYPE,
                 height: int = HEIGHT, width: int = WIDTH, channels: int = 3,
                 **extra) -> dict[str, object]:
    """Build the frame batch header fields the evaluator reads."""
    header: dict[str, object] = {
        "type": "frame_batch",
        "chunk_index": chunk_index,
        "content_type": content_type,
        "width": width,
        "height": height,
        "channels": channels,
        "num_frames": len(frames),
        "bytes_per_frame": height * width * channels,
    }
    header.update(extra)
    return header


# --------------------------------------------------------------------------------------------------
# Loopback engine
# --------------------------------------------------------------------------------------------------


@dataclass
class EnginePolicy:
    """Knobs of the loopback engine; the defaults replay a faithful baseline session."""

    events: tuple = EVENTS
    frames_per_chunk: int = FRAMES_PER_CHUNK
    channels: int = 3
    content_type: str = driver.RAW_RGB_CONTENT_TYPE
    delta_reference: str | None = "previous-frame"
    batches_per_chunk: int = 1
    two_part: bool = False
    omit_final_flag: bool = False
    pixel_bias: int = 0
    bias_chunks: tuple[int, ...] | None = None
    frame_count_delta: int = 0
    count_chunks: tuple[int, ...] = ()
    height_delta: int = 0
    shape_chunks: tuple[int, ...] = ()
    event_delay_chunks: int = 0
    echo_shift: int = 0
    stats_mode: str = "per_chunk"
    trailing_probe_sec: float = 0.0
    fault: str | None = None


@dataclass
class SessionLog:
    """What one engine-side session observed."""

    init: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    early_events: list[object] = field(default_factory=list)
    trailing: list[object] = field(default_factory=list)
    echoed: list[int] = field(default_factory=list)
    chunks_sent: int = 0
    error: str | None = None


class Engine:
    """A stateful real-time video engine that answers over a loopback WebSocket."""

    def __init__(self, policy: EnginePolicy) -> None:
        self.policy = policy
        self.sessions: list[SessionLog] = []
        self.closing = threading.Event()
        self.port = 0

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def url(self, path: str = ENDPOINT_PATH) -> str:
        return f"ws://127.0.0.1:{self.port}{path}"

    def stats(self, chunk_index: int) -> dict[str, object]:
        return {
            "type": "chunk_stats",
            "chunk_index": chunk_index,
            "chunk_total_ms": 10.0 + chunk_index,
            "scheduler_forward_ms": 5.0 + chunk_index,
        }

    def handle(self, connection) -> None:
        session = SessionLog()
        self.sessions.append(session)
        try:
            self._serve(connection, session)
        except Exception as error:  # the client half asserts; the engine only records
            session.error = repr(error)

    def _serve(self, connection, session: SessionLog) -> None:
        policy = self.policy
        session.init = cbor2.loads(connection.recv(timeout=TIMEOUT_SEC))
        max_chunks = int(session.init["max_chunks"])
        boundaries: dict[int, list] = {}
        for event in policy.events:
            after = int(event["after_chunk"])
            if after < max_chunks - 1:
                boundaries.setdefault(after, []).append(event)
        if policy.fault == "error":
            connection.send(cbor2.dumps({"type": "error", "content": "engine refused the session"}))
            return
        if policy.fault == "unknown":
            connection.send(cbor2.dumps({"type": "frame_batch_tail", "chunk_index": 0}))
            return
        if policy.fault == "text":
            connection.send("the engine answered with text")
            return
        if policy.fault == "non_map":
            connection.send(cbor2.dumps([1, 2, 3]))
            return
        if policy.fault == "stall":
            self.closing.wait(timeout=30)
            return
        pending: list[list[int]] = []
        active = -1
        self._drain(connection, session, boundaries, -1, pending, 0)
        previous: bytes | None = None
        for chunk in range(max_chunks):
            for entry in list(pending):
                if entry[0] <= chunk:
                    active = entry[1]
                    pending.remove(entry)
            with contextlib.suppress(TimeoutError):
                session.early_events.append(cbor2.loads(connection.recv(timeout=0)))
            previous = self._send_chunk(connection, session, chunk, active, previous)
            if policy.stats_mode == "per_chunk":
                connection.send(cbor2.dumps(self.stats(chunk)))
            self._drain(connection, session, boundaries, chunk, pending, chunk + 1)
        if policy.stats_mode == "deferred":
            for chunk in range(max_chunks):
                connection.send(cbor2.dumps(self.stats(chunk)))
        if policy.trailing_probe_sec:
            # Record anything the client sends past its last expected boundary, so an event that
            # the session trace should have withheld is observable instead of silently dropped.
            while True:
                try:
                    message = connection.recv(timeout=policy.trailing_probe_sec)
                except Exception:
                    break
                session.trailing.append(cbor2.loads(message))

    def _drain(self, connection, session: SessionLog, boundaries, boundary: int,
               pending: list[list[int]], effective: int) -> None:
        for _ in boundaries.get(boundary, []):
            message = cbor2.loads(connection.recv(timeout=TIMEOUT_SEC))
            session.events.append({"boundary": boundary, "chunks_sent": session.chunks_sent,
                                   "message": message})
            pending.append([effective + self.policy.event_delay_chunks, int(message["event_id"])])

    def _send_chunk(self, connection, session: SessionLog, chunk: int, active: int,
                    previous: bytes | None) -> bytes | None:
        policy = self.policy
        count = policy.frames_per_chunk
        if chunk in policy.count_chunks:
            count += policy.frame_count_delta
        height = HEIGHT + (policy.height_delta if chunk in policy.shape_chunks else 0)
        bias = policy.pixel_bias if policy.bias_chunks is None or chunk in policy.bias_chunks else 0
        frames = [
            engine_frame(chunk, index, active, channels=policy.channels, bias=bias, height=height)
            for index in range(count)
        ]
        session.echoed.append(active + policy.echo_shift if active >= 0 else -1)
        groups = [frames[index::policy.batches_per_chunk] for index in range(policy.batches_per_chunk)]
        groups = [group for group in groups if group]
        chained = policy.delta_reference == "previous-frame"
        for position, group in enumerate(groups):
            payload = pack_frames(group, policy.content_type, previous if chained else None)
            header = batch_header(
                group, chunk_index=chunk, content_type=policy.content_type, height=height,
                channels=policy.channels,
            )
            if policy.delta_reference is not None:
                header["delta_reference"] = policy.delta_reference
            if active >= 0:
                header["event_id"] = active + policy.echo_shift
            final = position == len(groups) - 1
            if not (final and policy.omit_final_flag):
                header["is_final_frame_batch"] = final
            if chained:
                previous = np.ascontiguousarray(group[-1][:, :, :3], dtype=np.uint8).tobytes()
            if policy.two_part:
                header["type"] = "frame_batch_header"
                connection.send(cbor2.dumps(header))
                connection.send(payload)
            else:
                header["payload"] = payload
                connection.send(cbor2.dumps(header))
        session.chunks_sent += 1
        return previous


@contextlib.contextmanager
def engine(policy: EnginePolicy | None = None):
    """Serve one loopback engine for the duration of the block."""
    served = Engine(policy or EnginePolicy())
    server = serve(served.handle, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    served.port = server.socket.getsockname()[1]
    try:
        yield served
    finally:
        served.closing.set()
        server.shutdown()
        thread.join(timeout=TIMEOUT_SEC)


# --------------------------------------------------------------------------------------------------
# Contract and reference helpers
# --------------------------------------------------------------------------------------------------


def benchmark_config(**overrides) -> dict:
    """Build a verifier configuration whose protocol matches the loopback engine."""
    benchmark = {
        "endpoint_path": ENDPOINT_PATH,
        "init": dict(INIT),
        "events": [dict(event) for event in EVENTS],
        "num_chunks": NUM_CHUNKS,
        "warmup_chunks": WARMUP_CHUNKS,
        "timeout_sec": TIMEOUT_SEC,
        "quality": dict(QUALITY),
    }
    benchmark.update(overrides)
    return {"realtime_video_benchmark": benchmark}


def write_config(path: Path, **overrides) -> Path:
    path.write_text(json.dumps(benchmark_config(**overrides), indent=2) + "\n")
    return path


def init_message(num_chunks: int = NUM_CHUNKS) -> dict:
    return driver.build_init_message(dict(INIT), driver.encode_png(first_frame()), num_chunks)


def record_session(served: Engine, num_chunks: int = NUM_CHUNKS, events=EVENTS,
                   timeout_sec: int = TIMEOUT_SEC):
    """Run one session of the evaluator's own client against the loopback engine."""
    return driver.run_session(
        served.url(), init_message(num_chunks), [dict(event) for event in events], num_chunks,
        timeout_sec,
    )


@dataclass
class Baseline:
    """A recorded faithful session and the reference npz derived from it."""

    path: Path
    session: object
    log: SessionLog


@pytest.fixture(scope="module")
def baseline(tmp_path_factory) -> Baseline:
    """Record one faithful session and save it with the evaluator's own reference writer."""
    root = tmp_path_factory.mktemp("realtime-reference")
    with stand_ins(), engine() as served:
        session = record_session(served)
        log = served.sessions[0]
    path = root / "realtime-gate.npz"
    driver.build_reference(path, first_frame(), session, dict(INIT), [dict(e) for e in EVENTS],
                           NUM_CHUNKS)
    return Baseline(path=path, session=session, log=log)


def reference_mapping(chunks, event_ids):
    """Build the in-memory shape of a loaded reference npz from decoded chunks."""
    return {
        "first_frame": first_frame(),
        "frames": np.stack([frame for chunk in chunks for frame in driver.select_key_frames(chunk)]),
        "chunk_frame_counts": np.asarray([len(chunk) for chunk in chunks], dtype=np.int64),
        "chunk_event_ids": np.asarray(event_ids, dtype=np.int64),
        "protocol_sha256": "0" * 64,
    }


def write_reference(path: Path, **overrides) -> Path:
    """Write a reference npz, dropping any array whose override is None."""
    chunks = [[engine_frame(index, frame, -1) for frame in range(FRAMES_PER_CHUNK)]
              for index in range(NUM_CHUNKS)]
    data = dict(reference_mapping(chunks, [-1] * NUM_CHUNKS))
    data["protocol_sha256"] = np.asarray("0" * 64)
    data.update(overrides)
    np.savez(path, **{key: value for key, value in data.items() if value is not None})
    return path


def make_session(chunks, event_ids, *, started: float = 100.0, done=None, stats=None,
                 sent=None, seen=None):
    """Build a SessionResult directly, for the comparison and summary rules."""
    return driver.SessionResult(
        chunk_frames=[list(chunk) for chunk in chunks],
        chunk_stats=list(stats or []),
        chunk_event_ids=list(event_ids),
        started_at=started,
        chunk_done_at=list(done if done is not None else
                           [started + 1.0 * (index + 1) for index in range(len(chunks))]),
        event_sent_at=dict(sent or {}),
        event_first_frame_at=dict(seen or {}),
    )


def biased(chunks, bias: int):
    """Return the same chunks with a constant deviation added to every pixel."""
    return [[(frame.astype(np.int64) + bias).astype(np.uint8) for frame in chunk]
            for chunk in chunks]


class TimeSpy:
    """Stand in for the evaluator's `time` module so the session gap does not slow the suite."""

    def __init__(self) -> None:
        self.slept: list[float] = []

    def perf_counter(self) -> float:
        return time.perf_counter()

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


# --------------------------------------------------------------------------------------------------
# Protocol fingerprint and contract validation
# --------------------------------------------------------------------------------------------------


def test_fingerprint_is_canonical_and_order_independent():
    first = driver.protocol_fingerprint({"b": 1, "a": 2}, EVENTS, NUM_CHUNKS)
    second = driver.protocol_fingerprint({"a": 2, "b": 1}, list(EVENTS), NUM_CHUNKS)
    assert first == second
    assert len(first) == 64 and int(first, 16) >= 0


@pytest.mark.parametrize("init,events,num_chunks", [
    ({"a": 3}, EVENTS, NUM_CHUNKS),
    (INIT, EVENTS[:1], NUM_CHUNKS),
    (INIT, EVENTS, NUM_CHUNKS + 1),
    (INIT, tuple(reversed(EVENTS)), NUM_CHUNKS),
])
def test_fingerprint_binds_every_part_of_the_protocol(init, events, num_chunks):
    assert (
        driver.protocol_fingerprint(init, events, num_chunks)
        != driver.protocol_fingerprint(INIT, EVENTS, NUM_CHUNKS)
    )


def test_benchmark_config_is_loaded_with_coerced_types():
    loaded = driver.load_benchmark_config(benchmark_config(num_chunks="4", warmup_chunks=2.0,
                                                           timeout_sec=10))
    assert loaded["endpoint_path"] == ENDPOINT_PATH
    assert loaded["num_chunks"] == 4 and loaded["warmup_chunks"] == 2
    assert loaded["timeout_sec"] == TIMEOUT_SEC
    assert loaded["init"] == INIT and loaded["init"] is not INIT
    assert [event["event_id"] for event in loaded["events"]] == [7, 9]
    assert loaded["quality"] == {"mean_abs_diff_max": 2.0, "psnr_db_min": 30.0}
    assert all(isinstance(value, float) for value in loaded["quality"].values())


@pytest.mark.parametrize("key", driver.RESERVED_INIT_KEYS)
def test_init_cannot_set_a_key_the_evaluator_enforces(key):
    init = {**INIT, key: "whatever"}
    with pytest.raises(ValueError, match=f"cannot set reserved key {key}"):
        driver.load_benchmark_config(benchmark_config(init=init))


@pytest.mark.parametrize("key", driver.POSTPROCESS_KEYS)
@pytest.mark.parametrize("value", [True, None, 0, "false"])
def test_postprocessing_must_be_explicitly_disabled(key, value):
    init = {**INIT}
    if value is None:
        init.pop(key)
    else:
        init[key] = value
    with pytest.raises(ValueError, match=f"init.{key} must be explicitly false"):
        driver.load_benchmark_config(benchmark_config(init=init))


@pytest.mark.parametrize("key", ["prompt", "size", "num_frames"])
def test_init_requires_the_generation_parameters(key):
    init = {key2: value for key2, value in INIT.items() if key2 != key}
    with pytest.raises(ValueError, match="requires prompt, size, and num_frames"):
        driver.load_benchmark_config(benchmark_config(init=init))


@pytest.mark.parametrize("overrides,name", [
    ({"init": [1, 2]}, "init"),
    ({"quality": 7.0}, "quality"),
    ({"events": ["not-a-map"]}, r"events\[\]"),
])
def test_non_object_contract_blocks_are_rejected(overrides, name):
    with pytest.raises(TypeError, match=name):
        driver.load_benchmark_config(benchmark_config(**overrides))


def test_a_non_object_benchmark_block_is_rejected():
    with pytest.raises(TypeError, match="realtime_video_benchmark must be a JSON object"):
        driver.load_benchmark_config({"realtime_video_benchmark": [1]})


@pytest.mark.parametrize("key", ["num_chunks", "warmup_chunks", "timeout_sec"])
@pytest.mark.parametrize("value", [0, -1])
def test_session_sizes_must_be_positive(key, value):
    with pytest.raises(ValueError, match="must be positive"):
        driver.load_benchmark_config(benchmark_config(**{key: value}))


@pytest.mark.parametrize("key", ["after_chunk", "kind", "payload", "event_id"])
def test_an_event_must_carry_every_field(key):
    event = {key2: value for key2, value in EVENTS[1].items() if key2 != key}
    with pytest.raises(ValueError, match=f"missing {key}"):
        driver.load_benchmark_config(benchmark_config(events=[event]))


@pytest.mark.parametrize("after_chunk", [-2, NUM_CHUNKS - 1, NUM_CHUNKS, 99])
def test_an_event_boundary_outside_the_session_is_rejected(after_chunk):
    event = {**EVENTS[1], "after_chunk": after_chunk}
    with pytest.raises(ValueError, match=r"out of range \[-1, num_chunks-2\]"):
        driver.load_benchmark_config(benchmark_config(events=[event]))


@pytest.mark.parametrize("after_chunk", [-1, 0, NUM_CHUNKS - 2])
def test_the_accepted_event_boundaries_include_both_ends(after_chunk):
    loaded = driver.load_benchmark_config(
        benchmark_config(events=[{**EVENTS[1], "after_chunk": after_chunk}])
    )
    assert loaded["events"][0]["after_chunk"] == after_chunk


def test_event_ids_must_be_non_negative():
    event = {**EVENTS[1], "event_id": -1}
    with pytest.raises(ValueError, match="must be non-negative and unique"):
        driver.load_benchmark_config(benchmark_config(events=[event]))


def test_event_ids_must_be_unique():
    events = [dict(EVENTS[0]), {**EVENTS[1], "event_id": EVENTS[0]["event_id"]}]
    with pytest.raises(ValueError, match="must be non-negative and unique"):
        driver.load_benchmark_config(benchmark_config(events=events))


@pytest.mark.parametrize("key", ["mean_abs_diff_max", "psnr_db_min"])
def test_quality_thresholds_are_required(key):
    quality = {key2: value for key2, value in QUALITY.items() if key2 != key}
    with pytest.raises(KeyError):
        driver.load_benchmark_config(benchmark_config(quality=quality))


# --------------------------------------------------------------------------------------------------
# Key frames and the reference npz
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("count,expected", [
    (1, (0, 0, 0)), (2, (0, 1, 1)), (3, (0, 1, 2)), (4, (0, 2, 3)), (9, (0, 4, 8)),
])
def test_key_frames_are_the_first_middle_and_last(count, expected):
    frames = list(range(count))
    assert driver.select_key_frames(frames) == [frames[index] for index in expected]


def test_an_empty_chunk_has_no_key_frames():
    with pytest.raises(ValueError, match="Empty frame chunk"):
        driver.select_key_frames([])


def test_a_recorded_session_round_trips_through_the_reference_writer(baseline):
    reference = driver.load_reference(baseline.path)
    assert reference["protocol_sha256"] == driver.protocol_fingerprint(INIT, EVENTS, NUM_CHUNKS)
    assert [int(count) for count in reference["chunk_frame_counts"]] == [FRAMES_PER_CHUNK] * NUM_CHUNKS
    assert [int(event) for event in reference["chunk_event_ids"]] == list(REFERENCE_EVENT_IDS)
    assert reference["frames"].shape == (NUM_CHUNKS * driver.KEY_FRAMES_PER_CHUNK, HEIGHT, WIDTH, 3)
    np.testing.assert_array_equal(reference["first_frame"], first_frame())
    expected = np.stack([frame for chunk in baseline.session.chunk_frames
                         for frame in driver.select_key_frames(chunk)])
    np.testing.assert_array_equal(reference["frames"], expected)


def test_the_reference_writer_refuses_a_short_session(tmp_path, baseline):
    with pytest.raises(ValueError, match="Session produced 4 chunks, expected 5"):
        driver.build_reference(tmp_path / "short.npz", first_frame(), baseline.session, INIT,
                               EVENTS, NUM_CHUNKS + 1)


def test_a_missing_reference_is_reported_with_its_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="Reference session data not found"):
        driver.load_reference(tmp_path / "absent.npz")


@pytest.mark.parametrize("key", ["first_frame", "frames", "chunk_frame_counts", "chunk_event_ids",
                                 "protocol_sha256"])
def test_every_reference_array_is_required(tmp_path, key):
    path = write_reference(tmp_path / "reference.npz", **{key: None})
    with pytest.raises(ValueError, match=f"missing required array {key}"):
        driver.load_reference(path)


@pytest.mark.parametrize("frames", [
    np.zeros((3, 4, 3), dtype=np.uint8),
    np.zeros((12, HEIGHT, WIDTH, 3), dtype=np.float32),
    np.zeros((12, HEIGHT, WIDTH, 4), dtype=np.uint8),
])
def test_reference_frames_must_be_a_uint8_rgb_stack(tmp_path, frames):
    path = write_reference(tmp_path / "reference.npz", frames=frames)
    with pytest.raises(ValueError, match=r"frames must be uint8 \[T,H,W,3\]"):
        driver.load_reference(path)


@pytest.mark.parametrize("first", [
    np.zeros((HEIGHT, WIDTH), dtype=np.uint8),
    np.zeros((HEIGHT, WIDTH, 3), dtype=np.int16),
    np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8),
])
def test_the_reference_first_frame_must_be_a_uint8_rgb_image(tmp_path, first):
    path = write_reference(tmp_path / "reference.npz", first_frame=first)
    with pytest.raises(ValueError, match=r"first_frame must be uint8 \[H,W,3\]"):
        driver.load_reference(path)


@pytest.mark.parametrize("counts", [
    np.asarray([FRAMES_PER_CHUNK] * (NUM_CHUNKS - 1), dtype=np.int64),
    np.asarray([[FRAMES_PER_CHUNK] * NUM_CHUNKS], dtype=np.int64),
])
def test_the_reference_must_hold_three_key_frames_per_chunk(tmp_path, counts):
    path = write_reference(tmp_path / "reference.npz", chunk_frame_counts=counts)
    with pytest.raises(ValueError, match="exactly 3 key frames per chunk"):
        driver.load_reference(path)


def test_the_reference_event_ids_must_match_the_chunk_count(tmp_path):
    path = write_reference(tmp_path / "reference.npz",
                           chunk_event_ids=np.asarray([-1] * (NUM_CHUNKS - 1), dtype=np.int64))
    with pytest.raises(ValueError, match="chunk_event_ids must match"):
        driver.load_reference(path)


def test_a_pickled_reference_payload_is_refused(tmp_path):
    path = tmp_path / "pickled.npz"
    write_reference(path, chunk_event_ids=np.asarray([{"event": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        driver.load_reference(path)


# --------------------------------------------------------------------------------------------------
# PNG encoding and message building
# --------------------------------------------------------------------------------------------------


def test_the_reference_image_is_encoded_as_a_lossless_rgb_png():
    blob = driver.encode_png(first_frame())
    assert blob[:8] == b"\x89PNG\r\n\x1a\n"
    assert PNG_CALLS[-1]["mode"] == "RGB" and PNG_CALLS[-1]["format"] == "PNG"
    np.testing.assert_array_equal(PNG_CALLS[-1]["array"], first_frame())
    np.testing.assert_array_equal(decode_png_bytes(blob), first_frame())


def test_the_init_message_enforces_the_raw_transport_and_the_chunk_limit():
    message = driver.build_init_message(INIT, b"png-bytes", 16)
    assert message["type"] == "init" and message["first_frame"] == b"png-bytes"
    assert message["max_chunks"] == 16 and message["realtime_output_format"] == "raw"
    assert all(message[key] == value for key, value in INIT.items())
    assert message is not INIT


def test_the_init_message_overrides_a_colliding_init_key():
    message = driver.build_init_message({**INIT, "max_chunks": 3}, b"", 16.0)
    assert message["max_chunks"] == 16 and isinstance(message["max_chunks"], int)


def test_the_event_message_drops_the_client_side_boundary():
    message = driver.build_event_message({**EVENTS[1], "event_id": "9"})
    assert message == {"type": "event", "kind": "prompt", "payload": EVENTS[1]["payload"],
                       "event_id": 9}
    assert "after_chunk" not in message


@pytest.mark.parametrize("endpoint,expected", [
    ("http://127.0.0.1:8000", f"ws://127.0.0.1:8000{ENDPOINT_PATH}"),
    ("http://127.0.0.1:8000/", f"ws://127.0.0.1:8000{ENDPOINT_PATH}"),
    ("https://host.example:443///", f"wss://host.example:443{ENDPOINT_PATH}"),
])
def test_the_websocket_url_keeps_the_host_and_port(endpoint, expected):
    assert driver.ws_url(endpoint, ENDPOINT_PATH) == expected


def test_a_relative_endpoint_path_is_rejected():
    with pytest.raises(ValueError, match="endpoint_path must start with /"):
        driver.ws_url("http://127.0.0.1:8000", "v1/realtime_video/generate")


@pytest.mark.parametrize("endpoint", ["ws://127.0.0.1:8000", "127.0.0.1:8000", ""])
def test_a_non_http_endpoint_is_rejected(endpoint):
    with pytest.raises(ValueError, match="Unsupported endpoint"):
        driver.ws_url(endpoint, ENDPOINT_PATH)


# --------------------------------------------------------------------------------------------------
# Raw frame transports
# --------------------------------------------------------------------------------------------------


def test_a_plain_raw_batch_decodes_into_contiguous_frames():
    frames = [engine_frame(0, index, -1) for index in range(3)]
    payload = pack_frames(frames, driver.RAW_RGB_CONTENT_TYPE)
    decoded = driver.decode_frame_batch(batch_header(frames), payload, None)
    assert len(decoded) == 3
    for expected, actual in zip(frames, decoded):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.uint8 and actual.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("content_type", ["image/png", "application/json", None])
def test_only_the_raw_transports_are_accepted(content_type):
    frames = [engine_frame(0, 0, -1)]
    header = batch_header(frames, content_type=content_type)
    with pytest.raises(ValueError, match="requires raw frame transport"):
        driver.decode_frame_batch(header, pack_frames(frames, driver.RAW_RGB_CONTENT_TYPE), None)


@pytest.mark.parametrize("delta", [-1, 1])
def test_a_raw_payload_of_the_wrong_size_is_rejected(delta):
    frames = [engine_frame(0, index, -1) for index in range(2)]
    payload = pack_frames(frames, driver.RAW_RGB_CONTENT_TYPE)
    payload = payload[:len(payload) + delta] if delta < 0 else payload + b"\x00"
    with pytest.raises(ValueError, match="Raw frame payload size mismatch"):
        driver.decode_frame_batch(batch_header(frames), payload, None)


def test_a_delta_gzip_batch_is_restored_against_the_previous_frame():
    previous = engine_frame(0, 2, -1)
    frames = [engine_frame(1, index, 7) for index in range(3)]
    payload = pack_frames(frames, driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE, previous.tobytes())
    decoded = driver.decode_frame_batch(
        batch_header(frames, content_type=driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE,
                     delta_reference="previous-frame"),
        payload, previous.tobytes(),
    )
    for expected, actual in zip(frames, decoded):
        np.testing.assert_array_equal(actual, expected)


def test_a_delta_gzip_batch_without_a_reference_frame_stands_alone():
    frames = [engine_frame(0, index, -1) for index in range(2)]
    payload = pack_frames(frames, driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE, None)
    decoded = driver.decode_frame_batch(
        batch_header(frames, content_type=driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE,
                     delta_reference="previous-frame"),
        payload, None,
    )
    for expected, actual in zip(frames, decoded):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("delta_reference", ["none", "keyframe", None])
def test_another_delta_reference_ignores_the_previous_frame(delta_reference):
    frames = [engine_frame(0, index, -1) for index in range(2)]
    payload = pack_frames(frames, driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE, None)
    header = batch_header(frames, content_type=driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE)
    if delta_reference is not None:
        header["delta_reference"] = delta_reference
    decoded = driver.decode_frame_batch(header, payload, engine_frame(3, 0, 9).tobytes())
    for expected, actual in zip(frames, decoded):
        np.testing.assert_array_equal(actual, expected)


def test_an_rgba_batch_drops_the_alpha_channel():
    frames = [engine_frame(0, index, -1, channels=4) for index in range(2)]
    payload = pack_frames(frames, driver.RAW_RGBA_DELTA_GZIP_CONTENT_TYPE, None)
    decoded = driver.decode_frame_batch(
        batch_header(frames, content_type=driver.RAW_RGBA_DELTA_GZIP_CONTENT_TYPE, channels=4),
        payload, None,
    )
    assert [frame.shape for frame in decoded] == [(HEIGHT, WIDTH, 3)] * 2
    for expected, actual in zip(frames, decoded):
        np.testing.assert_array_equal(actual, expected[:, :, :3])


def test_a_delta_payload_of_the_wrong_length_is_rejected():
    frames = [engine_frame(0, index, -1) for index in range(2)]
    payload = pack_frames(frames[:1], driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE, None)
    with pytest.raises(ValueError, match="delta gzip payload size mismatch"):
        driver.decode_frame_batch(
            batch_header(frames, content_type=driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE),
            payload, None,
        )


def test_a_delta_payload_that_is_not_gzip_framed_is_rejected():
    frames = [engine_frame(0, 0, -1)]
    with pytest.raises(zlib.error):
        driver.decode_frame_batch(
            batch_header(frames, content_type=driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE),
            zlib.compress(frames[0].tobytes()), None,
        )


def test_a_frame_geometry_that_disagrees_with_the_frame_size_is_rejected():
    frames = [engine_frame(0, index, -1) for index in range(2)]
    header = batch_header(frames, height=HEIGHT * 2)
    header["bytes_per_frame"] = HEIGHT * WIDTH * 3
    with pytest.raises(ValueError, match="cannot reshape array of size 36"):
        driver.decode_frame_batch(header, pack_frames(frames, driver.RAW_RGB_CONTENT_TYPE), None)


def test_rgba_delta_chaining_against_a_decoded_frame_is_unsupported():
    """Four-channel deltas cannot reference the carried previous frame, which has lost its alpha.

    `run_session` carries `frames[-1].tobytes()` after `decode_frame_batch` drops alpha, so an
    engine that both sends RGBA and asks for `previous-frame` chaining meets a three-channel
    reference. The gate therefore stops instead of comparing misaligned pixels. The task engines
    send RGB deltas or restate the reference, so this stays a boundary rather than a transport.
    """
    frames = [engine_frame(0, index, -1, channels=4) for index in range(2)]
    carried = engine_frame(0, 0, -1).tobytes()
    payload = pack_frames(frames, driver.RAW_RGBA_DELTA_GZIP_CONTENT_TYPE, None)
    header = batch_header(frames, content_type=driver.RAW_RGBA_DELTA_GZIP_CONTENT_TYPE, channels=4,
                          delta_reference="previous-frame")
    with pytest.raises(ValueError, match="could not be broadcast together"):
        driver.decode_frame_batch(header, payload, carried)


def test_the_delta_restorer_rejects_a_truncated_stream():
    frame = engine_frame(0, 0, -1)
    with pytest.raises(ValueError, match="expected 36, got 18"):
        driver.restore_delta_gzip(
            pack_frames([frame[:, :2, :]], driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE, None),
            bytes_per_frame=frame.size, num_frames=1, reference_frame=None,
        )


# --------------------------------------------------------------------------------------------------
# The stateful session loop
# --------------------------------------------------------------------------------------------------


def test_a_faithful_session_collects_every_chunk_its_stats_and_its_event_ids():
    with engine() as served:
        session = record_session(served)
        log = served.sessions[0]
    assert log.error is None
    assert len(session.chunk_frames) == NUM_CHUNKS
    assert [len(chunk) for chunk in session.chunk_frames] == [FRAMES_PER_CHUNK] * NUM_CHUNKS
    assert session.total_frames == NUM_CHUNKS * FRAMES_PER_CHUNK
    assert session.chunk_event_ids == list(REFERENCE_EVENT_IDS) == log.echoed
    assert [int(stat["chunk_index"]) for stat in session.chunk_stats] == list(range(NUM_CHUNKS))
    assert session.started_at < session.chunk_done_at[0]
    assert session.chunk_done_at == sorted(session.chunk_done_at)
    assert session.trace_wall_time_sec > 0
    for chunk in range(NUM_CHUNKS):
        for index in range(FRAMES_PER_CHUNK):
            np.testing.assert_array_equal(
                session.chunk_frames[chunk][index],
                engine_frame(chunk, index, REFERENCE_EVENT_IDS[chunk]),
            )


def test_the_init_message_reaches_the_engine_with_the_reference_image():
    with engine() as served:
        record_session(served)
        log = served.sessions[0]
    assert log.init["type"] == "init" and log.init["realtime_output_format"] == "raw"
    assert log.init["max_chunks"] == NUM_CHUNKS
    assert all(log.init[key] == value for key, value in INIT.items())
    np.testing.assert_array_equal(decode_png_bytes(log.init["first_frame"]), first_frame())


def test_every_event_is_sent_at_its_recorded_boundary():
    with engine() as served:
        session = record_session(served)
        log = served.sessions[0]
    assert log.early_events == []
    assert [entry["boundary"] for entry in log.events] == [-1, 1]
    assert [entry["chunks_sent"] for entry in log.events] == [0, 2]
    assert [entry["message"] for entry in log.events] == [
        driver.build_event_message(event) for event in EVENTS
    ]
    assert sorted(session.event_sent_at) == [7, 9]
    assert sorted(session.event_first_frame_at) == [7, 9]
    for event_id in (7, 9):
        assert session.event_sent_at[event_id] < session.event_first_frame_at[event_id]


def test_the_first_frame_timestamp_of_an_event_is_its_earliest_batch():
    with engine(EnginePolicy(batches_per_chunk=3)) as served:
        session = record_session(served)
    first_batch_of_chunk_two = session.event_first_frame_at[9]
    assert first_batch_of_chunk_two < session.chunk_done_at[2]
    assert session.event_first_frame_at[7] < session.chunk_done_at[0]


@pytest.mark.parametrize("policy", [
    EnginePolicy(two_part=True),
    EnginePolicy(content_type=driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE),
    EnginePolicy(content_type=driver.RAW_RGB_DELTA_GZIP_CONTENT_TYPE, batches_per_chunk=3),
    EnginePolicy(content_type=driver.RAW_RGBA_DELTA_GZIP_CONTENT_TYPE, channels=4,
                 delta_reference="keyframe"),
    EnginePolicy(batches_per_chunk=2),
    EnginePolicy(omit_final_flag=True),
    EnginePolicy(stats_mode="deferred"),
], ids=["two-part", "delta-gzip", "delta-gzip-batched", "rgba-delta", "two-batches",
        "implicit-final-flag", "deferred-stats"])
def test_the_session_loop_accepts_every_supported_transport(policy):
    with engine(policy) as served:
        session = record_session(served)
        log = served.sessions[0]
    assert log.error is None
    assert len(session.chunk_frames) == NUM_CHUNKS and len(session.chunk_stats) == NUM_CHUNKS
    assert [len(chunk) for chunk in session.chunk_frames] == [FRAMES_PER_CHUNK] * NUM_CHUNKS
    assert session.chunk_event_ids == list(REFERENCE_EVENT_IDS)
    expected = engine_frame(2, 0, 9, channels=policy.channels)[:, :, :3]
    np.testing.assert_array_equal(session.chunk_frames[2][0], expected)


def test_a_server_side_error_message_stops_the_session():
    with engine(EnginePolicy(fault="error")) as served:
        with pytest.raises(RuntimeError, match="Real-time server error: engine refused"):
            record_session(served)


def test_an_unknown_message_type_stops_the_session():
    with engine(EnginePolicy(fault="unknown")) as served:
        with pytest.raises(RuntimeError, match="Unknown real-time server message type"):
            record_session(served)


def test_a_text_message_stops_the_session():
    with engine(EnginePolicy(fault="text")) as served:
        with pytest.raises(TypeError, match="sent non-binary message"):
            record_session(served)


def test_a_message_that_is_not_a_map_stops_the_session():
    with engine(EnginePolicy(fault="non_map")) as served:
        with pytest.raises(TypeError, match="message is not a map"):
            record_session(served)


def test_a_silent_engine_times_out():
    with engine(EnginePolicy(fault="stall")) as served:
        with pytest.raises(TimeoutError):
            record_session(served, timeout_sec=1)


def test_a_non_binary_frame_payload_is_rejected():
    frames = [engine_frame(0, 0, -1)]
    header = batch_header(frames)
    header["payload"] = "not-bytes"

    def handle(connection):
        connection.recv(timeout=TIMEOUT_SEC)
        connection.send(cbor2.dumps(header))

    with raw_engine(handle) as url:
        with pytest.raises(TypeError, match="payload must be binary"):
            driver.run_session(url, init_message(1), [], 1, TIMEOUT_SEC)


def test_an_out_of_order_chunk_index_stops_the_session():
    frames = [engine_frame(0, 0, -1)]

    def handle(connection):
        connection.recv(timeout=TIMEOUT_SEC)
        for chunk_index in (0, 5):
            header = batch_header(frames, chunk_index=chunk_index, is_final_frame_batch=False)
            header["payload"] = pack_frames(frames, driver.RAW_RGB_CONTENT_TYPE)
            connection.send(cbor2.dumps(header))

    with raw_engine(handle) as url:
        with pytest.raises(RuntimeError, match="Out-of-order chunk: expected 0, got 5"):
            driver.run_session(url, init_message(1), [], 1, TIMEOUT_SEC)


def test_a_non_contiguous_chunk_index_stops_the_session():
    frames = [engine_frame(1, 0, -1)]

    def handle(connection):
        connection.recv(timeout=TIMEOUT_SEC)
        header = batch_header(frames, chunk_index=1, is_final_frame_batch=True)
        header["payload"] = pack_frames(frames, driver.RAW_RGB_CONTENT_TYPE)
        connection.send(cbor2.dumps(header))

    with raw_engine(handle) as url:
        with pytest.raises(RuntimeError, match="Non-contiguous chunk index: expected 0, got 1"):
            driver.run_session(url, init_message(1), [], 1, TIMEOUT_SEC)


@contextlib.contextmanager
def raw_engine(handler):
    """Serve one hand-written WebSocket handler and yield its session URL."""
    server = serve(handler, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"ws://127.0.0.1:{server.socket.getsockname()[1]}{ENDPOINT_PATH}"
    finally:
        server.shutdown()
        thread.join(timeout=TIMEOUT_SEC)


# --------------------------------------------------------------------------------------------------
# Chunk metrics and the reference comparison
# --------------------------------------------------------------------------------------------------


def test_identical_frames_measure_no_deviation():
    frames = np.stack([engine_frame(0, index, -1) for index in range(3)])
    assert driver.chunk_metrics(frames, frames) == {"mean_abs_diff": 0.0, "psnr_db": 100.0}


@pytest.mark.parametrize("bias", [1, 2, 3, 8])
def test_a_constant_deviation_measures_exactly(bias):
    frames = np.stack([engine_frame(0, index, -1) for index in range(3)])
    metrics = driver.chunk_metrics(frames, (frames.astype(np.int64) + bias).astype(np.uint8))
    assert metrics["mean_abs_diff"] == float(bias)
    assert metrics["psnr_db"] == 10.0 * math.log10(255.0**2 / float(bias) ** 2)


def test_the_peak_signal_to_noise_ratio_is_capped():
    frames = np.stack([engine_frame(0, 0, -1)])
    almost = frames.copy()
    almost[0, 0, 0, 0] = (int(frames[0, 0, 0, 0]) + 1) % 256
    assert driver.chunk_metrics(frames, almost)["psnr_db"] < 100.0
    assert driver.chunk_metrics(frames, frames)["psnr_db"] == 100.0


def reference_chunks(event_ids=REFERENCE_EVENT_IDS, count=FRAMES_PER_CHUNK, height=HEIGHT):
    return [[engine_frame(chunk, index, event_ids[chunk], height=height) for index in range(count)]
            for chunk in range(len(event_ids))]


def test_a_faithful_candidate_passes_every_chunk():
    chunks = reference_chunks()
    reference = reference_mapping(chunks, REFERENCE_EVENT_IDS)
    report = driver.compare_session(reference, make_session(chunks, REFERENCE_EVENT_IDS), QUALITY)
    assert report["passed"] is True and report["accuracy"] == 1.0
    assert report["num_chunks"] == NUM_CHUNKS
    assert report["total_frames"] == NUM_CHUNKS * FRAMES_PER_CHUNK
    assert report["expected_total_frames"] == NUM_CHUNKS * FRAMES_PER_CHUNK
    assert report["mean_abs_diff_worst"] == 0.0 and report["psnr_db_worst"] == 100.0
    assert report["thresholds"] == QUALITY and report["thresholds"] is not QUALITY
    assert [chunk["chunk_index"] for chunk in report["chunks"]] == list(range(NUM_CHUNKS))
    assert all("reason" not in chunk for chunk in report["chunks"])
    assert all(chunk["expected_frames"] == FRAMES_PER_CHUNK for chunk in report["chunks"])


@pytest.mark.parametrize("bias,quality,passes", [
    (2, {"mean_abs_diff_max": 2.0, "psnr_db_min": 0.0}, True),
    (3, {"mean_abs_diff_max": 2.0, "psnr_db_min": 0.0}, False),
    (2, {"mean_abs_diff_max": 255.0, "psnr_db_min": PSNR_AT_BIAS_TWO}, True),
    (3, {"mean_abs_diff_max": 255.0, "psnr_db_min": PSNR_AT_BIAS_TWO}, False),
], ids=["mean-at-limit", "mean-above-limit", "psnr-at-limit", "psnr-below-limit"])
def test_each_quality_threshold_decides_the_boundary_exactly(bias, quality, passes):
    chunks = reference_chunks()
    reference = reference_mapping(chunks, REFERENCE_EVENT_IDS)
    session = make_session(biased(chunks, bias), REFERENCE_EVENT_IDS)
    report = driver.compare_session(reference, session, quality)
    assert report["passed"] is passes
    assert report["accuracy"] == (1.0 if passes else 0.0)
    assert report["mean_abs_diff_worst"] == float(bias)
    if not passes:
        assert {chunk["reason"] for chunk in report["chunks"]} == {"pixels"}


def test_a_single_deviating_chunk_only_lowers_the_accuracy():
    chunks = reference_chunks()
    reference = reference_mapping(chunks, REFERENCE_EVENT_IDS)
    candidate = list(chunks)
    candidate[2] = biased([chunks[2]], 3)[0]
    report = driver.compare_session(reference, make_session(candidate, REFERENCE_EVENT_IDS), QUALITY)
    assert report["accuracy"] == 0.75 and report["passed"] is False
    assert [chunk["passed"] for chunk in report["chunks"]] == [True, True, False, True]
    assert report["chunks"][2]["reason"] == "pixels"
    assert report["mean_abs_diff_worst"] == 3.0


def test_a_mis_echoed_event_id_fails_the_chunk_even_with_faithful_pixels():
    chunks = reference_chunks()
    reference = reference_mapping(chunks, REFERENCE_EVENT_IDS)
    observed = [identifier + 1 for identifier in REFERENCE_EVENT_IDS]
    report = driver.compare_session(reference, make_session(chunks, observed), QUALITY)
    assert report["accuracy"] == 0.0 and report["passed"] is False
    assert {chunk["reason"] for chunk in report["chunks"]} == {"event"}
    assert report["chunks"][0]["event_id"] == 8
    assert report["chunks"][0]["expected_event_id"] == 7
    assert report["mean_abs_diff_worst"] == 0.0


def test_an_event_mismatch_outranks_a_pixel_mismatch():
    chunks = reference_chunks()
    reference = reference_mapping(chunks, REFERENCE_EVENT_IDS)
    session = make_session(biased(chunks, 3), [identifier + 1 for identifier in REFERENCE_EVENT_IDS])
    report = driver.compare_session(reference, session, QUALITY)
    assert {chunk["reason"] for chunk in report["chunks"]} == {"event"}


@pytest.mark.parametrize("count,height", [(FRAMES_PER_CHUNK - 1, HEIGHT),
                                          (FRAMES_PER_CHUNK + 1, HEIGHT),
                                          (FRAMES_PER_CHUNK, HEIGHT + 1)])
def test_a_chunk_of_the_wrong_shape_is_reported_without_metrics(count, height):
    chunks = reference_chunks()
    reference = reference_mapping(chunks, REFERENCE_EVENT_IDS)
    candidate = list(chunks)
    candidate[1] = [engine_frame(1, index, 7, height=height) for index in range(count)]
    report = driver.compare_session(reference, make_session(candidate, REFERENCE_EVENT_IDS), QUALITY)
    assert report["chunks"][1]["reason"] == "shape"
    assert report["chunks"][1]["frames"] == count
    assert "mean_abs_diff" not in report["chunks"][1]
    assert report["accuracy"] == 0.75


def test_a_session_that_stopped_early_reports_the_missing_chunks():
    chunks = reference_chunks()
    reference = reference_mapping(chunks, REFERENCE_EVENT_IDS)
    session = make_session(chunks[:2], REFERENCE_EVENT_IDS[:2])
    report = driver.compare_session(reference, session, QUALITY)
    assert report["accuracy"] == 0.5 and report["passed"] is False
    assert [chunk.get("reason") for chunk in report["chunks"]] == [None, None, "missing", "missing"]
    assert [chunk["frames"] for chunk in report["chunks"]] == [FRAMES_PER_CHUNK, FRAMES_PER_CHUNK, 0, 0]
    assert all("event_id" not in chunk for chunk in report["chunks"][2:])
    assert report["total_frames"] == 2 * FRAMES_PER_CHUNK
    assert report["expected_total_frames"] == NUM_CHUNKS * FRAMES_PER_CHUNK


def test_a_session_with_extra_chunks_cannot_pass():
    chunks = reference_chunks()
    reference = reference_mapping(chunks[:2], REFERENCE_EVENT_IDS[:2])
    report = driver.compare_session(reference, make_session(chunks, REFERENCE_EVENT_IDS), QUALITY)
    assert report["accuracy"] == 1.0 and report["passed"] is False
    assert report["num_chunks"] == 2


def test_a_reference_without_chunks_cannot_be_compared():
    """A chunkless reference has no accuracy to report; the contract forbids one from being built."""
    reference = {"chunk_frame_counts": np.asarray([], dtype=np.int64),
                 "chunk_event_ids": np.asarray([], dtype=np.int64),
                 "frames": np.zeros((0, HEIGHT, WIDTH, 3), dtype=np.uint8)}
    with pytest.raises(ZeroDivisionError):
        driver.compare_session(reference, make_session([], []), QUALITY)


# --------------------------------------------------------------------------------------------------
# Performance summary
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("values,fraction,expected", [
    ([5.0], 0.5, 5.0),
    ([5.0], 0.99, 5.0),
    ([2.0, 1.0], 0.5, 1.0),
    ([2.0, 1.0], 0.95, 2.0),
    ([1.0, 2.0, 3.0, 4.0], 0.5, 3.0),
    ([1.0, 2.0, 3.0, 4.0], 0.25, 2.0),
    ([1.0, 2.0, 3.0, 4.0], 0.99, 4.0),
])
def test_the_percentile_uses_the_nearest_rank(values, fraction, expected):
    assert driver._percentile(values, fraction) == expected


def performance_session():
    chunks = [[engine_frame(0, index, -1) for index in range(count)] for count in (2, 3, 4)]
    stats = [{"chunk_total_ms": 10.0 + index, "scheduler_forward_ms": 5.0 + index}
             for index in range(3)]
    return make_session(chunks, [-1, 7, 9], started=100.0, done=[101.0, 102.0, 104.0], stats=stats,
                        sent={7: 100.5}, seen={7: 101.5})


def test_the_performance_summary_reports_native_frames_over_the_trace():
    session = performance_session()
    warmup = make_session([[engine_frame(0, 0, -1)]] * 2, [-1, -1], started=50.0,
                          done=[50.5, 51.5])
    summary = driver.summarize_performance(session, warmup, EVENTS)
    assert summary["num_prompts"] == 1 and summary["max_concurrency"] == 1
    assert summary["completed"] == 1 and summary["request_success_rate"] == 1.0
    assert summary["wall_time_sec"] == 4.0
    assert summary["output_throughput"] == 9 / 4.0
    assert summary["ttft_ms_p50"] == summary["ttft_ms_p99"] == 1000.0
    assert summary["tpot_ms_p50"] == 1000.0 and summary["tpot_ms_p99"] == 2000.0
    raw = summary["raw"]
    assert raw["unit"] == "frames/sec"
    assert raw["trace_wall_time_sec"] == 4.0 and raw["total_frames"] == 9
    assert raw["num_chunks"] == 3 and raw["native_fps"] == 9 / 4.0
    assert raw["steady_state_fps"] == 7 / 3.0
    assert raw["first_chunk_latency_sec"] == 1.0
    assert raw["chunk_interval_sec_p50"] == 1.0
    assert raw["chunk_interval_sec_p95"] == 2.0
    assert raw["chunk_interval_sec_max"] == 2.0
    assert raw["server_chunk_total_ms_p50"] == 11.0
    assert raw["server_chunk_total_ms_p95"] == 12.0
    assert raw["server_scheduler_forward_ms_p50"] == 6.0
    assert raw["server_scheduler_forward_ms_p95"] == 7.0
    assert raw["warmup_chunks"] == 2 and raw["warmup_wall_time_sec"] == 1.5


def test_an_event_that_never_reached_a_frame_reports_no_latency():
    summary = driver.summarize_performance(performance_session(), performance_session(), EVENTS)
    assert summary["raw"]["event_to_frame_latency_sec"] == {"7": 1.0, "9": None}


def test_a_single_chunk_session_reports_the_sentinel_intervals():
    session = make_session([[engine_frame(0, 0, -1)] * 4], [-1], started=10.0, done=[12.0],
                           stats=[{"chunk_total_ms": 8.0, "scheduler_forward_ms": 4.0}])
    summary = driver.summarize_performance(session, session, ())
    assert summary["tpot_ms_p50"] == -1.0 and summary["tpot_ms_p99"] == -1.0
    assert summary["raw"]["chunk_interval_sec_p50"] == -1.0
    assert summary["raw"]["chunk_interval_sec_p95"] == -1.0
    assert summary["raw"]["chunk_interval_sec_max"] == -1.0
    assert summary["raw"]["steady_state_fps"] == -1.0
    assert summary["output_throughput"] == 2.0
    assert summary["raw"]["event_to_frame_latency_sec"] == {}


# --------------------------------------------------------------------------------------------------
# End to end
# --------------------------------------------------------------------------------------------------


def run_evaluate(served: Engine, baseline: Baseline, tmp_path: Path, monkeypatch, **overrides):
    """Drive `evaluate` against the loopback engine with the inter-session gap recorded only."""
    clock = TimeSpy()
    monkeypatch.setattr(driver, "time", clock)
    tmp_path.mkdir(parents=True, exist_ok=True)
    config = write_config(tmp_path / "verifier-config.json", **overrides)
    summary = driver.evaluate(served.endpoint, baseline.path, tmp_path / "out", config)
    return summary, clock


def test_a_faithful_run_scores_a_passing_gate_and_writes_every_receipt(baseline, tmp_path,
                                                                      monkeypatch):
    with engine() as served:
        summary, clock = run_evaluate(served, baseline, tmp_path, monkeypatch)
        sessions = served.sessions
    assert clock.slept == [driver.SESSION_GAP_SEC] and driver.SESSION_GAP_SEC == 2.0
    gate, performance = summary["gate"], summary["performance"]
    assert gate["passed"] is True and gate["accuracy"] == 1.0
    assert gate["mean_abs_diff_worst"] == 0.0 and gate["psnr_db_worst"] == 100.0
    assert performance["output_throughput"] > 0 and performance["request_success_rate"] == 1.0
    assert performance["raw"]["warmup_chunks"] == WARMUP_CHUNKS

    out = tmp_path / "out"
    chunks = json.loads((out / "realtime-chunks.json").read_text())
    assert chunks["chunks"] == gate["chunks"]
    assert [int(stat["chunk_index"]) for stat in chunks["chunk_stats"]] == list(range(NUM_CHUNKS))
    offsets = chunks["chunk_done_offset_sec"]
    assert len(offsets) == NUM_CHUNKS and offsets == sorted(offsets) and offsets[0] > 0
    lines = (out / "performance-result.jsonl").read_text().splitlines()
    assert len(lines) == NUM_CHUNKS
    assert [json.loads(line)["chunk_total_ms"] for line in lines] == [10.0 + i for i in range(NUM_CHUNKS)]
    logged = json.loads((out / "performance.log").read_text())
    assert logged == {"gate": gate, "performance": performance}

    assert [log.init["max_chunks"] for log in sessions] == [WARMUP_CHUNKS, NUM_CHUNKS]
    assert [[entry["boundary"] for entry in log.events] for log in sessions] == [[-1], [-1, 1]]


def test_the_warmup_session_runs_the_reduced_trace(baseline, tmp_path, monkeypatch):
    with engine() as served:
        summary, _ = run_evaluate(served, baseline, tmp_path, monkeypatch)
        warmup, scored = served.sessions
    assert warmup.chunks_sent == WARMUP_CHUNKS and scored.chunks_sent == NUM_CHUNKS
    assert summary["performance"]["raw"]["warmup_wall_time_sec"] > 0
    assert summary["gate"]["num_chunks"] == NUM_CHUNKS
    assert warmup.echoed == [7, 7] and scored.echoed == list(REFERENCE_EVENT_IDS)


def test_the_warmup_session_withholds_an_event_outside_its_trace(baseline, tmp_path, monkeypatch):
    """The reduced warmup trace keeps only the events that land before its last chunk boundary.

    The engine probes for trailing traffic, so an event injected past the end of the warmup trace
    is recorded rather than swallowed by the closing connection.
    """
    with engine(EnginePolicy(trailing_probe_sec=0.5)) as served:
        run_evaluate(served, baseline, tmp_path, monkeypatch)
        warmup, scored = served.sessions
    assert [entry["message"]["event_id"] for entry in warmup.events] == [7]
    assert [entry["message"]["event_id"] for entry in scored.events] == [7, 9]
    assert warmup.trailing == [] and scored.trailing == []


def test_a_reference_recorded_under_another_protocol_is_refused(baseline, tmp_path, monkeypatch):
    config = write_config(tmp_path / "verifier-config.json",
                          init={**INIT, "prompt": "a different scene"})
    with pytest.raises(ValueError, match="protocol fingerprint disagrees with task config"):
        driver.evaluate("http://127.0.0.1:1", baseline.path, tmp_path / "out", config)
    assert not (tmp_path / "out").exists()


def test_a_deviating_chunk_fails_the_gate_but_still_reports_performance(baseline, tmp_path,
                                                                       monkeypatch):
    with engine(EnginePolicy(pixel_bias=3, bias_chunks=(2,))) as served:
        summary, _ = run_evaluate(served, baseline, tmp_path, monkeypatch)
    gate = summary["gate"]
    assert gate["passed"] is False and gate["accuracy"] == 0.75
    assert gate["chunks"][2]["reason"] == "pixels"
    assert gate["mean_abs_diff_worst"] == 3.0
    assert summary["performance"]["output_throughput"] > 0
    assert json.loads((tmp_path / "out" / "performance.log").read_text())["gate"]["accuracy"] == 0.75


def test_a_late_event_fails_only_the_chunks_it_changes(baseline, tmp_path, monkeypatch):
    with engine(EnginePolicy(event_delay_chunks=1)) as served:
        summary, _ = run_evaluate(served, baseline, tmp_path, monkeypatch)
        scored = served.sessions[1]
    assert scored.echoed == [-1, 7, 7, 9]
    gate = summary["gate"]
    assert gate["accuracy"] == 0.5 and gate["passed"] is False
    assert [chunk.get("reason") for chunk in gate["chunks"]] == ["event", None, "event", None]


def test_a_shifted_event_echo_fails_every_chunk(baseline, tmp_path, monkeypatch):
    with engine(EnginePolicy(echo_shift=1)) as served:
        summary, _ = run_evaluate(served, baseline, tmp_path, monkeypatch)
    gate = summary["gate"]
    assert gate["accuracy"] == 0.0 and gate["mean_abs_diff_worst"] == 0.0
    assert {chunk["reason"] for chunk in gate["chunks"]} == {"event"}


@pytest.mark.parametrize("policy,reason", [
    (EnginePolicy(frame_count_delta=-1, count_chunks=(1,)), "shape"),
    (EnginePolicy(height_delta=1, shape_chunks=(3,)), "shape"),
], ids=["fewer-frames", "other-geometry"])
def test_a_chunk_of_another_geometry_fails_the_gate(baseline, tmp_path, monkeypatch, policy, reason):
    with engine(policy) as served:
        summary, _ = run_evaluate(served, baseline, tmp_path, monkeypatch)
    assert summary["gate"]["accuracy"] == 0.75
    assert [chunk["reason"] for chunk in summary["gate"]["chunks"] if not chunk["passed"]] == [reason]


def test_the_output_directory_is_created_when_absent(baseline, tmp_path, monkeypatch):
    with engine() as served:
        clock = TimeSpy()
        monkeypatch.setattr(driver, "time", clock)
        config = write_config(tmp_path / "verifier-config.json")
        out = tmp_path / "nested" / "out"
        driver.evaluate(served.endpoint, baseline.path, out, config)
    assert sorted(path.name for path in out.iterdir()) == [
        "performance-result.jsonl", "performance.log", "realtime-chunks.json",
    ]


def test_the_reward_follows_the_gate_and_the_baseline_denominator(baseline, tmp_path, monkeypatch):
    with engine() as served:
        passing, _ = run_evaluate(served, baseline, tmp_path, monkeypatch)
    with engine(EnginePolicy(pixel_bias=3, bias_chunks=(2,))) as served:
        failing, _ = run_evaluate(served, baseline, tmp_path / "second", monkeypatch)
    throughput = float(passing["performance"]["output_throughput"])
    rewards = _build_rewards(passing, throughput / 2.0, 1.0, 0.0)
    assert rewards["accuracy_within_tolerance"] == 1
    assert rewards["reward"] == pytest.approx(2.0)
    assert rewards["performance_score"] == pytest.approx(2.0)
    blocked = _build_rewards(failing, throughput / 2.0, 1.0, 0.0)
    assert blocked["accuracy_within_tolerance"] == 0
    assert blocked["reward"] == 0.0 and blocked["performance_score"] > 0
    assert blocked["gate_accuracy"] == 0.75


def test_the_command_line_entry_point_prints_the_summary(baseline, tmp_path, monkeypatch, capsys):
    with engine() as served:
        clock = TimeSpy()
        monkeypatch.setattr(driver, "time", clock)
        config = write_config(tmp_path / "verifier-config.json")
        monkeypatch.setattr(sys, "argv", [
            "realtime_video_eval.py", served.endpoint, str(baseline.path), str(tmp_path / "out"),
            str(config),
        ])
        driver.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["gate"]["passed"] is True
    assert printed["performance"]["output_throughput"] > 0


@pytest.mark.parametrize("count", [0, 3, 5])
def test_the_command_line_entry_point_reports_its_usage(monkeypatch, count):
    monkeypatch.setattr(sys, "argv", ["realtime_video_eval.py"] + ["x"] * count)
    with pytest.raises(SystemExit, match="usage: realtime_video_eval.py"):
        driver.main()


# --------------------------------------------------------------------------------------------------
# The compiled task contract
# --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_contract() -> dict:
    return json.loads(REAL_CONFIG.read_text())


def test_the_compiled_task_contract_loads(real_contract):
    loaded = driver.load_benchmark_config(real_contract)
    assert loaded["endpoint_path"] == ENDPOINT_PATH
    assert loaded["num_chunks"] == 16 and loaded["warmup_chunks"] == 2
    assert loaded["timeout_sec"] == 1800
    assert loaded["quality"] == {"mean_abs_diff_max": 2.0, "psnr_db_min": 35.0}
    assert loaded["init"]["enable_upscaling"] is False
    assert loaded["init"]["enable_frame_interpolation"] is False
    assert not set(loaded["init"]) & set(driver.RESERVED_INIT_KEYS)


def test_the_compiled_task_events_stay_inside_the_session(real_contract):
    loaded = driver.load_benchmark_config(real_contract)
    boundaries = [int(event["after_chunk"]) for event in loaded["events"]]
    identifiers = [int(event["event_id"]) for event in loaded["events"]]
    assert len(loaded["events"]) == 4
    assert boundaries == sorted(boundaries)
    assert all(-1 <= boundary <= loaded["num_chunks"] - 2 for boundary in boundaries)
    assert identifiers == sorted(set(identifiers)) and min(identifiers) >= 0


def test_the_compiled_task_warmup_trace_drops_every_event(real_contract):
    loaded = driver.load_benchmark_config(real_contract)
    warmup = [event for event in loaded["events"]
              if int(event["after_chunk"]) < loaded["warmup_chunks"] - 1]
    assert warmup == []


def test_the_compiled_task_gate_names_the_real_time_reference(real_contract):
    assert real_contract["gate"]["kind"] == "realtime-video-reference"
    assert real_contract["gate"]["data"].endswith(".npz")
    assert real_contract["gate"]["center"] == 1.0 and real_contract["gate"]["tolerance"] == 0.0


def test_the_compiled_task_fingerprint_is_stable(real_contract):
    loaded = driver.load_benchmark_config(real_contract)
    first = driver.protocol_fingerprint(loaded["init"], loaded["events"], loaded["num_chunks"])
    again = driver.load_benchmark_config(json.loads(REAL_CONFIG.read_text()))
    assert first == driver.protocol_fingerprint(again["init"], again["events"],
                                                again["num_chunks"])
    assert first != driver.protocol_fingerprint(loaded["init"], loaded["events"],
                                                loaded["num_chunks"] - 1)
