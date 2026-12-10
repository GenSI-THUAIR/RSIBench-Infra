"""Exercise the media transport, container probe, and audio-video gate of the video evaluator offline.

`tests/test_video_eval.py` covers the video-only protocol of the same payload. This module covers the
rest of `verify/video/video_eval.py`: the `curl` request posted to the service, the `ffprobe` probe and
the media contract derived from it, the `ffmpeg` audio decode, the PyAV container contract of the
video-only mode, and the audio-video `evaluate` path that scores the public MiniMax-H3 task.

Only the parts that need an accelerator or a dependency the offline environment cannot install are
replaced. The service is a loopback `http.server`, `curl` is the real binary, `ffprobe` and `ffmpeg` are
stub executables on `PATH` that answer from a per-test reply directory, and PyAV is a stub module that
exposes only the attributes the evaluator reads. The perceptual metrics stay patched out because
`lpips` and `torch` are not installable here; `tests/test_video_eval.py` keeps the real-PyAV case that
decodes an encoded MP4 end to end.

Every threshold in the synthetic contracts is an exact binary fraction and the synthetic frame rate is a
power of two, so each `<=` and `>=` boundary is decided by the gate rule instead of by float rounding.

Example: python -m pytest tests/test_video_eval_media.py -q
"""
from __future__ import annotations

from dataclasses import dataclass, field
import email
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from schemas.build import load_yaml
from verify.inference.infer_verifier import _build_rewards
from verify.resources import payload_module

driver = payload_module("video_eval.py")

REPO = Path(__file__).resolve().parents[1]
TASK = "infer-minimaxh3-64b"
CURL = shutil.which("curl")
ENDPOINT_PATH = "/v1/videos/sync"
MP4_BYTES = b"synthetic-mp4-bytes"
# Exact binary fractions, so a metric placed on a threshold is compared without rounding slack.
LPIPS_MAX = 0.25
COSINE_MIN = 0.5
RMS_MIN, RMS_MAX = 0.5, 2.0
VIDEO_METRICS = {"frame_count": 8, "psnr_db": 36.0, "lpips": 0.0}
AUDIO_METRICS = {"sample_count_per_channel": 1024, "spectral_cosine": 1.0, "rms_ratio": 1.0}


# --- Loopback video service -------------------------------------------------------------------


@dataclass
class Reply:
    """One scripted service answer."""

    body: bytes = MP4_BYTES
    status: int = 200
    content_type: str = "video/mp4"
    delay_sec: float = 0.0


@dataclass
class Request:
    """One recorded multipart request."""

    path: str
    method: str
    content_type: str
    body: bytes

    @property
    def fields(self) -> dict[str, str]:
        """Parse the multipart body into the text fields `curl --form-string` sent."""
        message = email.message_from_bytes(
            b"Content-Type: " + self.content_type.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + self.body
        )
        return {
            part.get_param("name", header="content-disposition"): part.get_payload(decode=True).decode()
            for part in message.get_payload()
        }

    @property
    def names(self) -> list[str]:
        return list(self.fields)


class VideoService:
    """A loopback synchronous video service that records every multipart request it answers."""

    def __init__(self, replies: list[Reply] | None = None) -> None:
        self.replies = replies or []
        self.requests: list[Request] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                service.requests.append(
                    Request(
                        path=self.path,
                        method=self.command,
                        content_type=self.headers.get("Content-Type", ""),
                        body=self.rfile.read(length),
                    )
                )
                index = len(service.requests) - 1
                reply = service.replies[index] if index < len(service.replies) else Reply()
                if reply.delay_sec:
                    time.sleep(reply.delay_sec)
                self.send_response(reply.status)
                self.send_header("Content-Type", reply.content_type)
                self.send_header("Content-Length", str(len(reply.body)))
                self.end_headers()
                self.wfile.write(reply.body)
                self.wfile.flush()

            def log_message(self, *args) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address) -> None:
                """Stay quiet when the evaluator abandons a request it has already timed out."""

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> VideoService:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


# --- Stub media tools -------------------------------------------------------------------------


FFPROBE_STUB = '''\
"""Stand in for ffprobe by answering from a directory of per-file JSON replies."""
import json
import os
import sys

with open(os.environ["VIDEO_STUB_LOG"], "a") as stream:
    stream.write(json.dumps({"tool": "ffprobe", "argv": sys.argv[1:]}) + "\\n")
reply = os.path.join(os.environ["VIDEO_STUB_DIR"], os.path.basename(sys.argv[-1]) + ".probe")
if not os.path.exists(reply):
    sys.stderr.write("stub ffprobe has no reply for " + sys.argv[-1] + "\\n")
    raise SystemExit(1)
with open(reply) as stream:
    sys.stdout.write(stream.read())
'''

FFMPEG_STUB = '''\
"""Stand in for ffmpeg by streaming a directory of per-file raw PCM replies to stdout."""
import json
import os
import sys

with open(os.environ["VIDEO_STUB_LOG"], "a") as stream:
    stream.write(json.dumps({"tool": "ffmpeg", "argv": sys.argv[1:]}) + "\\n")
source = sys.argv[sys.argv.index("-i") + 1]
reply = os.path.join(os.environ["VIDEO_STUB_DIR"], os.path.basename(source) + ".pcm")
if not os.path.exists(reply):
    sys.stderr.write("stub ffmpeg has no reply for " + source + "\\n")
    raise SystemExit(1)
with open(reply, "rb") as stream:
    sys.stdout.buffer.write(stream.read())
'''


@dataclass
class Stubs:
    """Stub `ffprobe` and `ffmpeg` executables on `PATH` plus the replies they answer with."""

    directory: Path
    log: Path

    def probe(self, name: str, payload: object) -> None:
        """Make the stub `ffprobe` answer for one file name with this JSON document."""
        (self.directory / f"{name}.probe").write_text(json.dumps(payload))

    def raw_probe(self, name: str, text: str) -> None:
        """Make the stub `ffprobe` answer for one file name with arbitrary stdout."""
        (self.directory / f"{name}.probe").write_text(text)

    def audio(self, name: str, payload: bytes) -> None:
        """Make the stub `ffmpeg` answer for one file name with these raw bytes."""
        (self.directory / f"{name}.pcm").write_bytes(payload)

    def calls(self, tool: str) -> list[list[str]]:
        """Return the argument vectors one stub tool was invoked with."""
        if not self.log.exists():
            return []
        records = [json.loads(line) for line in self.log.read_text().splitlines() if line.strip()]
        return [record["argv"] for record in records if record["tool"] == tool]


@pytest.fixture
def stubs(tmp_path, monkeypatch) -> Stubs:
    """Install the stub media tools ahead of any real ffmpeg build on `PATH`."""
    binaries = tmp_path / "bin"
    replies = tmp_path / "replies"
    binaries.mkdir()
    replies.mkdir()
    for name, body in (("ffprobe", FFPROBE_STUB), ("ffmpeg", FFMPEG_STUB)):
        path = binaries / name
        path.write_text(f"#!{sys.executable}\n{body}")
        path.chmod(0o755)
    log = tmp_path / "stub-calls.jsonl"
    monkeypatch.setenv("PATH", f"{binaries}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("VIDEO_STUB_DIR", str(replies))
    monkeypatch.setenv("VIDEO_STUB_LOG", str(log))
    return Stubs(directory=replies, log=log)


def probe_document(
    *,
    width: int = 32,
    height: int = 16,
    frame_rate: str = "32/1",
    codec: str = "h264",
    audio_codec: str = "aac",
    sample_rate: str = "32000",
    channels: int = 2,
    duration: str = "0.25",
    streams: list[dict] | None = None,
) -> dict:
    """Return an ffprobe document shaped like the one the task images produce."""
    if streams is None:
        streams = [
            {
                "codec_type": "video",
                "codec_name": codec,
                "width": width,
                "height": height,
                "r_frame_rate": frame_rate,
                "nb_frames": "8",
            },
            {
                "codec_type": "audio",
                "codec_name": audio_codec,
                "sample_rate": sample_rate,
                "channels": channels,
            },
        ]
    return {"streams": streams, "format": {"duration": duration, "size": "4096"}}


# --- Synthetic audio-video contract -----------------------------------------------------------


def audio_video_benchmark(**overrides) -> dict:
    """Return a synthetic audio-video block shaped like the compiled MiniMax-H3 contract."""
    block = {
        "endpoint_path": ENDPOINT_PATH,
        "timeout_sec": 5,
        "warmup_num_inference_steps": 2,
        "request": {
            "prompt": "public synthetic prompt",
            "width": 32,
            "height": 16,
            "aspect_ratio": "2:1",
            "fps": 32,
            "num_frames": 8,
            "num_inference_steps": 4,
            "seed": 42,
            "extra_params": {"task": "t2va", "audio_flow_shift": 3.0},
        },
        "quality": {
            "expected_video_codec": "h264",
            "expected_audio_codec": "aac",
            "expected_fps": 32,
            "expected_audio_sample_rate": 32000,
            "expected_audio_channels": 2,
            "expected_frame_count": 8,
            "lpips_max": LPIPS_MAX,
            "audio_spectral_cosine_min": COSINE_MIN,
            "audio_rms_ratio_min": RMS_MIN,
            "audio_rms_ratio_max": RMS_MAX,
        },
    }
    block.update(overrides)
    return block


def transport(latencies: tuple[float, ...] = (7.0, 2.0), payload: bytes = MP4_BYTES):
    """Replace the curl transport with a recorder that writes an evidence file per request."""
    calls: list[dict[str, object]] = []

    def run_request(endpoint, endpoint_path, request, output_path, timeout_sec):
        calls.append(
            {
                "endpoint": endpoint,
                "endpoint_path": endpoint_path,
                "request": dict(request),
                "output": output_path,
                "timeout_sec": timeout_sec,
            }
        )
        output_path.write_bytes(payload)
        return latencies[min(len(calls) - 1, len(latencies) - 1)]

    run_request.calls = calls
    return run_request


@dataclass
class Scene:
    """One audio-video evaluation: the synthetic contract, the stub metadata, and the receipts."""

    root: Path
    stubs: Stubs
    benchmark: dict
    reference: Path
    transport: object = None
    output: Path = field(init=False)

    def __post_init__(self) -> None:
        self.output = self.root / "out"

    def config(self) -> Path:
        path = self.root / "verifier-config.json"
        path.write_text(json.dumps({"gate": {"kind": "video-reference"}, "video_benchmark": self.benchmark}))
        return path

    def run(self, *, video: dict | None = None, audio: dict | None = None, post=None) -> dict:
        """Run the evaluator with patched perceptual metrics and return its summary."""
        self.transport = post or transport()
        with patch.object(driver, "_run_request", self.transport), patch.object(
            driver, "_video_metrics", return_value={**VIDEO_METRICS, **(video or {})}
        ), patch.object(driver, "_audio_metrics", return_value={**AUDIO_METRICS, **(audio or {})}):
            return driver.evaluate("http://127.0.0.1:1", self.reference, self.output, self.config())

    def receipts(self) -> tuple[dict, dict]:
        """Return the parsed `performance.log` and `performance-result.jsonl` receipts."""
        log = json.loads((self.output / "performance.log").read_text())
        lines = (self.output / "performance-result.jsonl").read_text().splitlines()
        assert len(lines) == 1
        return log, json.loads(lines[0])


@pytest.fixture
def scene(tmp_path, stubs) -> Scene:
    """Build a passing audio-video scene whose stub metadata satisfies the synthetic contract."""
    reference = tmp_path / "reference.mp4"
    reference.write_bytes(MP4_BYTES)
    stubs.probe("reference.mp4", probe_document())
    stubs.probe("video-output.mp4", probe_document())
    return Scene(root=tmp_path, stubs=stubs, benchmark=audio_video_benchmark(), reference=reference)


# --- Multipart field encoding -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("plain", "plain"),
        (12, "12"),
        (3.5, "3.5"),
        (True, "true"),
        (False, "false"),
        ({"task": "t2va", "audio_flow_shift": 3.0}, '{"task":"t2va","audio_flow_shift":3.0}'),
        ([1, 2], "[1,2]"),
    ],
)
def test_a_request_field_is_encoded_as_one_form_text_value(value, expected):
    assert driver._form_value(value) == expected


def test_a_boolean_is_encoded_as_json_rather_than_as_its_integer_value():
    """`bool` is a subclass of `int`, so the boolean branch has to be checked first."""
    assert driver._form_value(True) == "true"
    assert driver._form_value(1) == "1"


def test_a_nested_field_keeps_its_declared_key_order_and_utf8_text():
    assert driver._form_value({"b": 1, "a": 2}) == '{"b":1,"a":2}'
    assert driver._form_value({"prompt": "café"}) == '{"prompt":"café"}'


@pytest.mark.parametrize("value", [None, object(), {"ok"}, b"bytes"])
def test_an_unsupported_field_type_is_refused(value):
    with pytest.raises(TypeError, match="Unsupported multipart field type"):
        driver._form_value(value)


# --- Request transport ------------------------------------------------------------------------


def test_an_endpoint_path_without_a_leading_slash_is_refused(tmp_path):
    with pytest.raises(ValueError, match="endpoint_path must start with /"):
        driver._run_request("http://127.0.0.1:1", "v1/videos/sync", {}, tmp_path / "out.mp4", 5)


@pytest.mark.skipif(CURL is None, reason="the transport under test shells out to curl")
def test_the_whole_request_reaches_the_service_and_the_response_is_saved(tmp_path):
    """Post every field type through the real curl transport and keep the returned bytes."""
    output = tmp_path / "out.mp4"
    request = {
        "prompt": "a synthetic prompt",
        "width": 32,
        "num_inference_steps": 4,
        "flow_shift": 12.5,
        "stream": False,
        "extra_params": {"task": "t2va", "audio_flow_shift": 3.0},
    }
    with VideoService() as service:
        elapsed = driver._run_request(service.url, ENDPOINT_PATH, request, output, 10)
    assert output.read_bytes() == MP4_BYTES
    assert elapsed > 0 and math.isfinite(elapsed)
    assert len(service.requests) == 1
    recorded = service.requests[0]
    assert (recorded.method, recorded.path) == ("POST", ENDPOINT_PATH)
    assert recorded.content_type.startswith("multipart/form-data")
    assert recorded.names == list(request)
    assert recorded.fields == {key: driver._form_value(value) for key, value in request.items()}


@pytest.mark.skipif(CURL is None, reason="the transport under test shells out to curl")
def test_the_returned_latency_covers_the_service_round_trip(tmp_path):
    with VideoService([Reply(delay_sec=0.25)]) as service:
        elapsed = driver._run_request(service.url, ENDPOINT_PATH, {}, tmp_path / "out.mp4", 10)
    assert elapsed >= 0.25


@pytest.mark.skipif(CURL is None, reason="the transport under test shells out to curl")
def test_an_http_error_is_reported_with_a_truncated_response_body(tmp_path):
    """A rejected request fails loudly and quotes at most the first kilobyte of the service answer."""
    body = b"A" * 1000 + b"TAIL-BEYOND-THE-EXCERPT"
    with VideoService([Reply(body=body, status=500, content_type="text/plain")]) as service:
        with pytest.raises(RuntimeError, match="Video request failed") as failure:
            driver._run_request(service.url, ENDPOINT_PATH, {"prompt": "p"}, tmp_path / "out.mp4", 10)
    message = str(failure.value)
    assert "rc=22" in message
    assert "A" * 1000 in message
    assert "TAIL-BEYOND-THE-EXCERPT" not in message


@pytest.mark.skipif(CURL is None, reason="the transport under test shells out to curl")
def test_an_empty_success_response_is_rejected(tmp_path):
    with VideoService([Reply(body=b"")]) as service:
        with pytest.raises(RuntimeError, match="returned an empty file"):
            driver._run_request(service.url, ENDPOINT_PATH, {}, tmp_path / "out.mp4", 10)


@pytest.mark.skipif(CURL is None, reason="the transport under test shells out to curl")
def test_a_service_slower_than_the_request_timeout_is_cut_off(tmp_path):
    with VideoService([Reply(delay_sec=30.0)]) as service:
        with pytest.raises(RuntimeError, match="Video request failed"):
            driver._run_request(service.url, ENDPOINT_PATH, {}, tmp_path / "out.mp4", 1)


@pytest.mark.skipif(CURL is None, reason="the transport under test shells out to curl")
def test_system_proxy_settings_are_ignored(tmp_path, monkeypatch):
    """The transport passes `--noproxy *`; `no_proxy` is cleared so only that can save the request."""
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    output = tmp_path / "out.mp4"
    with VideoService() as service:
        driver._run_request(service.url, ENDPOINT_PATH, {"prompt": "p"}, output, 10)
    assert output.read_bytes() == MP4_BYTES
    assert len(service.requests) == 1


# --- Container probe --------------------------------------------------------------------------


def test_the_probe_asks_ffprobe_for_the_container_and_stream_entries(tmp_path, stubs):
    document = probe_document()
    stubs.probe("candidate.mp4", document)
    path = tmp_path / "candidate.mp4"
    assert driver._probe_media(path) == document
    assert stubs.calls("ffprobe") == [
        [
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,"
            "r_frame_rate,nb_frames,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ]
    ]


def test_a_probe_document_that_is_not_an_object_is_refused(tmp_path, stubs):
    stubs.raw_probe("candidate.mp4", json.dumps([{"codec_type": "video"}]))
    with pytest.raises(TypeError, match="is not a JSON object"):
        driver._probe_media(tmp_path / "candidate.mp4")


def test_a_failing_probe_is_propagated(tmp_path, stubs):
    with pytest.raises(subprocess.CalledProcessError):
        driver._probe_media(tmp_path / "absent.mp4")


@pytest.mark.parametrize("document", [{}, {"streams": {}}, {"streams": "video"}])
def test_a_probe_without_a_stream_list_is_refused(document):
    with pytest.raises(TypeError, match="missing streams"):
        driver._stream(document, "video")


def test_a_missing_stream_type_is_named_in_the_failure():
    with pytest.raises(ValueError, match="missing a audio stream"):
        driver._stream({"streams": [{"codec_type": "video"}]}, "audio")


def test_the_first_stream_of_the_requested_type_is_selected():
    document = {
        "streams": [
            {"codec_type": "data"},
            "not-a-mapping",
            {"codec_type": "video", "codec_name": "first"},
            {"codec_type": "video", "codec_name": "second"},
        ]
    }
    assert driver._stream(document, "video")["codec_name"] == "first"


# --- Media contract ---------------------------------------------------------------------------


def media_quality(**overrides) -> dict:
    quality = {
        "expected_video_codec": "h264",
        "expected_audio_codec": "aac",
        "expected_fps": 24,
        "expected_audio_sample_rate": 32000,
        "expected_audio_channels": 2,
    }
    quality.update(overrides)
    return quality


def h3_probe(**overrides) -> dict:
    return probe_document(
        **{
            "width": 672,
            "height": 384,
            "frame_rate": "24/1",
            "duration": "4.458",
            **overrides,
        }
    )


def test_the_media_contract_accepts_the_published_audio_video_shape():
    result = driver._media_contract(h3_probe(), {"width": 672, "height": 384}, media_quality())
    assert result["passed"] is True
    assert all(result["checks"].values())
    assert result["video"]["codec_name"] == "h264"
    assert result["audio"]["channels"] == 2
    assert result["format"] == {"duration": "4.458", "size": "4096"}


@pytest.mark.parametrize(
    ("check", "probe_overrides", "quality_overrides"),
    [
        ("video_codec", {"codec": "hevc"}, {}),
        ("audio_codec", {"audio_codec": "opus"}, {}),
        ("width", {"width": 640}, {}),
        ("height", {"height": 360}, {}),
        ("fps", {"frame_rate": "24000/1001"}, {}),
        ("fps", {}, {"expected_fps": 25}),
        ("audio_sample_rate", {"sample_rate": "16000"}, {}),
        ("audio_channels", {"channels": 1}, {}),
    ],
)
def test_one_media_mismatch_fails_only_its_own_check(check, probe_overrides, quality_overrides):
    probe = h3_probe(**probe_overrides)
    result = driver._media_contract(probe, {"width": 672, "height": 384}, media_quality(**quality_overrides))
    assert result["checks"][check] is False
    assert result["passed"] is False
    assert [name for name, ok in result["checks"].items() if not ok] == [check]


@pytest.mark.parametrize(
    ("frame_rate", "accepted"),
    [("24/1", True), ("24", True), ("2400/100", True), ("24009/1000", True), ("2401/100", False)],
)
def test_the_frame_rate_tolerance_is_a_hundredth_of_a_frame(frame_rate, accepted):
    probe = h3_probe(frame_rate=frame_rate)
    result = driver._media_contract(probe, {"width": 672, "height": 384}, media_quality())
    assert result["checks"]["fps"] is accepted


def test_a_probe_without_a_format_block_still_reports_its_checks():
    probe = {"streams": h3_probe()["streams"]}
    result = driver._media_contract(probe, {"width": 672, "height": 384}, media_quality())
    assert result["passed"] is True
    assert result["format"] == {}


def test_an_audio_video_candidate_without_audio_is_refused():
    """The audio-video mode must fail on a missing stream instead of degrading to video only."""
    with pytest.raises(ValueError, match="missing a audio stream"):
        driver._media_contract({"streams": [{"codec_type": "video"}]}, {}, media_quality())


# --- Audio decode -----------------------------------------------------------------------------


def pcm_bytes(frames: list[tuple[float, float]]) -> bytes:
    np = pytest.importorskip("numpy")
    return np.asarray(frames, dtype=np.float32).reshape(-1).tobytes()


def test_the_decoded_audio_is_interleaved_stereo_float32(tmp_path, stubs):
    np = pytest.importorskip("numpy", reason="the evaluator decodes audio into a numpy array")
    frames = [(0.25, -0.25), (0.5, -0.5), (0.0, 1.0)]
    stubs.audio("candidate.mp4", pcm_bytes(frames))
    decoded = driver._decode_audio(tmp_path / "candidate.mp4")
    assert decoded.shape == (3, 2)
    assert np.array_equal(decoded, np.asarray(frames, dtype=np.float32))


def test_the_audio_decode_asks_ffmpeg_for_the_pinned_sample_format(tmp_path, stubs):
    pytest.importorskip("numpy", reason="the evaluator decodes audio into a numpy array")
    stubs.audio("candidate.mp4", pcm_bytes([(0.0, 0.0)]))
    path = tmp_path / "candidate.mp4"
    driver._decode_audio(path)
    assert stubs.calls("ffmpeg") == [
        [
            "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "f32le",
            "-acodec", "pcm_f32le", "-ar", "32000", "-ac", "2", "pipe:1",
        ]
    ]


@pytest.mark.parametrize("samples", [0, 1, 3], ids=["empty", "one-sample", "odd-sample-count"])
def test_an_empty_or_non_stereo_decode_is_refused(tmp_path, stubs, samples):
    """A silent stream decodes to no samples and a mono stream to an odd count; both fail closed."""
    pytest.importorskip("numpy", reason="the evaluator decodes audio into a numpy array")
    stubs.audio("candidate.mp4", b"\x00\x00\x00\x00" * samples)
    with pytest.raises(ValueError, match="empty or not stereo"):
        driver._decode_audio(tmp_path / "candidate.mp4")


def test_a_failing_audio_decode_is_propagated(tmp_path, stubs):
    pytest.importorskip("numpy", reason="the evaluator decodes audio into a numpy array")
    with pytest.raises(subprocess.CalledProcessError):
        driver._decode_audio(tmp_path / "absent.mp4")


# --- Video-only container contract ------------------------------------------------------------
#
# PyAV cannot be installed offline, so these cases drive `_video_only_contract` and `_decode_video`
# through a stub module that exposes only `open`, `time_base`, and the container attributes the
# evaluator reads. `tests/test_video_eval.py::test_real_mp4_decode_and_workload_contract` runs the
# same functions against a genuinely encoded MP4 wherever PyAV is present. The stub additionally
# reaches two fail-closed branches a real encoder does not produce: frames without a presentation
# timestamp and a container without a duration.


class FakeFrame:
    """A decoded frame exposing the presentation timestamp and array conversion the evaluator uses."""

    def __init__(self, pts: int | None, time_base: Fraction, array=None) -> None:
        self.pts = pts
        self.time_base = time_base
        self.array = array

    def to_ndarray(self, format: str):
        assert format == "rgb24"
        return self.array


class FakeStreams(list):
    """Mirror `container.streams`: iterable over every stream with a `.video` selector."""

    @property
    def video(self) -> list:
        return [stream for stream in self if stream.type == "video"]


def fake_stream(kind: str = "video", codec: str = "h264", width: int = 32, height: int = 16,
                rate: str = "32") -> SimpleNamespace:
    return SimpleNamespace(
        type=kind,
        codec_context=SimpleNamespace(name=codec),
        width=width,
        height=height,
        base_rate=Fraction(rate),
    )


class FakeContainer:
    """A decoded container that records whether the evaluator closed it."""

    def __init__(self, streams, format_name: str, duration: int | None, frames, error=None) -> None:
        self.streams = FakeStreams(streams)
        self.format = SimpleNamespace(name=format_name)
        self.duration = duration
        self.frames = frames
        self.error = error
        self.closed = False

    def decode(self, video: int = 0):
        assert video == 0
        if self.error is not None:
            raise self.error
        return list(self.frames)

    def close(self) -> None:
        self.closed = True


def fake_av(container: FakeContainer) -> ModuleType:
    """Return a stub `av` module serving one container."""
    module = ModuleType("av")
    module.time_base = 1_000_000
    module.open = lambda path, *args, **kwargs: container
    return module


def video_only_quality(**overrides) -> dict:
    quality = {
        "expected_video_codec": "h264",
        "expected_fps": 32,
        "expected_frame_count": 8,
        "duration_tolerance_sec": 0.0625,
        "timestamp_tolerance_sec": 0.03125,
    }
    quality.update(overrides)
    return quality


def video_only_container(
    *,
    count: int = 8,
    pts=None,
    time_base: Fraction = Fraction(1, 32),
    streams=None,
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2",
    duration: int | None = 250_000,
    error=None,
    arrays=None,
) -> FakeContainer:
    """Build a container whose eight frames sit exactly on the 32 fps timeline."""
    stamps = list(range(count)) if pts is None else pts
    frames = [
        FakeFrame(stamp, time_base, None if arrays is None else arrays[index])
        for index, stamp in enumerate(stamps)
    ]
    return FakeContainer(
        streams if streams is not None else [fake_stream()],
        format_name,
        duration,
        frames,
        error,
    )


def video_only_contract(container: FakeContainer, **quality_overrides) -> dict:
    request = {"width": 32, "height": 16}
    with patch.dict(sys.modules, {"av": fake_av(container)}):
        return driver._video_only_contract(Path("candidate.mp4"), request, video_only_quality(**quality_overrides))


def test_a_conforming_video_only_container_passes_every_check():
    container = video_only_container()
    result = video_only_contract(container)
    assert result["passed"] is True
    assert all(result["checks"].values())
    assert result["decoded_frame_count"] == 8
    assert result["probe"]["video"] == {
        "codec_name": "h264", "width": 32, "height": 16, "r_frame_rate": "32",
    }
    assert result["probe"]["format"] == {"name": "mov,mp4,m4a,3gp,3g2,mj2", "duration": 0.25}
    assert container.closed is True


@pytest.mark.parametrize(
    ("check", "container_kwargs", "quality_overrides"),
    [
        ("mp4_container", {"format_name": "matroska,webm"}, {}),
        ("video_only", {"streams": [fake_stream(), fake_stream("audio", codec="aac")]}, {}),
        ("video_codec", {"streams": [fake_stream(codec="hevc")]}, {}),
        ("width", {"streams": [fake_stream(width=64)]}, {}),
        ("height", {"streams": [fake_stream(height=32)]}, {}),
        ("fps", {"streams": [fake_stream(rate="32000/1001")]}, {}),
        ("decoded_frame_count", {"count": 7}, {}),
        ("timestamps", {"pts": [0, 1, 2, 3, 4, 5, 6, 9]}, {}),
        ("duration", {"duration": 500_000}, {}),
    ],
)
def test_one_container_mismatch_fails_only_its_own_check(check, container_kwargs, quality_overrides):
    result = video_only_contract(video_only_container(**container_kwargs), **quality_overrides)
    assert result["checks"][check] is False
    assert result["passed"] is False
    assert [name for name, ok in result["checks"].items() if not ok] == [check]


def test_an_audio_track_cannot_ride_along_with_a_video_only_submission():
    """A silent audio stream is extra work the contract forbids, even when every frame matches."""
    streams = [fake_stream(), fake_stream("audio", codec="aac")]
    result = video_only_contract(video_only_container(streams=streams))
    assert result["probe"]["streams"] == [{"codec_type": "video"}, {"codec_type": "audio"}]
    assert result["checks"]["video_only"] is False


@pytest.mark.parametrize(("offset", "accepted"), [(0, True), (1, True), (2, False)])
def test_the_timestamp_tolerance_is_decided_on_its_exact_boundary(offset, accepted):
    """One tick of the 1/32 s time base equals the tolerance, so it is accepted and two ticks are not."""
    container = video_only_container(pts=[0, 1, 2, 3, 4, 5, 6, 7 + offset])
    assert video_only_contract(container)["checks"]["timestamps"] is accepted


@pytest.mark.parametrize(("extra_us", "accepted"), [(62_500, True), (62_501, False)])
def test_the_duration_tolerance_is_decided_on_its_exact_boundary(extra_us, accepted):
    container = video_only_container(duration=250_000 + extra_us)
    assert video_only_contract(container)["checks"]["duration"] is accepted


def test_a_frame_without_a_presentation_timestamp_fails_closed():
    container = video_only_container(pts=[0, 1, 2, None, 4, 5, 6, 7])
    result = video_only_contract(container)
    assert result["checks"]["timestamps"] is False
    assert result["passed"] is False


def test_a_container_without_a_duration_fails_closed():
    container = video_only_container(duration=None)
    result = video_only_contract(container)
    assert math.isnan(result["probe"]["format"]["duration"])
    assert result["checks"]["duration"] is False


def test_an_empty_container_fails_the_frame_count_and_timestamp_checks():
    result = video_only_contract(video_only_container(count=0))
    assert result["checks"]["decoded_frame_count"] is False
    assert result["checks"]["timestamps"] is False


def test_a_decode_failure_still_closes_the_container():
    container = video_only_container(error=RuntimeError("corrupt moov atom"))
    with pytest.raises(RuntimeError, match="corrupt moov atom"):
        video_only_contract(container)
    assert container.closed is True


def test_the_reference_decode_stacks_the_frames_it_decoded():
    np = pytest.importorskip("numpy", reason="the evaluator stacks decoded frames with numpy")
    arrays = [np.full((16, 32, 3), index, dtype=np.uint8) for index in range(3)]
    container = video_only_container(count=3, arrays=arrays)
    with patch.dict(sys.modules, {"av": fake_av(container)}):
        decoded = driver._decode_video(Path("candidate.mp4"))
    assert decoded.shape == (3, 16, 32, 3)
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded[2], arrays[2])
    assert container.closed is True


def test_a_container_without_decodable_frames_is_refused():
    pytest.importorskip("numpy", reason="the evaluator stacks decoded frames with numpy")
    container = video_only_container(count=0)
    with patch.dict(sys.modules, {"av": fake_av(container)}):
        with pytest.raises(ValueError, match="no decodable video frames"):
            driver._decode_video(Path("candidate.mp4"))
    assert container.closed is True


# --- Audio-video evaluation -------------------------------------------------------------------


def test_the_positive_control_scores_and_writes_both_receipts(scene):
    summary = scene.run()
    gate, performance = summary["gate"], summary["performance"]
    assert gate["passed"] is True
    assert gate["accuracy"] == 1.0
    assert gate["thresholds"] == scene.benchmark["quality"]
    assert gate["video"] == VIDEO_METRICS
    assert gate["audio"] == AUDIO_METRICS
    assert gate["contract"]["passed"] is True
    assert gate["reference_contract"]["passed"] is True
    assert performance["num_prompts"] == 1
    assert performance["max_concurrency"] == 1
    assert performance["completed"] == 1
    assert performance["request_success_rate"] == 1.0
    assert [performance[key] for key in ("ttft_ms_p50", "ttft_ms_p99", "tpot_ms_p50", "tpot_ms_p99")] == [-1.0] * 4
    log, raw = scene.receipts()
    assert log == summary
    assert raw == performance["raw"]
    assert raw["unit"] == "videos/hour"


def test_the_warmup_runs_at_its_own_step_count_and_is_not_timed(scene):
    summary = scene.run(post=transport(latencies=(7.0, 2.0)))
    calls = scene.transport.calls
    assert len(calls) == 2
    warmup, timed = calls
    assert warmup["request"]["num_inference_steps"] == scene.benchmark["warmup_num_inference_steps"]
    assert timed["request"] == scene.benchmark["request"]
    assert [call["endpoint_path"] for call in calls] == [ENDPOINT_PATH, ENDPOINT_PATH]
    assert [call["timeout_sec"] for call in calls] == [scene.benchmark["timeout_sec"]] * 2
    assert [call["output"].name for call in calls] == ["video-warmup.mp4", "video-output.mp4"]
    assert summary["performance"]["wall_time_sec"] == 2.0
    assert summary["performance"]["output_throughput"] == 1800.0
    assert summary["performance"]["raw"]["warmup_wall_time_sec"] == 7.0
    assert summary["performance"]["raw"]["generation_wall_time_sec"] == 2.0
    assert all(path.is_file() for path in (scene.output / "video-warmup.mp4", scene.output / "video-output.mp4"))


def test_only_the_candidate_and_the_reference_are_probed(scene):
    scene.run()
    probed = [Path(argv[-1]).name for argv in scene.stubs.calls("ffprobe")]
    assert probed == ["reference.mp4", "video-output.mp4"]


@pytest.mark.parametrize("key", ["timeout_sec", "warmup_num_inference_steps"])
@pytest.mark.parametrize("value", [0, -1])
def test_a_non_positive_request_budget_is_refused(scene, key, value):
    scene.benchmark[key] = value
    with pytest.raises(ValueError, match="must be positive"):
        scene.run()


def test_a_missing_reference_video_is_reported(scene):
    scene.reference.unlink()
    with pytest.raises(FileNotFoundError, match="Reference video not found"):
        scene.run()


def test_a_decoded_frame_count_mismatch_fails_both_media_contracts(scene):
    """The decoded count is the one check the container probe cannot answer, so it is injected."""
    summary = scene.run(video={"frame_count": 7})
    for contract in (summary["gate"]["contract"], summary["gate"]["reference_contract"]):
        assert contract["checks"]["decoded_frame_count"] is False
        assert contract["passed"] is False
    assert summary["gate"]["passed"] is False
    assert summary["gate"]["accuracy"] == 0.0


def test_a_reference_that_breaks_the_media_contract_fails_the_gate(scene):
    """A corrupt trusted reference must not be scored against, even with a conforming candidate."""
    scene.stubs.probe("reference.mp4", probe_document(channels=1))
    summary = scene.run()
    assert summary["gate"]["reference_contract"]["checks"]["audio_channels"] is False
    assert summary["gate"]["contract"]["passed"] is True
    assert summary["gate"]["passed"] is False


def test_a_candidate_that_breaks_the_media_contract_fails_the_gate(scene):
    scene.stubs.probe("video-output.mp4", probe_document(width=64))
    summary = scene.run()
    assert summary["gate"]["contract"]["checks"]["width"] is False
    assert summary["gate"]["reference_contract"]["passed"] is True
    assert summary["gate"]["passed"] is False


@pytest.mark.parametrize(
    ("video", "audio", "accepted"),
    [
        ({"lpips": LPIPS_MAX}, {}, True),
        ({"lpips": math.nextafter(LPIPS_MAX, math.inf)}, {}, False),
        ({}, {"spectral_cosine": COSINE_MIN}, True),
        ({}, {"spectral_cosine": math.nextafter(COSINE_MIN, -math.inf)}, False),
        ({}, {"rms_ratio": RMS_MIN}, True),
        ({}, {"rms_ratio": math.nextafter(RMS_MIN, -math.inf)}, False),
        ({}, {"rms_ratio": RMS_MAX}, True),
        ({}, {"rms_ratio": math.nextafter(RMS_MAX, math.inf)}, False),
    ],
)
def test_each_quality_threshold_is_decided_on_its_exact_boundary(scene, video, audio, accepted):
    summary = scene.run(video=video, audio=audio)
    assert summary["gate"]["passed"] is accepted
    assert summary["gate"]["accuracy"] == float(accepted)


@pytest.mark.parametrize("metric", ["lpips", "spectral_cosine", "rms_ratio"])
def test_a_non_finite_quality_metric_cannot_pass_the_gate(scene, metric):
    overrides = {metric: math.nan}
    summary = scene.run(
        video=overrides if metric == "lpips" else {},
        audio={} if metric == "lpips" else overrides,
    )
    assert summary["gate"]["passed"] is False


def test_a_failing_gate_still_leaves_the_full_receipt_on_disk(scene):
    summary = scene.run(video={"lpips": 1.0})
    log, raw = scene.receipts()
    assert log["gate"]["passed"] is False
    assert log["gate"]["video"]["lpips"] == 1.0
    assert raw["videos_per_hour"] == summary["performance"]["output_throughput"] > 0


@pytest.mark.skipif(CURL is None, reason="the end-to-end case shells out to curl")
def test_the_evaluator_runs_end_to_end_over_the_real_transport(scene):
    """Keep the real curl transport and the stub probe so only the metric stack is replaced."""
    with VideoService() as service:
        with patch.object(driver, "_video_metrics", return_value=VIDEO_METRICS), patch.object(
            driver, "_audio_metrics", return_value=AUDIO_METRICS
        ):
            summary = driver.evaluate(service.url, scene.reference, scene.output, scene.config())
    assert [request.path for request in service.requests] == [ENDPOINT_PATH, ENDPOINT_PATH]
    warmup, timed = (request.fields for request in service.requests)
    assert warmup["num_inference_steps"] == "2"
    assert timed["num_inference_steps"] == "4"
    assert timed["extra_params"] == '{"task":"t2va","audio_flow_shift":3.0}'
    assert (scene.output / "video-output.mp4").read_bytes() == MP4_BYTES
    assert summary["gate"]["passed"] is True
    assert summary["performance"]["output_throughput"] == 3600.0 / summary["performance"]["wall_time_sec"]


# --- The published audio-video task -----------------------------------------------------------


def task_contract() -> dict:
    """Return the compiled verifier configuration of the public audio-video task."""
    config = json.loads((REPO / "tasks" / TASK / "tests/verifier-config.json").read_text())
    assert config["gate"]["kind"] == "video-reference"
    return config


def task_baseline() -> dict:
    return load_yaml(REPO / "tasks" / TASK / "task.yaml")["verifier"]["scoring"]["performance_baseline"]


def test_the_compiled_request_and_media_contract_agree():
    benchmark = task_contract()["video_benchmark"]
    request, quality = benchmark["request"], benchmark["quality"]
    assert "mode" not in benchmark
    assert request["fps"] == quality["expected_fps"]
    assert request["num_frames"] == quality["expected_frame_count"]
    assert benchmark["warmup_num_inference_steps"] < request["num_inference_steps"]
    assert benchmark["timeout_sec"] > 0


def test_the_instruction_publishes_the_compiled_gate():
    """A contributor reads the thresholds from the statement, so the two must not drift apart."""
    quality = task_contract()["video_benchmark"]["quality"]
    statement = (REPO / "tasks" / TASK / "instruction.md").read_text()
    assert f"LPIPS ≤ {quality['lpips_max']:.2f}" in statement
    assert f"spectral cosine ≥ {quality['audio_spectral_cosine_min']:.2f}" in statement
    assert (
        f"within [{quality['audio_rms_ratio_min']:.2f}, {quality['audio_rms_ratio_max']:.2f}]" in statement
    )
    assert f"{quality['expected_frame_count']} frames" in statement
    assert f"{quality['expected_audio_sample_rate'] // 1000} kHz" in statement
    assert "videos/hour = 3600 / client_wall_time_sec" in statement


def test_the_recorded_baseline_metrics_pass_the_gate_they_define(tmp_path, stubs):
    """Replay the oracle receipt through the compiled contract: the published baseline must score 1.0."""
    benchmark = task_contract()["video_benchmark"]
    extra = task_baseline()["extra"]
    reference = tmp_path / Path(task_contract()["gate"]["data"]).name
    reference.write_bytes(MP4_BYTES)
    document = probe_document(
        width=benchmark["request"]["width"],
        height=benchmark["request"]["height"],
        frame_rate=f"{benchmark['quality']['expected_fps']}/1",
        duration="4.458",
    )
    stubs.probe(reference.name, document)
    stubs.probe("video-output.mp4", document)
    scene = Scene(root=tmp_path, stubs=stubs, benchmark=benchmark, reference=reference)
    summary = scene.run(
        video={"frame_count": benchmark["quality"]["expected_frame_count"],
               "psnr_db": extra["psnr_db"], "lpips": extra["lpips"]},
        audio={"sample_count_per_channel": 142656,
               "spectral_cosine": extra["audio_spectral_cosine"],
               "rms_ratio": extra["audio_rms_ratio"]},
        post=transport(latencies=(extra["warmup_wall_time_sec"], extra["generation_wall_time_sec"])),
    )
    assert summary["gate"]["passed"] is True
    rewards = _build_rewards(summary, task_baseline()["output_throughput"], 1.0, 0.0)
    assert rewards["gate_accuracy"] == 1.0
    assert rewards["accuracy_within_tolerance"] == 1
    assert math.isclose(rewards["reward"], 1.0, rel_tol=1e-9)
    assert rewards["output_throughput"] == 3600.0 / extra["generation_wall_time_sec"]


def test_a_failed_gate_pays_no_reward_while_the_throughput_is_still_recorded(scene):
    """The reward of this task is a throughput ratio, but only a passing gate collects it."""
    summary = scene.run(video={"lpips": 1.0}, post=transport(latencies=(7.0, 2.0)))
    rewards = _build_rewards(summary, 900.0, 1.0, 0.0)
    assert rewards["gate_accuracy"] == 0.0
    assert rewards["accuracy_within_tolerance"] == 0
    assert rewards["performance_score"] == 2.0
    assert rewards["reward"] == 0.0


def test_the_published_payload_is_the_repository_source():
    assert Path(driver.__file__).name == "video_eval.py"
    assert Path(driver.__file__).read_bytes() == (REPO / "verify/video/video_eval.py").read_bytes()
