"""Exercise the trusted C1 TTS driver offline against a loopback PCM service and deterministic fakes.

The pinned ASR, WER, and conversion packages are absent from a CPU test environment, so this module
injects stand-ins for them and for the installed-version receipt. Everything else stays real: the
frozen manifest and asset digests, the AST-restricted official scorer, the raw-PCM capture contract
spoken over a loopback socket, the persisted receipts, and the scored summary all come from
`verify/tts/tts_c1_eval.py` itself.

The synthetic case texts are ASCII and the conversion table maps upper case to lower case, which
stands in for the traditional-to-simplified step without committing non-English fixtures. Each case
carries a distinct audio payload and a distinct transcript, so a misaligned case-to-audio pairing
changes the measured word error rate instead of passing unnoticed.

Example: python -m pytest tests/test_tts_c1_eval.py -q
"""
from __future__ import annotations

import base64
import contextlib
from dataclasses import dataclass, field
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.metadata
import inspect
import io
import json
import os
from pathlib import Path
import socket
import string
import subprocess
import sys
import threading
import time
import types
import unittest.mock
import wave

import httpx
import pytest

from verify.resources import payload_module

driver = payload_module("tts_c1_eval.py")
protocol = payload_module("tts_c1_protocol.py")

MODEL = "synthetic/tts-test-model"
OFFLINE_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
# Case 3 keeps a mark that only the stand-in for zhon.hanzi.punctuation removes, and case 4 keeps one
# substituted character, so the replayed reference is 0.25 / 4 * 100 percent.
CASES = (
    {"id": "c1", "text": "abcd", "transcript": "ABCD", "seconds": 2.0},
    {"id": "c2", "text": "efgh", "transcript": "EFGH", "seconds": 3.0},
    {"id": "c3", "text": "i§jk", "transcript": "IJK", "seconds": 4.0},
    {"id": "c4", "text": "lmno", "transcript": "LMNP", "seconds": 1.0},
)
REFERENCE_WER_PERCENT = 6.25
REFERENCE_SECONDS = 10.0
HANZI_PUNCTUATION = "§«»"

SCORER_SOURCE = '''"""Stand-in for the pinned official scorer: only process_one may ever execute."""
import urllib.request

urllib.request.urlopen("https://example.invalid/scorer-weights")
raise SystemExit("the official scorer command line must never run inside the verifier")


def process_one(hypothesis, truth):
    for mark in punctuation_all:
        truth = truth.replace(mark, "")
        hypothesis = hypothesis.replace(mark, "")
    if lang == "zh":
        truth = " ".join(list(truth))
        hypothesis = " ".join(list(hypothesis))
    measures = compute_measures(truth, hypothesis)
    return (truth, hypothesis, measures["wer"], measures["substitutions"],
            measures["deletions"], measures["insertions"])


def main():
    raise SystemExit("unreachable")


if __name__ == "__main__":
    main()
'''


def case_pcm(index: int) -> bytes:
    """Return the distinct 24 kHz s16le payload the stub service speaks for one case."""
    return bytes((index + 1, 17)) * 480


def prompt_wav(index: int) -> bytes:
    """Return the distinct reference prompt audio the driver must send with one case."""
    return wav(bytes((200 - index, 3)) * 120)


def wav(pcm: bytes) -> bytes:
    """Wrap raw PCM as a 24 kHz mono 16-bit WAV without using the module under test."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(24000)
        stream.writeframes(pcm)
    return buffer.getvalue()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transcripts() -> dict[bytes, str]:
    """Map every committed audio payload to the transcript the stand-in ASR returns for it."""
    return {case_pcm(index): case["transcript"] for index, case in enumerate(CASES)}


def word_measures(truth: str, hypothesis: str) -> dict[str, float | int]:
    """Compute a word-level error rate with operation counts, standing in for jiwer."""
    reference, candidate = truth.split(), hypothesis.split()
    table = [[(0, 0, 0, 0)] * (len(candidate) + 1) for _ in range(len(reference) + 1)]
    for row in range(1, len(reference) + 1):
        table[row][0] = (row, 0, row, 0)
    for column in range(1, len(candidate) + 1):
        table[0][column] = (column, 0, 0, column)
    for row in range(1, len(reference) + 1):
        for column in range(1, len(candidate) + 1):
            if reference[row - 1] == candidate[column - 1]:
                table[row][column] = table[row - 1][column - 1]
                continue
            substitute, delete, insert = table[row - 1][column - 1], table[row - 1][column], table[row][column - 1]
            cost = min(substitute[0], delete[0], insert[0]) + 1
            if substitute[0] + 1 == cost:
                table[row][column] = (cost, substitute[1] + 1, substitute[2], substitute[3])
            elif delete[0] + 1 == cost:
                table[row][column] = (cost, delete[1], delete[2] + 1, delete[3])
            else:
                table[row][column] = (cost, insert[1], insert[2], insert[3] + 1)
    cost, substitutions, deletions, insertions = table[-1][-1]
    return {"wer": cost / max(len(reference), 1), "substitutions": substitutions,
            "deletions": deletions, "insertions": insertions}


class FakeAsrModel:
    """Stand-in for the pinned FunASR model: it transcribes the committed PCM payloads only."""

    def __init__(self, table: dict[bytes, str], **kwargs) -> None:
        self.table = table
        self.kwargs = kwargs
        self.inputs: list[str] = []
        self.batch_sizes: list[int] = []

    def generate(self, *, input: str, batch_size_s: int) -> list[dict[str, str]]:
        self.inputs.append(input)
        self.batch_sizes.append(batch_size_s)
        with wave.open(input, "rb") as audio:
            geometry = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
            if geometry != (1, 2, 24000):
                raise AssertionError(f"Unexpected audio geometry {geometry} for {input}")
            frames = audio.readframes(audio.getnframes())
        if frames not in self.table:
            raise AssertionError(f"Unknown audio payload for {input}")
        return [{"text": self.table[frames]}]


def to_simplified(text: str, locale: str) -> str:
    """Stand in for zhconv: map upper case to lower case as traditional maps to simplified."""
    if locale != "zh-cn":
        raise AssertionError(f"Unexpected conversion locale {locale!r}")
    return text.lower()


def pinned_version(name: str) -> str:
    """Report the exact pins the driver demands; an unknown package is absent, as in production."""
    if name not in driver.PACKAGES:
        raise importlib.metadata.PackageNotFoundError(name)
    return driver.PACKAGES[name]


def fake_modules(models: list[FakeAsrModel], *, table=None, measures=None) -> dict[str, types.ModuleType]:
    """Build the FunASR, jiwer, zhon, and zhconv stand-ins the CPU driver imports lazily."""
    table = transcripts() if table is None else table
    funasr = types.ModuleType("funasr")

    def auto_model(**kwargs):
        models.append(FakeAsrModel(table, **kwargs))
        return models[-1]

    funasr.AutoModel = auto_model
    jiwer = types.ModuleType("jiwer")
    jiwer.compute_measures = word_measures if measures is None else measures
    zhon = types.ModuleType("zhon")
    hanzi = types.ModuleType("zhon.hanzi")
    hanzi.punctuation = HANZI_PUNCTUATION
    zhon.hanzi = hanzi
    zhconv = types.ModuleType("zhconv")
    zhconv.convert = to_simplified
    return {"funasr": funasr, "jiwer": jiwer, "zhon": zhon, "zhon.hanzi": hanzi, "zhconv": zhconv}


@contextlib.contextmanager
def scoring_environment(models: list[FakeAsrModel], *, table=None, measures=None, versions=None):
    """Install the scoring stand-ins and restore the offline flags the driver exports.

    The stand-ins replace single entries of sys.modules instead of patching the whole mapping, so
    modules the driver imports lazily inside the block (httpx, numpy) survive the restore.
    """
    stubs = fake_modules(models, table=table, measures=measures)
    saved_modules = {name: sys.modules.get(name) for name in stubs}
    saved_environment = {key: os.environ.get(key) for key in OFFLINE_KEYS}
    sys.modules.update(stubs)
    version = pinned_version if versions is None else versions
    try:
        with unittest.mock.patch("importlib.metadata.version", version):
            yield models
    finally:
        for name, module in saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
        for key, value in saved_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def build_assets(root: Path, *, cases=CASES, scorer_source=SCORER_SOURCE, reference_wer=REFERENCE_WER_PERCENT,
                 wer_limit=10.0, baseline=5.0, calibration=False, output_root=None, max_audio_sec=1.0) -> dict:
    """Write a frozen C1 asset set under root and return the verifier configuration bound to it."""
    assets = root / "tts-c1"
    audio = assets / "audio"
    audio.mkdir(parents=True)
    scorer = assets / "scorer" / "official_run_wer.py"
    scorer.parent.mkdir()
    scorer.write_text(scorer_source)
    weights = root / "asr" / "model.pt"
    weights.parent.mkdir()
    weights.write_bytes(b"synthetic asr weights")
    rows = []
    for index, case in enumerate(cases):
        prompt = audio / f"ref-{case['id']}.wav"
        prompt.write_bytes(prompt_wav(index))
        oracle = audio / f"oracle-{case['id']}.wav"
        oracle.write_bytes(wav(case_pcm(index)))
        rows.append({"id": case["id"], "text": case["text"], "ref_text": f"prompt-{case['id']}",
                     "oracle_audio_seconds": case["seconds"],
                     "reference_audio_path": f"audio/{prompt.name}",
                     "oracle_audio_path": f"audio/{oracle.name}",
                     "oracle_audio_sha256": sha256(oracle)})
    cases_path = assets / "cases.json"
    write_json(cases_path, {"language": "zh", "count": len(rows), "cases": rows})
    reference_path = assets / "oracle.json"
    write_json(reference_path, {"language": "zh", "case_count": len(rows),
                                "metric": {"name": "wer_percent", "value": reference_wer}})

    def reference(path: Path) -> dict:
        return {"path": str(path), "sha256": sha256(path)}

    benchmark = {
        "protocol": protocol.PROTOCOL, "calibration_only": calibration, "concurrency": 1, "rounds": 1,
        "warmup_requests": 1, "case_count": len(rows), "wer_limit_percent": wer_limit,
        "request_timeout_sec": 30.0, "run_timeout_sec": 600.0, "max_audio_sec": max_audio_sec,
        "asr_device": "cpu", "asset_root": str(assets),
        "cases": reference(cases_path), "reference": reference(reference_path),
        "scorer": reference(scorer), "asr_weights": reference(weights),
        "request": {"model": MODEL, "task_type": "Base", "language": "auto", "response_format": "pcm",
                    "stream_format": "audio", "speed": 1.0, "max_new_tokens": 2048, "seed": 42},
    }
    if output_root is not None:
        benchmark["output_root"] = str(output_root)
    return {"served_model_name": MODEL,
            "gate": {"kind": "tts-c1-wer", "data": str(cases_path), "center": 1, "tolerance": 0},
            "performance_baseline": {"unit": protocol.UNIT, "higher_is_better": True,
                                     "output_throughput": None if calibration else baseline},
            "tts_benchmark": benchmark}


@dataclass
class Reply:
    """One scripted response from the stub speech service."""

    chunks: tuple[bytes, ...] = ()
    status: int = 200
    content_type: str = "application/octet-stream"
    headers: dict[str, str] = field(default_factory=dict)
    delay_before_last_sec: float = 0.0


def pcm_reply(request: dict, index: int) -> Reply:
    """Answer with the payload committed for the requested case text, split across three writes."""
    texts = {case["text"]: position for position, case in enumerate(CASES)}
    if request.get("input") not in texts:
        return Reply(status=404)
    pcm = case_pcm(texts[request["input"]])
    third = len(pcm) // 3 // 2 * 2
    return Reply(chunks=(pcm[:third], pcm[third:2 * third], pcm[2 * third:]))


class SpeechService:
    """A loopback /v1/audio/speech stub that answers with raw PCM under a scripted contract."""

    def __init__(self, reply=pcm_reply) -> None:
        self.reply = reply
        self.requests: list[dict] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                request = json.loads(body)
                service.requests.append({"path": self.path, "headers": dict(self.headers), "body": request})
                reply = service.reply(request, len(service.requests) - 1)
                self.send_response(reply.status)
                self.send_header("Content-Type", reply.content_type)
                self.send_header("Content-Length", str(sum(len(chunk) for chunk in reply.chunks)))
                for key, value in reply.headers.items():
                    self.send_header(key, value)
                self.end_headers()
                for position, chunk in enumerate(reply.chunks):
                    if reply.delay_before_last_sec and position == len(reply.chunks) - 1:
                        time.sleep(reply.delay_before_last_sec)
                    self.wfile.write(chunk)
                    self.wfile.flush()

            def log_message(self, *args) -> None:
                pass

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address) -> None:
                """Stay quiet when the driver aborts a stream it has already rejected."""

        self.server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> SpeechService:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def bodies(self) -> list[dict]:
        return [record["body"] for record in self.requests]


def expected_body(config: dict, index: int, root: Path) -> dict:
    """Rebuild the request the driver must send for one case from the frozen manifest."""
    case = CASES[index]
    prompt = (root / "tts-c1" / "audio" / f"ref-{case['id']}.wav").read_bytes()
    return {**config["tts_benchmark"]["request"], "input": case["text"], "ref_text": f"prompt-{case['id']}",
            "ref_audio": "data:audio/wav;base64," + base64.b64encode(prompt).decode()}


@pytest.fixture
def asr():
    """Provide the scoring stand-ins and expose the ASR models the driver constructed."""
    models: list[FakeAsrModel] = []
    with scoring_environment(models):
        yield models


def oracle_paths(config: dict) -> list[Path]:
    benchmark = config["tts_benchmark"]
    rows = json.loads(Path(benchmark["cases"]["path"]).read_text())["cases"]
    return [protocol.resolve_case_asset(row["oracle_audio_path"], benchmark) for row in rows]


def test_save_keeps_text_readable_and_refuses_non_finite_numbers(tmp_path):
    driver.save(tmp_path / "receipt.json", {"label": "café", "value": 1.5})
    assert (tmp_path / "receipt.json").read_text() == '{\n  "label": "café",\n  "value": 1.5\n}\n'
    with pytest.raises(ValueError):
        driver.save(tmp_path / "invalid.json", {"value": float("nan")})


def test_pcm_wav_wraps_mono_24khz_audio_without_touching_frames():
    pcm = case_pcm(2)
    with wave.open(io.BytesIO(driver.pcm_wav(pcm)), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, 24000)
        assert stream.getnframes() == len(pcm) // 2
        assert stream.readframes(stream.getnframes()) == pcm


@pytest.mark.parametrize("pcm", [b"", b"\x01", b"\x01\x02\x03"])
def test_pcm_wav_rejects_an_empty_or_truncated_buffer(pcm):
    with pytest.raises(ValueError, match="Empty or incomplete s16le PCM buffer"):
        driver.pcm_wav(pcm)


def test_pinned_scoring_dependencies_match_the_published_set():
    assert driver.PACKAGES == {"funasr": "1.4.15", "jiwer": "3.1.0", "zhon": "2.1.1", "zhconv": "1.4.3",
                               "rapidfuzz": "3.14.6", "click": "8.5.0", "torch": "2.8.0",
                               "transformers": "4.57.3", "soundfile": "0.13.1"}


def test_dependency_receipt_records_versions_and_forces_offline_mode(tmp_path):
    config = build_assets(tmp_path)
    local_build = {**driver.PACKAGES, "torch": driver.PACKAGES["torch"] + "+cpu"}
    with scoring_environment([], versions=local_build.__getitem__):
        for key in OFFLINE_KEYS:
            os.environ.pop(key, None)
        driver.dependencies(config["tts_benchmark"], tmp_path)
        assert all(os.environ[key] == "1" for key in OFFLINE_KEYS)
    receipt = json.loads((tmp_path / "tts-c1-runtime.json").read_text())
    assert receipt["packages"] == local_build
    assert receipt["asr_device"] == "cpu"
    assert receipt["pid"] == os.getpid() and receipt["python"] == sys.version


def test_dependency_drift_is_rejected(tmp_path):
    config = build_assets(tmp_path)
    drifted = {**driver.PACKAGES, "jiwer": "3.0.0"}
    with scoring_environment([], versions=drifted.__getitem__):
        with pytest.raises(ValueError, match="Scoring dependency drift: jiwer=3.0.0 expected=3.1.0"):
            driver.dependencies(config["tts_benchmark"], tmp_path)
    assert not (tmp_path / "tts-c1-runtime.json").exists()


def test_an_absent_scoring_dependency_is_fatal(tmp_path):
    config = build_assets(tmp_path)
    available = {key: value for key, value in driver.PACKAGES.items() if key != "soundfile"}
    with scoring_environment([], versions=pinned_version_of(available)):
        with pytest.raises(importlib.metadata.PackageNotFoundError):
            driver.dependencies(config["tts_benchmark"], tmp_path)


def pinned_version_of(available: dict[str, str]):
    """Report versions from a reduced environment so an absent package raises, as production does."""
    def version(name: str) -> str:
        if name not in available:
            raise importlib.metadata.PackageNotFoundError(name)
        return available[name]
    return version


def test_scorer_executes_only_the_pinned_process_one_function(tmp_path, asr):
    assert "urllib.request.urlopen" in SCORER_SOURCE and "raise SystemExit" in SCORER_SOURCE
    config = build_assets(tmp_path)
    model, process_one = driver.scorer(config["tts_benchmark"])
    assert model is asr[0]
    assert asr[0].kwargs == {"model": str(tmp_path / "asr"), "device": "cpu", "disable_update": True}
    # The normalization table and language come from the injected namespace, not the scorer module.
    assert process_one("ABCD", "abcd") == ("a b c d", "A B C D", 1.0, 4, 0, 0)
    assert process_one("i§jk", "i§jk") == ("i j k", "i j k", 0.0, 0, 0, 0)
    assert all(mark in string.punctuation + HANZI_PUNCTUATION for mark in HANZI_PUNCTUATION)


@pytest.mark.parametrize("replacement", ["", "def process_one(hypothesis, truth):\n    return 0\n"])
def test_scorer_requires_exactly_one_process_one(tmp_path, asr, replacement):
    source = SCORER_SOURCE + replacement if replacement else SCORER_SOURCE.replace("def process_one", "def scored_one")
    config = build_assets(tmp_path, scorer_source=source)
    with pytest.raises(ValueError, match="Official scorer must define exactly one process_one function"):
        driver.scorer(config["tts_benchmark"])


def test_a_tampered_scorer_is_rejected(tmp_path, asr):
    config = build_assets(tmp_path)
    scorer = Path(config["tts_benchmark"]["scorer"]["path"])
    scorer.write_text(SCORER_SOURCE.replace('measures["wer"]', "0.0"))
    with pytest.raises(ValueError, match="Trusted asset SHA-256 mismatch"):
        driver.scorer(config["tts_benchmark"])


def test_score_streams_one_row_per_case_and_averages_percent_wer(tmp_path, asr):
    config = build_assets(tmp_path)
    benchmark = config["tts_benchmark"]
    rows = protocol.load_assets(benchmark)
    paths = oracle_paths(config)
    output = tmp_path / "wer.jsonl"
    assert driver.score(rows, paths, benchmark, output) == REFERENCE_WER_PERCENT
    scored = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["id"] for row in scored] == [case["id"] for case in CASES]
    assert [row["wer"] for row in scored] == [0.0, 0.0, 0.0, 0.25]
    assert [row["substitutions"] for row in scored] == [0, 0, 0, 1]
    assert [row["deletions"] for row in scored] == [0, 0, 0, 0]
    assert [row["insertions"] for row in scored] == [0, 0, 0, 0]
    # The hypothesis is the converted and normalized transcript of this case's own audio.
    assert [row["hypothesis"] for row in scored] == ["a b c d", "e f g h", "i j k", "l m n p"]
    assert [row["truth"] for row in scored] == ["a b c d", "e f g h", "i j k", "l m n o"]
    assert [row["audio_sha256"] for row in scored] == [sha256(path) for path in paths]
    assert asr[0].inputs == [str(path) for path in paths]
    assert asr[0].batch_sizes == [300] * len(CASES)


def test_score_refuses_to_overwrite_an_existing_transcript_log(tmp_path, asr):
    config = build_assets(tmp_path)
    benchmark = config["tts_benchmark"]
    rows = protocol.load_assets(benchmark)
    output = tmp_path / "wer.jsonl"
    output.write_text("stale\n")
    with pytest.raises(FileExistsError):
        driver.score(rows, oracle_paths(config), benchmark, output)
    assert output.read_text() == "stale\n"


def test_score_requires_one_audio_file_per_case(tmp_path, asr):
    config = build_assets(tmp_path)
    benchmark = config["tts_benchmark"]
    rows = protocol.load_assets(benchmark)
    with pytest.raises(ValueError):
        driver.score(rows, oracle_paths(config)[:3], benchmark, tmp_path / "short.jsonl")
    with pytest.raises(ValueError):
        driver.score(rows[:3], oracle_paths(config), benchmark, tmp_path / "long.jsonl")


def test_score_rejects_a_non_finite_utterance_wer(tmp_path):
    config = build_assets(tmp_path)
    benchmark = config["tts_benchmark"]
    rows = protocol.load_assets(benchmark)

    def measures(truth, hypothesis):
        return {"wer": float("nan"), "substitutions": 0, "deletions": 0, "insertions": 0}

    with scoring_environment([], measures=measures):
        with pytest.raises(ValueError, match="utterance_wer must be a finite number"):
            driver.score(rows, oracle_paths(config), benchmark, tmp_path / "wer.jsonl")


def test_preflight_replays_the_frozen_reference_on_native_oracle_audio(tmp_path, asr):
    config = build_assets(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    driver.preflight(config, out)
    assert json.loads((out / "tts-c1-preflight.json").read_text()) == {
        "passed": True, "wer_percent": REFERENCE_WER_PERCENT, "expected": REFERENCE_WER_PERCENT,
        "count": len(CASES), "config": config, "case_ids": [case["id"] for case in CASES],
        "reference_audio_seconds": REFERENCE_SECONDS,
    }
    assert asr[0].inputs == [str(path) for path in oracle_paths(config)]
    replay = (out / "tts-c1-reference-cpu.jsonl").read_text().splitlines()
    assert len(replay) == len(CASES)
    assert json.loads((out / "tts-c1-runtime.json").read_text())["asr_device"] == "cpu"


@pytest.mark.parametrize("reference_wer,accepted", [(REFERENCE_WER_PERCENT + 1e-11, True),
                                                    (REFERENCE_WER_PERCENT + 1e-9, False),
                                                    (REFERENCE_WER_PERCENT / 2, False)])
def test_preflight_holds_the_reference_replay_to_a_tight_tolerance(tmp_path, asr, reference_wer, accepted):
    config = build_assets(tmp_path, reference_wer=reference_wer)
    out = tmp_path / "out"
    out.mkdir()
    if accepted:
        driver.preflight(config, out)
        assert json.loads((out / "tts-c1-preflight.json").read_text())["expected"] == reference_wer
        return
    with pytest.raises(ValueError, match="CPU ASR reference replay mismatch"):
        driver.preflight(config, out)
    assert not (out / "tts-c1-preflight.json").exists()


def test_capture_returns_raw_pcm_with_streaming_metrics(tmp_path):
    def reply(request, index):
        answer = pcm_reply(request, index)
        return Reply(chunks=answer.chunks, delay_before_last_sec=0.025)

    with SpeechService(reply) as service, httpx.Client(timeout=30, trust_env=False) as client:
        payload = json.dumps({"input": CASES[0]["text"]}).encode()
        pcm, metrics = driver.collect(client, service.url, payload, 48000)
    assert pcm == case_pcm(0)
    assert metrics["audio_seconds"] == len(pcm) / 48000
    assert 0 < metrics["ttfp_ms"] < metrics["e2e_ms"]
    assert metrics["rtf"] == pytest.approx(metrics["e2e_ms"] / 1000 / metrics["audio_seconds"])
    arrivals = metrics["arrivals"]
    assert [record["bytes"] for record in arrivals] == sorted(record["bytes"] for record in arrivals)
    assert arrivals[-1]["bytes"] == len(pcm)
    assert arrivals[0]["elapsed_sec"] * 1000 == metrics["ttfp_ms"]
    assert service.requests[0]["path"] == "/v1/audio/speech"
    assert service.requests[0]["headers"]["Content-Type"] == "application/json"
    assert service.requests[0]["headers"]["Accept-Encoding"] == "identity"


@pytest.mark.parametrize("reply,message", [
    (Reply(status=500), "500"),
    (Reply(chunks=(case_pcm(0),), content_type="audio/wav"), "Expected raw PCM content-type, got audio/wav"),
    (Reply(chunks=(case_pcm(0),), headers={"Content-Encoding": "gzip"}), "Compressed PCM transport is not accepted"),
    (Reply(chunks=(case_pcm(0),), headers={"X-Sample-Rate": "16000"}), "Response header x-sample-rate mismatch"),
    (Reply(chunks=(case_pcm(0),), headers={"X-Channels": "2"}), "Response header x-channels mismatch"),
    (Reply(chunks=(b"\x01\x02" * 30000,)), "Generated audio exceeded max_audio_sec limit"),
    (Reply(chunks=()), "Empty or incomplete PCM response"),
    (Reply(chunks=(b"\x01" * 961,)), "Empty or incomplete PCM response"),
])
def test_capture_rejects_a_non_conformant_response(reply, message):
    with SpeechService(lambda request, index: reply) as service, httpx.Client(timeout=30, trust_env=False) as client:
        payload = json.dumps({"input": CASES[0]["text"]}).encode()
        with pytest.raises(driver.CaptureFailure) as failure:
            driver.collect(client, service.url, payload, 48000)
        assert message in str(failure.value)
        assert failure.value.details["status"] == reply.status
        assert "pcm" not in failure.value.details
        assert len(service.requests) == 1, "a rejected capture is never retried"


def test_capture_reports_a_transport_failure_without_a_status():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed = probe.getsockname()[1]
    with httpx.Client(timeout=5, trust_env=False) as client:
        with pytest.raises(driver.CaptureFailure) as failure:
            driver.collect(client, f"http://127.0.0.1:{closed}", b"{}", 48000)
    assert failure.value.pcm == b""
    assert failure.value.details["arrivals"] == []
    assert "status" not in failure.value.details
    assert failure.value.details["error"].startswith("ConnectError")


def test_capture_keeps_partial_bytes_for_diagnostics_without_retrying():
    prefix = b"\x07\x08" * 4000
    reply = Reply(chunks=(prefix, b"\x09\x0a" * 21000))
    with SpeechService(lambda request, index: reply) as service, httpx.Client(timeout=30, trust_env=False) as client:
        with pytest.raises(driver.CaptureFailure) as failure:
            driver.collect(client, service.url, b"{}", 48000)
    assert failure.value.pcm.startswith(prefix)
    assert len(failure.value.pcm) > 48000
    assert failure.value.details["arrivals"][-1]["bytes"] == len(failure.value.pcm)
    assert len(service.requests) == 1


class StubClient:
    """Minimal httpx.Client surface for a framing contract a conformant server cannot put on the wire."""

    def __init__(self, response) -> None:
        self.response = response
        self.calls: list[tuple] = []

    @contextlib.contextmanager
    def stream(self, method, url, *, content, headers):
        self.calls.append((method, url, content, headers))
        yield self.response


class StubResponse:
    status_code = 200

    def __init__(self, headers: dict[str, str], chunks: tuple[bytes, ...]) -> None:
        self.headers = headers
        self.chunks = chunks

    def raise_for_status(self) -> None:
        return None

    def iter_raw(self):
        yield from self.chunks


def test_capture_accepts_the_alternative_pcm_media_types_and_ignores_an_empty_read():
    pcm = case_pcm(3)
    response = StubResponse({"content-type": "audio/pcm; charset=binary", "content-encoding": "identity",
                             "x-sample-rate": "24000", "x-channels": "1"}, (b"", pcm[:2], b"", pcm[2:]))
    captured, metrics = driver.collect(StubClient(response), "http://speech.invalid", b"{}", 48000)
    assert captured == pcm
    assert [record["bytes"] for record in metrics["arrivals"]] == [2, len(pcm)]


def test_capture_rejects_a_content_length_that_disagrees_with_the_received_bytes():
    pcm = case_pcm(1)
    response = StubResponse({"content-type": "application/octet-stream",
                             "content-length": str(len(pcm) + 2)}, (pcm,))
    client = StubClient(response)
    with pytest.raises(driver.CaptureFailure) as failure:
        driver.collect(client, "http://speech.invalid/", b"{}", 48000)
    assert "Response Content-Length disagrees with received PCM bytes" in str(failure.value)
    method, url, content, headers = client.calls[0]
    assert (method, url, content) == ("POST", "http://speech.invalid/v1/audio/speech", b"{}")
    assert headers == {"Content-Type": "application/json", "Accept-Encoding": "identity"}


def test_run_measures_scores_and_persists_a_complete_capture(tmp_path, asr):
    output_root = tmp_path / "audio-root"
    output_root.mkdir()
    config = build_assets(tmp_path, output_root=output_root)
    baseline = config["performance_baseline"]["output_throughput"]
    out = tmp_path / "out"
    out.mkdir()
    with SpeechService() as service:
        driver.preflight(config, out)
        summary = driver.run(config, service.url, out)

    # The warmup is requested but excluded from the timed window, the scored set, and the receipts.
    assert len(service.requests) == len(CASES) + 1
    assert service.bodies()[0] == expected_body(config, 0, tmp_path)
    assert service.bodies()[1:] == [expected_body(config, index, tmp_path) for index in range(len(CASES))]
    assert summary["gate"] == {"passed": True, "accuracy": 1, "wer_percent": REFERENCE_WER_PERCENT,
                              "wer_limit_percent": 10.0, "count": len(CASES)}
    assert summary["protocol"] == protocol.PROTOCOL
    assert summary["cases_sha256"] == config["tts_benchmark"]["cases"]["sha256"]
    performance = summary["performance"]
    assert performance["throughput_unit"] == protocol.UNIT
    assert performance["reference_audio_seconds"] == REFERENCE_SECONDS
    assert performance["output_throughput"] == REFERENCE_SECONDS / performance["wall_time_sec"]
    assert performance["actual_audio_seconds"] == len(CASES) * len(case_pcm(0)) / 48000
    assert (performance["completed"], performance["concurrency"], performance["rounds"]) == (len(CASES), 1, 1)
    assert performance["request_success_rate"] == 1
    for metric in ("ttfp_ms", "e2e_ms", "rtf"):
        assert 0 < performance[f"{metric}_p50"] <= performance[f"{metric}_p99"]

    measurements = json.loads((out / "tts-c1-measurements.json").read_text())
    assert [row["id"] for row in measurements] == [case["id"] for case in CASES]
    assert performance["wall_time_sec"] >= sum(row["e2e_ms"] for row in measurements) / 1000

    audio_dir = Path(summary["audio_dir"])
    assert audio_dir.parent == output_root and len(audio_dir.name) == 32
    assert json.loads((out / "tts-c1-output-location.json").read_text()) == {"audio_dir": str(audio_dir)}
    assert sorted(path.name for path in audio_dir.iterdir()) == sorted(
        ["benchmark-summary.json", "measurements.json", "warmup.json", "warmup.wav"]
        + [f"{case['id']}.wav" for case in CASES])
    for index, case in enumerate(CASES):
        with wave.open(str(audio_dir / f"{case['id']}.wav"), "rb") as stream:
            assert stream.readframes(stream.getnframes()) == case_pcm(index)
    with wave.open(str(audio_dir / "warmup.wav"), "rb") as stream:
        assert stream.readframes(stream.getnframes()) == case_pcm(0)
    assert json.loads((audio_dir / "warmup.json").read_text())["audio_seconds"] == len(case_pcm(0)) / 48000
    assert json.loads((audio_dir / "measurements.json").read_text()) == measurements
    for row in measurements:
        assert row["audio_path"] == str(audio_dir / f"{row['id']}.wav")
        assert row["audio_sha256"] == sha256(Path(row["audio_path"]))

    scored = [json.loads(line) for line in (out / "tts-c1-wer.jsonl").read_text().splitlines()]
    assert [row["audio_sha256"] for row in scored] == [row["audio_sha256"] for row in measurements]
    assert json.loads((out / "benchmark-summary.json").read_text()) == summary
    assert json.loads((audio_dir / "benchmark-summary.json").read_text()) == summary
    assert json.loads((out / "gate-result.json").read_text()) == summary["gate"]
    rewards = protocol.rewards(summary, baseline)
    assert rewards["performance_score"] == performance["output_throughput"] / baseline
    assert rewards["reward"] == rewards["performance_score"] and rewards["calibration_only"] == 0


def test_run_reports_a_failed_gate_above_the_wer_limit(tmp_path, asr):
    config = build_assets(tmp_path, wer_limit=1.0)
    out = tmp_path / "out"
    out.mkdir()
    with SpeechService() as service:
        driver.preflight(config, out)
        summary = driver.run(config, service.url, out)
    assert summary["gate"] == {"passed": False, "accuracy": 0, "wer_percent": REFERENCE_WER_PERCENT,
                               "wer_limit_percent": 1.0, "count": len(CASES)}
    assert json.loads((out / "gate-result.json").read_text())["accuracy"] == 0
    assert protocol.rewards(summary, config["performance_baseline"]["output_throughput"])["reward"] == 0.0


def test_run_scores_a_calibration_capture_without_a_baseline(tmp_path, asr):
    config = build_assets(tmp_path, calibration=True)
    out = tmp_path / "out"
    out.mkdir()
    with SpeechService() as service:
        driver.preflight(config, out)
        summary = driver.run(config, service.url, out)
    rewards = protocol.rewards(summary, config["performance_baseline"]["output_throughput"])
    assert rewards["calibration_only"] == 1 and rewards["reward"] == 1
    assert "performance_score" not in rewards


def test_run_stores_audio_under_a_fresh_directory_per_run(tmp_path, asr):
    output_root = tmp_path / "audio-root"
    config = build_assets(tmp_path, output_root=output_root)
    directories = []
    with SpeechService():
        pass
    with SpeechService() as service:
        for name in ("first", "second"):
            out = tmp_path / name
            out.mkdir()
            driver.preflight(config, out)
            directories.append(driver.run(config, service.url, out)["audio_dir"])
    assert len(set(directories)) == 2
    assert {Path(directory).parent for directory in directories} == {output_root}


def test_run_without_an_output_root_writes_under_the_verifier_directory(tmp_path, asr):
    config = build_assets(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    with SpeechService() as service:
        driver.preflight(config, out)
        summary = driver.run(config, service.url, out)
    assert Path(summary["audio_dir"]).parent == out / "tts-c1-output"


def test_run_requires_a_matching_preflight_receipt(tmp_path, asr):
    config = build_assets(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    with SpeechService() as service:
        with pytest.raises(FileNotFoundError):
            driver.run(config, service.url, out)
        driver.preflight(config, out)
        drifted = json.loads(json.dumps(config))
        drifted["tts_benchmark"]["wer_limit_percent"] = 9.0
        with pytest.raises(ValueError, match="Missing matching CPU scoring preflight receipt"):
            driver.run(drifted, service.url, out)
        receipt = json.loads((out / "tts-c1-preflight.json").read_text())
        receipt["passed"] = "yes"
        driver.save(out / "tts-c1-preflight.json", receipt)
        with pytest.raises(ValueError, match="Missing matching CPU scoring preflight receipt"):
            driver.run(config, service.url, out)
    assert not (out / "benchmark-summary.json").exists()
    assert len(service.requests) == 0


def test_run_keeps_completed_measurements_when_a_capture_fails(tmp_path, asr):
    config = build_assets(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    # Request 0 is the warmup, so index 3 is the third scored case.
    failing = lambda request, index: Reply(status=503) if index == 3 else pcm_reply(request, index)
    with SpeechService(failing) as service:
        driver.preflight(config, out)
        with pytest.raises(driver.CaptureFailure):
            driver.run(config, service.url, out)
    assert len(service.requests) == 4, "the failed case is not retried and the next case is not attempted"
    audio_dir = Path(json.loads((out / "tts-c1-output-location.json").read_text())["audio_dir"])
    assert sorted(path.name for path in audio_dir.iterdir()) == [
        "c1.wav", "c2.wav", "c3.failed.json", "c3.failed.pcm", "measurements.json", "warmup.json", "warmup.wav"]
    assert (audio_dir / "c3.failed.pcm").read_bytes() == b""
    assert json.loads((audio_dir / "c3.failed.json").read_text())["status"] == 503
    failure = json.loads((out / "tts-c1-failure.json").read_text())
    assert failure["id"] == "c3" and failure["audio_dir"] == str(audio_dir) and failure["status"] == 503
    measurements = json.loads((out / "tts-c1-measurements.json").read_text())
    assert [row["id"] for row in measurements] == ["c1", "c2"]
    for name in ("benchmark-summary.json", "gate-result.json", "tts-c1-wer.jsonl"):
        assert not (out / name).exists()


def test_run_stops_before_timing_when_the_warmup_fails(tmp_path, asr):
    config = build_assets(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    with SpeechService(lambda request, index: Reply(status=500)) as service:
        driver.preflight(config, out)
        with pytest.raises(driver.CaptureFailure):
            driver.run(config, service.url, out)
    assert len(service.requests) == 1
    audio_dir = Path(json.loads((out / "tts-c1-output-location.json").read_text())["audio_dir"])
    assert sorted(path.name for path in audio_dir.iterdir()) == ["warmup.failed.json", "warmup.failed.pcm"]
    assert json.loads((out / "tts-c1-failure.json").read_text())["id"] == "warmup"
    assert not (out / "tts-c1-measurements.json").exists()


def test_the_packaged_import_is_the_published_payload(tmp_path):
    """The driver ships twice: as a package module for the repository and as a flat remote payload."""
    from verify.tts import tts_c1_eval as packaged

    assert Path(packaged.__file__).read_bytes() == Path(driver.__file__).read_bytes()
    assert packaged.PACKAGES == driver.PACKAGES
    assert packaged.protocol.PROTOCOL == protocol.PROTOCOL == "tts-c1-wer/1"
    assert packaged.protocol.UNIT == protocol.UNIT


def write_scoring_site(root: Path) -> Path:
    """Materialize the scoring stand-ins and their version metadata for a subprocess run."""
    site = root / "site"
    (site / "zhon").mkdir(parents=True)
    (site / "zhon" / "__init__.py").write_text("")
    (site / "zhon" / "hanzi.py").write_text(f"punctuation = {HANZI_PUNCTUATION!r}\n")
    (site / "zhconv.py").write_text("\n".join(["import builtins", inspect.getsource(to_simplified),
                                               "convert = to_simplified"]) + "\n")
    (site / "jiwer.py").write_text(inspect.getsource(word_measures) + "\ncompute_measures = word_measures\n")
    (site / "funasr.py").write_text("\n".join([
        "import wave", f"CASES = {CASES!r}", inspect.getsource(case_pcm), inspect.getsource(transcripts),
        inspect.getsource(FakeAsrModel),
        "def AutoModel(**kwargs):", "    return FakeAsrModel(transcripts(), **kwargs)"]) + "\n")
    for name, version in driver.PACKAGES.items():
        metadata = site / f"{name}-{version}.dist-info"
        metadata.mkdir()
        (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    return site


def test_the_command_line_entry_point_runs_the_preflight_then_the_scored_run(tmp_path):
    """Invoke the published payload the way the verifier does: three positional arguments, no stubs."""
    config = build_assets(tmp_path)
    config_path = tmp_path / "verifier-config.json"
    write_json(config_path, config)
    out = tmp_path / "logs" / "verifier"
    environment = {**os.environ, "PYTHONPATH": str(write_scoring_site(tmp_path)), "PYTHONDONTWRITEBYTECODE": "1"}
    with SpeechService() as service:
        for endpoint in ("preflight", service.url):
            completed = subprocess.run([sys.executable, str(Path(driver.__file__)), str(config_path),
                                        endpoint, str(out)], capture_output=True, text=True, env=environment)
            assert completed.returncode == 0, completed.stderr
    assert json.loads((out / "tts-c1-preflight.json").read_text())["wer_percent"] == REFERENCE_WER_PERCENT
    assert json.loads((out / "benchmark-summary.json").read_text())["gate"]["passed"] is True
    assert len(service.requests) == len(CASES) + 1


def test_main_dispatches_the_preflight_and_the_scored_run(tmp_path, asr, monkeypatch):
    config = build_assets(tmp_path)
    config_path = tmp_path / "verifier-config.json"
    write_json(config_path, config)
    out = tmp_path / "logs" / "verifier"
    with SpeechService() as service:
        monkeypatch.setattr(sys, "argv", ["tts_c1_eval.py", str(config_path), "preflight", str(out)])
        driver.main()
        assert json.loads((out / "tts-c1-preflight.json").read_text())["passed"] is True
        assert not (out / "benchmark-summary.json").exists()
        monkeypatch.setattr(sys, "argv", ["tts_c1_eval.py", str(config_path), service.url, str(out)])
        driver.main()
    summary = json.loads((out / "benchmark-summary.json").read_text())
    assert summary["gate"]["wer_percent"] == REFERENCE_WER_PERCENT
    assert len(service.requests) == len(CASES) + 1
