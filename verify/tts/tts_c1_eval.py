"""Trusted CPU Driver for single-round C1 raw PCM TTS capture, Chinese WER, and CPU ASR preflight.

Arguments: CONFIG, ENDPOINT ("preflight" runs reference replay check only), OUT_DIR.
Example: /opt/tts-eval/bin/python3 tts_c1_eval.py config.json http://127.0.0.1:8000 /logs/verifier
Audio stays in memory during timing and is persisted after timing completes; failed requests are never retried.
"""
from __future__ import annotations

import ast
import base64
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import string
import sys
import time
import uuid
import wave

if __package__:
    from . import tts_c1_protocol as protocol
else:
    import tts_c1_protocol as protocol


PACKAGES = {"funasr": "1.4.15", "jiwer": "3.1.0", "zhon": "2.1.1", "zhconv": "1.4.3",
            "rapidfuzz": "3.14.6", "click": "8.5.0", "torch": "2.8.0", "transformers": "4.57.3",
            "soundfile": "0.13.1"}


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def dependencies(b: dict, out: Path) -> None:
    """Verify pinned ASR and WER packages are installed in the active evaluation environment."""
    actual = {key: importlib.metadata.version(key) for key in PACKAGES}
    for key, expected in PACKAGES.items():
        if actual[key].split("+")[0] != expected:
            raise ValueError(f"Scoring dependency drift: {key}={actual[key]} expected={expected}")
    save(out / "tts-c1-runtime.json", {"packages": actual, "asr_device": b["asr_device"],
                                       "python": sys.version, "pid": os.getpid()})
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")


def scorer(b: dict):
    from funasr import AutoModel
    from jiwer import compute_measures
    from zhon.hanzi import punctuation
    # Execute only the SHA-pinned official pure normalization/WER function, not its CLI or downloader.
    source = protocol.asset(b["scorer"])
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "process_one"]
    if len(functions) != 1:
        raise ValueError("Official scorer must define exactly one process_one function")
    namespace = {"compute_measures": compute_measures, "punctuation_all": punctuation + string.punctuation, "lang": "zh"}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    model = AutoModel(model=str(Path(b["asr_weights"]["path"]).parent), device=b["asr_device"], disable_update=True)
    return model, namespace["process_one"]


def score(rows: list[dict], paths: list[Path], b: dict, output: Path) -> float:
    import zhconv
    model, process_one = scorer(b)
    results = []
    with output.open("x") as stream:
        for row, path in zip(rows, paths, strict=True):
            generated = model.generate(input=str(path), batch_size_s=300)
            transcript = zhconv.convert(generated[0]["text"], "zh-cn")
            truth, hyp, wer, subs, deletions, insertions = process_one(transcript, row["text"])
            result = {"id": row["id"], "truth": truth, "hypothesis": hyp, "wer": protocol.number(wer, "utterance_wer"),
                      "substitutions": subs, "deletions": deletions, "insertions": insertions,
                      "audio_sha256": protocol.sha256(path)}
            results.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(json.dumps({"stage": "score", "completed": len(results), "count": len(rows)}), flush=True)
    return sum(row["wer"] for row in results) / len(results) * 100


def preflight(config: dict, out: Path) -> None:
    b = protocol.validate(config)
    rows = protocol.load_assets(b)
    dependencies(b, out)
    measured = score(rows, [protocol.resolve_case_asset(row["oracle_audio_path"], b) for row in rows], b,
                     out / "tts-c1-reference-cpu.jsonl")
    expected = protocol.read_json(protocol.asset(b["reference"]))["metric"]["value"]
    # CPU driver must reproduce the frozen native reference WER on the same 202 audio files.
    if not math.isclose(measured, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"CPU ASR reference replay mismatch: {measured} != {expected}")
    save(out / "tts-c1-preflight.json", {"passed": True, "wer_percent": measured, "expected": expected,
                                         "count": len(rows), "config": config,
                                         "case_ids": [row["id"] for row in rows],
                                         "reference_audio_seconds": sum(row["oracle_audio_seconds"] for row in rows)})


def pcm_wav(pcm: bytes) -> bytes:
    if not pcm or len(pcm) % 2:
        raise ValueError("Empty or incomplete s16le PCM buffer")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(pcm)
    return buffer.getvalue()


class CaptureFailure(ValueError):
    """Deterministic HTTP/PCM failure carrying received bytes for diagnostics without retry."""

    def __init__(self, observation: dict, cause: Exception):
        super().__init__(str(cause))
        self.pcm = bytes(observation.get("pcm", b""))
        self.details = {key: value for key, value in observation.items() if key != "pcm"}
        self.details["error"] = f"{type(cause).__name__}: {cause}"


def collect(client, endpoint: str, payload: bytes, max_bytes: int) -> tuple[bytes, dict]:
    import httpx
    observation = {}
    try:
        return _collect(client, endpoint, payload, max_bytes, observation)
    except (httpx.HTTPError, ValueError) as error:
        raise CaptureFailure(observation, error) from error


def _collect(client, endpoint: str, payload: bytes, max_bytes: int, observation: dict) -> tuple[bytes, dict]:
    start = time.perf_counter()
    pcm = bytearray()
    arrivals = []
    observation.update(pcm=pcm, arrivals=arrivals)
    with client.stream("POST", endpoint.rstrip("/") + "/v1/audio/speech", content=payload,
                       headers={"Content-Type": "application/json", "Accept-Encoding": "identity"}) as response:
        observation.update(status=response.status_code, headers=dict(response.headers))
        response.raise_for_status()
        mime = response.headers.get("content-type", "").split(";", 1)[0].lower()
        if mime not in ("application/octet-stream", "audio/pcm", "audio/raw"):
            raise ValueError(f"Expected raw PCM content-type, got {mime}")
        if response.headers.get("content-encoding", "identity") != "identity":
            raise ValueError("Compressed PCM transport is not accepted")
        for key, expected in (("x-sample-rate", "24000"), ("x-channels", "1")):
            if key in response.headers and response.headers[key] != expected:
                raise ValueError(f"Response header {key} mismatch")
        for chunk in response.iter_raw():
            if not chunk:
                continue
            pcm.extend(chunk)
            arrivals.append({"elapsed_sec": time.perf_counter() - start, "bytes": len(pcm)})
            if len(pcm) > max_bytes:
                raise ValueError("Generated audio exceeded max_audio_sec limit")
        if "content-length" in response.headers and int(response.headers["content-length"]) != len(pcm):
            raise ValueError("Response Content-Length disagrees with received PCM bytes")
    elapsed = time.perf_counter() - start
    if not pcm or len(pcm) % 2:
        raise ValueError("Empty or incomplete PCM response")
    return bytes(pcm), {"ttfp_ms": arrivals[0]["elapsed_sec"] * 1000, "e2e_ms": elapsed * 1000,
                        "audio_seconds": len(pcm) / 48000, "rtf": elapsed / (len(pcm) / 48000), "arrivals": arrivals}


def run(config: dict, endpoint: str, out: Path) -> dict:
    import httpx
    import numpy as np
    b = protocol.validate(config)
    pre = protocol.read_json(out / "tts-c1-preflight.json")
    if pre["passed"] is not True or pre["config"] != config:
        raise ValueError("Missing matching CPU scoring preflight receipt")
    rows = protocol.load_assets(b)
    dependencies(b, out)
    output_root = Path(b["output_root"]) if b.get("output_root") else (out / "tts-c1-output")
    output_root.mkdir(parents=True, exist_ok=True)
    audio_dir = output_root / uuid.uuid4().hex
    audio_dir.mkdir(parents=True, exist_ok=False)
    save(out / "tts-c1-output-location.json", {"audio_dir": str(audio_dir)})
    payloads = []
    for row in rows:
        reference = protocol.resolve_case_asset(row["reference_audio_path"], b).read_bytes()
        payloads.append(json.dumps({**b["request"], "input": row["text"], "ref_text": row["ref_text"],
                                   "ref_audio": "data:audio/wav;base64," + base64.b64encode(reference).decode()}).encode())
    outputs, measurements = [], []
    paths = []

    def request(client, payload: bytes, name: str):
        try:
            return collect(client, endpoint, payload, int(b["max_audio_sec"] * 48000))
        except CaptureFailure as failure:
            (audio_dir / (name + ".failed.pcm")).write_bytes(failure.pcm)
            save(audio_dir / (name + ".failed.json"), failure.details)
            save(out / "tts-c1-failure.json", {"id": name, "audio_dir": str(audio_dir), **failure.details})
            raise

    with httpx.Client(timeout=b["request_timeout_sec"], trust_env=False, follow_redirects=False) as client:
        warm_pcm, warm_metrics = request(client, payloads[0], "warmup")
        (audio_dir / "warmup.wav").write_bytes(pcm_wav(warm_pcm))
        save(audio_dir / "warmup.json", warm_metrics)
        start = time.perf_counter()
        try:
            for row, payload in zip(rows, payloads, strict=True):
                pcm, metrics = request(client, payload, row["id"])
                outputs.append(pcm)
                measurements.append({"id": row["id"], **metrics})
        finally:
            duration = time.perf_counter() - start
            for pcm, measurement in zip(outputs, measurements, strict=True):
                path = audio_dir / (measurement["id"] + ".wav")
                path.write_bytes(pcm_wav(pcm))
                measurement.update(audio_path=str(path), audio_sha256=protocol.sha256(path))
                paths.append(path)
            save(out / "tts-c1-measurements.json", measurements)
            save(audio_dir / "measurements.json", measurements)
    wer = score(rows, paths, b, out / "tts-c1-wer.jsonl")
    seconds = sum(row["oracle_audio_seconds"] for row in rows)
    perf = {"throughput_unit": protocol.UNIT, "output_throughput": seconds / duration,
            "reference_audio_seconds": seconds, "wall_time_sec": duration,
            "actual_audio_seconds": sum(m["audio_seconds"] for m in measurements),
            "request_success_rate": 1, "completed": len(rows), "concurrency": 1, "rounds": 1}
    for metric in ("ttfp_ms", "e2e_ms", "rtf"):
        for percentile in (50, 99):
            perf[f"{metric}_p{percentile}"] = float(np.percentile([m[metric] for m in measurements], percentile))
    summary = {"protocol": protocol.PROTOCOL,
               "gate": {"passed": wer <= b["wer_limit_percent"], "accuracy": int(wer <= b["wer_limit_percent"]),
                        "wer_percent": wer, "wer_limit_percent": b["wer_limit_percent"], "count": len(rows)},
               "performance": perf, "audio_dir": str(audio_dir), "cases_sha256": b["cases"]["sha256"]}
    protocol.rewards(summary, config["performance_baseline"]["output_throughput"])
    save(audio_dir / "benchmark-summary.json", summary)
    save(out / "benchmark-summary.json", summary)
    save(out / "gate-result.json", summary["gate"])
    return summary


def main() -> None:
    config = protocol.read_json(Path(sys.argv[1]))
    endpoint, out = sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    if endpoint == "preflight":
        preflight(config, out)
    else:
        run(config, endpoint, out)


if __name__ == "__main__":
    main()
