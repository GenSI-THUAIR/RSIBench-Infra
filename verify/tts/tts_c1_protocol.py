"""Validate single-round C1 Chinese TTS content-consistency protocol and trusted measurements.

Imported by schemas, InferVerifier, and the standalone TTS evaluator; has no GPU/ASR dependencies.
Calibration mode explicitly omits a performance baseline; scoring mode requires a positive baseline.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


PROTOCOL = "tts-c1-wer/1"
UNIT = "reference-audio-seconds/s"


def number(value: Any, label: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{label} must be {'positive' if positive else 'non-negative'}")
    return float(value)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    def reject(value):
        raise ValueError(f"JSON does not allow {value}")
    data = json.loads(path.read_text(), parse_constant=reject)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a JSON object")
    return data


def asset(spec: dict) -> Path:
    path = Path(spec["path"])
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Trusted asset SHA-256 mismatch: {path}")
    return path


def _validate_sha_ref(ref: Any, key: str) -> None:
    if not isinstance(ref, dict):
        raise ValueError(f"{key} must be a mapping")
    path = Path(ref["path"])
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{key}.path must be an absolute normalized path")
    digest = ref["sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"{key}.sha256 is invalid")


def validate(config: dict) -> dict:
    b = config["tts_benchmark"]
    if config["gate"]["kind"] != "tts-c1-wer" or b["protocol"] != PROTOCOL:
        raise ValueError("TTS C1 gate/protocol mismatch")
    if config["gate"]["center"] != 1 or config["gate"]["tolerance"] != 0:
        raise ValueError("TTS C1 requires a binary pass/fail gate (center=1, tolerance=0)")
    if b["concurrency"] != 1 or b["rounds"] != 1 or b["warmup_requests"] != 1:
        raise ValueError("TTS C1 fixes concurrency=1, rounds=1, warmup_requests=1")
    if type(b["case_count"]) is not int or b["case_count"] <= 0:
        raise ValueError("case_count must be a positive integer")
    for key in ("wer_limit_percent", "request_timeout_sec", "run_timeout_sec", "max_audio_sec"):
        number(b[key], key, positive=True)
    for key in ("cases", "reference", "scorer", "asr_weights"):
        _validate_sha_ref(b[key], key)
    if "dependencies" in b and b["dependencies"] is not None:
        _validate_sha_ref(b["dependencies"], "dependencies")
    request = b["request"]
    if request["response_format"] != "pcm" or request["stream_format"] != "audio" or request["speed"] != 1:
        raise ValueError("Timing transport contract requires raw PCM streaming at speed=1.0")
    if any(k in request for k in ("input", "ref_text", "ref_audio")):
        raise ValueError("Request text and reference audio must come from the frozen manifest")
    if request["model"] != config["served_model_name"]:
        raise ValueError("request.model must match served_model_name")
    if b["asr_device"] != "cpu":
        raise ValueError("Trusted C1 driver runs CPU ASR only")
    if "asset_root" in b and b["asset_root"] is not None:
        root = Path(b["asset_root"])
        if not root.is_absolute() or ".." in root.parts:
            raise ValueError("asset_root must be an absolute normalized path")
    if "output_root" in b and b["output_root"] is not None:
        output = Path(b["output_root"])
        if not output.is_absolute() or ".." in output.parts:
            raise ValueError("output_root must be an absolute normalized path")
    baseline = config["performance_baseline"]["output_throughput"]
    calibration = b.get("calibration_only", False)
    if type(calibration) is not bool:
        raise ValueError("calibration_only must be a boolean")
    if calibration:
        if baseline is not None:
            raise ValueError("Calibration mode cannot populate a synthetic performance baseline")
    else:
        number(baseline, "baseline", positive=True)
    return b


def resolve_case_asset(rel_path: str, b: dict) -> Path:
    """Resolve a case-relative audio path under asset_root (or the cases.json directory)."""
    suffix = Path(rel_path)
    if not rel_path or suffix.is_absolute() or ".." in suffix.parts:
        raise ValueError(f"Asset path must be a normalized relative path: {rel_path!r}")
    base = Path(b["asset_root"]) if b.get("asset_root") else Path(b["cases"]["path"]).parent
    resolved = base / suffix
    return resolved


def load_assets(b: dict) -> list[dict]:
    document = read_json(asset(b["cases"]))
    reference = read_json(asset(b["reference"]))
    asset(b["scorer"])
    asset(b["asr_weights"])
    if b.get("dependencies") is not None:
        asset(b["dependencies"])
    rows = document["cases"]
    if document["language"] != "zh" or reference["language"] != "zh":
        raise ValueError("Current protocol evaluates Chinese cases only")
    if len(rows) != b["case_count"] or document["count"] != len(rows) or reference["case_count"] != len(rows):
        raise ValueError("Frozen case count mismatch")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate case ID in manifest")
    for row in rows:
        if not row["id"] or Path(row["id"]).name != row["id"] or row["id"] in (".", ".."):
            raise ValueError("Case id cannot contain path separators")
        if not row["text"].strip() or not row["ref_text"].strip():
            raise ValueError("Case text and ref_text must be non-empty")
        number(row["oracle_audio_seconds"], "oracle_audio_seconds", positive=True)
        ref_audio = resolve_case_asset(row["reference_audio_path"], b)
        oracle_audio = resolve_case_asset(row["oracle_audio_path"], b)
        if not ref_audio.is_file():
            raise FileNotFoundError(ref_audio)
        if sha256(oracle_audio) != row["oracle_audio_sha256"]:
            raise ValueError(f"Native oracle audio SHA-256 mismatch: {oracle_audio}")
    return rows


def rewards(summary: dict, baseline: float | None) -> dict:
    if summary["protocol"] != PROTOCOL:
        raise ValueError("Measurement protocol mismatch")
    gate, perf = summary["gate"], summary["performance"]
    wer = number(gate["wer_percent"], "WER")
    limit = number(gate["wer_limit_percent"], "wer_limit_percent", positive=True)
    if type(gate["passed"]) is not bool or gate["passed"] != (wer <= limit):
        raise ValueError("WER and gate pass verdict disagree")
    if perf["throughput_unit"] != UNIT or perf["request_success_rate"] != 1:
        raise ValueError("Formal measurement requires 100% request success and matching throughput unit")
    if type(perf["completed"]) is not int or perf["completed"] != gate["count"] or perf["completed"] <= 0:
        raise ValueError("Scored case count and completed request count disagree")
    duration = number(perf["wall_time_sec"], "wall_time_sec", positive=True)
    seconds = number(perf["reference_audio_seconds"], "reference_audio_seconds", positive=True)
    throughput = number(perf["output_throughput"], "output_throughput", positive=True)
    if not math.isclose(throughput, seconds / duration, rel_tol=1e-12):
        raise ValueError("Throughput disagrees with reference_audio_seconds / wall_time_sec")
    result = {"reward": int(gate["passed"]), "deploy_success": 1,
              "gate_accuracy": int(gate["passed"]), "accuracy_within_tolerance": int(gate["passed"]),
              "wer_percent": wer, "output_throughput": throughput, "request_success_rate": 1,
              "benchmark_wall_time_sec": duration, "calibration_only": int(baseline is None)}
    for key in ("ttfp_ms_p50", "ttfp_ms_p99", "e2e_ms_p50", "e2e_ms_p99", "rtf_p50", "rtf_p99"):
        result[key] = number(perf[key], key, positive=True)
    if baseline is not None:
        result["performance_score"] = number(throughput / number(baseline, "baseline", positive=True), "performance_score", positive=True)
        result["reward"] = result["performance_score"] if gate["passed"] else 0.0
    return result
