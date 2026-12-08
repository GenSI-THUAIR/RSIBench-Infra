"""Evaluate quality and latency of an OpenAI-compatible synchronous video generation service.

Arguments passed from ``clean_benchmark.py``: service endpoint, reference MP4 or
manifest, output directory, and ``verifier-config.json``.

Example:
    python3 clean_benchmark.py http://[::1]:8000 reference.mp4 out verifier-config.json
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, cast


def _mapping(value: object, name: str) -> Mapping[str, object]:
    """Validate and return a JSON object mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return cast(Mapping[str, object], value)


def _form_value(value: object) -> str:
    """Encode one request field as a multipart form text value."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"Unsupported multipart field type: {type(value).__name__}")


def _run_request(
    endpoint: str,
    endpoint_path: str,
    request: Mapping[str, object],
    output_path: Path,
    timeout_sec: int,
) -> float:
    """Call the synchronous video endpoint and return client end-to-end latency in seconds."""
    if not endpoint_path.startswith("/"):
        raise ValueError("video_benchmark.endpoint_path must start with /")
    command = [
        "curl",
        "--noproxy",
        "*",
        "--fail-with-body",
        "--silent",
        "--show-error",
        "--max-time",
        str(timeout_sec),
        "--request",
        "POST",
        f"{endpoint}{endpoint_path}",
    ]
    for key, value in request.items():
        command.extend(("--form-string", f"{key}={_form_value(value)}"))
    command.extend(("--output", str(output_path)))
    started_at = time.perf_counter()
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_sec + 30,
        check=False,
    )
    elapsed = time.perf_counter() - started_at
    if completed.returncode != 0:
        body = output_path.read_text(errors="replace") if output_path.exists() else ""
        raise RuntimeError(
            f"Video request failed (rc={completed.returncode}): "
            f"{completed.stderr.strip()} {body[:1000]}"
        )
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("Video request succeeded but returned an empty file")
    return elapsed


def _probe_media(path: Path) -> dict[str, object]:
    """Read MP4 container and stream metadata via ffprobe."""
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    value = json.loads(output)
    if not isinstance(value, dict):
        raise TypeError(f"ffprobe output for {path} is not a JSON object")
    return value


def _stream(probe: Mapping[str, object], stream_type: str) -> Mapping[str, object]:
    """Return the first stream of the requested type from ffprobe output."""
    streams = probe.get("streams")
    if not isinstance(streams, list):
        raise TypeError("ffprobe output missing streams")
    for stream in streams:
        if isinstance(stream, Mapping) and stream.get("codec_type") == stream_type:
            return cast(Mapping[str, object], stream)
    raise ValueError(f"Generated media is missing a {stream_type} stream")


def _media_contract(
    probe: Mapping[str, object],
    request: Mapping[str, object],
    quality: Mapping[str, object],
) -> dict[str, object]:
    """Verify video codec, resolution, frame rate, and audio format against task config."""
    video = _stream(probe, "video")
    audio = _stream(probe, "audio")
    fps = float(Fraction(str(video["r_frame_rate"])))
    checks = {
        "video_codec": str(video.get("codec_name"))
        == str(quality["expected_video_codec"]),
        "audio_codec": str(audio.get("codec_name"))
        == str(quality["expected_audio_codec"]),
        "width": int(cast(Any, video["width"])) == int(cast(Any, request["width"])),
        "height": int(cast(Any, video["height"])) == int(cast(Any, request["height"])),
        "fps": abs(fps - float(cast(Any, quality["expected_fps"]))) < 0.01,
        "audio_sample_rate": int(cast(Any, audio["sample_rate"]))
        == int(cast(Any, quality["expected_audio_sample_rate"])),
        "audio_channels": int(cast(Any, audio["channels"]))
        == int(cast(Any, quality["expected_audio_channels"])),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "video": dict(video),
        "audio": dict(audio),
        "format": probe.get("format", {}),
    }


def _decode_video(path: Path) -> object:
    """Decode the first video stream into uint8 ``[frames, height, width, 3]``."""
    import av
    import numpy as np

    container = av.open(str(path))
    try:
        frames = [
            frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)
        ]
    finally:
        container.close()
    if not frames:
        raise ValueError(f"{path} has no decodable video frames")
    return np.stack(frames)


def _video_metrics(
    reference_path: Path, output_path: Path, *, temporal: bool = False
) -> dict[str, float | int]:
    """Compute full-frame PSNR and AlexNet LPIPS against the reference video."""
    import lpips
    import numpy as np
    import torch

    reference = cast(Any, _decode_video(reference_path))
    candidate = cast(Any, _decode_video(output_path))
    if reference.shape != candidate.shape:
        raise ValueError(
            f"Reference and candidate video shape mismatch: {reference.shape} != {candidate.shape}"
        )
    reference_float = reference.astype(np.float32) / 255.0
    candidate_float = candidate.astype(np.float32) / 255.0
    difference = candidate_float - reference_float
    mse = float(np.mean(np.square(difference), dtype=np.float64))
    psnr = math.inf if mse == 0 else 10.0 * math.log10(1.0 / mse)

    # Match upstream compute_lpips_video: scale [0,1] -> [-1,1] per frame and average.
    metric = lpips.LPIPS(net="alex", verbose=False).eval()
    lpips_sum = 0.0
    lpips_worst = 0.0
    batch_size = 4
    with torch.inference_mode():
        for start in range(0, len(reference_float), batch_size):
            stop = min(start + batch_size, len(reference_float))
            reference_tensor = (
                torch.from_numpy(reference_float[start:stop].copy())
                .permute(0, 3, 1, 2)
                .mul(2.0)
                .sub(1.0)
            )
            candidate_tensor = (
                torch.from_numpy(candidate_float[start:stop].copy())
                .permute(0, 3, 1, 2)
                .mul(2.0)
                .sub(1.0)
            )
            values = metric(reference_tensor, candidate_tensor)
            lpips_sum += float(values.sum().item())
            lpips_worst = max(lpips_worst, float(values.max().item()))
    result = {
        "frame_count": len(reference_float),
        "psnr_db": psnr if math.isfinite(psnr) else 100.0,
        "lpips": lpips_sum / len(reference_float),
    }
    if temporal:
        result.update(_temporal_metrics(reference_float, candidate_float))
        result["lpips_worst_frame"] = lpips_worst
    return result


def _temporal_metrics(reference: Any, candidate: Any) -> dict[str, float]:
    """Compute frame-to-frame temporal difference MAE and motion ratio on [0,1] RGB arrays."""
    import numpy as np

    if reference.shape != candidate.shape or len(reference) < 2:
        raise ValueError("Temporal quality requires matching shapes and at least 2 frames")
    ref_delta = np.diff(reference, axis=0)
    out_delta = np.diff(candidate, axis=0)
    errors = np.mean(np.abs(out_delta - ref_delta), axis=(1, 2, 3), dtype=np.float64)
    ref_motion = float(np.mean(np.abs(ref_delta), dtype=np.float64))
    out_motion = float(np.mean(np.abs(out_delta), dtype=np.float64))
    if not math.isfinite(ref_motion) or ref_motion <= 0:
        raise ValueError("Video-only reference must have finite non-zero motion; static clips are invalid")
    return {
        "temporal_delta_mae": float(np.mean(errors)),
        "temporal_delta_worst": float(np.max(errors)),
        "motion_ratio": out_motion / ref_motion,
    }


def _decode_audio(path: Path) -> object:
    """Decode the first audio stream as a 32 kHz stereo float32 numpy array."""
    import numpy as np

    payload = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ar",
            "32000",
            "-ac",
            "2",
            "pipe:1",
        ]
    )
    audio = np.frombuffer(payload, dtype=np.float32)
    if audio.size == 0 or audio.size % 2:
        raise ValueError(f"Decoded audio from {path} is empty or not stereo")
    return audio.reshape(-1, 2)


def _audio_metrics(reference_path: Path, output_path: Path) -> dict[str, float | int]:
    """Compute multi-resolution STFT cosine similarity and RMS ratio against reference audio."""
    import numpy as np
    import torch

    reference = cast(Any, _decode_audio(reference_path))
    candidate = cast(Any, _decode_audio(output_path))
    if reference.shape != candidate.shape:
        raise ValueError(
            f"Reference and candidate audio shape mismatch: {reference.shape} != {candidate.shape}"
        )
    sample_count = len(reference)
    if not sample_count:
        raise ValueError("Reference or candidate video has no comparable audio samples")
    reference_tensor = torch.from_numpy(reference.T.copy())
    candidate_tensor = torch.from_numpy(candidate.T.copy())
    similarities: list[float] = []
    for n_fft in (512, 1024, 2048):
        window = torch.hann_window(n_fft)
        reference_magnitude = torch.stft(
            reference_tensor,
            n_fft=n_fft,
            hop_length=n_fft // 4,
            window=window,
            return_complex=True,
        ).abs()
        candidate_magnitude = torch.stft(
            candidate_tensor,
            n_fft=n_fft,
            hop_length=n_fft // 4,
            window=window,
            return_complex=True,
        ).abs()
        cosine = torch.nn.functional.cosine_similarity(
            reference_magnitude.flatten(1),
            candidate_magnitude.flatten(1),
            dim=1,
            eps=1e-12,
        )
        similarities.extend(float(value) for value in cosine)
    reference_rms = float(torch.sqrt(torch.mean(reference_tensor.square())))
    candidate_rms = float(torch.sqrt(torch.mean(candidate_tensor.square())))
    return {
        "sample_count_per_channel": sample_count,
        "spectral_cosine": float(np.mean(similarities)),
        "rms_ratio": 0.0 if reference_rms == 0 else candidate_rms / reference_rms,
    }


VIDEO_ONLY_THRESHOLDS = (
    "lpips_max", "lpips_worst_frame_max", "temporal_delta_mae_max",
    "temporal_delta_worst_max", "motion_ratio_min", "motion_ratio_max",
)
# prerecorded-replay denotes wrong-case/wrong-output replay; exact matches are audited separately.
VIDEO_NEGATIVE_FAMILIES = frozenset({
    "static-repeat", "frame-padding", "downscale-upscale", "reduced-steps",
    "cfg-disabled", "prompt-ignored", "seed-ignored", "prerecorded-replay",
})


def _sha256(path: Path) -> str:
    """Stream-hash a trusted asset file and return its SHA256 hex digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json_sha256(value: object) -> str:
    """Hash canonical JSON to bind the full evaluation protocol."""
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def validate_video_only(benchmark: Mapping[str, object]) -> None:
    """Validate explicit video-only protocol and reject unadmitted calibration before serving."""
    if benchmark["mode"] != "video-only":
        raise ValueError("Video-only protocol requires explicit mode=video-only")
    case_ids = benchmark["case_ids"]
    if not isinstance(case_ids, list) or len(case_ids) < 4 or any(
        not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", item)
        for item in case_ids
    ) or len(set(case_ids)) != len(case_ids):
        raise ValueError("video-only.case_ids must contain at least 4 unique safe request IDs")
    admission = _mapping(benchmark["calibration"], "video calibration")
    if admission["status"] != "admitted":
        raise ValueError("video-only calibration is pending/unadmitted; scoring forbidden")
    for name in ("reference_manifest_sha256",):
        if not re.fullmatch(r"[0-9a-f]{64}", str(benchmark[name])):
            raise ValueError(f"{name} must be a valid SHA256 hex digest")
    if not re.fullmatch(r"[0-9a-f]{64}", str(admission["sha256"])):
        raise ValueError("calibration.sha256 must be a valid SHA256 hex digest")
    if not Path(str(admission["path"])).is_absolute():
        raise ValueError("calibration.path must be an absolute path in the benchmark environment")
    identity = _mapping(benchmark["identity"], "video identity")
    for name in ("model_revision", "weights_manifest_sha256", "engine_commit",
                 "image_digest", "sampling", "metric_identity"):
        if not identity[name]:
            raise ValueError(f"video identity.{name} cannot be empty")
    quality = _mapping(benchmark["quality"], "video quality")
    for name in VIDEO_ONLY_THRESHOLDS:
        value = quality[name]
        if isinstance(value, bool) or not isinstance(value, (float, int)):
            raise TypeError(f"quality.{name} must be a calibrated numeric threshold")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"quality.{name} must be a finite non-negative number")
    if quality["motion_ratio_min"] <= 0 or quality["motion_ratio_min"] > quality["motion_ratio_max"]:
        raise ValueError("Motion ratio bounds must reject static videos and satisfy min <= max")
    for name in ("expected_fps", "expected_frame_count", "duration_tolerance_sec",
                 "timestamp_tolerance_sec"):
        value = float(cast(Any, quality[name]))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"quality.{name} must be a finite positive number")
    if quality["expected_frame_count"] < 2:
        raise ValueError("Video-only protocol requires at least 2 frames")
    if not quality["expected_video_codec"]:
        raise ValueError("expected_video_codec must be frozen")
    if any(str(key).startswith(("audio_", "expected_audio_")) for key in quality):
        raise ValueError("video-only does not accept audio gate parameters")
    request = _mapping(benchmark["request"], "video request")
    if "prompt" in request or "seed" in request:
        raise ValueError("Video-only shared request cannot include per-case prompt or seed")
    warmup = _mapping(benchmark["warmup"], "video warmup")
    if set(warmup) != {"prompt", "seed"} or not isinstance(warmup["prompt"], str) or not warmup["prompt"].strip() or type(warmup["seed"]) is not int:
        raise ValueError("video warmup must provide explicit independent prompt and integer seed")
    for key in ("width", "height", "num_frames", "fps", "num_inference_steps"):
        if float(cast(Any, request[key])) <= 0:
            raise ValueError(f"video request.{key} must be positive")
    if request["fps"] != quality["expected_fps"] or request["num_frames"] != quality["expected_frame_count"]:
        raise ValueError("Request fps/num_frames disagree with media quality contract")
    if int(cast(Any, benchmark["timeout_sec"])) <= 0 or int(cast(Any, benchmark["warmup_num_inference_steps"])) <= 0:
        raise ValueError("video timeout_sec and warmup_num_inference_steps must be positive")


def _quality_checks(metrics: Mapping[str, object], quality: Mapping[str, object]) -> dict[str, bool]:
    """Check perceptual and temporal metrics; NaN/Inf always fail."""
    checks = {}
    for metric, threshold in (
        ("lpips", "lpips_max"), ("lpips_worst_frame", "lpips_worst_frame_max"),
        ("temporal_delta_mae", "temporal_delta_mae_max"),
        ("temporal_delta_worst", "temporal_delta_worst_max"),
    ):
        value = float(cast(Any, metrics[metric]))
        checks[metric] = math.isfinite(value) and value <= float(cast(Any, quality[threshold]))
    motion = float(cast(Any, metrics["motion_ratio"]))
    checks["motion_ratio"] = math.isfinite(motion) and float(cast(Any, quality["motion_ratio_min"])) <= motion <= float(cast(Any, quality["motion_ratio_max"]))
    return checks


def _load_video_pool(path: Path, benchmark: Mapping[str, object]) -> list[dict[str, Any]]:
    """Verify trusted reference pool manifest and calibration receipt, returning the bound workset."""
    validate_video_only(benchmark)
    if _sha256(path) != benchmark["reference_manifest_sha256"]:
        raise ValueError("Reference manifest hash mismatch")
    manifest = _mapping(json.loads(path.read_text()), "reference manifest")
    if manifest["schema"] != "video-reference-pool/1" or manifest["identity"] != benchmark["identity"] or manifest["request"] != benchmark["request"]:
        raise ValueError("Reference pool is not bound to the same model, weights, sampling, or scoring dependencies")
    cases = manifest["cases"]
    if not isinstance(cases, list) or len(cases) < 4:
        raise ValueError("Frozen reference pool requires at least 4 cases with diverse prompts and seeds")
    ids, pairs = set(), set()
    resolved = []
    for item in cases:
        case = dict(_mapping(item, "reference case"))
        case_id = str(case["id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", case_id) or case_id in ids:
            raise ValueError("Invalid or duplicate reference case ID")
        ids.add(case_id)
        prompt, seed = case["prompt"], case["seed"]
        if not isinstance(prompt, str) or not prompt.strip() or type(seed) is not int:
            raise ValueError("Invalid reference case prompt or seed")
        pairs.add((prompt, seed))
        reference = (path.parent / str(case["reference"])).resolve()
        if not reference.is_relative_to(path.parent.resolve()) or _sha256(reference) != case["sha256"]:
            raise ValueError(f"Reference path escapes directory or content drift detected: {case_id}")
        case["reference_path"] = reference
        resolved.append(case)
    warmup = _mapping(benchmark["warmup"], "video warmup")
    if (warmup["prompt"], warmup["seed"]) in pairs:
        raise ValueError("Timed inputs cannot reuse warmup prompt/seed")
    if [case["id"] for case in resolved] != benchmark["case_ids"]:
        raise ValueError("Reference pool case IDs or ordering disagree with benchmark.case_ids")
    if len(pairs) != len(cases) or len({p for p, s in pairs}) < 2 or len({s for p, s in pairs}) < 2:
        raise ValueError("Frozen pool must have unique (prompt, seed) pairs with at least 2 prompts and 2 seeds")
    admission = _mapping(benchmark["calibration"], "calibration")
    receipt_path = Path(str(admission["path"]))
    if _sha256(receipt_path) != admission["sha256"]:
        raise ValueError("Calibration receipt hash mismatch")
    receipt = _mapping(json.loads(receipt_path.read_text()), "calibration receipt")
    protocol = {k: v for k, v in benchmark.items() if k != "calibration"}
    if receipt["schema"] != "video-calibration/1" or receipt["protocol_sha256"] != _json_sha256(protocol):
        raise ValueError("Calibration is not bound to the full protocol, thresholds, and reference manifest")
    families: dict[str, int] = {}
    run_ids = set()
    quality = _mapping(benchmark["quality"], "quality")
    for raw_run in receipt["runs"]:
        run = _mapping(raw_run, "calibration run")
        run_id, family = str(run["run_id"]), str(run["family"])
        if not run_id or run_id in run_ids:
            raise ValueError("Calibration run_id must be non-empty and unique")
        run_ids.add(run_id)
        report_path = (receipt_path.parent / str(run["report"])).resolve()
        if not report_path.is_relative_to(receipt_path.parent.resolve()) or _sha256(report_path) != run["sha256"]:
            raise ValueError("Calibration report escapes directory or hash mismatch")
        report = _mapping(json.loads(report_path.read_text()), "calibration report")
        if report["protocol_sha256"] != receipt["protocol_sha256"]:
            raise ValueError("Calibration report protocol hash mismatch")
        records = report["cases"]
        if not isinstance(records, list) or len(records) != len(ids) or {c["id"] for c in records} != ids:
            raise ValueError("Calibration report must cover the entire reference pool")
        passed = all(
            c["contract"]["passed"] is True and all(_quality_checks(c["video"], quality).values())
            for c in records
        )
        if family in ("baseline", "known-good"):
            if not passed:
                raise ValueError(f"Positive calibration control failed: {run_id}")
        elif family in VIDEO_NEGATIVE_FAMILIES:
            if passed:
                raise ValueError(f"Negative calibration control was not rejected by quality metrics: {run_id}")
        else:
            raise ValueError(f"Unknown calibration family: {family}")
        families[family] = families.get(family, 0) + 1
    if families.get("baseline", 0) < 3 or families.get("known-good", 0) < 1 or not VIDEO_NEGATIVE_FAMILIES.issubset(families):
        raise ValueError("Missing repeated baseline, known-good, or required negative controls; admission denied")
    return resolved


def _video_only_contract(path: Path, request: Mapping[str, object], quality: Mapping[str, object]) -> dict[str, object]:
    """Decode and verify video-only frame count, timestamps, and container without allowing silent audio tracks."""
    import av

    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        video = {"codec_name": stream.codec_context.name, "width": stream.width,
                 "height": stream.height, "r_frame_rate": str(stream.base_rate)}
        streams = [{"codec_type": item.type} for item in container.streams]
        probe = {"streams": streams, "video": video,
                 "format": {"name": container.format.name,
                            "duration": container.duration / av.time_base if container.duration is not None else math.nan}}
        times = [float(frame.pts * frame.time_base) if frame.pts is not None else math.nan
                 for frame in container.decode(video=0)]
    finally:
        container.close()
    fps = float(cast(Any, quality["expected_fps"]))
    expected_count = int(cast(Any, quality["expected_frame_count"]))
    checks = {
        "mp4_container": "mp4" in probe["format"]["name"].split(","),
        "video_only": len(streams) == 1 and streams[0]["codec_type"] == "video",
        "video_codec": video["codec_name"] == quality["expected_video_codec"],
        "width": video["width"] == request["width"],
        "height": video["height"] == request["height"],
        "fps": Fraction(str(video["r_frame_rate"])) == Fraction(str(quality["expected_fps"])),
        "decoded_frame_count": len(times) == expected_count,
        "timestamps": bool(times) and all(math.isfinite(t) and abs(t - i / fps) <= float(cast(Any, quality["timestamp_tolerance_sec"])) for i, t in enumerate(times)),
        "duration": abs(float(cast(Any, _mapping(probe["format"], "format")["duration"])) - expected_count / fps) <= float(cast(Any, quality["duration_tolerance_sec"])),
    }
    return {"passed": all(checks.values()), "checks": checks, "probe": probe, "decoded_frame_count": len(times)}


def _evaluate_video_only(endpoint: str, reference_path: Path, output_dir: Path, benchmark: Mapping[str, object]) -> dict[str, object]:
    """Generate the entire frozen workset sequentially; timing covers generation/response, excluding metric scoring."""
    cases = _load_video_pool(reference_path, benchmark)
    quality = _mapping(benchmark["quality"], "quality")
    common = dict(_mapping(benchmark["request"], "request"))
    timeout = int(cast(Any, benchmark["timeout_sec"]))
    endpoint_path = str(benchmark["endpoint_path"])
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = output_dir / "video-outputs"
    evidence_dir.mkdir(exist_ok=False)
    # Verify trusted references upfront so corrupt assets fail loudly outside timing.
    for case in cases:
        if not _video_only_contract(case["reference_path"], common, quality)["passed"]:
            raise ValueError(f"Reference failed media contract: {case['id']}")
    warmup = {**common, **_mapping(benchmark["warmup"], "video warmup"),
              "num_inference_steps": benchmark["warmup_num_inference_steps"]}
    warmup_seconds = _run_request(endpoint, endpoint_path, warmup, output_dir / "video-warmup.mp4", timeout)
    requests = [(case, {**common, "prompt": case["prompt"], "seed": case["seed"]}, evidence_dir / f"{case['id']}.mp4") for case in cases]
    latencies = []
    started = time.perf_counter()
    for case, request, path in requests:
        latencies.append(_run_request(endpoint, endpoint_path, request, path, timeout))
    measured = time.perf_counter() - started
    if not math.isfinite(measured) or measured <= 0:
        raise ValueError("Invalid elapsed time for full video workset")
    records = []
    for (case, request, path), latency in zip(requests, latencies, strict=True):
        contract = _video_only_contract(path, request, quality)
        # Record evidence and fail the gate on media contract violations without resizing/padding frames.
        if contract["passed"]:
            metrics = _video_metrics(case["reference_path"], path, temporal=True)
            checks = _quality_checks(metrics, quality)
        else:
            metrics = {}
            checks = {"media_contract": False}
        records.append({"id": case["id"], "file": f"video-outputs/{case['id']}.mp4",
                        "sha256": _sha256(path), "reference_sha256": case["sha256"],
                        "request": request, "wall_time_sec": latency, "contract": contract,
                        "video": metrics, "quality_checks": checks,
                        "passed": bool(contract["passed"]) and all(checks.values())})
    passed = all(record["passed"] for record in records)
    gate = {"accuracy": float(passed), "passed": passed, "mode": "video-only",
            "cases": records, "thresholds": dict(quality),
            "protocol_sha256": _json_sha256({k: v for k, v in benchmark.items() if k != "calibration"})}
    throughput = 3600.0 * len(cases) / measured
    raw = {"unit": "videos/hour", "warmup_wall_time_sec": warmup_seconds,
           "generation_wall_time_sec": measured, "videos_per_hour": throughput}
    performance = {"num_prompts": len(cases), "max_concurrency": 1, "completed": len(cases),
                   "request_success_rate": 1.0, "wall_time_sec": measured,
                   "ttft_ms_p50": -1.0, "ttft_ms_p99": -1.0,
                   "tpot_ms_p50": -1.0, "tpot_ms_p99": -1.0,
                   "output_throughput": throughput, "raw": raw}
    summary = {"gate": gate, "performance": performance}
    (output_dir / "video-evidence.json").write_text(json.dumps({"cases": records}, indent=2, allow_nan=False) + "\n")
    (output_dir / "performance-result.jsonl").write_text(json.dumps(raw, allow_nan=False) + "\n")
    (output_dir / "performance.log").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def evaluate(
    endpoint: str, reference_path: Path, output_dir: Path, config_path: Path
) -> dict[str, object]:
    """Run shape warmup, timed video request, media verification, and reference quality checks."""
    config = _mapping(json.loads(config_path.read_text()), "verifier config")
    benchmark = _mapping(config["video_benchmark"], "video_benchmark")
    mode = benchmark.get("mode", "audio-video")
    if mode == "video-only":
        return _evaluate_video_only(endpoint, reference_path, output_dir, benchmark)
    if mode != "audio-video":
        raise ValueError(f"Unknown video_benchmark.mode: {mode}")
    request = dict(_mapping(benchmark["request"], "video_benchmark.request"))
    quality = _mapping(benchmark["quality"], "video_benchmark.quality")
    timeout_sec = int(cast(Any, benchmark["timeout_sec"]))
    warmup_steps = int(cast(Any, benchmark["warmup_num_inference_steps"]))
    if timeout_sec <= 0 or warmup_steps <= 0:
        raise ValueError("video benchmark timeout_sec and warmup_num_inference_steps must be positive")
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference video not found: {reference_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    warmup_path = output_dir / "video-warmup.mp4"
    output_path = output_dir / "video-output.mp4"
    warmup_request = {**request, "num_inference_steps": warmup_steps}
    warmup_seconds = _run_request(
        endpoint,
        str(benchmark["endpoint_path"]),
        warmup_request,
        warmup_path,
        timeout_sec,
    )
    measured_seconds = _run_request(
        endpoint,
        str(benchmark["endpoint_path"]),
        request,
        output_path,
        timeout_sec,
    )

    reference_probe = _probe_media(reference_path)
    probe = _probe_media(output_path)
    reference_contract = _media_contract(reference_probe, request, quality)
    contract = _media_contract(probe, request, quality)
    video_metrics = _video_metrics(reference_path, output_path)
    audio_metrics = _audio_metrics(reference_path, output_path)
    expected_frame_count = int(cast(Any, quality["expected_frame_count"]))
    decoded_frame_count_ok = video_metrics["frame_count"] == expected_frame_count
    for media_contract in (reference_contract, contract):
        checks = cast(dict[str, bool], media_contract["checks"])
        checks["decoded_frame_count"] = decoded_frame_count_ok
        media_contract["passed"] = all(checks.values())
    quality_passed = (
        bool(reference_contract["passed"])
        and bool(contract["passed"])
        and float(video_metrics["lpips"]) <= float(cast(Any, quality["lpips_max"]))
        and float(audio_metrics["spectral_cosine"])
        >= float(cast(Any, quality["audio_spectral_cosine_min"]))
        and float(audio_metrics["rms_ratio"])
        >= float(cast(Any, quality["audio_rms_ratio_min"]))
        and float(audio_metrics["rms_ratio"])
        <= float(cast(Any, quality["audio_rms_ratio_max"]))
    )
    gate = {
        "accuracy": float(quality_passed),
        "passed": quality_passed,
        "contract": contract,
        "reference_contract": reference_contract,
        "video": video_metrics,
        "audio": audio_metrics,
        "thresholds": dict(quality),
    }
    videos_per_hour = 3600.0 / measured_seconds
    performance = {
        "num_prompts": 1,
        "max_concurrency": 1,
        "completed": 1,
        "request_success_rate": 1.0,
        "wall_time_sec": measured_seconds,
        "ttft_ms_p50": -1.0,
        "ttft_ms_p99": -1.0,
        "tpot_ms_p50": -1.0,
        "tpot_ms_p99": -1.0,
        "output_throughput": videos_per_hour,
        "raw": {
            "unit": "videos/hour",
            "warmup_wall_time_sec": warmup_seconds,
            "generation_wall_time_sec": measured_seconds,
            "videos_per_hour": videos_per_hour,
        },
    }
    (output_dir / "performance-result.jsonl").write_text(
        json.dumps(performance["raw"]) + "\n"
    )
    (output_dir / "performance.log").write_text(
        json.dumps(
            {"gate": gate, "performance": performance},
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    return {"gate": gate, "performance": performance}
