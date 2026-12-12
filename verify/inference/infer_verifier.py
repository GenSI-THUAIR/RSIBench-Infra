"""Evaluate an inference-engine submission using a separate Serve job and clean Benchmark job.

Invoked via Harbor's verifier extension point with no CLI arguments. Harbor
provides the clean Benchmark environment; this verifier creates a fresh Serve
environment matching the task topology, applies the submission artifact, and
runs trusted quality-gate and performance workloads against it.

Task-specific configuration (engine_repo, submission artifact, gate protocol,
topology, model path, bench_serving settings, and performance baseline) lives
in each task's `tests/verifier-config.json`:

    {
      "python": "python3",
      "engine_repo": "/sgl-workspace/sglang",
      "patch_artifact": "sglang.patch",
      "gate": {
        "kind": "gsm8k-sglang-generate",
        "data": "/mnt/rsibench/rsibench/gsm8k_test.jsonl",
        "center": 0.970,
        "tolerance": 0.05,
        "stop_tokens": ["Question", "Assistant:", "<|im_end|>"],
        "source": "calibration provenance"
      },
      "service_label": "Qwen3.8-27B",
      "serve_node_count": 1,
      "serve_gpus_per_node": 1,
      "health_timeout_sec": 1800,
      "model_path": "/mnt/rsibench/qwen3p8_27b_fp8",
      "served_model_name": "qwen3.8-27b",
      "bench_serving": {
        "backend": "sglang",
        "script_path": "/sgl-workspace/sglang/python/sglang/bench_serving.py",
        "dataset_name": "random-ids",
        "random_input_len": 60000,
        "random_output_len": 256,
        "random_range_ratio": 1.0,
        "max_concurrency": 8,
        "num_prompts": 16,
        "seed": 42
      },
      "performance_baseline": {"output_throughput": 37.47}
    }

Example:
    harbor run ... \
      --verifier verify.inference.infer_verifier:InferVerifier
"""

from __future__ import annotations

from verify.resources import REPO_ROOT, payload_file as _verifier_script
import asyncio
import json
import logging
import math
import re
import shlex
import sys
import time
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, cast, override
from urllib.parse import urlsplit

import httpx

from harbor.environments.base import ExecResult

from verify.grading.grm_verifier import GrmGradedVerifier, VerifyOutcome
from harbor_envs.abstract_mlplat.mlplatform_base import MLPlatformEnvironment
from verify.grading.phase_budget import phase
from verify.grading.service_liveness import check_launches, check_ray_launches, run_with_service_watch
from verify.delivery.patch_eval import (
    ControllerExitError,
    ServiceEndpointError,
    archive_detached_log,
    assert_port_owned,
    exec_detail,
    failure_log_tail,
    pod_label,
    run_detached,
    start_patched_service,
    submission_artifact,
    raise_if_environment_stopped,
)

METADATA_NAME = "patch-metadata.json"
CONFIG_NAME = "verifier-config.json"
SERVICE_IDENTITY_NAME = "service-identity.json"
_SERVICE_IDENTITY_MAX_BYTES = 64 * 1024
_SERVICE_IDENTITY_TIMEOUT_SEC = 10
# Floor for the clean-artifact phase; collecting video evidence raises it from a transfer estimate.
CLEAN_ARTIFACT_BUDGET_SEC = 600
# How far that estimate may raise the floor. The estimator is sized for a conservative 128KiB/s
# transfer while video evidence is large and serial, hence the multiplier; the ceiling keeps one
# slow media transfer from spending the verifier's own total deadline.
CLEAN_ARTIFACT_BUDGET_CEILING_SEC = 7200
CLEAN_ARTIFACT_TRANSFER_MULTIPLIER = 3
# Budget for copying a failed benchmark driver's whole log to the host. That copy runs inside the
# clean-artifact phase, so it gets half the floor above: the bounded tail fetch ahead of it plus
# this archive still leave the phase room to raise the exit code it is already holding.
BENCHMARK_LOG_ARCHIVE_SEC = CLEAN_ARTIFACT_BUDGET_SEC // 2
# Matches verify/delivery/serve_controller.py WORKDIR/rank-0.{log,rc}:
# rc file appears only after launch.sh (or its exec'd service) exits.
SERVE_RC_PATH = "/workspace/deploy/rank-0.rc"
SERVE_LOG_PATH = "/workspace/deploy/rank-0.log"
OCI_EVIDENCE_PATH = "/workspace/deploy/oci-layer-rank-0.json"
GATE_COMPARISONS = ("two_sided", "lower_bound")
WINDOW_EVIDENCE_FILES = (
    "window/manifest.json",
    "window/requests.jsonl",
    "window/summary.json",
    "window-idle-before-gate.json",
)
GATE_KINDS = (
    "gsm8k-sglang-generate",
    "gsm8k-openai-chat",
    "gpqa-diamond-openai-chat",
    "longbench-v2-openai-chat",
    "mmmu-openai-chat",
    "video-reference",
    "action-reference",
    "realtime-video-reference",
    "tts-c1-wer",
)
BENCH_KEYS = (
    "backend",
    "script_path",
    "dataset_name",
    "random_input_len",
    "random_output_len",
    "random_range_ratio",
    "max_concurrency",
    "num_prompts",
    "seed",
    "extra_args",
)
VIDEO_BENCH_KEYS = (
    "endpoint_path",
    "request",
    "warmup_num_inference_steps",
    "timeout_sec",
    "quality",
)
VIDEO_REQUEST_KEYS = (
    "prompt",
    "width",
    "height",
    "fps",
    "num_frames",
    "num_inference_steps",
    "seed",
)
VIDEO_QUALITY_KEYS = (
    "expected_video_codec",
    "expected_audio_codec",
    "expected_fps",
    "expected_audio_sample_rate",
    "expected_audio_channels",
    "expected_frame_count",
    "lpips_max",
    "audio_spectral_cosine_min",
    "audio_rms_ratio_min",
    "audio_rms_ratio_max",
)
ACTION_BENCH_KEYS = (
    "endpoint_path",
    "num_inference_steps",
    "sample_size",
    "warmup_requests",
    "timed_rounds",
    "request_timeout_sec",
    "quality",
)
ACTION_QUALITY_KEYS = (
    "max_abs_diff_max",
    "mean_abs_diff_max",
)
REALTIME_BENCH_KEYS = (
    "endpoint_path",
    "init",
    "events",
    "num_chunks",
    "warmup_chunks",
    "timeout_sec",
    "quality",
)


class DeploymentFailed(RuntimeError):
    """Raised when an agent submission fails to deploy or become ready in a clean Serve job.

    Caught by verify() to emit structured reward=0 (deploy_success=0) instead of
    an infrastructure exception.
    """


def _deployment_failure_rewards(exc: BaseException) -> dict[str, float | int]:
    return {"reward": 0.0, "deploy_success": 0}


async def _serve_log_tail(serve_environment: MLPlatformEnvironment) -> str:
    """Return the rank-0 serve log tail for a failure message, or a note saying why it is absent.

    Both call sites already hold their verdict - a launch exit code, or a service that does not own
    its port - and read the log only to explain it, so the fetch must never raise in their place.
    The tag and directory are derived from SERVE_LOG_PATH to keep both tails on that one constant.
    """
    log = PurePosixPath(SERVE_LOG_PATH)
    return await failure_log_tail(serve_environment, log.stem, str(log.parent))


@dataclass(frozen=True)
class VerifierConfig:
    """Task-level verifier configuration parsed from tests/verifier-config.json."""

    python: str
    engine_repo: str
    patch_artifact: str
    gate_kind: str
    gate_data: str
    gate_center: float
    gate_tolerance: float
    service_label: str
    serve_node_count: int
    serve_gpus_per_node: int
    health_timeout_sec: int
    model_path: str
    served_model_name: str
    gate_stop_tokens: tuple[str, ...]
    baseline_output_throughput: float | None
    gate_timeout_sec: int | None = None
    # Optional online rollout reward mode (None uses bench_serving throughput).
    agentic_rollout: Mapping[str, Any] | None = None
    # Explicit per-pod uses the per-pod launcher; default keeps the standard deploy flow.
    serve_launch_mode: str | None = None
    # Explicit one-sided lower-bound gate comparison; default is two_sided.
    gate_comparison: str = "two_sided"
    # Optional post-readiness identity check; does not replace read-only weights, gates, or GRM.
    service_identity: Mapping[str, Any] | None = None
    # Controls Driver -> host MP4 transfer without affecting video generation, gates, or timing.
    collect_video_outputs: bool = True
    # Optional TTS C1 benchmark protocol configuration.
    tts_benchmark: Mapping[str, Any] | None = None


def _is_json_scalar(value: object) -> bool:
    return (
        value is None
        or type(value) in (str, bool, int)
        or (type(value) is float and math.isfinite(value))
    )


def _validate_service_identity(value: object) -> Mapping[str, Any]:
    """Validate a same-origin root-relative endpoint_path and non-empty flat JSON scalar assertions."""
    if not isinstance(value, Mapping) or set(value) != {"endpoint_path", "expected"}:
        raise ValueError("service_identity must contain exactly endpoint_path and expected")
    path = value["endpoint_path"]
    if (
        not isinstance(path, str)
        or not path.startswith("/")
        or path.startswith("//")
        or "\\" in path
        or any(ord(char) <= 32 or ord(char) == 127 for char in path)
        or urlsplit(path).path != path
    ):
        raise ValueError("service_identity.endpoint_path must be a root-relative path without query or fragment")
    expected = value["expected"]
    if (
        not isinstance(expected, Mapping)
        or not expected
        or any(not isinstance(key, str) or not key.strip() for key in expected)
        or not all(_is_json_scalar(item) for item in expected.values())
    ):
        raise ValueError("service_identity.expected must be a non-empty flat JSON scalar map")
    return {"endpoint_path": path, "expected": dict(expected)}


def _reject_identity_json_constant(value: str) -> None:
    raise ValueError("service_identity JSON cannot contain non-finite constants")


def _validate_gate_comparison(comparison: object) -> str:
    if not isinstance(comparison, str) or comparison not in GATE_COMPARISONS:
        raise ValueError(f"gate.comparison must be one of {GATE_COMPARISONS}")
    return comparison


def _accuracy_passes(
    accuracy: float, center: float, tolerance: float, comparison: str
) -> bool:
    comparison = _validate_gate_comparison(comparison)
    if comparison == "lower_bound":
        return accuracy >= center - tolerance
    return abs(accuracy - center) <= tolerance


def _validate_window_benchmark(raw: Mapping[str, Any]) -> None:
    """Validate Mooncake arrival mode and explicit C1 fixed-window configuration."""
    bench = raw.get("bench_serving")
    if not isinstance(bench, Mapping):
        return
    mode = bench.get("arrival_mode", "trace")
    if not isinstance(mode, str) or mode not in {"trace", "asap"}:
        raise ValueError("bench_serving.arrival_mode must be trace or asap")
    if "arrival_mode" in bench and bench.get("dataset_name") != "mooncake":
        raise ValueError("bench_serving.arrival_mode is only valid for mooncake")
    reserved = {"--mooncake-arrival-mode"}
    if "arrival_mode" in bench:
        reserved.update({"--request-rate", "--use-trace-timestamps"})
    if any(str(arg).partition("=")[0] in reserved for arg in bench.get("extra_args", [])):
        raise ValueError("arrival scheduling must be set by bench_serving.arrival_mode, not extra_args")
    if "window_duration_sec" not in bench:
        return
    duration = bench["window_duration_sec"]
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or not 0 < duration <= 3600
    ):
        raise ValueError("bench_serving.window_duration_sec must be positive and <= 3600")
    if raw.get("agentic_rollout") is not None or raw["gate"]["kind"] in (
        "video-reference", "action-reference", "realtime-video-reference", "audio-tts-reference", "tts-c1-wer"
    ) or any(raw.get(key) is not None for key in (
        "video_benchmark", "action_benchmark", "realtime_video_benchmark", "audio_benchmark", "tts_benchmark"
    )):
        raise ValueError("window_duration_sec does not support rollout/video/action/audio protocols")
    if (
        bench.get("backend") not in {"vllm", "sglang"}
        or bench.get("dataset_name") != "mooncake"
        or type(bench.get("max_concurrency")) is not int
        or bench["max_concurrency"] != 1
    ):
        raise ValueError("window_duration_sec requires vllm/sglang/mooncake with max_concurrency=1")
    if type(bench.get("window_full_duration", False)) is not bool:
        raise ValueError("window_full_duration must be a boolean")
    engines = bench.get("window_expected_engines")
    if type(engines) is not int or engines <= 0:
        raise ValueError("bench_serving.window_expected_engines must be a positive integer")
    idle_backend = bench.get("window_idle_backend", bench["backend"])
    if idle_backend != bench["backend"] and not (idle_backend == "trtllm" and bench["backend"] == "vllm"):
        raise ValueError("window_idle_backend must match backend or be trtllm over vllm wire protocol")
    if idle_backend == "trtllm" and engines != 1:
        raise ValueError("TRT-LLM idle metrics currently support only 1 serving engine")
    warmup_requests = bench.get("warmup_requests", 0)
    if type(warmup_requests) is not int or warmup_requests < 0:
        raise ValueError("bench_serving.warmup_requests must be a non-negative integer")
    timeout = bench.get("warmup_timeout_sec", 600)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("bench_serving.warmup_timeout_sec must be a finite positive number")


def _load_verifier_config(tests_dir: Path) -> VerifierConfig:
    """Load task verifier configuration from tests/verifier-config.json; fail loudly if missing."""
    config_path = tests_dir / CONFIG_NAME
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Task missing verifier config: {config_path} (see infer_verifier module docstring)"
        )
    raw = json.loads(config_path.read_text())
    if not isinstance(raw, Mapping):
        raise TypeError(f"{config_path} must be a JSON object")
    if "serve_launch_mode" in raw and raw["serve_launch_mode"] != "per-pod":
        raise ValueError(f"{config_path}: serve_launch_mode only supports 'per-pod'; omit for default")
    collect_video_outputs = raw.get('collect_video_outputs', True)
    if type(collect_video_outputs) is not bool:
        raise TypeError('collect_video_outputs must be a boolean')
    if not collect_video_outputs and (raw.get('gate', {}).get('kind') != 'video-reference'
                                     or raw.get('video_benchmark', {}).get('mode') != 'video-only'):
        raise ValueError('collect_video_outputs=false is only supported for video-only evaluation')
    try:
        gate = raw["gate"]
        if not isinstance(gate, Mapping):
            raise TypeError(f"{config_path}: gate must be a JSON object")
        if gate["kind"] not in GATE_KINDS:
            raise ValueError(f"{config_path}: gate.kind must be one of {GATE_KINDS}")
        gate_comparison = _validate_gate_comparison(gate.get("comparison", "two_sided"))
        _validate_window_benchmark(raw)
        stop_tokens = gate["stop_tokens"]
        if not isinstance(stop_tokens, list) or not all(
            isinstance(token, str) for token in stop_tokens
        ):
            raise TypeError(f"{config_path}: gate.stop_tokens must be a list of strings")
        baseline = raw["performance_baseline"]
        if not isinstance(baseline, Mapping):
            raise TypeError(f"{config_path}: performance_baseline must be a JSON object")
        tts_benchmark = None
        if gate["kind"] == "tts-c1-wer" or "tts_benchmark" in raw:
            from verify.resources import payload_module
            tts_benchmark = payload_module("tts_c1_protocol.py").validate(dict(raw))
        if gate["kind"] == "tts-c1-wer":
            pass
        elif gate["kind"] == "video-reference":
            video_bench = raw["video_benchmark"]
            if not isinstance(video_bench, Mapping):
                raise TypeError(f"{config_path}: video_benchmark must be a JSON object")
            missing = [key for key in VIDEO_BENCH_KEYS if key not in video_bench]
            if missing:
                raise ValueError(f"{config_path}: video_benchmark missing fields {missing}")
            request = video_bench["request"]
            if not isinstance(request, Mapping):
                raise TypeError(
                    f"{config_path}: video_benchmark.request must be a JSON object"
                )
            mode = video_bench.get("mode", "audio-video")
            if mode not in ("audio-video", "video-only"):
                raise ValueError(f"Unknown video_benchmark.mode: {mode}")
            request_keys = VIDEO_REQUEST_KEYS if mode == "audio-video" else tuple(
                key for key in VIDEO_REQUEST_KEYS if key not in ("prompt", "seed")
            )
            missing = [key for key in request_keys if key not in request]
            if missing:
                raise ValueError(
                    f"{config_path}: video_benchmark.request missing fields {missing}"
                )
            quality = video_bench["quality"]
            if not isinstance(quality, Mapping):
                raise TypeError(
                    f"{config_path}: video_benchmark.quality must be a JSON object"
                )
            if mode == "video-only":
                from verify.resources import payload_module
                validate_video_only = payload_module("video_eval.py").validate_video_only

                validate_video_only(video_bench)
            missing = [key for key in VIDEO_QUALITY_KEYS if key not in quality] if mode == "audio-video" else []
            if missing:
                raise ValueError(
                    f"{config_path}: video_benchmark.quality missing fields {missing}"
                )
        elif gate["kind"] == "action-reference":
            action_bench = raw["action_benchmark"]
            if not isinstance(action_bench, Mapping):
                raise TypeError(f"{config_path}: action_benchmark must be a JSON object")
            missing = [key for key in ACTION_BENCH_KEYS if key not in action_bench]
            if missing:
                raise ValueError(f"{config_path}: action_benchmark missing fields {missing}")
            quality = action_bench["quality"]
            if not isinstance(quality, Mapping):
                raise TypeError(f"{config_path}: action_benchmark.quality must be a JSON object")
            missing = [key for key in ACTION_QUALITY_KEYS if key not in quality]
            if missing:
                raise ValueError(f"{config_path}: action_benchmark.quality missing fields {missing}")
        elif gate["kind"] == "realtime-video-reference":
            realtime_bench = raw["realtime_video_benchmark"]
            if not isinstance(realtime_bench, Mapping):
                raise TypeError(f"{config_path}: realtime_video_benchmark must be a JSON object")
            missing = [key for key in REALTIME_BENCH_KEYS if key not in realtime_bench]
            if missing:
                raise ValueError(f"{config_path}: realtime_video_benchmark missing fields {missing}")
        else:
            bench = raw["bench_serving"]
            if not isinstance(bench, Mapping):
                raise TypeError(f"{config_path}: bench_serving must be a JSON object")
            missing = [key for key in BENCH_KEYS if key not in bench]
            if missing:
                raise ValueError(f"{config_path}: bench_serving missing fields {missing}")
        config = VerifierConfig(
            collect_video_outputs=collect_video_outputs,
            tts_benchmark=tts_benchmark,
            python=str(raw["python"]),
            engine_repo=str(raw["engine_repo"]),
            patch_artifact=submission_artifact(raw),
            gate_kind=str(gate["kind"]),
            gate_data=str(gate["data"]),
            gate_center=float(gate["center"]),
            gate_tolerance=float(gate["tolerance"]),
            service_label=str(raw.get("service_label", "patched")),
            serve_node_count=int(cast(Any, raw["serve_node_count"])),
            serve_gpus_per_node=int(cast(Any, raw["serve_gpus_per_node"])),
            health_timeout_sec=int(cast(Any, raw["health_timeout_sec"])),
            model_path=str(raw["model_path"]),
            served_model_name=str(raw["served_model_name"]),
            gate_stop_tokens=tuple(stop_tokens),
            baseline_output_throughput=(
                None if tts_benchmark is not None and tts_benchmark.get("calibration_only")
                else float(cast(Any, baseline["output_throughput"]))
            ),
            gate_timeout_sec=(
                None if raw.get("gate_timeout_sec") is None
                else int(raw["gate_timeout_sec"])
            ),
            agentic_rollout=cast("Mapping[str, Any] | None", raw.get("agentic_rollout")),
            serve_launch_mode=raw.get("serve_launch_mode"),
            gate_comparison=gate_comparison,
            service_identity=(
                _validate_service_identity(raw["service_identity"])
                if "service_identity" in raw else None
            ),
        )
    except KeyError as exc:
        raise ValueError(f"{config_path}: missing required field {exc.args[0]}") from exc
    if not config.engine_repo.startswith("/"):
        raise ValueError(f"{config_path}: engine_repo must be an absolute path")
    if not config.patch_artifact or "/" in config.patch_artifact:
        raise ValueError(f"{config_path}: patch_artifact must be a plain filename")
    if config.baseline_output_throughput is not None and (
        not math.isfinite(config.baseline_output_throughput) or config.baseline_output_throughput <= 0
    ):
        raise ValueError(
            f"{config_path}: performance_baseline.output_throughput must be a finite positive number"
        )
    if config.serve_node_count <= 0 or config.serve_gpus_per_node <= 0:
        raise ValueError(
            f"{config_path}: serve_node_count and serve_gpus_per_node must be positive"
        )
    if config.gate_timeout_sec is not None and config.gate_timeout_sec <= 0:
        raise ValueError(f"{config_path}: gate_timeout_sec must be positive")
    if config.health_timeout_sec <= 0:
        raise ValueError(f"{config_path}: health_timeout_sec must be positive")
    if config.agentic_rollout is not None:
        ar = config.agentic_rollout
        if not isinstance(ar.get("subset"), list) or not ar["subset"]:
            raise ValueError(f"{config_path}: agentic_rollout.subset must be a non-empty list of task names")
        if int(cast(Any, ar.get("min_solved", -1))) < 0:
            raise ValueError(f"{config_path}: agentic_rollout.min_solved must be a non-negative integer")
    return config


def _detached_benchmark_launch(command: str, prefix: str) -> str:
    """Build a short command that starts a detached benchmark wrapper writing its real exit code to rc."""
    rc_path = shlex.quote(prefix + ".rc")
    wrapper = (
        f"if {command}; then rc=0; else rc=$?; fi\n"
        f"printf '%s\\n' \"$rc\" > {rc_path}"
    )
    launch = (
        f"set -e\nrm -f {rc_path}\n"
        f"setsid nohup bash -c {shlex.quote(wrapper)} "
        f"> {shlex.quote(prefix + '.log')} 2>&1 < /dev/null &\n"
        f"printf '%s\\n' $! > {shlex.quote(prefix + '.pid')}"
    )
    return "bash -lc " + shlex.quote(launch)


def _require_mapping(summary: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = summary.get(key)
    if not isinstance(value, Mapping):
        raise TypeError(f"benchmark summary missing {key} object")
    return cast(Mapping[str, object], value)


def _required_float(values: Mapping[str, object], key: str) -> float:
    try:
        value = float(cast(Any, values[key]))
    except KeyError as exc:
        raise ValueError(f"benchmark summary missing numeric field: {key}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"benchmark summary field is not numeric: {key}") from exc
    if not math.isfinite(value):
        raise ValueError(f"benchmark summary field is not a finite number: {key}")
    return value


def _published_gate_matches(summary_gate: object, gate_result: object) -> bool:
    """Compare the two copies of one gate object the trusted benchmark driver publishes.

    Canonical JSON instead of Python equality: a reference gate can publish a non-finite metric,
    and `==` holds on NaN only because the JSON parser hands both copies one shared object, which
    is not a guarantee worth resting a scoring rejection on.
    """
    return json.dumps(summary_gate, sort_keys=True) == json.dumps(gate_result, sort_keys=True)


def _video_evidence_transfer(video_benchmark: Mapping[str, object]) -> list[str]:
    """List what a media-collecting video-only run brings back inside the clean-artifact phase."""
    case_ids = [str(case_id) for case_id in cast(Any, video_benchmark["case_ids"])]
    return [
        "/logs/verifier/video-evidence.json",
        "/logs/verifier/benchmark-summary.json",
        *[f"/logs/verifier/video-outputs/{case_id}.mp4" for case_id in case_ids],
    ]


async def _clean_artifact_budget(
    environment: object, raw_cfg: Mapping[str, object], config: VerifierConfig
) -> int:
    """Size the clean-artifact phase: the shared floor, raised for the media a video run returns.

    Only a video-only task that collects media moves anything large here, and only an environment
    able to estimate a transfer may raise the floor: `completed_files_budget` is optional, so a
    platform without it collects under the same floor every other task uses. The estimate is
    multiplied and then capped, because a phase budget is what aborts an evaluation - one slow
    transfer may neither outlive the verifier's own deadline nor shorten the floor the rest of the
    collection step still has to finish inside.
    """
    video_benchmark = cast(Any, raw_cfg.get("video_benchmark", {}))
    if video_benchmark.get("mode") != "video-only" or not config.collect_video_outputs:
        return CLEAN_ARTIFACT_BUDGET_SEC
    estimate = getattr(environment, "completed_files_budget", None)
    if estimate is None:
        return CLEAN_ARTIFACT_BUDGET_SEC
    estimated = await estimate(_video_evidence_transfer(video_benchmark))
    return max(
        CLEAN_ARTIFACT_BUDGET_SEC,
        min(
            CLEAN_ARTIFACT_BUDGET_CEILING_SEC,
            math.ceil(estimated * CLEAN_ARTIFACT_TRANSFER_MULTIPLIER),
        ),
    )


def _build_rollout_rewards(
    gate: Mapping[str, object],
    verdict: Mapping[str, Any],
    baseline_throughput: float,
    gate_center: float,
    gate_tolerance: float,
    min_solved: int,
    gate_comparison: str = "two_sided",
) -> dict[str, float | int]:
    """Combine trusted gate and host-side online rollout results into Harbor rewards."""
    accuracy = _required_float(gate, "accuracy")
    accuracy_ok = _accuracy_passes(accuracy, gate_center, gate_tolerance, gate_comparison)
    perf = verdict["perf"]
    throughput = float(perf["output_throughput"] or 0.0)
    solved = int(verdict["solved"])
    rollout_ok = solved >= min_solved
    performance_score = throughput / baseline_throughput
    reward = performance_score if (accuracy_ok and rollout_ok) else 0.0
    return {
        "reward": reward,
        "deploy_success": 1,
        "gate_accuracy": accuracy,
        "accuracy_within_tolerance": int(accuracy_ok),
        "rollout_solved": solved,
        "rollout_n_tasks": int(verdict["n_tasks"]),
        "rollout_min_solved": min_solved,
        "rollout_gate_passed": int(rollout_ok),
        "performance_score": performance_score,
        "output_throughput": throughput,
        "rollout_requests_200": int(perf["requests_200"]),
        "ttft_ms_p50": float(perf["ttft_ms_p50"] or 0.0),
        "ttft_ms_p99": float(perf["ttft_ms_p99"] or 0.0),
        "rollout_span_sec": float(perf["span_sec"]),
    }


def _build_rewards(
    summary: Mapping[str, object],
    baseline_throughput: float | None,
    gate_center: float,
    gate_tolerance: float,
    gate_comparison: str = "two_sided",
    *,
    gate_kind: str | None = None,
) -> dict[str, float | int]:
    """Compute Harbor numeric rewards from quality-gate outcome and baseline throughput."""
    if gate_kind == "tts-c1-wer":
        from verify.resources import payload_module
        return payload_module("tts_c1_protocol.py").rewards(dict(summary), baseline_throughput)
    if baseline_throughput is None:
        raise ValueError("Lite scoring requires a performance baseline")
    if not math.isfinite(baseline_throughput) or baseline_throughput <= 0:
        raise ValueError("baseline throughput must be a finite positive number")
    gate = _require_mapping(summary, "gate")
    performance = _require_mapping(summary, "performance")

    accuracy = _required_float(gate, "accuracy")
    accuracy_ok = int(_accuracy_passes(accuracy, gate_center, gate_tolerance, gate_comparison))
    output_throughput = _required_float(performance, "output_throughput")
    success_rate = _required_float(performance, "request_success_rate")
    performance_ok = int(output_throughput > 0 and success_rate == 1.0)
    performance_score = (
        output_throughput / baseline_throughput if performance_ok else 0.0
    )
    if not math.isfinite(performance_score):
        raise ValueError("performance score must be a finite number")
    reward = performance_score if accuracy_ok else 0.0
    return {
        "reward": reward,
        "deploy_success": 1,
        "gate_accuracy": accuracy,
        "accuracy_within_tolerance": accuracy_ok,
        "performance_score": performance_score,
        "request_success_rate": success_rate,
        "ttft_ms_p50": _required_float(performance, "ttft_ms_p50"),
        "ttft_ms_p99": _required_float(performance, "ttft_ms_p99"),
        "tpot_ms_p50": _required_float(performance, "tpot_ms_p50"),
        "tpot_ms_p99": _required_float(performance, "tpot_ms_p99"),
        "output_throughput": output_throughput,
        "benchmark_wall_time_sec": _required_float(performance, "wall_time_sec"),
    }


class InferVerifier(GrmGradedVerifier):
    """Three-stage verifier: collected submission -> clean Serve job -> clean Benchmark job."""

    @property
    def _verifier_config_path(self) -> Path:
        return self.task.paths.tests_dir / CONFIG_NAME

    def _artifact(self, name: str) -> Path:
        """Return a top-level artifact collected by Harbor onto the host."""
        path = self.trial_paths.artifacts_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing verifier artifact: {path}")
        return path

    def _score_summary(self, summary, config):
        """Score a benchmark summary; subclasses may override for smoke or calibration runs."""
        return _build_rewards(
            summary, config.baseline_output_throughput, config.gate_center,
            config.gate_tolerance, gate_kind=config.gate_kind,
            gate_comparison=config.gate_comparison,
        )

    def _create_serve_environment(self) -> MLPlatformEnvironment:
        return self.environment.create_evaluation_environment(
            task=self.task,trial_paths=self.trial_paths,logger=self.logger,
            mode=getattr(self,'mode','score'),runtime=getattr(self,'_runtime',None),
            scoring=getattr(self,'_runtime_scoring',None))

    async def _raise_if_launch_exited(
        self, serve_environment: MLPlatformEnvironment
    ) -> None:
        """Check detached launch rc file; fail fast on non-zero exit with log tail."""
        try:
            probe = await serve_environment.exec(
                f"cat {SERVE_RC_PATH} 2>/dev/null || echo RUNNING",
                cwd="/tmp",
                timeout_sec=120,
            )
        except Exception as exc:  # noqa: BLE001 - tolerate transient poll transport errors
            self.logger.warning("serve rc probe skipped (transport): %s", exc)
            return
        lines = [
            line.strip() for line in (probe.stdout or "").splitlines() if line.strip()
        ]
        marker = lines[-1] if lines else ""
        if not marker.lstrip("-").isdigit() or int(marker) == 0:
            return
        raise RuntimeError(
            f"Patched service launch exited (rc={marker}), failing fast; "
            f"rank-0 log tail: {await _serve_log_tail(serve_environment)}"
        )

    @staticmethod
    def _per_pod_targets(
        serve_environment: MLPlatformEnvironment, config: VerifierConfig
    ) -> list[str | None]:
        """Return the head-first rank-to-pod mapping shared with patch_eval."""
        if config.serve_node_count == 1:
            return [None]
        pods = serve_environment.role_pod_names()[:config.serve_node_count]
        if len(pods) != config.serve_node_count or len(set(pods)) != len(pods):
            raise RuntimeError(
                f"per-pod topology mismatch: serve_node_count={config.serve_node_count}, pods={pods}"
            )
        return list(pods)

    async def _raise_if_per_pod_launch_exited(
        self, serve_environment: MLPlatformEnvironment, config: VerifierConfig
    ) -> None:
        """Verify no worker rank exited non-zero so head health cannot mask worker crashes."""
        for rank, pod in enumerate(self._per_pod_targets(serve_environment, config)):
            rc_path = f"/workspace/deploy/rank-{rank}.rc"
            probe = await serve_environment.exec(
                f"if test -f {rc_path}; then cat {rc_path}; else echo RUNNING; fi",
                cwd="/tmp", timeout_sec=30, pod_name=pod,
            )
            marker = (probe.stdout or "").strip()
            if probe.return_code != 0 or not (
                marker == "RUNNING" or marker.lstrip("-").isdigit()
            ):
                raise RuntimeError(
                    f"Unable to confirm per-pod rank-{rank} ({pod_label(pod)}) launch state: "
                    f"{exec_detail(probe)}"
                )
            # Allow launch.sh to daemonize and exit 0, matching the default path.
            if marker != "RUNNING" and int(marker) != 0:
                raise DeploymentFailed(
                    f"Patched per-pod rank-{rank} ({pod_label(pod)}) exited (rc={marker}); "
                    f"no relaunch; see serve-rank-{rank}.tail.log / oci-layer-rank-{rank}.json"
                )

    async def _wait_for_health(
        self, serve_environment: MLPlatformEnvironment, endpoint: str, config: VerifierConfig,
    ) -> None:
        """Wait for readiness under one shared wall-clock deadline covering probes, sleeps, and rc checks."""
        try:
            async with phase(self.trial_paths.verifier_dir / "phases", "serve-readiness", config.health_timeout_sec):
                await self._poll_health(serve_environment, endpoint, config)
        except TimeoutError as exc:
            raise DeploymentFailed(f"Patched service did not become ready within {config.health_timeout_sec}s: {endpoint}") from exc

    def _health_opener(self):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))

    async def _poll_health(
        self,
        serve_environment: MLPlatformEnvironment,
        endpoint: str,
        config: VerifierConfig,
    ) -> None:
        """Poll the patched service health endpoint from the host while periodically checking launch rc."""
        opener = self._health_opener()

        def probe() -> bool:
            request = urllib.request.Request(f"{endpoint}/health")
            try:
                with opener.open(request, timeout=20) as response:
                    return response.status == 200
            except OSError:
                return False

        attempts = max(1, (config.health_timeout_sec + 9) // 10)
        for attempt in range(1, attempts + 1):
            healthy = await asyncio.to_thread(probe)
            if config.serve_launch_mode == "per-pod" and (
                healthy or attempt == 1 or attempt % 6 == 0
            ):
                await self._raise_if_per_pod_launch_exited(serve_environment, config)
            elif config.serve_node_count > 1 and (healthy or attempt == 1 or attempt % 6 == 0):
                await check_ray_launches(serve_environment, config.python, config.serve_node_count)
            if healthy:
                return
            if attempt % 6 == 0:
                self.logger.info(
                    "Waiting for patched %s service: %s/%s",
                    config.service_label,
                    attempt,
                    attempts,
                )
                if config.serve_launch_mode != "per-pod" and config.serve_node_count == 1:
                    await self._raise_if_launch_exited(serve_environment)
            await asyncio.sleep(10)
        raise DeploymentFailed(
            f"Patched service did not become ready within {config.health_timeout_sec}s: {endpoint}"
        )

    async def _start_patched_service(
        self,
        serve_environment: MLPlatformEnvironment,
        patch_path: Path,
        metadata_path: Path,
        config: VerifierConfig,
    ) -> str:
        """Upload trusted controller and submission, launch in a clean Serve job, and return endpoint URL."""
        if config.serve_launch_mode == "per-pod":
            return await self._start_per_pod_service(
                serve_environment, patch_path, metadata_path, config
            )
        await serve_environment.upload_file(
            _verifier_script("serve_controller.py"),
            "/logs/verifier/serve_controller.py",
        )
        await serve_environment.upload_file(
            _verifier_script("oci_layer.py"), "/logs/verifier/oci_layer.py"
        )
        if config.serve_node_count > 1:
            await serve_environment.upload_file(
                _verifier_script("ray_service_probe.py"), "/logs/verifier/ray_service_probe.py"
            )
        await serve_environment.upload_file(
            self._verifier_config_path, f"/logs/verifier/{CONFIG_NAME}"
        )
        await serve_environment.upload_file(
            patch_path, f"/logs/verifier/{config.patch_artifact}"
        )
        await serve_environment.upload_file(
            metadata_path, f"/logs/verifier/{METADATA_NAME}"
        )
        result = await serve_environment.exec(
            f"{shlex.quote(config.python)} "
            "/logs/verifier/serve_controller.py "
            f"/logs/verifier/{config.patch_artifact} /logs/verifier/{METADATA_NAME} "
            f"/logs/verifier/{CONFIG_NAME}",
            cwd="/tmp",
            timeout_sec=1200,
        )
        if result.return_code != 0:
            raise DeploymentFailed(
                "Patched Serve job failed to start controller: "
                f"{exec_detail(result)}"
            )

        endpoint = await serve_environment.service_endpoint(serve_environment.service_port)
        try:
            await self._wait_for_health(serve_environment, endpoint, config)
        except DeploymentFailed:
            # Allow one in-place relaunch retry for transient graph-capture startup races.
            self.logger.warning(
                "Patched service failed initial readiness; retrying launch.sh once "
                "(see serve-rank-0.log for engine output)"
            )
            relaunch_result = await serve_environment.exec(
                f"{shlex.quote(config.python)} "
                "/logs/verifier/serve_controller.py "
                f"/logs/verifier/{config.patch_artifact} "
                f"/logs/verifier/{METADATA_NAME} "
                f"/logs/verifier/{CONFIG_NAME} --relaunch",
                cwd="/tmp",
                timeout_sec=1200,
            )
            if relaunch_result.return_code != 0:
                raise DeploymentFailed(
                    "Patched Serve job failed to relaunch controller: "
                    f"{exec_detail(relaunch_result)}"
                )
            await self._wait_for_health(serve_environment, endpoint, config)
        # Confirm the service listening on the port belongs to this trial's launch process tree.
        try:
            await assert_port_owned(
                serve_environment,
                self.logger,
                endpoint=endpoint,
                port=serve_environment.service_port,
            )
        except ServiceEndpointError as exc:
            raise type(exc)(
                f"{exc}; rank-0 log tail: {await _serve_log_tail(serve_environment)}"
            ) from exc
        return endpoint

    async def _start_per_pod_service(
        self,
        serve_environment: MLPlatformEnvironment,
        patch_path: Path,
        metadata_path: Path,
        config: VerifierConfig,
    ) -> str:
        """Opt-in per-pod launcher path without head-only relaunch or global pkill."""
        self._per_pod_targets(serve_environment, config)
        try:
            endpoint = await start_patched_service(
                serve_environment,
                python=config.python,
                patch_artifact=config.patch_artifact,
                patch_path=patch_path,
                metadata_path=metadata_path,
                config_path=self._verifier_config_path,
                port=serve_environment.service_port,
            )
        except ControllerExitError as exc:
            raise DeploymentFailed(str(exc)) from exc
        await self._wait_for_health(serve_environment, endpoint, config)
        # Unverified port ownership must not be converted into candidate reward=0.
        await assert_port_owned(
            serve_environment, self.logger,
            endpoint=endpoint, port=serve_environment.service_port,
        )
        return endpoint

    async def _verify_service_identity(
        self, endpoint: str, config: VerifierConfig
    ) -> None:
        """Optional post-readiness service identity check (supplemental to read-only weights and GRM)."""
        identity = config.service_identity
        if identity is None:
            return
        expected = identity["expected"]
        observed: dict[str, Any] = {}
        status = "http_error"
        # Endpoint is already verified; path is validated by host config rather than server responses.
        url = endpoint.rstrip("/") + identity["endpoint_path"]
        try:
            async with asyncio.timeout(_SERVICE_IDENTITY_TIMEOUT_SEC):
                async with httpx.AsyncClient(
                    trust_env=False, follow_redirects=False, timeout=5.0,
                ) as client:
                    async with client.stream(
                        "GET", url, headers={"Accept-Encoding": "identity"},
                    ) as response:
                        if response.status_code == 200:
                            body = bytearray()
                            # Stream raw bytes to guard against decompression bombs; ignore non-200 bodies.
                            async for chunk in response.aiter_raw():
                                if len(body) + len(chunk) > _SERVICE_IDENTITY_MAX_BYTES:
                                    status = "response_too_large"
                                    break
                                body.extend(chunk)
                            else:
                                try:
                                    payload = json.loads(
                                        body, parse_constant=_reject_identity_json_constant,
                                    )
                                except (ValueError, RecursionError):
                                    status = "invalid_json"
                                else:
                                    if not isinstance(payload, dict):
                                        status = "invalid_json"
                                    else:
                                        # Extract allowlisted scalar fields only.
                                        observed = {
                                            key: payload[key] for key in expected
                                            if key in payload and _is_json_scalar(payload[key])
                                        }
                                        if any(key not in payload for key in expected):
                                            status = "missing_field"
                                        elif any(key not in observed for key in expected):
                                            status = "invalid_field_type"
                                        elif all(
                                            observed[key] == value
                                            and isinstance(observed[key], bool) == isinstance(value, bool)
                                            for key, value in expected.items()
                                        ):
                                            status = "passed"
                                        else:
                                            status = "mismatch"
        except (TimeoutError, httpx.TimeoutException):
            status = "timeout"
        except httpx.HTTPError:
            status = "http_error"
        root = self.trial_paths.verifier_dir
        root.mkdir(parents=True, exist_ok=True)
        (root / SERVICE_IDENTITY_NAME).write_text(json.dumps(
            {"expected": expected, "observed": observed, "status": status},
            indent=2, ensure_ascii=False, allow_nan=False,
        ) + "\n")
        if status != "passed":
            raise DeploymentFailed(
                f"service_identity check failed ({status}); see {SERVICE_IDENTITY_NAME}"
            )

    async def _run_agentic_rollout(
        self, endpoint: str, config: VerifierConfig
    ) -> Mapping[str, Any]:
        """Run host-side online agentic rollout against the patched service and return verdict JSON."""
        ar = cast(Mapping[str, Any], config.agentic_rollout)
        out_dir = self.trial_paths.verifier_dir / "agentic-rollout"
        out_dir.mkdir(parents=True, exist_ok=True)
        subset_path = out_dir / "subset.txt"
        subset_path.write_text("\n".join(str(t) for t in ar["subset"]) + "\n")
        # Invoke rollout with sys.executable so it stays inside the Harbor virtualenv.
        cmd = [
            sys.executable,
            str(REPO_ROOT / "verify/inference/tb21/rollout.py"),
            "--endpoint", f"{endpoint}/v1",
            "--served-name", config.served_model_name,
            "--subset", str(subset_path),
            "--out", str(out_dir),
            "--agent", str(ar.get("agent", "terminus-2")),
            "--n-attempts", str(int(cast(Any, ar.get("n_attempts", 1)))),
            "--n-concurrent", str(int(cast(Any, ar.get("n_concurrent", 4)))),
            "--timeout-multiplier", str(ar.get("timeout_multiplier", "8")),
        ]
        # Register model_info with litellm so long trajectories use the real context window.
        if ar.get("model_info") is not None:
            cmd += ["--agent-kwarg", f"model_info={json.dumps(ar['model_info'])}"]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(REPO_ROOT),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        timeout_sec = int(cast(Any, ar.get("rollout_timeout_sec", 7200)))
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except asyncio.TimeoutError as exc:
            proc.kill()
            raise RuntimeError(
                f"Agentic rollout did not finish within {timeout_sec}s"
            ) from exc
        verdict_path = out_dir / "verdict.json"
        if proc.returncode != 0 or not verdict_path.is_file():
            raise RuntimeError(
                "Agentic rollout failed: "
                f"rc={proc.returncode}, tail={stdout.decode(errors='replace')[-1500:]}"
            )
        return cast(Mapping[str, Any], json.loads(verdict_path.read_text()))

    async def _exec_baseline_probe(self, command: str, *, timeout_sec: int) -> ExecResult:
        return await self.environment.exec_baseline_probe(command,timeout_sec=timeout_sec,logger=self.logger)


    async def _run_trusted_command(
        self, command: list[str], name: str, timeout_sec: int
    ) -> None:
        """Run detached audio benchmark wrapper; failure log tail must not mask original exceptions."""
        prefix = f"/logs/verifier/{name}"
        root = self.trial_paths.verifier_dir
        root.mkdir(parents=True, exist_ok=True)
        error = None
        try:
            async with phase(root / "phases", name, timeout_sec + 180):
                rc = await run_detached(
                    self.environment,
                    command=f"timeout --signal=TERM --kill-after=30 {timeout_sec} {shlex.join(command)}",
                    tag=name, timeout_sec=timeout_sec + 180, poll_interval_sec=10,
                )
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                async with asyncio.timeout(30):
                    await self.environment.download_file(f"{prefix}.log", root / f"{name}.log")
            except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
                if error is not None:
                    error.add_note(f"{name} log collection failed: {exc}")
                else:
                    logging.getLogger(__name__).warning("%s log collection failed: %s", name, exc)
        if rc != 0:
            raise RuntimeError(f"{name} failed (rc={rc}); see {root / (name + '.log')}")

    async def _raise_if_evaluation_stopped(self):
        """Abort early when either the Serve or Benchmark environment reaches a terminal platform state."""
        for environment in (getattr(self, '_serve_environment', None), self.environment):
            if environment is not None:
                await raise_if_environment_stopped(environment, context='Benchmark')

    async def _poll_benchmark_status(self, command: str | None = None):
        """Read-only poll for a detached benchmark exit code; retrying never restarts measurement."""
        await self._raise_if_evaluation_stopped()
        return await self.environment.exec(
            command if command is not None else "bash -lc "
            + shlex.quote(
                "if test -f /logs/verifier/clean-benchmark.rc; then "
                "echo DONE $(cat /logs/verifier/clean-benchmark.rc); "
                "else echo RUNNING; fi"
            ),
            cwd="/tmp",
            timeout_sec=120,
        )

    async def _run_clean_benchmark(
        self, endpoint: str, metadata: dict[str, object], config: VerifierConfig
    ) -> Mapping[str, object]:
        """Verify the Benchmark job is unpatched, then run trusted accuracy and performance workloads."""
        repo = shlex.quote(config.engine_repo)
        commit_result = await self._exec_baseline_probe(
            f"sudo -n git -C {repo} rev-parse HEAD",
            timeout_sec=30,
        )
        actual_commit = (commit_result.stdout or "").strip()
        if commit_result.return_code != 0 or actual_commit != metadata["base_commit"]:
            raise RuntimeError(
                "Benchmark job engine base commit mismatch: "
                f"expected={metadata['base_commit']}, actual={actual_commit}"
            )
        tree_result = await self._exec_baseline_probe(
            "set -e\n"
            "index=/tmp/.harbor-benchmark-baseline.index\n"
            "sudo -n rm -f $index\n"
            f"sudo -n env GIT_INDEX_FILE=$index git -C {repo} read-tree HEAD\n"
            f"sudo -n env GIT_INDEX_FILE=$index git -C {repo} add -A -- .\n"
            f"sudo -n env GIT_INDEX_FILE=$index git -C {repo} write-tree\n"
            "sudo -n rm -f $index\n",
            timeout_sec=300,
        )
        tree_lines = (tree_result.stdout or "").strip().splitlines()
        actual_tree = tree_lines[-1] if tree_lines else ""
        if tree_result.return_code != 0 or actual_tree != metadata["baseline_tree"]:
            raise RuntimeError(
                "Benchmark job initial engine worktree mismatch: "
                f"expected={metadata['baseline_tree']}, actual={actual_tree}"
            )


        for name in (
            "clean_benchmark.py",
            "fixed_window_benchmark.py",
            "gsm8k_eval.py",
            "gpqa_eval.py",
            "longbench_eval.py",
            "mmmu_eval.py",
            "video_eval.py",
            "action_eval.py",
            "realtime_video_eval.py",
            "tts_c1_protocol.py",
            "tts_c1_eval.py",
            "run_official_bench.py",
            "vendored_bench_serving.py",
        ):
            await self.environment.upload_file(
                _verifier_script(name), f"/logs/verifier/{name}"
            )
        await self.environment.upload_file(
            self._verifier_config_path, f"/logs/verifier/{CONFIG_NAME}"
        )
        # Size poll budget from bench_timeout_sec (default 5400) plus gate and teardown headroom.
        raw_cfg = json.loads((self._verifier_config_path).read_text())
        # Check both bench_serving and bench_serving_agentic budgets and use the larger value.
        bench_budgets = [
            int(raw_cfg.get(key, {}).get("bench_timeout_sec", 0) or 0)
            for key in ("bench_serving", "bench_serving_agentic")
        ]
        gate_timeout = int(raw_cfg.get("gate_timeout_sec", 0) or 0)
        if gate_timeout > 0:
            bench_budgets.append(gate_timeout)
        video_benchmark = raw_cfg.get("video_benchmark", {})
        if video_benchmark.get("mode") == "video-only":
            bench_budgets.append(
                (len(video_benchmark["case_ids"]) + 1) * int(video_benchmark["timeout_sec"])
            )
        tts_benchmark = raw_cfg.get("tts_benchmark", {})
        if isinstance(tts_benchmark, Mapping) and tts_benchmark.get("run_timeout_sec"):
            bench_budgets.append(int(tts_benchmark["run_timeout_sec"]))
        bench_budget = max([*bench_budgets, 5400])
        poll_budget = bench_budget + 1800
        async with phase(self.trial_paths.verifier_dir / 'phases', 'clean-driver', poll_budget):
            benchmark_rc = await run_detached(
                self.environment,
                command=(f"env OMP_NUM_THREADS=1 {config.python} /logs/verifier/clean_benchmark.py "
                         f"{shlex.quote(endpoint)} {shlex.quote(config.gate_data)} "
                         f"/logs/verifier /logs/verifier/{CONFIG_NAME}"),
                tag="clean-benchmark", timeout_sec=poll_budget,
                poll_status=self._poll_benchmark_status,
            )
        artifact_budget = await _clean_artifact_budget(self.environment, raw_cfg, config)
        async with phase(self.trial_paths.verifier_dir / 'phases', 'clean-artifact', artifact_budget):
            return await self._collect_clean_benchmark(benchmark_rc, raw_cfg, config)

    async def _collect_clean_benchmark(self, benchmark_rc: int, raw_cfg: dict, config: VerifierConfig) -> Mapping[str, object]:
        """Collect artifacts from a completed benchmark driver under a dedicated budget."""
        video_benchmark = raw_cfg.get('video_benchmark', {})
        self.trial_paths.verifier_dir.mkdir(parents=True, exist_ok=True)
        # Diagnostics first: archive the clean_benchmark.log tail before checking exit status or
        # artifacts, so a passing run keeps it too. The fetch must not raise - the benchmark exit
        # code below is the verdict, and a pod recycled between the two steps would otherwise void
        # a run that had already passed. A failed fetch becomes a note in the archived tail.
        log_tail = await failure_log_tail(self.environment, "clean-benchmark")
        (self.trial_paths.verifier_dir / "clean-benchmark.tail.log").write_text(
            log_tail
        )
        if "window_duration_sec" in raw_cfg.get("bench_serving", {}):
            await self._download_window_evidence()
        if benchmark_rc != 0:
            # The verdict is held, so keep the evidence behind the quoted tail: copy the whole
            # driver log off the pod before teardown deletes it. Only this branch pays for the
            # transfer, and it stays bounded so it cannot spend the phase that raises below.
            await archive_detached_log(
                self.environment,
                "clean-benchmark",
                "/logs/verifier",
                self.trial_paths.verifier_dir,
                timeout_sec=BENCHMARK_LOG_ARCHIVE_SEC,
            )
            raise RuntimeError(
                f"Clean Benchmark job failed (rc={benchmark_rc}): {log_tail[-1500:]}"
            )
        await self.environment.download_file(
            "/logs/verifier/gate-result.json",
            self.trial_paths.verifier_dir / "gate-result.json",
        )
        # Performance files are optional in gate-only mode (agentic_rollout).
        optional_names = ["performance.log", "performance-result.jsonl"]
        video_evidence = None
        if config.gate_kind == "video-reference":
            if video_benchmark.get("mode") == "video-only":
                video_evidence = await self._download_video_evidence(
                    video_benchmark["case_ids"], collect_media=config.collect_video_outputs)
            else:
                optional_names.append("video-output.mp4")
        if config.gate_kind == "action-reference":
            optional_names.append("action-diff.json")
        if config.gate_kind == "realtime-video-reference":
            optional_names.append("realtime-chunks.json")
        if config.gate_kind == "tts-c1-wer":
            optional_names.extend([
                "tts-c1-measurements.json",
                "tts-c1-wer.jsonl",
                "tts-c1-reference-cpu.jsonl",
                "tts-c1-preflight.json",
                "tts-c1-runtime.json",
                "tts-c1-output-location.json",
            ])
        for name in optional_names:
            try:
                await self.environment.download_file(
                    f"/logs/verifier/{name}", self.trial_paths.verifier_dir / name
                )
            except Exception:  # noqa: BLE001 - optional artifact
                self.logger.info("Optional benchmark artifact missing: %s", name)
        await self.environment.download_file(
            "/logs/verifier/benchmark-summary.json",
            self.trial_paths.verifier_dir / "benchmark-summary.json",
        )
        summary: Any = json.loads(
            (self.trial_paths.verifier_dir / "benchmark-summary.json").read_text()
        )
        if not isinstance(summary, Mapping):
            raise TypeError("benchmark-summary.json must contain an object")
        # Every gate kind writes gate-result.json and the summary's gate key from one sandbox-side
        # object, so the two copies must still agree here. Scoring is the cheapest place to reject a
        # tampered or truncated copy; the post-hoc audit only catches it after the run is published.
        gate_path = self.trial_paths.verifier_dir / "gate-result.json"
        try:
            gate: Any = json.loads(gate_path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"gate-result.json is not valid JSON: {exc}") from exc
        if not isinstance(gate, Mapping):
            raise TypeError("gate-result.json must contain an object")
        if not _published_gate_matches(summary.get("gate"), gate):
            raise ValueError("gate-result.json / benchmark summary gate mismatch")
        if video_evidence is not None and gate.get("cases") != video_evidence["cases"]:
            raise ValueError("video gate / evidence mismatch")
        return summary


    async def _download_window_evidence(self) -> None:
        """Best-effort download of fixed-window evidence files even after window or gate failures."""
        for name in WINDOW_EVIDENCE_FILES:
            try:
                remote = f"/logs/verifier/{name}"
                probe = await self.environment.exec(
                    f"test -f {shlex.quote(remote)}", cwd="/tmp", timeout_sec=30
                )
                if probe.return_code == 1:
                    continue
                if probe.return_code != 0:
                    raise RuntimeError(exec_detail(probe))
                local = self.trial_paths.verifier_dir / name
                local.parent.mkdir(parents=True, exist_ok=True)
                await self.environment.download_file(remote, local)
            except Exception as exc:  # noqa: BLE001 - diagnostics must not mask original failure
                self.logger.warning("Failed to collect window artifact %s: %s", name, exc)

    async def _download_video_evidence(self, case_ids: list[str], *, collect_media: bool = True) -> dict:
        """Always collect remote video evidence JSON; optionally download generated MP4 files."""
        import hashlib

        root = self.trial_paths.verifier_dir
        download_completed = getattr(
            self.environment, "download_completed_file", self.environment.download_file
        )
        await download_completed(
            "/logs/verifier/video-evidence.json", root / "video-evidence.json"
        )
        evidence = json.loads((root / "video-evidence.json").read_text())
        cases = evidence["cases"]
        if [case["id"] for case in cases] != case_ids:
            raise ValueError("video evidence has missing, duplicate, or out-of-order cases")
        if collect_media:
            (root / "video-outputs").mkdir(exist_ok=True)
        for case in cases:
            name = f"video-outputs/{case['id']}.mp4"
            if case["file"] != name:
                raise ValueError("video evidence filename does not match case ID")
            if not isinstance(case.get('sha256'), str) or not re.fullmatch(r'[a-f0-9]{64}', case['sha256']):
                raise ValueError(f'Invalid video evidence SHA-256: {name}')
            if collect_media:
                await download_completed(f"/logs/verifier/{name}", root / name)
                with (root / name).open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != case["sha256"]:
                    raise ValueError(f"video evidence hash mismatch: {name}")
        (root / 'video-collection.json').write_text(json.dumps({
            'media_collected': collect_media,
            'quality_evaluated_by': 'trusted-benchmark-driver',
            'case_ids': case_ids,
            'policy': 'local-media-and-summary' if collect_media else 'summary-only',
        }, indent=2) + '\n')
        return evidence

    async def _download_serve_logs(self, serve_environment: MLPlatformEnvironment) -> None:
        """Download Serve rank-0 logs; other rank statuses are recorded in controller output."""
        try:
            await serve_environment.download_file(
                SERVE_LOG_PATH,
                self.trial_paths.verifier_dir / "serve-rank-0.log",
            )
            await serve_environment.download_file(
                OCI_EVIDENCE_PATH,
                self.trial_paths.verifier_dir / "oci-layer-rank-0.json",
            )
        except Exception as exc:  # noqa: BLE001 - teardown must never block stopping Serve job
            self.logger.warning("Failed to download Serve rank-0 logs: %s", exc)

    async def _download_per_pod_serve_logs(
        self, serve_environment: MLPlatformEnvironment, config: VerifierConfig
    ) -> None:
        """Collect bounded log tails and OCI evidence from every pod via short per-pod exec calls."""
        try:
            root = self.trial_paths.verifier_dir
            root.mkdir(parents=True, exist_ok=True)
            pods = (
                serve_environment.role_pod_names()[:config.serve_node_count]
                if config.serve_node_count > 1 else [None]
            )
        except Exception as exc:  # noqa: BLE001 - teardown must not block stop
            self.logger.warning("Failed to prepare per-pod log collection: %s", exc)
            return
        for rank, pod in enumerate(pods):
            for command, name in (
                (f"tail -c 65536 /workspace/deploy/rank-{rank}.log",
                 f"serve-rank-{rank}.tail.log"),
                (f"cat /workspace/deploy/oci-layer-rank-{rank}.json",
                 f"oci-layer-rank-{rank}.json"),
            ):
                try:
                    result = await serve_environment.exec(
                        command, cwd="/tmp", timeout_sec=30, pod_name=pod,
                    )
                    if result.return_code != 0:
                        raise RuntimeError(exec_detail(result))
                    (root / name).write_text(result.stdout or "")
                except Exception as exc:  # noqa: BLE001 - best-effort per-file collection
                    self.logger.warning(
                        "Failed to collect %s from %s: %s", name, pod_label(pod), exc
                    )

    @override
    async def _verify_impl(self) -> VerifyOutcome:
        config = _load_verifier_config(self._verifier_config_path.parent)
        patch_path = self._artifact(config.patch_artifact)
        metadata_path = self._artifact(METADATA_NAME)
        metadata = json.loads(metadata_path.read_text())
        baseline_throughput = config.baseline_output_throughput

        serve_environment = self._create_serve_environment()
        self._serve_environment = serve_environment
        try:
            async with phase(self.trial_paths.verifier_dir / "phases", "serve-environment"):
                await serve_environment.start(force_build=False)
            try:
                async with phase(self.trial_paths.verifier_dir / "phases", "serve-start"):
                    endpoint = await self._start_patched_service(
                        serve_environment, patch_path, metadata_path, config
                    )
                await self._verify_service_identity(endpoint, config)
                pods = self._per_pod_targets(serve_environment, config) if config.serve_launch_mode == "per-pod" else [None]
                check = (lambda: check_ray_launches(serve_environment, config.python, config.serve_node_count)) if (
                    config.serve_launch_mode != "per-pod" and config.serve_node_count > 1
                ) else (lambda: check_launches(serve_environment, pods, label="infer"))
                async with phase(self.trial_paths.verifier_dir / "phases", "benchmark-and-collection"):
                    summary = await run_with_service_watch(
                        lambda: self._run_clean_benchmark(endpoint, metadata, config), check,
                        evidence_path=self.trial_paths.verifier_dir / "service-failure.json",
                    )
                if config.serve_launch_mode == "per-pod":
                    await self._raise_if_per_pod_launch_exited(serve_environment, config)
            except DeploymentFailed as exc:
                # failed=True triggers GRM failure attribution while recording deploy_success=0 / reward=0.
                rewards = {
                    **_deployment_failure_rewards(exc),
                    "deploy_error": str(exc)[:2000],
                }
                return VerifyOutcome(rewards, patch_path, metadata_path, failed=True)
            if config.agentic_rollout is not None:
                verdict = await run_with_service_watch(
                    lambda: self._run_agentic_rollout(endpoint, config), check,
                    evidence_path=self.trial_paths.verifier_dir / "rollout-service-failure.json",
                )
                if config.serve_launch_mode == "per-pod":
                    await self._raise_if_per_pod_launch_exited(serve_environment, config)
                rewards = _build_rollout_rewards(
                    cast(Mapping[str, object], summary["gate"]),
                    verdict,
                    baseline_throughput,
                    config.gate_center,
                    config.gate_tolerance,
                    int(cast(Any, config.agentic_rollout["min_solved"])),
                    gate_comparison=config.gate_comparison,
                )
            else:
                rewards = self._score_summary(summary, config)
            return VerifyOutcome(rewards, patch_path, metadata_path)
        finally:
            # Shield log collection and job teardown together so cancellation cannot leak the Serve job.
            async def _teardown() -> None:
                async with phase(self.trial_paths.verifier_dir / "phases", "serve-teardown", 180, cleanup=True):
                    try:
                        async with asyncio.timeout(120):
                            if config.serve_launch_mode == "per-pod":
                                await self._download_per_pod_serve_logs(serve_environment, config)
                            else:
                                await self._download_serve_logs(serve_environment)
                    except TimeoutError:
                        logging.getLogger(__name__).warning("serve log collection exceeded cleanup budget")
                    try:
                        await serve_environment.stop(delete=True)
                    except Exception as exc:  # noqa: BLE001 - teardown errors must not mask primary result
                        logging.getLogger(__name__).error(
                            "Failed to stop patched Serve job: %s", exc
                        )

            await asyncio.shield(_teardown())
