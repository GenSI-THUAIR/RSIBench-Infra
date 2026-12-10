"""Validate performance baseline metric keys, units, and optimization direction without coercing missing fields.

Shared by task.yaml compilation and calibration aggregation.
Example: validate_performance_baseline(config["verifier"]["scoring"])
"""

from __future__ import annotations

import math
from typing import Any


INFER_UNITS = {
    "gsm8k-sglang-generate": "tokens/s",
    "gsm8k-openai-chat": "tokens/s",
    "gpqa-diamond-openai-chat": "tokens/s",
    "longbench-v2-openai-chat": "tokens/s",
    "mmmu-openai-chat": "tokens/s",
    "video-reference": "videos/hour",
    "action-reference": "action_chunks/s",
    "realtime-video-reference": "frames/s",
    "tts-c1-wer": "reference-audio-seconds/s",
}


def training_baseline_seconds(baseline: dict[str, Any]) -> float:
    """Validate a calibrated training baseline denominator; uncalibrated drafts cannot score."""
    if baseline.get("status") == "pending_real_cluster_calibration":
        raise ValueError("Training recipe is pending real-cluster calibration and cannot be scored")
    rate, count = baseline.get("steps_per_hour"), baseline.get("timed_step_count")
    if baseline.get("unit") != "step/hour" or baseline.get("higher_is_better") is not True:
        raise ValueError("performance_baseline must use unit='step/hour' and higher_is_better=true")
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("performance_baseline.steps_per_hour must be a finite positive number")
    if type(count) is not int or count <= 0:
        raise ValueError("performance_baseline.timed_step_count must be a positive integer")
    seconds = count * 3600 / rate
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("performance_baseline converted total seconds must be finite and positive")
    recorded = baseline.get("extra", {}).get("timed_steps_sec")
    if recorded is not None and (
        type(recorded) not in (int, float) or not math.isfinite(recorded) or recorded <= 0
        or not math.isclose(seconds, recorded, rel_tol=1e-9, abs_tol=1e-9)
    ):
        raise ValueError("performance_baseline.extra.timed_steps_sec disagrees with steps_per_hour")
    return seconds


def validate_performance_baseline(scoring: dict[str, Any]) -> dict[str, Any]:
    """Return baseline metadata; uncalibrated training drafts may compile but cannot score."""
    path = "verifier.scoring.performance_baseline"
    baseline = scoring.get("performance_baseline")
    if not isinstance(baseline, dict):
        raise ValueError(f"{path} must be a mapping")
    training = scoring.get("verifier") == "verify.training.train_verifier:TrainVerifier"
    if training:
        metric, unit, higher = "steps_per_hour", "step/hour", True
        overrides = scoring.get("experiments", {}).get("performance", {}).get("overrides", {}).get("workload", {})
        count = overrides.get("timed_steps", scoring["workload"].get("timed_steps"))
        if type(count) is not int or count <= 0:
            raise ValueError("performance workload.timed_steps must be a positive integer")
        if baseline.get("status") == "pending_real_cluster_calibration":
            if (baseline.get(metric) is not None
                    or baseline.get("unit") != unit
                    or baseline.get("higher_is_better") is not True
                    or set(baseline) - {"status", "steps_per_hour", "unit", "higher_is_better", "source"}):
                raise ValueError("Uncalibrated training draft must keep an empty denominator without stale fields")
            return {"metric": metric, "unit": unit, "higher_is_better": higher,
                    "timed_step_count": count, "status": baseline["status"]}
    else:
        kind = scoring.get("gate", {}).get("kind")
        if kind not in INFER_UNITS:
            raise ValueError(f"{path} has no defined metric/unit for gate.kind={kind!r}")
        metric, unit, higher = "output_throughput", INFER_UNITS[kind], True
    for other_metric in {"output_throughput", "timed_steps_sec", "steps_per_hour"} - {metric}:
        if other_metric in baseline:
            raise ValueError(f"{path} must use {metric} and cannot contain {other_metric}")
    value = baseline.get(metric)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{path}.{metric} must be a finite positive number")
    if baseline.get("unit") != unit:
        raise ValueError(f"{path}.unit must be {unit!r}, got {baseline.get('unit')!r}")
    if baseline.get("higher_is_better") is not higher:
        raise ValueError(f"{path}.higher_is_better must be boolean {higher}")
    extra = baseline.get("extra", {})
    if isinstance(extra, dict) and "unit" in extra and extra["unit"] != unit:
        raise ValueError(f"{path}.extra.unit differs from top-level unit")
    result = {"metric": metric, "unit": unit, "higher_is_better": higher}
    if training:
        training_baseline_seconds(baseline)
        result["timed_step_count"] = count
    elif "timed_step_count" in baseline:
        raise ValueError(f"{path}.timed_step_count applies only to training wall-time baselines")
    return result
