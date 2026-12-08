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


def validate_performance_baseline(scoring: dict[str, Any]) -> dict[str, Any]:
    """Return inference baseline metadata ready for measurement reports."""
    path = "verifier.scoring.performance_baseline"
    baseline = scoring.get("performance_baseline")
    if not isinstance(baseline, dict):
        raise ValueError(f"{path} must be a mapping")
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
    if "timed_step_count" in baseline:
        raise ValueError(f"{path}.timed_step_count applies only to training wall-time baselines")
    return result
