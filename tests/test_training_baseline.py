"""Verify uncalibrated training drafts cannot score while calibrated baselines keep unit conversion."""

from copy import deepcopy

import pytest

from schemas.performance_baseline import training_baseline_seconds, validate_performance_baseline


def scoring():
    return {
        "verifier": "verify.training.train_verifier:TrainVerifier",
        "workload": {"timed_steps": 106},
        "gate_policy": {"admission": {"status": "pending"}},
        "performance_baseline": {
            "status": "pending_real_cluster_calibration", "steps_per_hour": None,
            "unit": "step/hour", "higher_is_better": True,
        },
    }


def test_pending_compiles_but_cannot_score():
    cfg = scoring()
    assert validate_performance_baseline(cfg)["timed_step_count"] == 106
    with pytest.raises(ValueError, match="cannot be scored"):
        training_baseline_seconds(cfg["performance_baseline"])


@pytest.mark.parametrize("mutation", [
    {"steps_per_hour": 1472.256059717387},
    {"extra": {"timed_steps_sec": 259.1940426947549}},
    {"timed_step_count": 106},
    {"higher_is_better": 1},
    {"unit": "steps/s"},
])
def test_pending_cannot_inherit_bf16_denominator(mutation):
    cfg = scoring()
    cfg["performance_baseline"].update(mutation)
    with pytest.raises(ValueError):
        validate_performance_baseline(cfg)


def test_quality_admitted_can_calibrate_performance_but_cannot_score():
    cfg = scoring()
    cfg["gate_policy"]["admission"]["status"] = "admitted"
    assert validate_performance_baseline(cfg)["status"] == "pending_real_cluster_calibration"
    with pytest.raises(ValueError, match="cannot be scored"):
        training_baseline_seconds(cfg["performance_baseline"])


def test_bf16_baseline_round_trip_and_smoke_workload():
    cfg = scoring()
    cfg["performance_baseline"] = {
        "steps_per_hour": 1472.256059717387, "timed_step_count": 106,
        "unit": "step/hour", "higher_is_better": True,
        "extra": {"timed_steps_sec": 259.1940426947549},
    }
    assert training_baseline_seconds(cfg["performance_baseline"]) == pytest.approx(259.1940426947549)
    assert validate_performance_baseline(cfg)["timed_step_count"] == 106
    cfg["experiments"] = {"performance": {"overrides": {"workload": {"timed_steps": 3}}}}
    assert validate_performance_baseline(cfg)["timed_step_count"] == 3
    changed = deepcopy(cfg)
    changed["performance_baseline"]["extra"]["timed_steps_sec"] *= 2
    with pytest.raises(ValueError, match="disagrees with steps_per_hour"):
        validate_performance_baseline(changed)


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf")])
def test_invalid_rates_rejected(value):
    baseline = {"steps_per_hour": value, "timed_step_count": 106,
                "unit": "step/hour", "higher_is_better": True}
    with pytest.raises(ValueError):
        training_baseline_seconds(baseline)
