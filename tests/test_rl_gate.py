"""Verify the host-side training gate decides PASS, FAIL, or INCONCLUSIVE on the evidence it holds.

`verify/training/rl_gate.py` is the one place where both published training tasks turn a measured
curve into a verdict: `evaluate_curve` is called by `TrainVerifier` and by the SFT admission tool,
and its status decides whether the measured speedup is published or zeroed. The decision is pure, so
each boundary it holds is checked here offline instead of only inside a scored cluster run: the
strict-relative, upper-bound, and mixed comparison modes, the quarantine and invalid-family paths
that refuse a vacuous PASS, the trusted digest an untrusted measurement is bound to, and the failure
count the reward record publishes. The guide section a reviewer reads is bound to the same source.
"""
from __future__ import annotations

import ast
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from schemas.build import load_yaml
from verify.training import rl_gate
from verify.training.rl_gate import (
    GateStatus, check_rule, evaluate_curve, evaluate_fingerprints, evaluate_gate, evaluate_gate_v2,
    evaluate_layer, evaluate_semantic_families, frozen_digest, gate_failure_total,
    infra_error_result, mixed_error,
)
from verify.training.train_verifier import _build_rewards

ROOT = Path(__file__).resolve().parents[1]
GUIDE_HEADING = "## Training gate verdicts"
TRAINING_TASKS = ["train-mimo-7b-sft-fp8", "train-qwen3-4b-longctxgrpo"]
DIGEST = "a" * 64
MIXED = {"comparison": "mixed", "paths": ["value"], "pass_boundary": 1.0, "fail_boundary": 2.0,
         "abs_floor": 1.0, "rel_tol": 0.0, "scale_floor": 0.0}
STRICT = {"comparison": "strict-relative", "paths": ["value"], "pass_boundary": 1.0,
          "fail_boundary": 1.0, "abs_floor": 0.0, "rel_tol": 0.1, "scale_floor": 0.0}
UPPER = {"comparison": "upper-bound", "paths": ["value"], "pass_boundary": 0.5,
         "fail_boundary": 1.0, "abs_floor": 2.0, "rel_tol": 0.0, "scale_floor": 0.0}


def gate_policy(task: str) -> dict:
    return load_yaml(ROOT / "tasks" / task / "task.yaml")["verifier"]["scoring"]["gate_policy"]


def curve(losses, grad_norms) -> dict:
    return {"steps": [{"step": index, "loss": loss, "global_grad_norm": norm}
                      for index, (loss, norm) in enumerate(zip(losses, grad_norms, strict=True))]}


class Signals:
    """Stand-in for the pydantic signal models the curve protocols return."""

    def __init__(self, payload):
        self.payload = payload

    def model_dump(self):
        return copy.deepcopy(self.payload)


class StubProtocol:
    """Minimal curve protocol: the three attributes `evaluate_curve` is documented to need."""

    RESULT_SCHEMA = "rl-curve-result/4"

    def __init__(self, *, signal_error=None, family_error=None):
        self.signal_error = signal_error
        self.family_error = family_error
        self.seen_digest = None

    def validate_families(self, policy):
        if self.family_error is not None:
            raise self.family_error

    def validate_signals(self, measured, frozen, frozen_sha256):
        self.seen_digest = frozen_sha256
        if self.signal_error is not None:
            raise self.signal_error
        return Signals(measured)


# --- path resolution ------------------------------------------------------------------------


def test_paths_expand_lists_and_wildcards_and_report_every_omission():
    payload = {"steps": [{"loss": 1.0}, {"loss": 2.0}], "meta": {"b": 2, "a": 1}, "name": "run"}
    assert rl_gate._resolve(payload, "steps[].loss") == [("steps[0].loss", 1.0), ("steps[1].loss", 2.0)]
    # A wildcard reports the children in a stable order so evidence does not depend on insertion.
    assert rl_gate._resolve(payload, "meta.*") == [("meta.a", 1), ("meta.b", 2)]
    for path in ("steps[].grad", "name[]", "name.*", "absent.deep", "steps.loss"):
        values = [value for _, value in rl_gate._resolve(payload, path)]
        assert values and all(isinstance(value, rl_gate._Missing) for value in values), path
    # Every element is reported, not only the first omission.
    assert rl_gate._resolve({"steps": [{}, {}]}, "steps[].loss") == [
        ("steps[0].loss", rl_gate._MISSING), ("steps[1].loss", rl_gate._MISSING)]
    assert repr(rl_gate._MISSING) == "<missing>"


# --- legacy v1 tolerance rules --------------------------------------------------------------


def test_a_tolerance_rule_refuses_an_unusable_measurement_before_comparing():
    assert check_rule("p", 1.0, 1.0, {}) == "p: tolerance rule is empty"
    for value in (None, "1.0", True, float("nan"), float("inf"), [1.0]):
        assert "measured value is not finite" in check_rule("p", value, 1.0, {"abs": 1.0})
    assert "baseline value is not finite" in check_rule("p", 1.0, None, {"abs": 1.0})
    # Without a delta rule there is no baseline to read, so a bound alone decides.
    assert check_rule("p", 1.0, None, {"min": 0.0, "max": 2.0}) is None


def test_a_tolerance_rule_checks_bounds_then_absolute_and_relative_deltas():
    assert check_rule("p", -1.0, None, {"min": 0.0}) == "p: -1.0 < min 0.0"
    assert check_rule("p", 3.0, None, {"max": 2.0}) == "p: 3.0 > max 2.0"
    assert check_rule("p", 1.05, 1.0, {"abs": 0.1}) is None
    assert check_rule("p", 1.05, 1.0, {"rel": 0.1}) is None
    assert check_rule("p", 1.05, 1.0, {"abs": 0.01, "rel": 0.1}) is None
    reason = check_rule("p", 1.5, 1.0, {"abs": 0.01, "rel": 0.1})
    assert "exceeds abs=0.01, rel=0.1" in reason
    # A zero baseline falls back to REL_EPS rather than dividing by zero.
    assert check_rule("p", rl_gate.REL_EPS, 0.0, {"rel": 1.0}) is None
    assert check_rule("p", 1.0, 0.0, {"rel": 1.0}) is not None


def test_a_layer_treats_the_baseline_as_authoritative():
    measured = {"steps": [{"loss": 1.0}, {"loss": 1.0}], "metrics": {"a": 1.0, "extra": 9.0}}
    baseline = {"steps": [{"loss": 1.0}, {"loss": 1.0}], "metrics": {"a": 1.0}}
    rules = {"steps[].loss": {"abs": 0.0}, "metrics.*": {"abs": 0.0}}
    # A wildcard path tolerates an additional backend metric the baseline never recorded.
    assert evaluate_layer(measured, baseline, rules) == []
    short = {"steps": [{"loss": 1.0}], "metrics": {"a": 1.0}}
    assert evaluate_layer(short, baseline, {"steps[].loss": {"abs": 0.0}}) == [
        "steps[].loss: measured 1 items disagrees with baseline 2 items"]
    assert evaluate_layer(measured, {"steps": [{}, {"loss": 1.0}]}, {"steps[].loss": {"abs": 0.0}}) == [
        "steps[0].loss: baseline signal missing"]
    assert evaluate_layer({}, baseline, {"metrics.a": {"abs": 0.0}}) == [
        "metrics.a: measured signal missing"]
    assert evaluate_layer({"metrics": {"a": 2.0}}, baseline, {"metrics.a": {"abs": 0.0}}) == [
        "metrics.a: |2.0 - 1.0| = 1.0 exceeds abs=0.0"]


def test_checkpoint_fingerprints_compare_tensor_identity_exactly_and_stats_by_tolerance():
    entry = {"shape": [2, 2], "dtype": "bf16", "mean": 1.0}
    rules = {"mean": {"abs": 0.1}}
    assert evaluate_fingerprints({"tensors": {"w": entry}}, {"tensors": {"w": entry}}, rules) == []
    assert evaluate_fingerprints({}, {"tensors": {}}, rules) == ["checkpoint fingerprint missing tensors object"]
    assert evaluate_fingerprints({"tensors": {}}, {}, rules) == [
        "baseline checkpoint fingerprint missing tensors object"]
    baseline = {"tensors": {f"w{index}": entry for index in range(10)}}
    failures = evaluate_fingerprints({"tensors": {"other": entry}}, baseline, rules)
    assert failures[0] == ("checkpoint missing tensors: ['w0', 'w1', 'w2', 'w3', 'w4', 'w5', 'w6', 'w7']"
                           " (total 10)")
    assert failures[1] == "checkpoint unexpected tensors: ['other'] (total 1)"
    assert evaluate_fingerprints({"tensors": {"w": None}}, {"tensors": {"w": entry}}, rules) == [
        "w: fingerprint entry is not an object"]
    drifted = {"shape": [4], "dtype": "fp8", "mean": 5.0}
    failures = evaluate_fingerprints({"tensors": {"w": drifted}}, {"tensors": {"w": entry}}, rules)
    assert [reason.split(":")[0] for reason in failures] == ["w.shape", "w.dtype", "w.mean"]


def test_the_legacy_gate_counts_failures_per_layer_and_skips_absent_layers():
    assert evaluate_gate({}, {}, {}) == {"passed": True, "failures": {}, "failure_counts": {}}
    tolerances = {"deterministic": {"a": {"abs": 0.0}}, "statistical": {"b": {"abs": 0.0}},
                  "checkpoint": {"mean": {"abs": 0.0}}}
    measured = {"deterministic": {"a": 2.0}, "statistical": {"b": 2.0}}
    baseline = {"deterministic": {"a": 1.0}, "statistical": {"b": 1.0}}
    result = evaluate_gate(measured, baseline, tolerances)
    assert result["passed"] is False
    assert result["failure_counts"] == {"deterministic": 1, "statistical": 1, "checkpoint": 1}
    assert result["failures"]["checkpoint"] == [
        "checkpoint fingerprint missing; cannot compare optimizer state"]
    entry = {"shape": [1], "dtype": "bf16", "mean": 1.0}
    passing = evaluate_gate(baseline, baseline, tolerances,
                            {"tensors": {"w": entry}}, {"tensors": {"w": entry}})
    assert passing == {"passed": True, "failures": {}, "failure_counts": {}}
    drifted = evaluate_gate(baseline, baseline, tolerances,
                            {"tensors": {"w": {**entry, "mean": 2.0}}}, {"tensors": {"w": entry}})
    assert drifted["passed"] is False and drifted["failure_counts"] == {"checkpoint": 1}
    assert drifted["failures"]["checkpoint"] == ["w.mean: |2.0 - 1.0| = 1.0 exceeds abs=0.0"]


# --- mixed-tolerance normalization ----------------------------------------------------------


def test_mixed_error_normalizes_by_the_allowed_band_and_refuses_a_negative_floor():
    assert mixed_error(1.1, 1.0, abs_floor=0.0, rel_tol=0.1, scale_floor=0.0) == pytest.approx(1.0)
    assert mixed_error(1.5, 1.0, abs_floor=1.0, rel_tol=0.0, scale_floor=0.0) == pytest.approx(0.5)
    # The scale floor keeps a near-zero reference from shrinking the band to nothing.
    assert mixed_error(0.1, 0.0, abs_floor=0.0, rel_tol=0.1, scale_floor=10.0) == pytest.approx(0.1)
    for value in (float("nan"), float("inf")):
        assert mixed_error(value, 1.0, abs_floor=0.0, rel_tol=1.0, scale_floor=0.0) == math.inf
        assert mixed_error(1.0, 1.0, abs_floor=value, rel_tol=1.0, scale_floor=0.0) == math.inf
    # A zero band is an exact-equality requirement, never an automatic pass.
    assert mixed_error(1.0, 1.0, abs_floor=0.0, rel_tol=0.0, scale_floor=0.0) == 0.0
    assert mixed_error(1.0, 0.0, abs_floor=0.0, rel_tol=1.0, scale_floor=0.0) == math.inf
    for floors in ({"abs_floor": -1.0}, {"rel_tol": -1.0}, {"scale_floor": -1.0}):
        with pytest.raises(ValueError, match="must be non-negative"):
            mixed_error(1.0, 1.0, **{"abs_floor": 0.0, "rel_tol": 0.0, "scale_floor": 0.0, **floors})


# --- semantic families ----------------------------------------------------------------------


@pytest.mark.parametrize("task", TRAINING_TASKS)
def test_published_policies_accept_their_reference_and_reject_a_drifted_curve(task):
    policy = gate_policy(task)
    families, quarantined = policy["semantic_families"], policy["quarantined"]
    reference = curve([2.0, 1.5, 1.0], [1.0, 0.8, 0.6])
    passing = evaluate_semantic_families(reference, reference, families, quarantined=quarantined)
    assert passing["status"] == "PASS" and passing["passed"] is True
    assert passing["fail_families"] == [] and passing["inconclusive_families"] == []
    # The published loss tolerance is relative, so 1.9 is 5% away from a reference of 2.0.
    drifted = evaluate_semantic_families(curve([1.9, 1.5, 1.0], [1.0, 0.8, 0.6]), reference,
                                         families, quarantined=quarantined)
    assert drifted["status"] == "FAIL" and drifted["fail_families"] == ["loss_curve"]
    assert drifted["evidence"]["grad_norm_curve"]["status"] == "PASS"
    inside = evaluate_semantic_families(curve([2.01, 1.5, 1.0], [1.05, 0.8, 0.6]), reference,
                                        families, quarantined=quarantined)
    assert inside["status"] == "PASS"


def test_strict_relative_mode_fails_at_its_boundary_and_reports_the_tolerance():
    reference = {"value": 1.0}
    passing = evaluate_semantic_families({"value": 1.0999}, reference, {"f": STRICT})
    assert passing["status"] == "PASS"
    assert passing["evidence"]["f"]["comparison"] == "strict-relative"
    assert passing["evidence"]["f"]["relative_tolerance"] == 0.1
    # The boundary itself is a failure: the normalized error must stay below 1.
    assert evaluate_semantic_families({"value": 1.1}, reference, {"f": STRICT})["status"] == "FAIL"
    # A zero reference accepts only an exact zero.
    assert evaluate_semantic_families({"value": 0.0}, {"value": 0.0}, {"f": STRICT})["status"] == "PASS"
    assert evaluate_semantic_families({"value": 1e-18}, {"value": 0.0}, {"f": STRICT})["status"] == "FAIL"


def test_mixed_mode_keeps_an_inconclusive_band_that_is_never_scored_as_a_verdict():
    reference = {"value": 0.0}
    assert evaluate_semantic_families({"value": 0.5}, reference, {"f": MIXED})["status"] == "PASS"
    gray = evaluate_semantic_families({"value": 1.5}, reference, {"f": MIXED})
    assert gray["status"] == "INCONCLUSIVE" and gray["passed"] is False
    assert gray["fail_families"] == [] and gray["inconclusive_families"] == ["f"]
    assert gray["evidence"]["f"]["status"] == "INCONCLUSIVE"
    assert "comparison" not in gray["evidence"]["f"]
    failing = evaluate_semantic_families({"value": 2.0}, reference, {"f": MIXED})
    assert failing["status"] == "FAIL" and failing["fail_families"] == ["f"]


def test_upper_bound_mode_caps_an_error_signal_and_refuses_a_negative_one():
    reference = {"value": 0.0}
    # The floor is the cap itself: the reported error is the measurement over `abs_floor`.
    assert evaluate_semantic_families({"value": 1.0}, reference, {"f": UPPER})["status"] == "PASS"
    gray = evaluate_semantic_families({"value": 1.5}, reference, {"f": UPPER})
    assert gray["status"] == "INCONCLUSIVE"
    assert gray["evidence"]["f"]["family_error"] == pytest.approx(0.75)
    assert gray["evidence"]["f"]["comparison"] == "upper-bound"
    assert evaluate_semantic_families({"value": 2.0}, reference, {"f": UPPER})["status"] == "FAIL"
    negative = evaluate_semantic_families({"value": -1.0}, reference, {"f": UPPER})
    assert negative["status"] == "FAIL"
    assert negative["evidence"]["f"]["missing"] == ["value: error must be nonnegative"]


@pytest.mark.parametrize("rule, reason", [
    pytest.param({**MIXED, "paths": []}, "paths must be a non-empty list", id="no-paths"),
    pytest.param({**MIXED, "paths": "value"}, "paths must be a non-empty list", id="paths-string"),
    pytest.param({k: v for k, v in MIXED.items() if k != "paths"}, "paths must be a non-empty list",
                 id="paths-absent"),
    pytest.param({**MIXED, "pass_boundary": None}, "finite non-negative numbers", id="boundary-none"),
    pytest.param({**MIXED, "fail_boundary": "2.0"}, "finite non-negative numbers", id="boundary-string"),
    pytest.param({**MIXED, "abs_floor": None}, "finite non-negative numbers", id="floor-none"),
    pytest.param({**MIXED, "abs_floor": -1.0}, "finite non-negative numbers", id="floor-negative"),
    pytest.param({**MIXED, "rel_tol": "0.1"}, "finite non-negative numbers", id="floor-string"),
    pytest.param({**MIXED, "scale_floor": True}, "finite non-negative numbers", id="floor-boolean"),
    pytest.param({**MIXED, "abs_floor": float("inf")}, "finite non-negative numbers", id="floor-infinite"),
    pytest.param({**MIXED, "fail_boundary": 1.0}, "mixed requires", id="mixed-empty-band"),
    pytest.param({**MIXED, "comparison": "unknown"}, "mixed requires", id="unknown-mode"),
    pytest.param({**STRICT, "rel_tol": 0.0}, "strict-relative requires", id="strict-zero-tolerance"),
    pytest.param({**STRICT, "pass_boundary": 0.9}, "strict-relative requires", id="strict-boundary"),
    pytest.param({**STRICT, "scale_floor": 0.1}, "strict-relative requires", id="strict-scale-floor"),
    pytest.param({**UPPER, "abs_floor": 0.0}, "upper-bound requires", id="upper-zero-floor"),
    pytest.param({**UPPER, "rel_tol": 0.1}, "upper-bound requires", id="upper-relative-tolerance"),
])
def test_a_family_rule_the_gate_cannot_read_is_inconclusive_rather_than_a_verdict(rule, reason):
    result = evaluate_semantic_families({"value": 1.0}, {"value": 1.0}, {"f": rule})
    assert result["status"] == "INCONCLUSIVE" and result["passed"] is False
    assert result["inconclusive_families"] == ["f"] and result["fail_families"] == []
    assert set(result["evidence"]["f"]) == {"status", "reason"}
    assert result["evidence"]["f"]["status"] == "INVALID"
    assert reason in result["evidence"]["f"]["reason"]


def test_a_missing_or_mismatched_signal_fails_the_family_it_belongs_to():
    reference = curve([2.0, 1.5], [1.0, 0.8])
    families = {"loss_curve": {**STRICT, "paths": ["steps[].loss"]}}
    absent = evaluate_semantic_families({"steps": [{}, {}]}, reference, families)
    assert absent["status"] == "FAIL" and absent["fail_families"] == ["loss_curve"]
    assert absent["evidence"]["loss_curve"]["missing"] == ["steps[0].loss", "steps[1].loss"]
    assert absent["evidence"]["loss_curve"]["family_error"] == math.inf
    short = evaluate_semantic_families(curve([2.0], [1.0]), reference, families)
    assert short["evidence"]["loss_curve"]["missing"] == ["steps[].loss: item count mismatch"]
    nonnumeric = evaluate_semantic_families({"steps": [{"loss": "2.0"}, {"loss": 1.5}]},
                                            reference, families)
    assert nonnumeric["status"] == "FAIL"
    assert nonnumeric["evidence"]["loss_curve"]["missing"] == ["steps[0].loss"]


def test_the_worst_elements_are_reported_in_order_and_bounded():
    count = 12
    reference = curve([1.0] * count, [1.0] * count)
    measured = curve([1.0 + index / 100 for index in range(count)], [1.0] * count)
    families = {"loss_curve": {**STRICT, "paths": ["steps[].loss"]}}
    worst = evaluate_semantic_families(measured, reference, families)["evidence"]["loss_curve"]["worst"]
    assert len(worst) == 8
    assert [path for path, _ in worst] == [f"steps[{index}].loss" for index in range(count - 1, 3, -1)]
    assert worst == sorted(worst, key=lambda item: item[1], reverse=True)


def test_a_quarantined_family_is_reported_but_can_never_carry_the_whole_verdict():
    reference = {"value": 1.0}
    families = {"f": {**STRICT, "quarantined": True, "reason": "known upstream flake"},
                "g": dict(STRICT)}
    result = evaluate_semantic_families({"value": 1.0}, reference, families, quarantined=["g"])
    assert result["status"] == "INCONCLUSIVE"
    assert result["evidence"] == {
        "f": {"status": "QUARANTINED", "reason": "known upstream flake"},
        "g": {"status": "QUARANTINED", "reason": None}}
    assert result["quarantined_families"] == ["g"]
    # An empty family set is the same vacuous PASS and is refused the same way.
    assert evaluate_semantic_families({}, {}, {})["status"] == "INCONCLUSIVE"
    mixed = evaluate_semantic_families({"value": 1.0}, reference, families, quarantined=[])
    assert mixed["status"] == "PASS" and mixed["evidence"]["f"]["status"] == "QUARANTINED"


def test_exact_invariants_override_a_passing_numerical_verdict():
    reference = {"value": 1.0, "renderer": "chat", "steps": [{"id": "a"}]}
    measured = {"value": 1.0, "renderer": "chat", "steps": [{"id": "a"}]}
    paths = ["renderer", "steps[].id"]
    passing = evaluate_gate_v2(measured, reference, {"f": STRICT}, exact_paths=paths)
    assert passing["status"] == "PASS" and passing["exact_failures"] == []
    changed = evaluate_gate_v2({**measured, "renderer": "base"}, reference, {"f": STRICT},
                               exact_paths=paths)
    assert changed["status"] == "FAIL" and changed["passed"] is False
    assert changed["exact_failures"] == ["renderer: measured='base', reference='chat'"]
    absent = evaluate_gate_v2({"value": 1.0}, reference, {"f": STRICT}, exact_paths=["renderer"])
    assert absent["exact_failures"] == ["renderer: signal missing"]
    counted = evaluate_gate_v2({**measured, "steps": [{"id": "a"}, {"id": "b"}]}, reference,
                               {"f": STRICT}, exact_paths=["steps[].id"])
    assert counted["exact_failures"] == ["steps[].id: item count mismatch"]
    # An inconclusive numerical verdict stays inconclusive when the invariants hold.
    gray = evaluate_gate_v2({"value": 1.5}, {"value": 0.0}, {"f": MIXED}, exact_paths=[])
    assert gray["status"] == "INCONCLUSIVE" and gray["exact_failures"] == []


def test_an_infrastructure_error_is_reported_as_its_own_unscoreable_status():
    result = infra_error_result("volume mount timed out")
    assert result["status"] == str(GateStatus.INFRA_ERROR) and result["passed"] is False
    assert result["reason"] == "volume mount timed out"
    assert result["schema"] == "rl-gate-result/2"
    assert result["fail_families"] == [] and result["inconclusive_families"] == []


# --- curve evaluation and the trusted/untrusted boundary ------------------------------------


def test_curve_evaluation_binds_the_measurement_to_the_trusted_frozen_digest():
    policy = {**gate_policy(TRAINING_TASKS[0]),
              "assets": {"frozen": {"path": "/mnt/example/frozen.json", "sha256": DIGEST, "bytes": 4}}}
    reference = SimpleNamespace(signals=Signals(curve([2.0, 1.5], [1.0, 0.8])))
    protocol = StubProtocol()
    result = evaluate_curve(curve([2.0, 1.5], [1.0, 0.8]), reference, object(), policy, protocol)
    assert protocol.seen_digest == DIGEST
    assert result["status"] == "PASS" and result["schema"] == "rl-curve-result/4"


@pytest.mark.parametrize("error", [ValueError("signals are not a curve"), TypeError("not an object"),
                                   KeyError("steps")])
def test_a_measurement_schema_violation_is_the_candidate_failing_not_a_contract_error(error):
    policy = {**gate_policy(TRAINING_TASKS[0]),
              "assets": {"frozen": {"path": "/mnt/example/frozen.json", "sha256": DIGEST, "bytes": 4}}}
    result = evaluate_curve({}, SimpleNamespace(), object(), policy, StubProtocol(signal_error=error))
    assert result == {"schema": "rl-curve-result/4", "status": "FAIL", "passed": False,
                      "exact_failures": [str(error)], "evidence": {}}


@pytest.mark.parametrize("assets", [
    pytest.param(None, id="absent"),
    pytest.param("frozen.json", id="not-an-object"),
    pytest.param({}, id="no-frozen-group"),
    pytest.param({"frozen": "frozen.json"}, id="frozen-not-an-object"),
    pytest.param({"frozen": {}}, id="no-digest"),
    pytest.param({"frozen": {"sha256": None}}, id="digest-absent"),
    pytest.param({"frozen": {"sha256": 7}}, id="digest-not-a-string"),
    pytest.param({"frozen": {"sha256": "a" * 63}}, id="digest-too-short"),
    pytest.param({"frozen": {"sha256": "A" * 64}}, id="digest-uppercase"),
    pytest.param({"frozen": {"sha256": f"{'a' * 63}z"}}, id="digest-not-hex"),
])
def test_a_frozen_asset_block_the_gate_cannot_read_is_a_contract_error_not_a_candidate_failure(assets):
    policy = {key: value for key, value in gate_policy(TRAINING_TASKS[0]).items() if key != "assets"}
    if assets is not None:
        policy["assets"] = assets
    protocol = StubProtocol()
    with pytest.raises(ValueError, match="gate_policy.assets.frozen.sha256"):
        evaluate_curve({}, SimpleNamespace(), object(), policy, protocol)
    # The measurement is never even compared, so no candidate is blamed for a contract defect.
    assert protocol.seen_digest is None


def test_a_family_contract_error_is_raised_rather_than_scored():
    policy = {**gate_policy(TRAINING_TASKS[0]), "assets": {"frozen": {"sha256": DIGEST}}}
    protocol = StubProtocol(family_error=ValueError("curve required loss/gn families"))
    with pytest.raises(ValueError, match="curve required"):
        evaluate_curve({}, SimpleNamespace(), object(), policy, protocol)
    assert protocol.seen_digest is None
    assert frozen_digest(policy) == DIGEST


def test_the_default_curve_protocol_is_the_published_rl_curve_payload(monkeypatch):
    requested, protocol = [], StubProtocol()

    def record(name):
        requested.append(name)
        return protocol

    monkeypatch.setattr("verify.resources.payload_module", record)
    policy = {"semantic_families": {"f": STRICT}, "quarantined": [],
              "assets": {"frozen": {"sha256": DIGEST}}}
    result = evaluate_curve({"value": 1.0}, SimpleNamespace(signals=Signals({"value": 1.0})),
                            object(), policy)
    assert requested == ["rl_curve_protocol.py"]
    assert result["status"] == "PASS"


# --- published failure counts ---------------------------------------------------------------


def test_the_failure_count_reads_both_result_schemas():
    assert gate_failure_total({}) == 0
    assert gate_failure_total({"failure_counts": {"deterministic": 2, "checkpoint": 1}}) == 3
    assert gate_failure_total({"status": "PASS", "fail_families": [], "exact_failures": []}) == 0
    assert gate_failure_total({"fail_families": ["loss_curve"], "exact_failures": ["renderer"],
                               "performance_contract_failures": ["step budget", "patch"]}) == 4
    # A malformed field contributes nothing instead of being counted by its characters.
    assert gate_failure_total({"exact_failures": "renderer", "fail_families": None}) == 0


def counted_result_keys() -> set[str]:
    """The gate-result keys `gate_failure_total` reads, taken from its own source."""
    module = ast.parse((ROOT / "verify" / "training" / "rl_gate.py").read_text())
    function = next(node for node in module.body
                    if isinstance(node, ast.FunctionDef) and node.name == "gate_failure_total")
    return {node.value for statement in function.body[1:] for node in ast.walk(statement)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)}


def test_the_guide_names_every_status_and_every_counted_failure_list():
    section = (ROOT / "verify" / "README.md").read_text().split(GUIDE_HEADING, 1)[1]
    section = section.split("\n## ", 1)[0]
    for status in GateStatus:
        assert f"`{status}`" in section, status
    # A reviewer reads the guide to know which failures the published count covers, so a key the
    # count starts or stops reading has to be documented with it.
    keys = counted_result_keys()
    assert keys == {"failure_counts", "fail_families", "exact_failures",
                    "performance_contract_failures"}
    for key in keys:
        assert f"`{key}`" in section, key


def test_a_training_reward_publishes_the_failures_its_gate_result_actually_names():
    summary = {"timed_steps_sec": 180, "timed_step_count": 100}
    reference = curve([2.0, 1.5], [1.0, 0.8])
    policy = gate_policy(TRAINING_TASKS[0])
    passing = evaluate_semantic_families(reference, reference, policy["semantic_families"],
                                         quarantined=policy["quarantined"])
    rewards = _build_rewards(summary, passing, 1000)
    assert rewards["reward"] == 2 and rewards["gate_passed"] == 1
    assert rewards["gate_status"] == "PASS" and rewards["gate_failure_count"] == 0
    failing = evaluate_semantic_families(curve([1.9, 1.5], [1.0, 0.8]), reference,
                                         policy["semantic_families"],
                                         quarantined=policy["quarantined"])
    failing["performance_contract_failures"] = ["summary.timed_step_count does not match workload"]
    rewards = _build_rewards(summary, failing, 1000)
    assert rewards["reward"] == 0 and rewards["gate_passed"] == 0
    assert rewards["gate_status"] == "FAIL" and rewards["gate_failure_count"] == 2
    legacy = _build_rewards(summary, {"passed": False, "failure_counts": {"deterministic": 3}}, 1000)
    assert legacy["gate_status"] == "FAIL" and legacy["gate_failure_count"] == 3
