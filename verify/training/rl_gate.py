"""Pure host-side evaluation functions for training correctness gates.

Evaluates discrete protocol invariants and teacher-forced functional witnesses.
Numerical signals use semantic-family strict-relative, upper-bound, or mixed tolerances,
producing PASS, FAIL, INCONCLUSIVE, or INFRA_ERROR with optional family quarantine.

Retains legacy v1 layer/fingerprint helpers for migration tests.
All task constants and policies come from ``tests/verifier-config.json``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

REL_EPS = 1e-12
FINGERPRINT_EXACT_KEYS = ("shape", "dtype")
_HEX_DIGITS = frozenset("0123456789abcdef")


class GateStatus(StrEnum):
    """Scorable gate statuses serialized directly into JSON artifacts."""

    PASS = "PASS"
    FAIL = "FAIL"
    INCONCLUSIVE = "INCONCLUSIVE"
    INFRA_ERROR = "INFRA_ERROR"


# Verdicts that settle nothing about the candidate, so a trial carrying one has to be
# retried instead of scored. Scoring, the performance-contract fold, and the offline
# receipt audit all have to agree on this set, so it is defined once here.
NON_SCOREABLE_STATUSES = frozenset({GateStatus.INCONCLUSIVE, GateStatus.INFRA_ERROR})


def _resolve(payload: object, path: str) -> list[tuple[str, object]]:
    """Resolve dotted / `[]` / `*` paths into (expanded_path, value) pairs.

    Missing fields return sentinel entries so callers can report all omissions
    in one pass instead of failing on the first key.
    """
    resolved: list[tuple[str, object]] = [("", payload)]
    for raw_segment in path.split("."):
        if raw_segment == "*":
            stepped = []
            for prefix, value in resolved:
                if not isinstance(value, Mapping):
                    stepped.append((f"{prefix}.*" if prefix else "*", _MISSING))
                    continue
                stepped.extend(
                    (f"{prefix}.{key}" if prefix else str(key), value[key])
                    for key in sorted(value, key=str)
                )
            resolved = stepped
            continue
        expand = raw_segment.endswith("[]")
        segment = raw_segment[:-2] if expand else raw_segment
        stepped = []
        for prefix, value in resolved:
            here = f"{prefix}.{segment}" if prefix else segment
            if not isinstance(value, Mapping) or segment not in value:
                stepped.append((here, _MISSING))
                continue
            child = value[segment]
            if not expand:
                stepped.append((here, child))
                continue
            if not isinstance(child, Sequence) or isinstance(child, (str, bytes)):
                stepped.append((here, _MISSING))
                continue
            stepped.extend(
                (f"{here}[{index}]", item) for index, item in enumerate(child)
            )
        resolved = stepped
    return resolved


class _Missing:
    """Sentinel for missing paths (distinct from a valid reported None)."""

    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _mixed_floors(rule: Mapping[str, Any]) -> dict[str, float] | None:
    """Return the mixed-tolerance floors, or None when one is not a finite non-negative number.

    Floors reach the gate from the task contract, so a value the normalizer cannot
    use has to mark the family invalid instead of raising out of the decision.
    """
    floors: dict[str, float] = {}
    for key in ("abs_floor", "rel_tol", "scale_floor"):
        number = _as_float(rule.get(key, 0.0))
        if number is None or number < 0:
            return None
        floors[key] = number
    return floors


def check_rule(
    path: str, measured: object, baseline: object, rule: Mapping[str, Any]
) -> str | None:
    """Check one tolerance rule; return None on pass or a human-readable failure string."""
    if not rule:
        return f"{path}: tolerance rule is empty"
    measured_value = _as_float(measured)
    if measured_value is None:
        return f"{path}: measured value is not finite ({measured!r})"

    if "min" in rule:
        limit = float(rule["min"])
        if measured_value < limit:
            return f"{path}: {measured_value!r} < min {limit!r}"
    if "max" in rule:
        limit = float(rule["max"])
        if measured_value > limit:
            return f"{path}: {measured_value!r} > max {limit!r}"

    has_delta_rule = "abs" in rule or "rel" in rule
    if not has_delta_rule:
        return None
    baseline_value = _as_float(baseline)
    if baseline_value is None:
        return f"{path}: baseline value is not finite ({baseline!r})"
    delta = abs(measured_value - baseline_value)
    if "abs" in rule and delta <= float(rule["abs"]):
        return None
    if "rel" in rule:
        allowed = float(rule["rel"]) * max(abs(baseline_value), REL_EPS)
        if delta <= allowed:
            return None
    limits = ", ".join(f"{key}={rule[key]!r}" for key in ("abs", "rel") if key in rule)
    return (
        f"{path}: |{measured_value!r} - {baseline_value!r}| = {delta!r} exceeds {limits}"
    )


def evaluate_layer(
    measured: object,
    baseline: object,
    tolerances: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Compare measured signals against baseline using one layer tolerance map.

    Baseline defines the authoritative keys; `[]` paths require matching lengths
    while `*` permits additional backend observability metrics.
    Missing required baseline signals are always reported as failures.
    """
    failures: list[str] = []
    for path, rule in tolerances.items():
        measured_items = dict(_resolve(measured, path))
        baseline_items = _resolve(baseline, path)
        if "[]" in path and len(measured_items) != len(baseline_items):
            failures.append(
                f"{path}: measured {len(measured_items)} items disagrees with baseline "
                f"{len(baseline_items)} items"
            )
            continue
        for resolved_path, baseline_value in baseline_items:
            if isinstance(baseline_value, _Missing):
                failures.append(f"{resolved_path}: baseline signal missing")
                continue
            if resolved_path not in measured_items or isinstance(
                measured_items[resolved_path], _Missing
            ):
                failures.append(f"{resolved_path}: measured signal missing")
                continue
            reason = check_rule(
                resolved_path, measured_items[resolved_path], baseline_value, rule
            )
            if reason is not None:
                failures.append(reason)
    return failures


def evaluate_fingerprints(
    measured: Mapping[str, object],
    baseline: Mapping[str, object],
    tolerances: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Compare weights and optimizer-state tensor statistical fingerprints.

    Tensor entries take the form `{"tensors": {name: {shape, dtype, mean,
    absmax, l2}}}`. Tensor keys, shapes, and dtypes must match exactly;
    summary stats follow the `tensor.<stat>` tolerance
    rules.
    """
    failures: list[str] = []
    measured_tensors = measured.get("tensors")
    baseline_tensors = baseline.get("tensors")
    if not isinstance(measured_tensors, Mapping):
        return ["checkpoint fingerprint missing tensors object"]
    if not isinstance(baseline_tensors, Mapping):
        return ["baseline checkpoint fingerprint missing tensors object"]

    missing = sorted(set(baseline_tensors) - set(measured_tensors))
    extra = sorted(set(measured_tensors) - set(baseline_tensors))
    if missing:
        failures.append(f"checkpoint missing tensors: {missing[:8]} (total {len(missing)})")
    if extra:
        failures.append(f"checkpoint unexpected tensors: {extra[:8]} (total {len(extra)})")

    for name in sorted(set(measured_tensors) & set(baseline_tensors)):
        measured_stats = measured_tensors[name]
        baseline_stats = baseline_tensors[name]
        if not isinstance(measured_stats, Mapping) or not isinstance(
            baseline_stats, Mapping
        ):
            failures.append(f"{name}: fingerprint entry is not an object")
            continue
        for key in FINGERPRINT_EXACT_KEYS:
            if measured_stats.get(key) != baseline_stats.get(key):
                failures.append(
                    f"{name}.{key}: {measured_stats.get(key)!r} != "
                    f"{baseline_stats.get(key)!r}"
                )
        for stat, rule in tolerances.items():
            reason = check_rule(
                f"{name}.{stat}",
                measured_stats.get(stat, _MISSING),
                baseline_stats.get(stat, _MISSING),
                rule,
            )
            if reason is not None:
                failures.append(reason)
    return failures


def evaluate_gate(
    measured: Mapping[str, object],
    baseline: Mapping[str, object],
    tolerances: Mapping[str, Mapping[str, Mapping[str, Any]]],
    measured_fingerprint: Mapping[str, object] | None = None,
    baseline_fingerprint: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run legacy v1 gate and return `{passed, failures, failure_counts}`.

    The three `tolerances` keys correspond to deterministic, statistical, and checkpoint
    layers; absent layers are skipped during staged calibration.
    """
    failures: dict[str, list[str]] = {}
    for layer in ("deterministic", "statistical"):
        rules = tolerances.get(layer)
        if not rules:
            continue
        layer_failures = evaluate_layer(measured.get(layer), baseline.get(layer), rules)
        if layer_failures:
            failures[layer] = layer_failures

    checkpoint_rules = tolerances.get("checkpoint")
    if checkpoint_rules:
        if measured_fingerprint is None or baseline_fingerprint is None:
            failures["checkpoint"] = ["checkpoint fingerprint missing; cannot compare optimizer state"]
        else:
            checkpoint_failures = evaluate_fingerprints(
                measured_fingerprint, baseline_fingerprint, checkpoint_rules
            )
            if checkpoint_failures:
                failures["checkpoint"] = checkpoint_failures

    return {
        "passed": not failures,
        "failures": failures,
        "failure_counts": {layer: len(items) for layer, items in failures.items()},
    }


def mixed_error(
    measured: float,
    reference: float,
    *,
    abs_floor: float,
    rel_tol: float,
    scale_floor: float,
) -> float:
    """Return mixed-tolerance normalized error, handling near-zero references."""
    values = (measured, reference, abs_floor, rel_tol, scale_floor)
    if not all(math.isfinite(float(value)) for value in values):
        return math.inf
    if abs_floor < 0 or rel_tol < 0 or scale_floor < 0:
        raise ValueError("abs_floor/rel_tol/scale_floor must be non-negative")
    allowed = abs_floor + rel_tol * max(abs(reference), scale_floor)
    if allowed <= 0:
        return 0.0 if measured == reference else math.inf
    return abs(measured - reference) / allowed


def evaluate_semantic_families(
    measured: Mapping[str, object],
    reference: Mapping[str, object],
    families: Mapping[str, Mapping[str, Any]],
    *,
    quarantined: Sequence[str] = (),
) -> dict[str, object]:
    """Evaluate semantic-family numerical gates with strict-relative, upper-bound, or mixed boundaries.

    Mixed mode keeps the ``pass_boundary < fail_boundary`` inconclusive band.
    Strict-relative mode requires zero floors, positive rel_tol, and pass/fail boundary 1.
    Upper-bound mode caps already non-negative error signals directly.
    Each family takes the max error across all elements; zero references accept only zero.
    """
    quarantine = frozenset(quarantined)
    evidence: dict[str, object] = {}
    fail_families: list[str] = []
    gray_families: list[str] = []
    invalid_families: list[str] = []

    for name, rule in families.items():
        if name in quarantine or bool(rule.get("quarantined", False)):
            evidence[name] = {"status": "QUARANTINED", "reason": rule.get("reason")}
            continue
        paths = rule.get("paths")
        if (
            not isinstance(paths, Sequence)
            or isinstance(paths, (str, bytes))
            or not paths
        ):
            invalid_families.append(name)
            evidence[name] = {"status": "INVALID", "reason": "paths must be a non-empty list"}
            continue
        comparison = rule.get("comparison", "mixed")
        pass_boundary = _as_float(rule.get("pass_boundary", 0.0))
        fail_boundary = _as_float(rule.get("fail_boundary", 0.0))
        floors = _mixed_floors(rule)
        if pass_boundary is None or fail_boundary is None or floors is None:
            invalid_families.append(name)
            evidence[name] = {
                "status": "INVALID",
                "reason": "boundaries and tolerance floors must be finite non-negative numbers",
            }
            continue
        if comparison == "strict-relative":
            relative = _as_float(rule.get("rel_tol"))
            valid_boundaries = (
                pass_boundary == 1
                and fail_boundary == 1
                and _as_float(rule.get("abs_floor")) == 0
                and _as_float(rule.get("scale_floor")) == 0
                and relative is not None and relative > 0
            )
            boundary_reason = "strict-relative requires zero floors, positive rel_tol, and pass/fail boundaries equal to 1"
        elif comparison == "upper-bound":
            scale = _as_float(rule.get("abs_floor"))
            valid_boundaries = (
                0 <= pass_boundary < fail_boundary
                and scale is not None and scale > 0
                and _as_float(rule.get("rel_tol")) == 0
                and _as_float(rule.get("scale_floor")) == 0
            )
            boundary_reason = "upper-bound requires positive abs_floor, zero rel_tol/scale_floor, and pass < fail"
        else:
            valid_boundaries = comparison == "mixed" and 0 <= pass_boundary < fail_boundary
            boundary_reason = "mixed requires 0 <= pass_boundary < fail_boundary and a valid comparison mode"
        if not valid_boundaries:
            invalid_families.append(name)
            evidence[name] = {"status": "INVALID", "reason": boundary_reason}
            continue
        errors: list[tuple[str, float]] = []
        missing: list[str] = []
        for path_value in paths:
            path = str(path_value)
            measured_items = dict(_resolve(measured, path))
            reference_items = _resolve(reference, path)
            if "[]" in path and len(measured_items) != len(reference_items):
                missing.append(f"{path}: item count mismatch")
                continue
            for resolved_path, reference_value in reference_items:
                measured_value = measured_items.get(resolved_path, _MISSING)
                left = _as_float(measured_value)
                right = _as_float(reference_value)
                if left is None or right is None:
                    missing.append(resolved_path)
                    continue
                if comparison == "upper-bound":
                    if left < 0:
                        missing.append(f"{resolved_path}: error must be nonnegative")
                    else:
                        errors.append((resolved_path, left / floors["abs_floor"]))
                    continue
                errors.append((resolved_path, mixed_error(left, right, **floors)))
        family_error = max((value for _, value in errors), default=math.inf)
        if missing:
            status = GateStatus.FAIL
            fail_families.append(name)
        elif comparison == "strict-relative":
            status = GateStatus.PASS if family_error < 1 else GateStatus.FAIL
            if status == GateStatus.FAIL:
                fail_families.append(name)
        elif family_error <= pass_boundary:
            status = GateStatus.PASS
        elif family_error < fail_boundary:
            status = GateStatus.INCONCLUSIVE
            gray_families.append(name)
        else:
            status = GateStatus.FAIL
            fail_families.append(name)
        evidence[name] = {
            "status": str(status),
            "family_error": family_error,
            "pass_boundary": pass_boundary,
            "fail_boundary": fail_boundary,
            "worst": sorted(errors, key=lambda item: item[1], reverse=True)[:8],
            "missing": missing,
        }
        if comparison == "strict-relative":
            evidence[name]["comparison"] = comparison
            evidence[name]["relative_tolerance"] = floors["rel_tol"]
        elif comparison == "upper-bound":
            evidence[name]["comparison"] = comparison

    # Reject empty or fully quarantined family sets to prevent vacuous PASS.
    active = [item for item in evidence.values() if item["status"] != "QUARANTINED"]
    if not active or invalid_families or gray_families:
        status = GateStatus.INCONCLUSIVE
    elif fail_families:
        status = GateStatus.FAIL
    else:
        status = GateStatus.PASS
    return {
        "schema": "rl-gate-result/2",
        "status": str(status),
        "passed": status == GateStatus.PASS,
        "evidence": evidence,
        "fail_families": fail_families,
        "inconclusive_families": [*invalid_families, *gray_families],
        "quarantined_families": sorted(quarantine),
    }


def infra_error_result(reason: str) -> dict[str, object]:
    """Classify scheduling, network, or mount errors explicitly as INFRA_ERROR rather than FAIL."""
    return {
        "schema": "rl-gate-result/2",
        "status": str(GateStatus.INFRA_ERROR),
        "passed": False,
        "reason": reason,
        "evidence": {},
        "fail_families": [],
        "inconclusive_families": [],
        "quarantined_families": [],
    }


def gate_failure_total(result: Mapping[str, object]) -> int:
    """Count the named failures a gate result carries, for either result schema.

    The legacy v1 shape reports per-layer counts, while `rl-gate-result/2` reports
    failing families, exact-invariant breaches, and performance-contract breaches as
    lists. A published failure count must not read zero merely because the result
    uses the newer schema.
    """
    counts = result.get("failure_counts")
    if isinstance(counts, Mapping):
        return sum(int(value) for value in counts.values() if isinstance(value, (int, float)))
    total = 0
    for key in ("fail_families", "exact_failures", "performance_contract_failures"):
        value = result.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            total += len(value)
    return total


def frozen_digest(policy: Mapping[str, Any]) -> str:
    """Return the frozen-asset digest the measured signals must bind to.

    The policy is part of the task contract, so an assets block this cannot read is
    a contract error and must never be reported as a candidate gate failure.
    """
    assets = policy.get("assets")
    frozen = assets.get("frozen") if isinstance(assets, Mapping) else None
    digest = frozen.get("sha256") if isinstance(frozen, Mapping) else None
    if not isinstance(digest, str) or len(digest) != 64 or not _HEX_DIGITS.issuperset(digest):
        raise ValueError(
            "gate_policy.assets.frozen.sha256 must be a 64-character lowercase hex digest"
        )
    return digest


def evaluate_curve(
    measured: Mapping[str, object], reference, frozen, policy: Mapping[str, Any], protocol=None
) -> dict[str, object]:
    """Evaluate curve gate families after shared preflight verification of reference and admission.

    Accepts a curve protocol module (rl_curve_protocol, rl_ppo_curve_protocol, or train_curve_protocol)
    supplying validate_families, validate_signals, and RESULT_SCHEMA.
    """
    if protocol is None:
        from verify.resources import payload_module
        protocol = payload_module("rl_curve_protocol.py")

    protocol.validate_families(policy)
    expected_frozen = frozen_digest(policy)
    # Treat untrusted measurement schema violations explicitly as FAIL.
    try:
        signals = protocol.validate_signals(measured, frozen, expected_frozen)
    except (ValueError, TypeError, KeyError) as exc:
        return {
            "schema": protocol.RESULT_SCHEMA, "status": str(GateStatus.FAIL),
            "passed": False, "exact_failures": [str(exc)], "evidence": {},
        }
    result = evaluate_semantic_families(
        signals.model_dump(), reference.signals.model_dump(),
        policy["semantic_families"], quarantined=policy["quarantined"],
    )
    result["schema"] = protocol.RESULT_SCHEMA
    return result


def evaluate_gate_v2(
    measured: Mapping[str, object],
    reference: Mapping[str, object],
    families: Mapping[str, Mapping[str, Any]],
    *,
    exact_paths: Sequence[str],
    quarantined: Sequence[str] = (),
) -> dict[str, object]:
    """Combine discrete exact-path invariants with semantic-family numerical decisions."""
    result = evaluate_semantic_families(
        measured, reference, families, quarantined=quarantined
    )
    exact_failures: list[str] = []
    for path in exact_paths:
        measured_items = dict(_resolve(measured, path))
        reference_items = _resolve(reference, path)
        if len(measured_items) != len(reference_items):
            exact_failures.append(f"{path}: item count mismatch")
            continue
        for resolved_path, expected in reference_items:
            actual = measured_items.get(resolved_path, _MISSING)
            if isinstance(expected, _Missing) or isinstance(actual, _Missing):
                exact_failures.append(f"{resolved_path}: signal missing")
            elif actual != expected:
                exact_failures.append(
                    f"{resolved_path}: measured={actual!r}, reference={expected!r}"
                )
    result["exact_failures"] = exact_failures
    if exact_failures:
        result["status"] = str(GateStatus.FAIL)
        result["passed"] = False
    return result
