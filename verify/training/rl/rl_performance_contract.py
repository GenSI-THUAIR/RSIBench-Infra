"""Validate optional per-step wall-time limits and unpadded sequence length coverage.

Called by TrainVerifier with trusted driver outputs and workload config; no CLI entrypoint.
Example: validate_requirements(summary, config). Tasks without requirements remain unchanged.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter

# The gate policy is named by the constant the curve protocol binds it to, the same way the
# protocol itself names it: a pod reads this file beside that protocol on every set it is shipped
# in, so a block renamed at the constant is renamed here too. The protocol reaches back into this
# module from inside one function, so the import below cannot be the other way round.
if __package__:
    from .rl_curve_protocol import POLICY_BLOCK
else:
    from rl_curve_protocol import POLICY_BLOCK


def length_observations(groups: list[dict], response_cap: int) -> dict:
    """Record unpadded sequence lengths and backend stop reasons."""
    pairs = [[len(group["prompt_tokens"]), len(rollout["tokens"])]
             for group in groups for rollout in group["rollouts"]]
    totals = sorted(p + r for p, r in pairs)
    if not totals:
        raise ValueError("length observations require nonempty rollouts")
    reasons = Counter(rollout.get("stop_reason") or "unknown"
                      for group in groups for rollout in group["rollouts"])
    complete_reasons = set(reasons) <= {"stop", "length"}
    return {
        "prompt_response_lengths": pairs,
        "sequence_length_quantiles": {
            "min": totals[0], "p50": statistics.median(totals),
            "p90": totals[math.ceil(len(totals) * .9) - 1],
            "p99": totals[math.ceil(len(totals) * .99) - 1], "max": totals[-1],
        },
        "response_at_limit_count": sum(r == response_cap for _, r in pairs),
        "stop_reason_counts": dict(reasons),
        "truncation_rate": reasons["length"] / len(pairs) if complete_reasons else None,
        "truncation_rate_upper_bound": sum(r == response_cap for _, r in pairs) / len(pairs),
        "truncation_measurement": ("backend stop_reason" if complete_reasons else
                                   "length-cap-hit; incomplete stop reasons; EOS at cap may overcount"),
    }


def _checked_length_requirements(config: dict) -> tuple[int, int, int, int | None]:
    requirements = config["performance_requirements"]
    workload = config["workload"]
    expected_count = workload["groups_per_batch"] * workload["group_size"]
    long_threshold = requirements["min_sequence_tokens"]
    long_count = requirements["min_long_sequences"]
    median_threshold = requirements.get("min_median_sequence_tokens")
    cap = workload["max_prompt_tokens"] + workload["max_response_tokens"]
    if (any(type(n) is not int or n <= 0 for n in (long_threshold, long_count))
            or long_threshold > cap or long_count > expected_count
            or (median_threshold is not None and
                (type(median_threshold) is not int or not 0 < median_threshold <= cap))):
        raise ValueError("invalid performance length requirements")
    return expected_count, long_threshold, long_count, median_threshold


def check_sequence_lengths(pairs, config: dict, label: str) -> tuple[list[str], int | None]:
    """Check unpadded sequence-length threshold; return failures and response token count."""
    expected_count, long_threshold, long_count, median_threshold = _checked_length_requirements(config)
    workload = config["workload"]
    if (not isinstance(pairs, list) or len(pairs) != expected_count
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(v) is not int or v <= 0 for v in pair)
                   or pair[0] > workload["max_prompt_tokens"]
                   or pair[1] > workload["max_response_tokens"] for pair in pairs)):
        return [f"{label}: missing or invalid actual prompt/response lengths"], None
    failures = []
    totals = [p + r for p, r in pairs]
    covered = sum(n >= long_threshold for n in totals)
    if covered < long_count:
        failures.append(f"{label}: long sequence coverage {covered} < {long_count}")
    if median_threshold is not None and statistics.median(totals) < median_threshold:
        failures.append(f"{label}: median actual length below {median_threshold}")
    return failures, sum(r for _, r in pairs)


def require_frozen_coverage(frozen, config: dict) -> None:
    """Verify that frozen correctness batches also meet long-context sequence coverage."""
    if config.get("performance_requirements") is None:
        return
    if len(frozen.batches) != config[POLICY_BLOCK]["schedule"]["batch_count"]:
        raise ValueError("frozen length coverage: incomplete batch count")
    failures = []
    for index, batch in enumerate(frozen.batches):
        pairs = [[len(datum.prompt_tokens), len(datum.response_tokens)] for datum in batch]
        errors, _ = check_sequence_lengths(pairs, config, f"frozen_batches[{index}]")
        failures.extend(errors)
    if failures:
        # The joined per-batch failures have no fixed text of their own, so this rejection leads
        # with the same stem as the one above: that stem is what a guide can quote and an operator
        # can search the driver log for.
        raise ValueError("frozen length coverage unmet: " + "; ".join(failures))


def validate_requirements(summary: dict, config: dict) -> list[str]:
    """Reject per-step timeouts, short sequences, shrunk batches, and missing updates individually."""
    requirements = config.get("performance_requirements")
    if requirements is None:
        return []
    workload = config["workload"]
    expected_count = workload["groups_per_batch"] * workload["group_size"]
    minibatch = workload["minibatch_size"]
    if expected_count % minibatch:
        raise ValueError("performance requirements require complete optimizer minibatches")
    updates = expected_count // minibatch * workload["ppo_epochs"]
    limit = requirements["max_step_seconds"]
    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
        raise ValueError("invalid performance requirements")
    _checked_length_requirements(config)
    failures = []
    steps = summary.get("timed_steps")
    if not isinstance(steps, list) or len(steps) != workload["timed_steps"]:
        return ["performance requirements: missing complete timed step records"]
    elapsed = []
    for index, step in enumerate(steps):
        label = f"timed_steps[{index}]"
        if step.get("step") != workload["warmup_steps"] + index:
            failures.append(f"{label}: nonconsecutive step index")
        seconds = step.get("elapsed_sec")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            failures.append(f"{label}: missing finite positive elapsed_sec")
        else:
            elapsed.append(seconds)
            if seconds > limit:
                failures.append(f"{label}: elapsed_sec={seconds} exceeds {limit}")
        for key, expected in (("rollout_count", expected_count), ("datum_count", expected_count),
                              ("dropped_rollout_count", 0), ("substep_count", updates)):
            if step.get(key) != expected:
                failures.append(f"{label}.{key}: expected {expected}, got {step.get(key)!r}")
        pairs = step.get("length_observations", {}).get("prompt_response_lengths")
        errors, response_tokens = check_sequence_lengths(pairs, config, label)
        failures.extend(errors)
        if response_tokens is not None and step.get("response_token_count") != response_tokens:
            failures.append(f"{label}: response token accounting mismatch")
    total = summary.get("timed_steps_sec")
    if (type(total) not in (int, float) or not math.isfinite(total)
            or total < sum(elapsed)):
        failures.append("timed_steps_sec is smaller than the sum of individual step times")
    return failures
