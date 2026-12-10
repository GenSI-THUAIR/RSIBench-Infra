"""Trusted GRPO/PPO math and configuration validation without engine or GPU dependencies.

Inputs: task workload and scalar rewards; outputs advantages or per-token PPO loss.
Example: group_advantages([1.0, -1.0], normalize=True)
Adapted from verl 8718ca30 compute_grpo_outcome_advantage / compute_policy_loss_vanilla.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence


def group_advantages(rewards: Sequence[float], *, normalize: bool = False) -> list[float]:
    """GRPO uses sample std (ddof=1) with epsilon=1e-6; legacy mode centers only."""
    if not rewards or not all(math.isfinite(value) for value in rewards):
        raise ValueError("rewards must be a non-empty finite numeric sequence")
    if normalize and len(rewards) == 1:
        return [float(rewards[0]) / (1.0 + 1e-6)]
    mean = statistics.fmean(rewards)
    scale = statistics.stdev(rewards) + 1e-6 if normalize else 1.0
    return [(reward - mean) / scale for reward in rewards]


def ppo_token_loss(current: float, old: float, advantage: float, config: Mapping[str, float]) -> float:
    """Dual-clip PPO objective matching verl vanilla policy loss with minibatch token-mean denominator."""
    if not all(math.isfinite(value) for value in (current, old, advantage)):
        raise ValueError("PPO inputs must be finite")
    ratio = math.exp(max(-20.0, min(20.0, current - old)))
    clipped = max(config["clip_low_threshold"], min(config["clip_high_threshold"], ratio))
    loss = max(-advantage * ratio, -advantage * clipped)
    return min(loss, -advantage * config["clip_ratio_c"]) if advantage < 0 else loss


def validate_ppo_workload(workload: Mapping) -> None:
    """Require explicit PPO reduction, old_logprobs anchor, and clip thresholds."""
    expected = {
        "loss_fn": "ppo", "loss_reduction": "token-mean",
        "old_logprobs": "recompute-once-per-rollout-batch",
        "advantage_normalization": "group-std",
    }
    if any(workload.get(key) != value for key, value in expected.items()):
        raise ValueError("PPO workload must declare token-mean, recompute-once-per-rollout-batch, and group-std")
    cfg = workload.get("loss_fn_config")
    if not isinstance(cfg, Mapping) or set(cfg) != {"clip_low_threshold", "clip_high_threshold", "clip_ratio_c"}:
        raise ValueError("PPO must explicitly declare all three clip parameters")
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in cfg.values()):
        raise ValueError("PPO clip parameters must be finite numbers")
    if not 0 < cfg["clip_low_threshold"] <= 1 <= cfg["clip_high_threshold"] or cfg["clip_ratio_c"] <= 1:
        raise ValueError("invalid PPO clip range")


def low_var_kl(current: float, reference: float) -> float:
    """Pinned verl k3 KL penalty with both clamps preserved."""
    if not all(math.isfinite(value) for value in (current, reference)):
        raise ValueError("KL inputs must be finite")
    delta = max(-20.0, min(20.0, reference - current))
    return max(-10.0, min(10.0, math.expm1(delta) - delta))


def validate_ppo_kl_workload(workload: Mapping) -> None:
    """Bind explicit KL objective configuration without changing standard Tinker PPO."""
    validate_ppo_workload({**workload, "loss_fn": "ppo"})
    if workload.get("loss_fn") != "custom_from_config":
        raise ValueError("PPO+KL requires explicit custom_from_config objective")
    kl = workload.get("kl")
    if (not isinstance(kl, Mapping) or set(kl) != {"type", "coefficient", "reference"}
            or kl["type"] != "low_var_kl" or kl["reference"] != "frozen-initial-policy"
            or type(kl["coefficient"]) not in (int, float)
            or not math.isfinite(kl["coefficient"]) or kl["coefficient"] <= 0):
        raise ValueError("PPO+KL requires initial_checkpoint reference, low_var_kl, and a positive finite coef")
