"""curve/6: dual-clipped PPO + KL curve protocol with frozen old and reference logprobs.

Accepts config, multimodal Frozen assets, and per-step current-forward signals; returns strictly validated assets.
Example: load_curve_assets(config). Rejects curve/4 and curve/5 admitted assets.
"""
from __future__ import annotations

import sys
from typing import Annotated, Literal

from pydantic import Field, model_validator

if __package__:
    from . import rl_curve_protocol as base, rl_ppo_curve_protocol as ppo
    from .rl_objective import validate_ppo_kl_workload
else:
    import rl_curve_protocol as base
    import rl_ppo_curve_protocol as ppo
    from rl_objective import validate_ppo_kl_workload

PROTOCOL = "rl-curve/6"
RESULT_SCHEMA = "rl-curve-result/6"
LOSS_SOURCE = "trusted/dual-clipped-ppo-plus-kl/token-mean/current-forward/float64-v1"
PRIMARY_PATHS = {
    **base.PRIMARY_PATHS,
    "policy_loss_curve": ["steps[].policy_loss"], "kl_loss_curve": ["steps[].kl_loss"],
    "actor_forward_curve": ["steps[].actor_forward_error"],
    "reference_forward_curve": ["steps[].reference_forward_error"],
    "kl_gradient_probe": ["kl_probe.global_grad_norm"],
}
Schedule = base.Schedule
Asset = base.Asset
StepInput = base.StepInput
fingerprint = base.fingerprint
read_json = base.read_json
checked_asset = base.checked_asset
grad_norm_contract = base.grad_norm_contract
policy_fingerprint = base.policy_fingerprint
workload_fingerprint = base.workload_fingerprint
candidate_config_fingerprint = base.candidate_config_fingerprint


class KLConfig(base.StrictModel):
    type: Literal["low_var_kl"]
    coefficient: Annotated[float, Field(gt=0)]
    reference: Literal["frozen-initial-policy"]


class Identity(ppo.Identity):
    protocol: Literal["rl-curve/6"]
    loss_fn: Literal["custom_from_config"]
    auxiliary_losses: Literal["kl"]
    kl: KLConfig
    recipe_commit: base.Name
    reward_source_sha256: base.SHA


class FrozenDatum(ppo.FrozenDatum):
    ref_logprobs: list[float]
    reward: float

    @model_validator(mode="after")
    def reference_aligned(self):
        if len(self.ref_logprobs) != len(self.response_tokens):
            raise ValueError("frozen reference logprob count disagrees with response token count")
        return self

    def inputs(self):
        values = super().inputs()
        values["ref_logprobs"] = [0.0] * (len(self.prompt_tokens) - 1) + self.ref_logprobs
        return values


class Frozen(ppo.Frozen):
    schema_version: Literal["rl-curve-frozen/6"] = Field(alias="schema")
    identity: Identity
    batches: list[list[FrozenDatum]]


class CurveStep(base.CurveStep):
    policy_loss: float
    kl_loss: base.NonNegative
    actor_forward_error: base.NonNegative
    reference_forward_error: base.NonNegative


class KLProbe(base.StrictModel):
    source_step: Annotated[int, Field(ge=0)]
    source_input_sha256: base.SHA
    datum_count: base.PositiveInt
    effective_token_count: base.PositiveInt
    reference_offset: Annotated[float, Field(gt=0)]
    learning_rate: Literal[0.0]
    global_grad_norm: base.NonNegative
    loss: float


class Signals(base.Signals):
    schema_version: Literal["rl-curve-signals/6"] = Field(alias="schema")
    loss_source: Literal["trusted/dual-clipped-ppo-plus-kl/token-mean/current-forward/float64-v1"]
    steps: Annotated[list[CurveStep], Field(min_length=1)]
    kl_probe: KLProbe


class Reference(base.Reference):
    schema_version: Literal["rl-curve-reference/6"] = Field(alias="schema")
    signals: Signals


class Calibration(base.Calibration):
    schema_version: Literal["rl-curve-calibration/6"] = Field(alias="schema")
    no_kl_runs: Annotated[list[base.SHA], Field(min_length=1)]

    @model_validator(mode="after")
    def independent_kl_control(self):
        runs = self.baseline_runs + self.known_good_runs + self.no_update_runs + self.wrong_lr_runs + self.no_kl_runs
        if len(set(runs)) != len(runs):
            raise ValueError("missing-KL negative control must be an independent run receipt")
        return self


class FrozenManifest(ppo.FrozenManifest):
    schema_version: Literal["rl-curve-frozen-manifest/6"] = Field(alias="schema")
    identity: Identity


class Preflight(base.StrictModel):
    schema_version: Literal["rl-curve-preflight/6"] = Field(alias="schema")
    assets: dict[str, Asset]
    frozen: FrozenManifest
    reference: Reference
    calibration: Calibration


def step_inputs(frozen):
    return frozen.steps if isinstance(frozen, FrozenManifest) else base.step_inputs(frozen)


def validate_families(policy):
    base.validate_families(policy, primary_paths=PRIMARY_PATHS)


def validate_config(config, *, admitted=True):
    # Read the gate policy and the receipt nested in it for what every protocol reads off them
    # before reading either for the one field that stands in front of the rest, so a contract
    # declaring no policy or no receipt at all is refused by the block it owes rather than by this
    # check's own descent into it.
    if admitted:
        admission = base.admission_block(
            base.gate_block(config, base.POLICY_BLOCK, base.ADMITTED_POLICY_FIELDS))
        if admission["status"] != "admitted":
            raise ValueError("curve/6 is not admitted and cannot be scored")
    workload = config["workload"]
    validate_ppo_kl_workload(workload)
    identity, schedule = base.validate_config(
        config, admitted=admitted, protocol=PROTOCOL, identity_model=Identity,
        families_validator=validate_families,
    )
    for key in ("loss_reduction", "old_logprobs", "advantage_normalization"):
        if workload[key] != getattr(identity, key):
            raise ValueError(f"PPO+KL identity mismatch for {key}")
    if (workload["loss_fn_config"] != identity.loss_fn_config.model_dump()
            or workload["kl"] != identity.kl.model_dump()
            or workload["adam"].get("weight_decay") != identity.optimizer.weight_decay
            or workload["reward"]["source_sha256"] != identity.reward_source_sha256
            or config["recipe"]["commit"] != identity.recipe_commit
            or fingerprint(config["recipe"]["runtime_source"]) != identity.source_sha256):
        raise ValueError("PPO+KL objective/optimizer/reward/recipe identity mismatch")
    return identity, schedule


def validate_signals(payload, frozen, frozen_sha256):
    result = base.validate_signals(payload, frozen, frozen_sha256, signals_model=Signals, input_steps=step_inputs(frozen))
    import math
    for step in result.steps:
        if not math.isclose(step.loss, step.policy_loss + frozen.identity.kl.coefficient * step.kl_loss, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError("PG+KL components disagree with total loss")
    source = step_inputs(frozen)[-1]
    probe = result.kl_probe
    if (probe.source_step != source.step or probe.source_input_sha256 != source.input_sha256
            or probe.datum_count != source.datum_count or probe.effective_token_count != source.effective_token_count
            or probe.reference_offset != 1.0):
        raise ValueError("pure-KL probe must bind the final canonical minibatch and fixed offset")
    return result


def load_curve_assets(config, paths=None):
    return base.load_curve_assets(config, paths, contract=sys.modules[__name__])


def build_preflight(config):
    return ppo.build_preflight(config, contract=sys.modules[__name__])


def load_preflight(config, payload):
    return ppo.load_preflight(config, payload, contract=sys.modules[__name__])
