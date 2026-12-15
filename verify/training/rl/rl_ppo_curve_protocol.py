"""curve/5: dual-clipped token-mean PPO contract with frozen training-side old logprobs.

Inputs and outputs are isomorphic to curve/4 and reuse strict asset, schedule, integrity, and admission checks.
Example: load_curve_assets(config). Rejects curve/4 identity, frozen, reference, and calibration assets.
"""

from __future__ import annotations

import sys
from typing import Literal

from pydantic import Field, model_validator

if __package__:
    from . import rl_curve_protocol as base
    from .rl_objective import validate_ppo_workload
else:
    import rl_curve_protocol as base
    from rl_objective import validate_ppo_workload

PROTOCOL = "rl-curve/5"
RESULT_SCHEMA = "rl-curve-result/5"
LOSS_SOURCE = "trusted/dual-clipped-ppo/token-mean/current-forward/float64-v1"

Schedule = base.Schedule
Asset = base.Asset
StepInput = base.StepInput
CurveStep = base.CurveStep
fingerprint = base.fingerprint
read_json = base.read_json
checked_asset = base.checked_asset
grad_norm_contract = base.grad_norm_contract
validate_families = base.validate_families
policy_fingerprint = base.policy_fingerprint
workload_fingerprint = base.workload_fingerprint
candidate_config_fingerprint = base.candidate_config_fingerprint


class ClipConfig(base.StrictModel):
    clip_low_threshold: float
    clip_high_threshold: float
    clip_ratio_c: float


class Identity(base.Identity):
    protocol: Literal["rl-curve/5"]
    loss_fn: Literal["ppo"]
    loss_reduction: Literal["token-mean"]
    loss_fn_config: ClipConfig
    old_logprobs: Literal["recompute-once-per-rollout-batch"]
    advantage_normalization: Literal["group-std"]


class FrozenDatum(base.FrozenDatum):
    # Keep sampling logprobs as provenance evidence; PPO denominator uses only pre-update frozen training logprobs.
    old_logprobs: list[float]

    @model_validator(mode="after")
    def anchor_aligned(self):
        if len(self.old_logprobs) != len(self.response_tokens):
            raise ValueError("frozen training old-logprob count disagrees with response token count")
        return self

    def inputs(self):
        values = super().inputs()
        values["logprobs"] = [0.0] * (len(self.prompt_tokens) - 1) + self.old_logprobs
        return values


class Frozen(base.Frozen):
    schema_version: Literal["rl-curve-frozen/5"] = Field(alias="schema")
    identity: Identity
    batches: list[list[FrozenDatum]]


class Signals(base.Signals):
    schema_version: Literal["rl-curve-signals/5"] = Field(alias="schema")
    loss_source: Literal["trusted/dual-clipped-ppo/token-mean/current-forward/float64-v1"]


class Reference(base.Reference):
    schema_version: Literal["rl-curve-reference/5"] = Field(alias="schema")
    signals: Signals


class Calibration(base.Calibration):
    schema_version: Literal["rl-curve-calibration/5"] = Field(alias="schema")


class FrozenManifest(base.StrictModel):
    """Compact manifest returned after trusted CPU asset verification so the host avoids downloading gigabyte token arrays."""
    schema_version: Literal['rl-curve-frozen-manifest/5'] = Field(alias='schema')
    identity: Identity
    schedule: Schedule
    frozen_sha256: base.SHA
    frozen_bytes: base.PositiveInt
    steps: list[StepInput]

    @property
    def identity_sha256(self):
        return fingerprint({'identity': self.identity.model_dump(), 'schedule': self.schedule.model_dump()})

    @model_validator(mode='after')
    def complete(self):
        per_epoch = self.schedule.datums_per_batch // self.schedule.minibatch_size
        if len(self.steps) != self.schedule.step_count:
            raise ValueError('frozen manifest optimizer step count mismatch')
        for index, step in enumerate(self.steps):
            if (step.step != index or step.batch != index // (per_epoch*self.schedule.ppo_epochs)
                    or step.epoch != index // per_epoch % self.schedule.ppo_epochs
                    or step.offset != index % per_epoch * self.schedule.minibatch_size
                    or step.datum_count != self.schedule.minibatch_size
                    or not step.datum_count <= step.effective_token_count <= step.input_token_count):
                raise ValueError('frozen manifest input order or workload mismatch')
        return self


class Preflight(base.StrictModel):
    schema_version: Literal['rl-curve-preflight/5'] = Field(alias='schema')
    assets: dict[str, Asset]
    frozen: FrozenManifest
    reference: Reference
    calibration: Calibration


def step_inputs(frozen):
    return frozen.steps if isinstance(frozen, FrozenManifest) else base.step_inputs(frozen)


def validate_config(config, *, admitted=True):
    # Read the gate policy and the receipt nested in it for what every protocol reads off them
    # before reading either for the one field that stands in front of the rest, so a contract
    # declaring no policy or no receipt at all is refused by the block it owes rather than by this
    # check's own descent into it.
    if admitted:
        admission = base.admission_block(
            base.gate_block(config, base.POLICY_BLOCK, base.ADMITTED_POLICY_FIELDS))
        if admission['status'] != 'admitted':
            raise ValueError('curve/5 is not admitted and cannot be scored')
    validate_ppo_workload(config["workload"])
    identity, schedule = base.validate_config(config, admitted=admitted, protocol=PROTOCOL, identity_model=Identity)
    for key in ("loss_reduction", "old_logprobs", "advantage_normalization"):
        if config["workload"][key] != getattr(identity, key):
            raise ValueError(f"PPO identity/workload mismatch for {key}")
    if config["workload"]["loss_fn_config"] != identity.loss_fn_config.model_dump():
        raise ValueError("PPO clip parameters disagree with identity")
    return identity, schedule


def validate_signals(payload, frozen, frozen_sha256):
    return base.validate_signals(payload, frozen, frozen_sha256, signals_model=Signals, input_steps=step_inputs(frozen))


def load_curve_assets(config, paths=None):
    return base.load_curve_assets(config, paths, contract=sys.modules[__name__])


def build_preflight(config, *, contract=None):
    """Run on the clean CPU driver: verify SHA/schema/references and emit a compact preflight payload."""
    contract = contract or sys.modules[__name__]
    version = contract.PROTOCOL.rsplit('/', 1)[1]
    frozen, reference = contract.load_curve_assets(config)
    assets = {key: Asset.model_validate(value) for key, value in config[base.POLICY_BLOCK]['assets'].items()}
    manifest = contract.FrozenManifest.model_validate({
        'schema':f'rl-curve-frozen-manifest/{version}', 'identity':frozen.identity.model_dump(),
        'schedule':frozen.schedule.model_dump(), 'frozen_sha256':assets['frozen'].sha256,
        'frozen_bytes':assets['frozen'].bytes, 'steps':[step.model_dump() for step in contract.step_inputs(frozen)],
    })
    return contract.Preflight.model_validate({
        'schema':f'rl-curve-preflight/{version}', 'assets':{key:value.model_dump() for key,value in assets.items()},
        'frozen':manifest.model_dump(), 'reference':reference.model_dump(),
        'calibration':checked_asset(assets['calibration']),
    }).model_dump()


def load_preflight(config, payload, *, contract=None):
    """Host-side loader accepting only trusted driver payloads and re-verifying identity, asset bindings, and manifests."""
    contract = contract or sys.modules[__name__]
    identity, schedule = contract.validate_config(config)
    value = contract.Preflight.model_validate(payload)
    policy = config[base.POLICY_BLOCK]
    assets = {key: Asset.model_validate(item) for key,item in policy['assets'].items()}
    frozen = value.frozen
    if (value.assets != assets or frozen.identity != identity or frozen.schedule != schedule
            or frozen.frozen_sha256 != assets['frozen'].sha256 or frozen.frozen_bytes != assets['frozen'].bytes):
        raise ValueError('remote preflight asset or identity binding mismatch')
    contract.validate_signals(value.reference.signals.model_dump(), frozen, assets['frozen'].sha256)
    admission = base.admission_block(policy)
    expected = {'calibration_id':admission['calibration_id'], 'identity_sha256':frozen.identity_sha256,
                'frozen_sha256':assets['frozen'].sha256, 'reference_sha256':assets['reference'].sha256,
                'policy_sha256':policy_fingerprint(policy)}
    if any(getattr(value.calibration, key) != item for key,item in expected.items()):
        raise ValueError('remote preflight calibration/reference/threshold binding mismatch')
    return frozen, value.reference
