"""Portable RL curve/4 contract shared by host verifier and clean remote drivers without GPU/SDK deps.

Inputs: JSON config, frozen datums, per-step signals, and calibration receipts; missing fields fail loudly.
Example: load_curve_assets(config) validates all assets before creating a Train job.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

PROTOCOL = "rl-curve/4"
RESULT_SCHEMA = "rl-curve-result/4"
LOSS_SOURCE = "trusted/importance_sampling/masked-sum/current-forward/float64-v1"
GRAD_SOURCE = "optim_step/skyrl.ai/grad_norm/global-post-sync-preclip"
# Native grad_norm key and source for verl-tinker gateways (identity.backend prefix verl-tinker);
# other backends use the SkyRL key. Both report post-sync, pre-clip global total norm.
# The gateway appends ":mean" to the worker {"grad_norm": norm} response per SDK convention
# (verl_tinker/data/datum_processing._coerce_verl_metrics_to_floats; FSDP global norm is identical
# across ranks, so grad_norm:mean equals the global total norm).
VERL_GRAD_KEY = "grad_norm:mean"
VERL_GRAD_SOURCE = "optim_step/grad_norm:mean/verl-fsdp-global-preclip"
GRAD_SOURCES = Literal[
    "optim_step/skyrl.ai/grad_norm/global-post-sync-preclip",
    "optim_step/grad_norm:mean/verl-fsdp-global-preclip",
]
SHA = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Name = Annotated[str, Field(min_length=1)]
PositiveInt = Annotated[int, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
Token = Annotated[int, Field(ge=0)]
PRIMARY_PATHS = {
    "loss_curve": ["steps[].loss"],
    "grad_norm_curve": ["steps[].global_grad_norm"],
}
# The document every curve protocol is handed, under the path an author edits it at.
CONTRACT = "verifier.scoring"
# Its two gate blocks and the admission receipt nested in one of them, by the names an author edits
# them at. Every read of them in this module and in the protocols built on it is spelled through
# these names, because a block name is also written into the refusals raised under it: the receipt
# is refused under the policy that carries it, so a name changed at the read and left behind in the
# path would keep pointing a scored run at a block its contract no longer has - a wrong path rather
# than an error, which nothing downstream can report.
POLICY_BLOCK = "gate_policy"
GATE_BLOCK = "gate"
RECEIPT_BLOCK = "admission"
# What each of its two gate blocks is read for with no default, whatever the protocol and whatever
# the run. The host loader settles the shape of both blocks before handing the whole contract over
# and leaves what each owes here, because this is also read where that loader is not: on the pod,
# by the driver a branch starts with nothing but the per-branch file it was given.
POLICY_FIELDS = ("identity", "schedule", "version")
GATE_FIELDS = ("replay_batch_size", "replay_steps")
# What an admitted contract is read for on top of those: the three assets it admits, the path its
# reference is published under, the receipt that admitted them, and the per-family thresholds a
# verdict is read against. A recording run reaches none of those reads and owes none of them.
ADMITTED_POLICY_FIELDS = tuple(sorted(
    POLICY_FIELDS + (RECEIPT_BLOCK, "assets", "reference", "semantic_families")))
ADMITTED_GATE_FIELDS = tuple(sorted(GATE_FIELDS + ("frozen_trajectories",)))
# What the admission receipt nested inside an admitted policy is read for: the verdict the two PPO
# protocols refuse a run on, and the identifier every protocol binds the calibration asset to. Both
# are owed by any scored contract, because the receipt is one document - one that names a
# calibration but states no verdict, or the reverse, is one a tool stopped halfway through writing.
ADMISSION_FIELDS = ("calibration_id", "status")


class StrictModel(BaseModel):
    """Reject extra keys, implicit string coercion, bool numerics, and NaN/Inf."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    def model_dump(self, **kwargs):
        """Use field alias for wire schema key without shadowing Pydantic methods."""
        kwargs.setdefault("by_alias", True)
        return super().model_dump(**kwargs)

    @field_validator("completed", mode="before", check_fields=False)
    @classmethod
    def completed_boolean(cls, value):
        """Literal[True] accepts integer 1; require raw JSON true."""
        if value is not True:
            raise ValueError("completed must be JSON true")
        return value


class Schedule(StrictModel):
    batch_count: PositiveInt
    datums_per_batch: PositiveInt
    minibatch_size: PositiveInt
    ppo_epochs: PositiveInt

    @model_validator(mode="after")
    def divisible(self):
        """Every frozen batch must divide evenly with no tail padding."""
        if self.datums_per_batch % self.minibatch_size:
            raise ValueError("curve schedule forbids tail batches or datum duplication")
        return self

    @property
    def step_count(self) -> int:
        return self.batch_count * self.ppo_epochs * self.datums_per_batch // self.minibatch_size


class OptimizerIdentity(StrictModel):
    learning_rate: Annotated[float, Field(gt=0)]
    beta1: Annotated[float, Field(ge=0, lt=1)]
    beta2: Annotated[float, Field(ge=0, lt=1)]
    eps: Annotated[float, Field(gt=0)]
    weight_decay: NonNegative
    max_grad_norm: Annotated[float, Field(gt=0)]


class Identity(StrictModel):
    protocol: Literal["rl-curve/4"]
    data_version: Name
    workload_sha256: SHA
    base_model_name: Name
    model_config_sha256: SHA
    # SHA of external model asset manifest.
    initial_state_sha256: SHA
    optimizer: OptimizerIdentity
    algorithm: Literal["grpo"]
    reward_kind: Name
    loss_fn: Literal["importance_sampling"]
    loss_reduction: Literal["sum"]
    sampling_seed: int
    training_seed: int
    precision: Literal["bf16"]
    forward_mode: Literal["train"]
    backend: Name
    attention_mode: Name
    # Reconstructs the policy IS objective rather than auxiliary KL/entropy/MTP/MoE losses.
    auxiliary_losses: Literal["disabled"]
    source_sha256: SHA


class FrozenImage(StrictModel):
    """Content-deduplicated b64 PNG image payload referenced by SHA from VL datums."""

    data: Name
    format: Literal["png"]


class FrozenDatum(StrictModel):
    id: Name
    prompt_tokens: Annotated[list[Token], Field(min_length=1)]
    response_tokens: Annotated[list[Token], Field(min_length=1)]
    sampling_logprobs: list[float]
    advantage: float
    # VL extension: content SHAs of prompt images; empty for text-only datums.
    images: list[SHA] = Field(default_factory=list)

    @model_validator(mode="after")
    def aligned(self):
        """Frozen sampling logprobs must align 1:1 with response tokens without None padding."""
        if len(self.sampling_logprobs) != len(self.response_tokens):
            raise ValueError("frozen datum sampling logprob/token count mismatch")
        return self

    def inputs(self) -> dict[str, Any]:
        """Build hashable canonical next-token shifted inputs matching RLDriver.build_datum."""
        tokens = self.prompt_tokens + self.response_tokens
        prefix = len(self.prompt_tokens) - 1
        inputs = {
            "model_input": tokens[:-1],
            "target_tokens": tokens[1:],
            "weights": [0.0] * prefix + [1.0] * len(self.response_tokens),
            "logprobs": [0.0] * prefix + self.sampling_logprobs,
            "advantages": [0.0] * prefix + [self.advantage] * len(self.response_tokens),
        }
        if self.images:
            inputs["images"] = list(self.images)
        return inputs

    @model_serializer(mode="wrap")
    def _without_empty_images(self, handler):
        """Keep text-only datum serialization identical to legacy /4 assets by omitting empty images."""
        data = handler(self)
        if not data.get("images"):
            data.pop("images", None)
        return data


class Frozen(StrictModel):
    schema_version: Literal["rl-curve-frozen/4"] = Field(alias="schema")
    identity: Identity
    schedule: Schedule
    batches: list[list[FrozenDatum]]
    # VL extension: content SHA -> image payload; absent in text-only assets.
    images: dict[SHA, FrozenImage] = Field(default_factory=dict)

    @model_validator(mode="after")
    def complete(self):
        """Reject undersized batches, missing images, or duplicate datum IDs."""
        if len(self.batches) != self.schedule.batch_count:
            raise ValueError("frozen batch_count mismatch")
        ids = []
        for batch in self.batches:
            if len(batch) != self.schedule.datums_per_batch:
                raise ValueError("frozen datums_per_batch mismatch")
            ids.extend(datum.id for datum in batch)
            for datum in batch:
                if any(sha not in self.images for sha in datum.images):
                    raise ValueError(f"frozen datum {datum.id} references a missing image")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate frozen datum id")
        for sha, image in self.images.items():
            if hashlib.sha256(base64.b64decode(image.data, validate=True)).hexdigest() != sha:
                raise ValueError(f"frozen image payload disagrees with SHA: {sha}")
        return self

    def image_payloads(self, datum: FrozenDatum) -> list[dict[str, str]]:
        """Return image payload dicts ([{data, format}]) for RLDriver.image_chunks."""
        return [self.images[sha].model_dump() for sha in datum.images]

    @model_serializer(mode="wrap")
    def _without_empty_images(self, handler):
        """Keep text-only asset serialization identical to legacy /4 assets by omitting empty images map."""
        data = handler(self)
        if not data.get("images"):
            data.pop("images", None)
        return data

    @property
    def identity_sha256(self) -> str:
        return fingerprint({"identity": self.identity.model_dump(), "schedule": self.schedule.model_dump()})


class StepInput(StrictModel):
    step: Annotated[int, Field(ge=0)]
    batch: Annotated[int, Field(ge=0)]
    epoch: Annotated[int, Field(ge=0)]
    offset: Annotated[int, Field(ge=0)]
    input_sha256: SHA
    mask_sha256: SHA
    datum_count: PositiveInt
    input_token_count: PositiveInt
    effective_token_count: PositiveInt


class CurveStep(StepInput):
    loss: float
    global_grad_norm: NonNegative
    completed: Literal[True]


class Signals(StrictModel):
    schema_version: Literal["rl-curve-signals/4"] = Field(alias="schema")
    identity_sha256: SHA
    frozen_sha256: SHA
    patch_sha256: SHA
    candidate_config_sha256: SHA
    loss_source: Literal["trusted/importance_sampling/masked-sum/current-forward/float64-v1"]
    grad_norm_source: GRAD_SOURCES
    steps: Annotated[list[CurveStep], Field(min_length=1)]
    completed: Literal[True]


class Reference(StrictModel):
    schema_version: Literal["rl-curve-reference/4"] = Field(alias="schema")
    # Recordings stay unadmitted until approved by an independent calibration receipt.
    admission: Literal["unadmitted"]
    signals: Signals


class Asset(StrictModel):
    path: Name
    sha256: SHA
    bytes: PositiveInt


class Family(StrictModel):
    comparison: Literal["mixed", "strict-relative", "upper-bound"] = "mixed"
    paths: Annotated[list[Name], Field(min_length=1)]
    abs_floor: NonNegative
    rel_tol: NonNegative
    scale_floor: NonNegative
    pass_boundary: NonNegative
    fail_boundary: NonNegative

    @model_validator(mode="after")
    def boundaries(self):
        """Mixed/upper-bound keep an inconclusive band; strict-relative uses a single strict boundary."""
        if self.comparison == "strict-relative":
            if (
                self.abs_floor != 0 or self.scale_floor != 0 or self.rel_tol <= 0
                or self.pass_boundary != 1 or self.fail_boundary != 1
            ):
                raise ValueError("strict-relative requires zero floors, positive rel_tol, and pass/fail boundaries equal to 1")
        elif self.pass_boundary >= self.fail_boundary:
            raise ValueError("family requires pass_boundary < fail_boundary")
        if self.comparison == "upper-bound" and (
            self.abs_floor <= 0 or self.rel_tol != 0 or self.scale_floor != 0
        ):
            raise ValueError("upper-bound requires positive abs_floor and zero rel_tol/scale_floor")
        return self


class Calibration(StrictModel):
    schema_version: Literal["rl-curve-calibration/4"] = Field(alias="schema")
    status: Literal["admitted"]
    calibration_id: Name
    identity_sha256: SHA
    frozen_sha256: SHA
    reference_sha256: SHA
    policy_sha256: SHA
    baseline_runs: Annotated[list[SHA], Field(min_length=2)]
    known_good_runs: Annotated[list[SHA], Field(min_length=1)]
    no_update_runs: Annotated[list[SHA], Field(min_length=1)]
    wrong_lr_runs: Annotated[list[SHA], Field(min_length=1)]

    @model_validator(mode="after")
    def independent(self):
        runs = self.baseline_runs + self.known_good_runs + self.no_update_runs + self.wrong_lr_runs
        if len(set(runs)) != len(runs):
            raise ValueError("calibration must reference independent baseline and control run receipts")
        return self


def grad_norm_contract(backend: str) -> tuple[str, str]:
    """Return (optim_step grad_norm key, signals.grad_norm_source) for identity.backend.

    verl-tinker gateways use grad_norm:mean; other backends keep the SkyRL key.
    Preserves existing skyrl-megatron asset contracts.
    """
    if backend.startswith("verl-tinker"):
        return VERL_GRAD_KEY, VERL_GRAD_SOURCE
    return "skyrl.ai/grad_norm", GRAD_SOURCE


def fingerprint(value: Any) -> str:
    """Canonical JSON SHA256; rejects NaN and preserves list ordering."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _unique_object(pairs):
    """Reject duplicate keys at raw JSON parse time so later values cannot mask bad data."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON duplicate key: {key}")
        result[key] = value
    return result


def read_json(path: Path) -> Any:
    """Shared host/remote strict JSON decoder; schema validation enforces finiteness."""
    return json.loads(path.read_text(), object_pairs_hook=_unique_object)


def checked_asset(asset: Asset, path: Path | None = None) -> Any:
    """Verify exact byte length and SHA256 before parsing JSON; never guess or synthesize assets."""
    path = path or Path(asset.path)
    if path.stat().st_size != asset.bytes:
        raise ValueError(f"curve asset byte length mismatch: {path}")
    content = path.read_bytes()
    if len(content) != asset.bytes or hashlib.sha256(content).hexdigest() != asset.sha256:
        raise ValueError(f"curve asset SHA256/bytes mismatch: {path}")
    # Parse the verified bytes directly to avoid TOCTOU replacement.
    return json.loads(content, object_pairs_hook=_unique_object)


def step_inputs(frozen: Frozen) -> list[StepInput]:
    """Generate contiguous optimizer step contracts including zero-weight shifted prompt masks."""
    result = []
    size = frozen.schedule.minibatch_size
    for batch_index, batch in enumerate(frozen.batches):
        for epoch in range(frozen.schedule.ppo_epochs):
            for offset in range(0, len(batch), size):
                datums = batch[offset : offset + size]
                inputs = [datum.inputs() for datum in datums]
                masks = [item["weights"] for item in inputs]
                result.append(StepInput(
                    step=len(result), batch=batch_index, epoch=epoch, offset=offset,
                    input_sha256=fingerprint([{"id": datum.id, **item} for datum, item in zip(datums, inputs, strict=True)]),
                    mask_sha256=fingerprint(masks), datum_count=len(datums),
                    input_token_count=sum(len(item["model_input"]) for item in inputs),
                    effective_token_count=sum(sum(weight != 0 for weight in mask) for mask in masks),
                ))
    return result


def validate_signals(payload: Any, frozen: Frozen, frozen_sha256: str, *, signals_model=Signals, input_steps=None) -> Signals:
    """Validate version, contiguous steps, input fingerprints, and finite per-step loss/grad_norm."""
    signals = signals_model.model_validate(payload)
    if signals.identity_sha256 != frozen.identity_sha256 or signals.frozen_sha256 != frozen_sha256:
        raise ValueError("curve identity/frozen SHA mismatch")
    expected = step_inputs(frozen) if input_steps is None else input_steps
    if len(signals.steps) != len(expected):
        raise ValueError("curve optimizer step count mismatch")
    for step, contract in zip(signals.steps, expected, strict=True):
        if {key: getattr(step, key) for key in StepInput.model_fields} != contract.model_dump():
            raise ValueError(f"curve step {contract.step} input, count, or order mismatch")
    return signals


def gate_block(config: Mapping[str, Any], section: str, fields: Sequence[str], *,
               under: str = CONTRACT) -> Mapping[str, Any]:
    """Return one gate block of a compiled training contract once it declares what is read off it.

    Every field absent from the block is named at once, under the path an author edits it at,
    because both readers that get here hold the compiled contract and nothing else: the offline
    compiler, which loads it before a cluster exists, and the trusted driver of a branch, which was
    started with a per-branch copy of it and whose refusals reach an operator as a log tail. A bare
    key error in either names neither the document nor the block it came out of.

    A block declared as something other than a JSON object is refused here too, together with a
    document that is not one - a recording run is pointed at a configuration an operator wrote by
    hand. Indexing either reaches a reader as a message about Python list indices, which says
    nothing about the contract being held. The host verifier settles the shape of the gate policy
    before selecting a protocol, because it reads the version pinned there to make that choice; the
    gate block is settled by this check alone, on the host as on a pod.

    `under` is the path the block is nested at, so a block one level further in is refused under the
    block that carries it rather than under the contract root; see `admission_block`.
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"{under} must be a JSON object, got {type(config).__name__}")
    if section not in config:
        raise ValueError(f"{under} is missing the {section} block this curve gate is read from")
    block = config[section]
    where = f"{under}.{section}"
    if not isinstance(block, Mapping):
        raise TypeError(f"{where} must be a JSON object, got {type(block).__name__}")
    absent = [name for name in fields if name not in block]
    if absent:
        raise ValueError(f"{where} is missing the fields this curve gate reads: {absent}")
    return block


def admission_block(policy: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the admission receipt of a gate policy once it declares the verdict and the id read.

    The policy itself is settled by `gate_block` before this is reached, which is what makes the
    receipt the first thing nested a level further in that is read by name: a receipt declared as a
    list, or one missing the verdict, used to end a scored run as a message about Python indices or
    as a bare key error, neither of which names the contract, the policy, or the receipt inside it.
    """
    return gate_block(policy, RECEIPT_BLOCK, ADMISSION_FIELDS, under=f"{CONTRACT}.{POLICY_BLOCK}")


def protocol_for(config: Mapping[str, Any], candidates: Sequence[Any]) -> Any:
    """Return the curve protocol a contract pins, out of the ones the reader asking for it acts on.

    Selecting a protocol is the first read of the per-branch file on a pod, before any protocol has
    been chosen to read the rest of it, so the gate policy is settled here for every field a
    protocol reads off it rather than for the one field the choice branches on: a contract that
    declares no policy at all is refused by the block it owes rather than deeper in.

    Each reader states which protocols it acts on, because the published set is not the whole set
    for every one of them - the gate driver replays any of the three, while the preflight tool
    beside it builds a manifest for the two PPO branches alone - and a version outside the set a
    reader holds is refused by naming the versions inside it. Looking the version up in a mapping of
    modules instead ends a tool run by hand with a bare key error that names neither the block the
    version came out of nor the versions it would have been answered by.
    """
    version = gate_block(config, POLICY_BLOCK, POLICY_FIELDS)["version"]
    for candidate in candidates:
        if candidate.PROTOCOL == version:
            return candidate
    accepted = ", ".join(candidate.PROTOCOL for candidate in candidates)
    raise ValueError(f"{CONTRACT}.{POLICY_BLOCK} pins an unknown RL curve protocol: {version!r}; "
                     f"this reader acts on {accepted}")


def validate_families(policy: Mapping[str, Any], *, primary_paths=PRIMARY_PATHS) -> None:
    """Require both loss and grad_norm families enabled with valid thresholds."""
    families = policy["semantic_families"]
    if (
        policy.get("required_families") != list(primary_paths)
        or set(families) != set(primary_paths)
        or policy.get("quarantined") != []
    ):
        raise ValueError("curve required loss/gn families cannot be empty, missing, or quarantined")
    for name, paths in primary_paths.items():
        rule = Family.model_validate(families[name])
        if rule.paths != paths:
            raise ValueError(f"curve required family paths mismatch: {name}")


def workload_fingerprint(config: Mapping[str, Any]) -> str:
    """Bind full GRPO data, grouping, sampling, and optimizer semantics without locking parallelism."""
    workload = {
        key: value for key, value in config["workload"].items()
        if key not in {"warmup_steps", "timed_steps", "adam_note"}
    }
    return fingerprint({
        "workload": workload, "dataset": config["dataset"],
        "renderer_name": config.get("renderer_name"),
    })


def validate_config(config: Mapping[str, Any], *, admitted: bool = True, protocol=PROTOCOL, identity_model=Identity, families_validator=validate_families) -> tuple[Identity, Schedule]:
    """Validate Gate config against workload and identity; admitted=False is for recording only."""
    policy = gate_block(config, POLICY_BLOCK, ADMITTED_POLICY_FIELDS if admitted else POLICY_FIELDS)
    if policy["version"] != protocol:
        raise ValueError(f"requires {protocol}; cannot reuse another protocol version")
    identity = identity_model.model_validate(policy["identity"])
    schedule = Schedule.model_validate(policy["schedule"])
    if identity.workload_sha256 != workload_fingerprint(config):
        raise ValueError("curve workload_sha256 disagrees with task workload")
    workload = config["workload"]
    expected = {
        "algorithm": identity.algorithm, "loss_fn": identity.loss_fn,
        "sampling_seed": identity.sampling_seed, "lora_rank": 0,
        "minibatch_size": schedule.minibatch_size, "ppo_epochs": schedule.ppo_epochs,
    }
    if any(workload.get(key) != value for key, value in expected.items()):
        raise ValueError("curve identity/schedule disagrees with workload")
    if workload["reward"]["kind"] != identity.reward_kind:
        raise ValueError("curve reward identity mismatch")
    if workload["groups_per_batch"] * workload["group_size"] != schedule.datums_per_batch:
        raise ValueError("curve schedule must match candidate training batch")
    if any(workload["adam"].get(key) != getattr(identity.optimizer, key) for key in ("learning_rate", "beta1", "beta2", "eps")):
        raise ValueError("curve optimizer identity mismatch")
    if config["base_model_name"] != identity.base_model_name or config["model_config_sha256"] != identity.model_config_sha256:
        raise ValueError("curve model identity mismatch")
    gate = gate_block(config, GATE_BLOCK, ADMITTED_GATE_FIELDS if admitted else GATE_FIELDS)
    if gate["replay_steps"] != schedule.batch_count or gate["replay_batch_size"] != schedule.datums_per_batch:
        raise ValueError("curve replay schedule mismatch")
    if admitted:
        admission_block(policy)
        families_validator(policy)
        if set(policy["assets"]) != {"frozen", "reference", "calibration"}:
            raise ValueError("curve assets must contain exactly frozen, reference, and calibration")
        for kind in ("frozen", "reference", "calibration"):
            Asset.model_validate(policy["assets"][kind])
        if policy["assets"]["frozen"]["path"] != gate["frozen_trajectories"] or policy["assets"]["reference"]["path"] != policy["reference"]:
            raise ValueError("curve asset path disagrees with driver configuration")
    return identity, schedule


def policy_fingerprint(policy: Mapping[str, Any]) -> str:
    """Bind protocol and loss/grad_norm thresholds so policy edits invalidate old admissions."""
    return fingerprint({key: policy[key] for key in ("version", "required_families", "semantic_families", "quarantined")})


def load_curve_assets(config: Mapping[str, Any], paths: Mapping[str, Path] | None = None, *, contract=None) -> tuple[Frozen, Reference]:
    """Shared host/remote preflight verifying frozen, reference, and calibration admission."""
    validate = validate_config if contract is None else contract.validate_config
    frozen_model = Frozen if contract is None else contract.Frozen
    reference_model = Reference if contract is None else contract.Reference
    calibration_model = Calibration if contract is None else contract.Calibration
    validate_result = validate_signals if contract is None else contract.validate_signals
    identity, schedule = validate(config)
    policy = config[POLICY_BLOCK]
    # Read by name rather than indexed: the contract check above settles the receipt, and this is
    # also where a per-branch copy on a pod is read, so the name is what the refusal has to carry.
    admission = admission_block(policy)
    paths = paths or {}
    assets = {key: Asset.model_validate(value) for key, value in policy["assets"].items()}
    frozen = frozen_model.model_validate(checked_asset(assets["frozen"], paths.get("frozen")))
    reference = reference_model.model_validate(checked_asset(assets["reference"], paths.get("reference")))
    calibration = calibration_model.model_validate(checked_asset(assets["calibration"], paths.get("calibration")))
    if frozen.identity != identity or frozen.schedule != schedule:
        raise ValueError("curve frozen identity/schedule mismatch")
    if config.get("performance_requirements") is not None:
        if __package__:
            from .rl_performance_contract import require_frozen_coverage
        else:
            from rl_performance_contract import require_frozen_coverage
        require_frozen_coverage(frozen, config)
    validate_result(reference.signals.model_dump(), frozen, assets["frozen"].sha256)
    expected = {
        "calibration_id": admission["calibration_id"],
        "identity_sha256": frozen.identity_sha256,
        "frozen_sha256": assets["frozen"].sha256,
        "reference_sha256": assets["reference"].sha256,
        "policy_sha256": policy_fingerprint(policy),
    }
    if any(getattr(calibration, key) != value for key, value in expected.items()):
        raise ValueError("curve calibration identity/reference/threshold admission mismatch")
    return frozen, reference


def candidate_config_fingerprint(config: Mapping[str, Any]) -> str:
    """Bind trusted launch inputs shared by Gate and Performance; patch SHA binds source edits.

    Avoids locking microbatch or parallelism layout to reference while excluding
    only run directories, profile tags, and timed step counts.
    """
    launch = dict(config.get("launch_env", {}))
    launch.pop("HARBOR_EVALUATION_PROFILE", None)
    return fingerprint({
        "model_path": config["model_path"], "model_config_sha256": config["model_config_sha256"],
        "base_model_name": config["base_model_name"], "workload_sha256": workload_fingerprint(config),
        "launch_env": launch,
        "nodes": config["serve_node_count"], "gpus_per_node": config["serve_gpus_per_node"],
        "identity": config[POLICY_BLOCK]["identity"],
    })
