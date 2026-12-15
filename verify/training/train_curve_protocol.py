"""Portable train-curve/1 protocol for fixed-input continuous SFT/OPD optimizer-step curves.

Shares strict Pydantic models and helpers with rl_curve_protocol while parameterizing Identity
by training_kind and freezing token-level Datum inputs (model_input/target_tokens/weights,
plus sampling logprobs and per-token advantages for OPD). Gate decisions reuse
verify.training.rl_gate.evaluate_curve.
All fields are strictly validated.

Inputs: JSON config, frozen datums, per-step signals, and calibration receipts; missing fields fail loudly.
Example: load_curve_assets(config) validates all assets before starting a Train job.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_serializer, model_validator

# Flat-imported alongside rl_curve_protocol on remote pods and imported from verify.training
# on the host without duplicating protocol code.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_curve_protocol import (
    ADMITTED_GATE_FIELDS,
    ADMITTED_POLICY_FIELDS,
    GATE_BLOCK,
    GATE_FIELDS,
    GRAD_SOURCES,
    POLICY_BLOCK,
    POLICY_FIELDS,
    PRIMARY_PATHS,
    SHA,
    Asset,
    CurveStep,
    Name,
    OptimizerIdentity,
    StepInput,
    StrictModel,
    Token,
    admission_block,
    checked_asset,
    fingerprint,
    gate_block,
    grad_norm_contract,
    policy_fingerprint,
    read_json,
    validate_families,
)
from rl_curve_protocol import (
    Calibration as _RLCalibration,
)
from rl_curve_protocol import (
    Schedule as FixedSchedule,
)

PROTOCOL = "train-curve/1"
RESULT_SCHEMA = "train-curve-result/1"
# SFT: -sum(w * logp) with normalized weights matching Tinker cross_entropy.
CE_LOSS_SOURCE = "trusted/cross_entropy/weighted-nll-sum/current-forward/float64-v1"
# OPD: importance-sampling masked sum matching rl-curve/4 with frozen per-token advantages.
IS_LOSS_SOURCE = "trusted/importance_sampling/masked-sum/current-forward/float64-v1"
KIND_LOSS = {"sft": ("cross_entropy", CE_LOSS_SOURCE), "opd": ("importance_sampling", IS_LOSS_SOURCE),
             "swe": ("importance_sampling", IS_LOSS_SOURCE)}
__all__ = [
    "PRIMARY_PATHS",
    "PROTOCOL",
    "RESULT_SCHEMA",
    "Asset",
    "Calibration",
    "CurveStep",
    "Frozen",
    "FrozenDatum",
    "Identity",
    "Reference",
    "Signals",
    "StepInput",
    "candidate_config_fingerprint",
    "checked_asset",
    "fingerprint",
    "grad_norm_contract",
    "load_curve_assets",
    "policy_fingerprint",
    "read_json",
    "step_inputs",
    "validate_config",
    "validate_families",
    "validate_signals",
    "workload_fingerprint",
]


class SegmentSchedule(StrictModel):
    """SWE fixed trajectory count; segment counts come from frozen batches without tail padding."""
    batch_count: Annotated[int, Field(gt=0)]
    rollouts_per_batch: Annotated[int, Field(gt=0)]
    minibatch_size: Annotated[int, Field(gt=0)]
    ppo_epochs: Annotated[int, Field(gt=0)]


Schedule = FixedSchedule


class FP8CoverageSpec(StrictModel):
    """Bind operator quantization semantics while keeping parameter, reduction, and optimizer dtypes explicit."""

    format: Literal["hybrid"]
    weight_gradient: Literal[True]
    coverage: Literal["transformer-linear-forward-backward"]
    high_precision: Literal["embedding-output-head-norm-softmax-loss-optimizer"]
    parameter_dtype: Literal["bf16"]

    @field_validator("weight_gradient", mode="before")
    @classmethod
    def enabled_weight_gradient(cls, value):
        if value is not True:
            raise ValueError("FP8 weight_gradient must be JSON true")
        return value


class FP8Spec(FP8CoverageSpec):
    recipe: Literal["delayed"]
    margin: Literal[0]
    amax_history_len: Literal[1024]
    amax_compute_algo: Literal["max"]

    @field_validator("margin", "amax_history_len", mode="before")
    @classmethod
    def integer_recipe_values(cls, value):
        if type(value) is not int:
            raise ValueError("FP8 scaling parameters must be integers")
        return value


class FP8CurrentSpec(FP8CoverageSpec):
    recipe: Literal["tensorwise"]
    use_power_2_scales: Literal[False]
    fprop_split_accumulator: Literal[False]
    dgrad_split_accumulator: Literal[True]
    wgrad_split_accumulator: Literal[True]

    @field_validator("use_power_2_scales", "fprop_split_accumulator",
                     "dgrad_split_accumulator", "wgrad_split_accumulator", mode="before")
    @classmethod
    def boolean_recipe_values(cls, value):
        if type(value) is not bool:
            raise ValueError("FP8 current scaling parameters must be JSON bool")
        return value


class Identity(StrictModel):
    protocol: Literal["train-curve/1"]
    training_kind: Literal["sft", "opd", "swe"]
    data_version: Name
    workload_sha256: SHA
    base_model_name: Name
    model_config_sha256: SHA
    # SHA of external model asset manifest.
    initial_state_sha256: SHA
    # Frozen teacher identity for OPD (None for SFT).
    teacher_base_model_name: Name | None = None
    teacher_config_sha256: SHA | None = None
    optimizer: OptimizerIdentity
    loss_fn: Literal["cross_entropy", "importance_sampling"]
    loss_reduction: Literal["sum"]
    # OPD sampling seed (None for SFT).
    sampling_seed: int | None = None
    training_seed: int
    precision: Literal["bf16", "fp8"]
    fp8: Annotated[FP8Spec | FP8CurrentSpec, Field(discriminator="recipe")] | None = None
    forward_mode: Literal["train"]
    backend: Name
    attention_mode: Name
    auxiliary_losses: Literal["disabled", "mtp-hard-ce/0.1/full-grad/micro-token-mean"]
    source_sha256: SHA
    agent_config_sha256: SHA | None = None

    @model_serializer(mode="wrap")
    def preserve_existing_identity(self, handler):
        """Optional fields stay excluded when None so SFT/OPD identity hashes remain stable."""
        result = handler(self)
        if self.fp8 is None:
            result.pop("fp8", None)
        if self.training_kind != "swe":
            result.pop("agent_config_sha256", None)
        return result

    @model_validator(mode="after")
    def kind_bound(self):
        """Enforce strict consistency between training_kind, precision, loss_fn, teacher, and seed."""
        if (self.precision == "fp8") != (self.fp8 is not None):
            raise ValueError("FP8 precision requires an fp8 recipe; BF16 must not carry an fp8 recipe")
        if self.fp8 is not None and (self.training_kind != "sft" or self.backend != "skyrl-megatron"):
            raise ValueError("FP8 contract currently supports skyrl-megatron SFT only")
        if self.auxiliary_losses != "disabled" and self.training_kind != "sft":
            raise ValueError("MTP hard-CE identity is supported for sft only")
        if self.loss_fn != KIND_LOSS[self.training_kind][0]:
            raise ValueError(f"training_kind={self.training_kind} requires loss_fn={KIND_LOSS[self.training_kind][0]}")
        has_teacher = self.teacher_base_model_name is not None and self.teacher_config_sha256 is not None
        if self.training_kind == "opd" and not (has_teacher and self.sampling_seed is not None):
            raise ValueError("opd identity requires teacher_base_model_name, teacher_config_sha256, and sampling_seed")
        if self.training_kind == "sft" and (has_teacher or self.sampling_seed is not None):
            raise ValueError("sft identity must not carry teacher or sampling_seed")
        if self.training_kind == "swe" and (self.teacher_base_model_name is not None or self.teacher_config_sha256 is not None or self.sampling_seed is None or self.agent_config_sha256 is None):
            raise ValueError("swe identity must bind agent config/seed and must not carry teacher")
        if self.training_kind != "swe" and self.agent_config_sha256 is not None:
            raise ValueError("agent_config_sha256 applies to swe only")
        return self


class FrozenImageInput(StrictModel):
    """Position- and content-bound ImageChunk rejecting candidate-side file paths."""
    offset: Annotated[int, Field(ge=0)]
    expected_tokens: Annotated[int, Field(gt=0)]
    token_id: Token
    data: Name
    format: Literal["jpeg", "png"]
    sha256: SHA


class FrozenDatum(StrictModel):
    """One frozen training datum containing token-level Tinker Datum inputs."""

    id: Name
    model_input: Annotated[list[Token], Field(min_length=1)]
    target_tokens: Annotated[list[Token], Field(min_length=1)]
    weights: list[float]
    # OPD: sampling logprobs and per-token advantages (0 on prompt positions).
    logprobs: list[float] = Field(default_factory=list)
    advantages: list[float] = Field(default_factory=list)
    images: list[FrozenImageInput] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def preserve_text_assets(self, handler):
        result = handler(self)
        if not self.images:
            result.pop("images", None)
        return result

    @model_validator(mode="after")
    def aligned(self):
        """Require equal token vector lengths and paired OPD logprobs/advantages."""
        length = len(self.model_input)
        if len(self.target_tokens) != length or len(self.weights) != length:
            raise ValueError("frozen datum target/weights length disagrees with model_input")
        if bool(self.logprobs) != bool(self.advantages):
            raise ValueError("frozen datum logprobs and advantages must appear together")
        if self.logprobs and (len(self.logprobs) != length or len(self.advantages) != length):
            raise ValueError("frozen datum logprobs/advantages length disagrees with model_input")
        if not any(weight != 0 for weight in self.weights):
            raise ValueError(f"frozen datum {self.id} has no supervised loss tokens")
        if self.images:
            from sft_multimodal import validate_images

            validate_images(self.model_input, [image.model_dump() for image in self.images])
        return self

    def inputs(self) -> dict[str, Any]:
        """Return hashable canonical loss_fn_inputs representation."""
        inputs: dict[str, Any] = {
            "model_input": list(self.model_input),
            "target_tokens": list(self.target_tokens),
            "weights": list(self.weights),
        }
        if self.logprobs:
            inputs["logprobs"] = list(self.logprobs)
            inputs["advantages"] = list(self.advantages)
        if self.images:
            inputs["images"] = [image.model_dump() for image in self.images]
        return inputs


class Frozen(StrictModel):
    schema_version: Literal["train-curve-frozen/1"] = Field(alias="schema")
    identity: Identity
    schedule: FixedSchedule | SegmentSchedule
    batches: list[list[FrozenDatum]]

    @model_validator(mode="after")
    def complete(self):
        """Verify batch sizes, unique datum IDs, and training_kind vector shape."""
        if len(self.batches) != self.schedule.batch_count:
            raise ValueError("frozen batch_count mismatch")
        ids = []
        segmented = self.identity.training_kind == "swe"
        if isinstance(self.schedule, SegmentSchedule) != segmented:
            raise ValueError("schedule type disagrees with training_kind")
        for batch in self.batches:
            if not batch or (not segmented and len(batch) != self.schedule.datums_per_batch):
                raise ValueError("frozen datums_per_batch mismatch")
            for datum in batch:
                if bool(datum.logprobs) != (self.identity.training_kind in {"opd", "swe"}):
                    raise ValueError(f"frozen datum {datum.id} vector shape disagrees with training_kind")
            ids.extend(datum.id for datum in batch)
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate frozen datum id")
        return self

    @property
    def identity_sha256(self) -> str:
        return fingerprint({"identity": self.identity.model_dump(), "schedule": self.schedule.model_dump()})


class Signals(StrictModel):
    schema_version: Literal["train-curve-signals/1"] = Field(alias="schema")
    identity_sha256: SHA
    frozen_sha256: SHA
    patch_sha256: SHA
    candidate_config_sha256: SHA
    loss_source: Literal[
        "trusted/cross_entropy/weighted-nll-sum/current-forward/float64-v1",
        "trusted/importance_sampling/masked-sum/current-forward/float64-v1",
    ]
    grad_norm_source: GRAD_SOURCES
    steps: Annotated[list[CurveStep], Field(min_length=1)]
    completed: Literal[True]


class Reference(StrictModel):
    schema_version: Literal["train-curve-reference/1"] = Field(alias="schema")
    # Recordings stay unadmitted until approved by an independent calibration receipt.
    admission: Literal["unadmitted"]
    signals: Signals


class RunJobs(StrictModel):
    """Bind one cold-start job run to its immutable output signal receipt."""
    driver_job_id: Name
    train_job_id: Name
    signals_sha256: SHA
    run_summary_sha256: SHA


class Calibration(_RLCalibration):
    schema_version: Literal["train-curve-calibration/1"] = Field(alias="schema")
    no_mtp_runs: Annotated[list[SHA], Field(min_length=1)] | None = None
    run_jobs: dict[str, list[RunJobs]] | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_calibration(self, handler):
        result = handler(self)
        if self.no_mtp_runs is None:
            result.pop("no_mtp_runs", None)
        if self.run_jobs is None:
            result.pop("run_jobs", None)
        return result

    @model_validator(mode="after")
    def independent(self):
        if self.run_jobs is None:
            return super().independent()
        groups = {name: getattr(self, name + '_runs') for name in ('baseline', 'known_good', 'no_update', 'wrong_lr')}
        if self.no_mtp_runs is not None:
            groups['no_mtp'] = self.no_mtp_runs
        if set(self.run_jobs) != set(groups):
            raise ValueError('run_jobs must cover all baseline and control groups')
        job_ids, summaries = [], []
        for label, digests in groups.items():
            rows = self.run_jobs[label]
            if len(rows) != len(digests):
                raise ValueError('run_jobs count disagrees with signals receipt count')
            for digest, row in zip(digests, rows, strict=True):
                if row.signals_sha256 != digest:
                    raise ValueError('run_jobs entry is not bound to matching signals SHA')
                job_ids.extend([row.driver_job_id, row.train_job_id])
                summaries.append(row.run_summary_sha256)
        if len(set(job_ids)) != len(job_ids) or len(set(summaries)) != len(summaries):
            raise ValueError('calibration must use independent Train/Driver jobs and run summaries')
        return self

    @model_validator(mode="after")
    def independent_mtp_control(self):
        runs = (self.baseline_runs + self.known_good_runs + self.no_update_runs
                + self.wrong_lr_runs + (self.no_mtp_runs or []))
        if self.run_jobs is None and len(set(runs)) != len(runs):
            raise ValueError("MTP calibration must reference an independent no_mtp control receipt")
        return self


def step_inputs(frozen: Frozen) -> list[StepInput]:
    """Build the contiguous optimizer step contract list from frozen batches."""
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


def validate_signals(payload: Any, frozen: Frozen, frozen_sha256: str) -> Signals:
    """Validate protocol version, step sequence, input fingerprints, loss source, and finite scalars."""
    signals = Signals.model_validate(payload)
    if signals.identity_sha256 != frozen.identity_sha256 or signals.frozen_sha256 != frozen_sha256:
        raise ValueError("curve identity/frozen SHA mismatch")
    if signals.loss_source != KIND_LOSS[frozen.identity.training_kind][1]:
        raise ValueError("curve loss_source disagrees with training_kind")
    if signals.grad_norm_source != grad_norm_contract(frozen.identity.backend)[1]:
        raise ValueError("curve grad_norm_source disagrees with identity.backend")
    expected = step_inputs(frozen)
    if len(signals.steps) != len(expected):
        raise ValueError("curve optimizer step count mismatch")
    for step, contract in zip(signals.steps, expected, strict=True):
        if {key: getattr(step, key) for key in StepInput.model_fields} != contract.model_dump():
            raise ValueError(f"curve step {contract.step} input, count, or order mismatch")
    return signals


def workload_fingerprint(config: Mapping[str, Any]) -> str:
    """Bind full training data and optimization semantics without locking microbatch or parallelism layout."""
    workload = {
        key: value for key, value in config["workload"].items()
        if key not in {"warmup_steps", "timed_steps", "steps_per_epoch", "warmup_epochs", "timed_epochs"}
    }
    return fingerprint({
        "training_kind": config["training_kind"], "workload": workload,
        "dataset": config["dataset"], "teacher": config.get("teacher"),
        "renderer_name": config.get("renderer_name"),
    })


def validate_config(config: Mapping[str, Any], *, admitted: bool = True) -> tuple[Identity, Schedule]:
    """Validate Gate config against workload and identity; admitted=False is for recording only."""
    policy = gate_block(config, POLICY_BLOCK, ADMITTED_POLICY_FIELDS if admitted else POLICY_FIELDS)
    if policy["version"] != PROTOCOL:
        raise ValueError(f"requires {PROTOCOL}")
    identity = Identity.model_validate(policy["identity"])
    schedule_type = SegmentSchedule if identity.training_kind == "swe" else FixedSchedule
    schedule = schedule_type.model_validate(policy["schedule"])
    if identity.training_kind != config["training_kind"]:
        raise ValueError("curve identity training_kind disagrees with task")
    if identity.workload_sha256 != workload_fingerprint(config):
        raise ValueError("curve workload_sha256 disagrees with task workload")
    workload = config["workload"]
    if identity.precision == "fp8":
        if workload.get("precision") != "fp8" or workload.get("fp8") != identity.fp8.model_dump():
            raise ValueError("FP8 identity disagrees with workload precision/recipe")
    elif workload.get("fp8") is not None or workload.get("precision", "bf16") != "bf16":
        raise ValueError("BF16 identity disagrees with workload precision")
    if workload["loss_fn"] != identity.loss_fn or workload.get("lora_rank") != 0:
        raise ValueError("curve loss_fn/lora_rank disagrees with workload")
    if identity.training_kind == "sft":
        # SFT executes one forward_backward + optim_step per batch.
        if schedule.minibatch_size != schedule.datums_per_batch or schedule.ppo_epochs != 1:
            raise ValueError("sft curve schedule must execute one update per batch")
        if workload["batch_size"] != schedule.datums_per_batch:
            raise ValueError("curve schedule must match candidate training batch size")
        if identity.auxiliary_losses != "disabled":
            if workload.get("mtp") != {"num_layers": 1, "loss_scaling_factor": 0.1,
                                       "loss": "hard_cross_entropy", "detach_encoder": False,
                                       "detach_output_head": False, "reduction": "microbatch_token_mean",
                                       "global_grad_clip": True}:
                raise ValueError("MTP identity disagrees with workload")
        elif workload.get("mtp"):
            raise ValueError("MTP workload cannot declare auxiliary loss disabled")
    elif identity.training_kind == "swe":
        if workload["groups_per_batch"] * workload["group_size"] != schedule.rollouts_per_batch:
            raise ValueError("swe schedule rollout scale mismatch")
        if workload["minibatch_size"] != schedule.minibatch_size or workload["ppo_epochs"] != schedule.ppo_epochs:
            raise ValueError("swe schedule update semantics mismatch")
        if workload["sampling_seed"] != identity.sampling_seed or workload["algorithm"] != "grpo":
            raise ValueError("swe algorithm/seed mismatch")
    else:
        if workload["groups_per_batch"] * workload["group_size"] != schedule.datums_per_batch:
            raise ValueError("curve schedule must match candidate training batch size")
        if workload["minibatch_size"] != schedule.minibatch_size or workload["ppo_epochs"] != schedule.ppo_epochs:
            raise ValueError("curve identity/schedule disagrees with workload")
        if workload["sampling_seed"] != identity.sampling_seed:
            raise ValueError("curve sampling_seed mismatch")
        teacher = config["teacher"]
        if teacher["base_model_name"] != identity.teacher_base_model_name or teacher["model_config_sha256"] != identity.teacher_config_sha256:
            raise ValueError("curve teacher identity mismatch")
    if any(workload["adam"].get(key) != getattr(identity.optimizer, key) for key in ("learning_rate", "beta1", "beta2", "eps")):
        raise ValueError("curve optimizer identity mismatch")
    if config["base_model_name"] != identity.base_model_name or config["model_config_sha256"] != identity.model_config_sha256:
        raise ValueError("curve model identity mismatch")
    gate = gate_block(config, GATE_BLOCK, ADMITTED_GATE_FIELDS if admitted else GATE_FIELDS)
    batch_size = schedule.rollouts_per_batch if identity.training_kind == "swe" else schedule.datums_per_batch
    if gate["replay_steps"] != schedule.batch_count or gate["replay_batch_size"] != batch_size:
        raise ValueError("curve replay schedule mismatch")
    if admitted:
        admission_block(policy)
        validate_families(policy)
        if set(policy["assets"]) != {"frozen", "reference", "calibration"}:
            raise ValueError("curve assets must contain exactly frozen, reference, and calibration")
        for kind in ("frozen", "reference", "calibration"):
            Asset.model_validate(policy["assets"][kind])
        if policy["assets"]["frozen"]["path"] != gate["frozen_trajectories"] or policy["assets"]["reference"]["path"] != policy["reference"]:
            raise ValueError("curve asset path disagrees with driver configuration")
    return identity, schedule


def load_curve_assets(config: Mapping[str, Any], paths: Mapping[str, Path] | None = None) -> tuple[Frozen, Reference]:
    """Shared host/remote preflight verifying frozen, reference, and calibration admission."""
    identity, schedule = validate_config(config)
    policy = config[POLICY_BLOCK]
    # Read by name rather than indexed: the contract check above settles the receipt, and this is
    # also where a per-branch copy on a pod is read, so the name is what the refusal has to carry.
    admission = admission_block(policy)
    paths = paths or {}
    assets = {key: Asset.model_validate(value) for key, value in policy["assets"].items()}
    frozen = Frozen.model_validate(checked_asset(assets["frozen"], paths.get("frozen")))
    reference = Reference.model_validate(checked_asset(assets["reference"], paths.get("reference")))
    calibration = Calibration.model_validate(checked_asset(assets["calibration"], paths.get("calibration")))
    if (identity.auxiliary_losses != "disabled") != bool(calibration.no_mtp_runs):
        raise ValueError("MTP admission requires an independent no_mtp control receipt")
    if identity.auxiliary_losses != "disabled" and calibration.run_jobs is None:
        raise ValueError('MTP admission requires independent Train/Driver run_jobs receipts')
    if frozen.identity != identity or frozen.schedule != schedule:
        raise ValueError("curve frozen identity/schedule mismatch")
    validate_signals(reference.signals.model_dump(), frozen, assets["frozen"].sha256)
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
    """Bind trusted launch configuration shared across Gate and Performance branches."""
    launch = dict(config.get("launch_env", {}))
    launch.pop("HARBOR_EVALUATION_PROFILE", None)
    return fingerprint({
        "model_path": config["model_path"], "model_config_sha256": config["model_config_sha256"],
        "base_model_name": config["base_model_name"], "teacher": config.get("teacher"),
        "workload_sha256": workload_fingerprint(config), "launch_env": launch,
        "nodes": config["serve_node_count"], "gpus_per_node": config["serve_gpus_per_node"],
        "identity": config[POLICY_BLOCK]["identity"],
    })
