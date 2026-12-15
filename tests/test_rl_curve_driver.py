"""Verify the trusted curve gate driver recomputes and publishes the loss the host gate scores.

`verify/training/rl/rl_curve_driver.py` is the driver `tasks/train-qwen3-4b-longctxgrpo` names for its
gate experiment: it replays the frozen schedule against the candidate engine, recomputes the objective
on the trusted CPU from raw engine output, and writes the `gate-signals.json` that `TrainVerifier`
turns into a PASS, FAIL, or INCONCLUSIVE verdict. Every number in that file is therefore a scored
quantity, so the recomputation is pinned here offline instead of only inside a two-node cluster run:
the protocol selection, the float32 recovery of candidate logprobs, the three trusted objectives, the
schedule and grad-norm contracts the replay must hold the engine to, and the asset checks `main` runs
before it creates an output directory.

The engine double echoes the anchors the driver submitted, which makes the measured ratio exactly 1
and the expected PPO loss exactly `-advantage`; a driver that anchored on sampling logprobs instead of
the frozen training-side ones would publish a different curve and fail these cases.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from verify.resources import payload_module

driver_module = payload_module("rl_curve_driver.py")
train_driver = payload_module("rl_train_driver.py")
base_protocol = payload_module("rl_curve_protocol.py")
ppo_protocol = payload_module("rl_ppo_curve_protocol.py")
kl_protocol = payload_module("rl_ppo_kl_curve_protocol.py")
objective = payload_module("rl_objective.py")

PATCH_SHA = "1f" * 32
CLIP = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28, "clip_ratio_c": 3.0}
SCHEDULE = {"batch_count": 2, "datums_per_batch": 2, "minibatch_size": 1, "ppo_epochs": 2}
# One frozen image, referenced by content SHA from the first datum.
IMAGE_BYTES = b"\x89PNG\r\n\x1a\nfixture-image"
IMAGE_B64 = base64.b64encode(IMAGE_BYTES).decode()
IMAGE_SHA = hashlib.sha256(IMAGE_BYTES).hexdigest()
DATASET = {"path": "data/curve-fixture.jsonl", "sha256": "d1" * 32}
WORKLOAD = {
    "algorithm": "grpo", "loss_fn": "ppo", "loss_reduction": "token-mean",
    "old_logprobs": "recompute-once-per-rollout-batch", "advantage_normalization": "group-std",
    "loss_fn_config": dict(CLIP), "reward": {"kind": "math-dapo-verl"},
    "sampling_seed": 7, "lora_rank": 0, "minibatch_size": 1, "ppo_epochs": 2,
    "groups_per_batch": 1, "group_size": 2, "max_prompt_tokens": 8, "max_response_tokens": 8,
    "adam": {"learning_rate": 1e-6, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8},
    "warmup_steps": 0, "timed_steps": 0,
}
WORKLOAD_SHA = base_protocol.workload_fingerprint(
    {"workload": WORKLOAD, "dataset": DATASET, "renderer_name": None}
)
IDENTITY = {
    "protocol": "rl-curve/5", "data_version": "curve-fixture-v1", "workload_sha256": WORKLOAD_SHA,
    "base_model_name": "fixture/Model-1B", "model_config_sha256": "c0" * 32,
    "initial_state_sha256": "c1" * 32,
    "optimizer": {"learning_rate": 1e-6, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
                  "weight_decay": 0.0, "max_grad_norm": 1.0},
    "algorithm": "grpo", "reward_kind": "math-dapo-verl", "loss_fn": "ppo",
    "loss_reduction": "token-mean", "loss_fn_config": dict(CLIP),
    "old_logprobs": "recompute-once-per-rollout-batch", "advantage_normalization": "group-std",
    "sampling_seed": 7, "training_seed": 11, "precision": "bf16", "forward_mode": "train",
    "backend": "skyrl-megatron", "attention_mode": "flash", "auxiliary_losses": "disabled",
    "source_sha256": "c2" * 32,
}
FAMILIES = {
    "loss_curve": {"comparison": "mixed", "paths": ["steps[].loss"], "abs_floor": 0.05,
                   "rel_tol": 0.0, "scale_floor": 0.0, "pass_boundary": 1.0, "fail_boundary": 2.0},
    "grad_norm_curve": {"comparison": "mixed", "paths": ["steps[].global_grad_norm"],
                        "abs_floor": 0.05, "rel_tol": 0.0, "scale_floor": 0.0,
                        "pass_boundary": 1.0, "fail_boundary": 2.0},
}
# Advantage 0.5 - index, so both the positive and the dual-clipped negative branch are replayed.
ADVANTAGES = [0.5 - index for index in range(4)]
# Schedule order: batch 0 (epochs 0 and 1 over datums 0 and 1), then batch 1 over datums 2 and 3.
REPLAY_ORDER = [0, 1, 0, 1, 2, 3, 2, 3]
EXPECTED_LOSSES = [-ADVANTAGES[index] for index in REPLAY_ORDER]
GRAD_NORMS = [0.5 + index for index in range(len(REPLAY_ORDER))]


# --- Tinker SDK and engine doubles ----------------------------------------------------------


class Tensor:
    """TensorData double carrying the metadata the trusted reader validates before using `data`."""

    def __init__(self, data, dtype, shape):
        self.data, self.dtype, self.shape = list(data), dtype, list(shape)


class Datum:
    """Datum double: the driver only reads `model_input` and `loss_fn_inputs` back."""

    def __init__(self, model_input, loss_fn_inputs):
        self.model_input, self.loss_fn_inputs = model_input, loss_fn_inputs


class ModelInput:
    def __init__(self, chunks):
        self.chunks = list(chunks)

    @classmethod
    def from_ints(cls, tokens):
        return cls([SimpleNamespace(kind="text", tokens=list(tokens))])


SDK = SimpleNamespace(types=SimpleNamespace(
    TensorData=Tensor, Datum=Datum, ModelInput=ModelInput,
    EncodedTextChunk=lambda tokens: SimpleNamespace(kind="text", tokens=list(tokens)),
    ImageChunk=lambda data, format: SimpleNamespace(kind="image", data=data, format=format),
    AdamParams=lambda **fields: SimpleNamespace(**fields),
))


def tensor_payload(values) -> dict:
    """Raw TensorData JSON, the shape the engine returns over the validated HTTP boundary."""
    return {"data": list(values), "dtype": "float32", "shape": [len(values)]}


class Engine:
    """Training-client double returning raw JSON responses and recording what it was asked to run.

    `current` maps the submitted `loss_fn_inputs` to the per-token current logprobs; the default
    echoes the anchors, so the recomputed ratio is exactly 1 for every token.
    """

    def __init__(self, *, current=None, grad_norms=None, grad_key="skyrl.ai/grad_norm"):
        self.current = current if current is not None else (lambda inputs: list(inputs["logprobs"].data))
        self.grad_norms = list(GRAD_NORMS if grad_norms is None else grad_norms)
        self.grad_key = grad_key
        self.submitted, self.optim_calls = [], []

    def _outputs(self, datums) -> dict:
        return {"loss_fn_outputs": [{"logprobs": tensor_payload(self.current(item.loss_fn_inputs))}
                                    for item in datums]}

    def forward_backward(self, datums, loss_fn, **kwargs):
        self.submitted.append({"loss_fn": loss_fn, "datums": list(datums), **kwargs})
        return self._outputs(datums)

    def forward(self, datums, loss_fn):
        self.submitted.append({"loss_fn": loss_fn, "datums": list(datums), "forward_only": True})
        return self._outputs(datums)

    def optim_step(self, adam):
        self.optim_calls.append(adam)
        return {"metrics": {self.grad_key: self.grad_norms[len(self.optim_calls) - 1]}}


class CurveDriver(train_driver.RLDriver):
    """Driver double: the real datum, minibatch, and loss path with the Tinker client replaced."""

    def __init__(self, endpoint, config, output_dir, durable_output_dir=None, *, service_client=None):
        self.endpoint = endpoint
        self.config = config
        self.output_dir = output_dir
        self.durable_output_dir = durable_output_dir
        self.workload = config["workload"]
        self.vl = False
        self.batch_order = None
        self.tinker = SDK
        self.training_client = service_client if service_client is not None else Engine()


# --- frozen asset and configuration fixtures ------------------------------------------------


def frozen_datum(index: int) -> dict:
    """One frozen datum whose sampling anchors differ from the training-side anchors on purpose."""
    datum = {
        "id": f"datum-{index}",
        "prompt_tokens": [11 + index, 12 + index],
        "response_tokens": [21 + index, 22 + index],
        "sampling_logprobs": [-0.5 - index, -0.75 - index],
        "old_logprobs": [-0.25 - index / 8, -0.125 - index / 8],
        "advantage": ADVANTAGES[index],
    }
    if index == 0:
        datum["images"] = [IMAGE_SHA]
    return datum


def frozen_asset(**identity_overrides) -> dict:
    return {
        "schema": "rl-curve-frozen/5", "identity": {**IDENTITY, **identity_overrides},
        "schedule": dict(SCHEDULE),
        "batches": [[frozen_datum(0), frozen_datum(1)], [frozen_datum(2), frozen_datum(3)]],
        "images": {IMAGE_SHA: {"data": IMAGE_B64, "format": "png"}},
    }


def curve_config(*, assets=None, backend=IDENTITY["backend"]) -> dict:
    """A gate configuration the /5 contract accepts; `assets` is only needed by admitted routes."""
    policy = {
        "version": "rl-curve/5", "identity": {**IDENTITY, "backend": backend},
        "schedule": dict(SCHEDULE), "required_families": list(FAMILIES),
        "semantic_families": {name: dict(rule) for name, rule in FAMILIES.items()},
        "quarantined": [],
    }
    if assets is not None:
        policy["assets"] = assets
    return {
        "base_model_name": IDENTITY["base_model_name"], "model_config_sha256": IDENTITY["model_config_sha256"],
        "model_path": "models/fixture-model", "serve_node_count": 2, "serve_gpus_per_node": 8,
        "dataset": dict(DATASET), "renderer_name": None,
        "launch_env": {"HARBOR_EVALUATION_PROFILE": "gate"},
        "workload": json.loads(json.dumps(WORKLOAD)),
        "gate": {"replay_steps": SCHEDULE["batch_count"], "replay_batch_size": SCHEDULE["datums_per_batch"],
                 "frozen_trajectories": "" if assets is None else assets["frozen"]["path"]},
        "gate_policy": policy,
    }


def write_asset(path: Path, payload: dict) -> dict:
    """Persist one curve asset and describe it the way the gate policy pins it."""
    content = json.dumps(payload).encode()
    path.write_bytes(content)
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def admitted_curve_config(tmp_path: Path) -> dict:
    """Write an admitted frozen/reference/calibration asset set and bind it into a configuration."""
    frozen_descriptor = write_asset(tmp_path / "frozen.json", frozen_asset())
    frozen = ppo_protocol.Frozen.model_validate(frozen_asset())
    steps = ppo_protocol.step_inputs(frozen)
    reference = {
        "schema": "rl-curve-reference/5", "admission": "unadmitted",
        "signals": {
            "schema": "rl-curve-signals/5", "identity_sha256": frozen.identity_sha256,
            "frozen_sha256": frozen_descriptor["sha256"], "patch_sha256": "ab" * 32,
            "candidate_config_sha256": "ac" * 32, "loss_source": ppo_protocol.LOSS_SOURCE,
            "grad_norm_source": base_protocol.GRAD_SOURCE, "completed": True,
            "steps": [{**step.model_dump(), "loss": loss, "global_grad_norm": norm, "completed": True}
                      for step, loss, norm in zip(steps, EXPECTED_LOSSES, GRAD_NORMS, strict=True)],
        },
    }
    reference_descriptor = write_asset(tmp_path / "reference.json", reference)
    config = curve_config(assets={"frozen": frozen_descriptor, "reference": reference_descriptor,
                                  "calibration": {"path": "", "sha256": "ad" * 32, "bytes": 1}})
    policy = config["gate_policy"]
    policy["reference"] = reference_descriptor["path"]
    policy["admission"] = {"status": "admitted", "calibration_id": "curve-fixture-20261211"}
    calibration = {
        "schema": "rl-curve-calibration/5", "status": "admitted",
        "calibration_id": policy["admission"]["calibration_id"],
        "identity_sha256": frozen.identity_sha256, "frozen_sha256": frozen_descriptor["sha256"],
        "reference_sha256": reference_descriptor["sha256"],
        "policy_sha256": base_protocol.policy_fingerprint(policy),
        "baseline_runs": ["b1" * 32, "b2" * 32], "known_good_runs": ["b3" * 32],
        "no_update_runs": ["b4" * 32], "wrong_lr_runs": ["b5" * 32],
    }
    policy["assets"]["calibration"] = write_asset(tmp_path / "calibration.json", calibration)
    return config


def replay(config=None, engine=None) -> tuple[dict, Engine]:
    """Run one full curve replay against the engine double and return the published signals."""
    config = curve_config() if config is None else config
    engine = Engine() if engine is None else engine
    frozen = ppo_protocol.Frozen.model_validate(
        frozen_asset(backend=config["gate_policy"]["identity"]["backend"]))
    driver = CurveDriver("http://fixture:8000", config, Path("."), service_client=engine)
    return driver_module.run_curve(driver, frozen, "ef" * 32, PATCH_SHA), engine


# --- datum helpers for the objective functions ----------------------------------------------


def objective_datum(*, weights, logprobs, advantages, reference=None) -> Datum:
    """One already-built training datum, as `optimizer_steps` hands it to the trusted recomputation."""
    inputs = {
        "target_tokens": Tensor(range(100, 100 + len(weights)), "int64", [len(weights)]),
        "weights": Tensor(weights, "float32", [len(weights)]),
        "logprobs": Tensor(logprobs, "float32", [len(logprobs)]),
        "advantages": Tensor(advantages, "float32", [len(advantages)]),
    }
    if reference is not None:
        inputs["ref_logprobs"] = Tensor(reference, "float32", [len(reference)])
    return Datum(ModelInput.from_ints(range(len(weights))), inputs)


def response(*currents) -> dict:
    """The raw forward_backward response shape: one current-logprob tensor per submitted datum."""
    return {"loss_fn_outputs": [{"logprobs": tensor_payload(values)} for values in currents]}


# --- protocol selection and float32 recovery ------------------------------------------------


def pinned(version):
    """Return a contract pinning one curve protocol, declaring what selecting one reads.

    The selection reads the gate policy for every field a protocol reads off it, not for the one
    field it branches on, so that a contract declaring no policy at all is refused by the block it
    owes rather than deeper in. A fixture here carries the other two for that reason alone.
    """
    return {"gate_policy": {"version": version, "identity": {}, "schedule": {}}}


def test_protocol_for_returns_the_contract_the_gate_policy_declares():
    for module in (base_protocol, ppo_protocol, kl_protocol):
        assert driver_module.protocol_for(pinned(module.PROTOCOL)) is module
    # A policy naming an unpublished protocol must not fall back to the closest contract.
    for version in ("rl-curve/7", "rl-curve/4.5", "train-curve/1", ""):
        with pytest.raises(ValueError, match="unknown RL curve protocol"):
            driver_module.protocol_for(pinned(version))


def test_float32_recovers_the_value_the_engine_computed():
    for value in (0.1, -0.25, 1e-8, 3.4e38, 0.0, -0.0):
        assert driver_module._float32(value) == struct.unpack("f", struct.pack("f", value))[0]
    # The recovery is lossy on purpose: the engine only ever saw the float32 neighbour.
    assert driver_module._float32(0.1) != 0.1
    assert driver_module._float32(0.1) == pytest.approx(0.1, abs=1e-8)
    # A value beyond the float32 range saturates instead of round-tripping, which is what makes the
    # finiteness guards in the objectives below sufficient.
    assert driver_module._float32(1e39) == math.inf and driver_module._float32(-1e39) == -math.inf


def test_every_trusted_objective_refuses_a_logprob_outside_the_float32_range():
    datum = objective_datum(weights=[0.0, 1.0], logprobs=[0.0, -0.25], advantages=[0.0, -0.75],
                            reference=[0.0, -0.3])
    # A float32 tensor carrying a float64 magnitude is finite JSON, so only the objectives can
    # reject it; the clamped ones refuse the saturated value on both sides.
    for value in (1e39, -1e39):
        with pytest.raises(ValueError, match="must be finite"):
            driver_module.trusted_ppo_loss([datum], response([0.0, value]), CLIP)
        with pytest.raises(ValueError, match="must be finite"):
            driver_module.trusted_ppo_kl_loss([datum], response([0.0, value]), CLIP, 0.25)
    # The masked-sum objective has no exponent clamp: it refuses the overflowing side, including at a
    # prompt position it never scores, and keeps the underflowing side as the zero ratio it means.
    with pytest.raises(ValueError, match="IS objective"):
        driver_module.trusted_is_loss([datum], response([0.0, 1e39]))
    with pytest.raises(ValueError, match="IS objective"):
        driver_module.trusted_is_loss([datum], response([1e39, -0.25]))
    assert driver_module.trusted_is_loss([datum], response([0.0, -1e39])) == 0.0


# --- trusted importance-sampling objective (curve/4) ----------------------------------------


def test_trusted_is_loss_is_the_masked_sum_over_every_frozen_token():
    datum = objective_datum(weights=[0.0, 1.0, 1.0], logprobs=[0.0, -0.25, -0.5],
                            advantages=[0.0, 0.75, 0.75])
    measured = driver_module.trusted_is_loss([datum], response([0.0, -0.1, -0.3]))
    recover = driver_module._float32
    assert measured == pytest.approx(
        -(math.exp(recover(-0.1) - recover(-0.25)) * recover(0.75))
        - (math.exp(recover(-0.3) - recover(-0.5)) * recover(0.75)), rel=1e-12)
    # The objective is a SUM, so a second identical datum doubles it rather than averaging it.
    doubled = driver_module.trusted_is_loss([datum, datum], response([0.0, -0.1, -0.3], [0.0, -0.1, -0.3]))
    assert doubled == pytest.approx(2 * measured, rel=1e-12)
    # Zero-weight prompt positions are validated but cannot change the value.
    loud = objective_datum(weights=[0.0, 1.0, 1.0], logprobs=[9.0, -0.25, -0.5],
                           advantages=[1e30, 0.75, 0.75])
    assert driver_module.trusted_is_loss([loud], response([-7.0, -0.1, -0.3])) == pytest.approx(measured)


def test_trusted_is_loss_refuses_a_current_forward_it_cannot_recompute():
    datum = objective_datum(weights=[0.0, 1.0], logprobs=[0.0, -0.25], advantages=[0.0, 0.75])
    current = [0.0, -0.1]
    for outputs in ([], [tensor_payload(current)] * 2, {"logprobs": tensor_payload(current)}):
        with pytest.raises(ValueError, match="current-forward per-datum output"):
            driver_module.trusted_is_loss([datum], {"loss_fn_outputs": outputs})
    with pytest.raises(ValueError, match="current-forward per-datum output"):
        driver_module.trusted_is_loss([], response())
    # Truncated, padded, or non-finite per-token vectors are rejected, not silently realigned.
    for values in ([0.0], [0.0, -0.1, 0.0], [0.0, float("inf")], [0.0, None]):
        with pytest.raises(ValueError, match=r"current\[0\]"):
            driver_module.trusted_is_loss([datum], response(values))
    # An exponent that overflows float64 is reported as the non-finite objective it is; math.exp
    # raises instead of returning infinity, so the finiteness guard alone would never see it.
    huge = objective_datum(weights=[0.0, 1.0], logprobs=[0.0, -1e30], advantages=[0.0, 0.75])
    with pytest.raises(ValueError, match="IS objective"):
        driver_module.trusted_is_loss([huge], response([0.0, 1e30]))
    # Terms that are each finite can still overflow the sum, which fsum reports by raising.
    large = objective_datum(weights=[0.0, 1.0], logprobs=[0.0, 0.0], advantages=[0.0, 1.0])
    current = [0.0, 709.0]
    assert math.isfinite(driver_module.trusted_is_loss([large] * 2, response(current, current)))
    with pytest.raises(ValueError, match="non-finite IS masked sum"):
        driver_module.trusted_is_loss([large] * 3, response(current, current, current))


# --- trusted dual-clipped PPO objective (curve/5) -------------------------------------------


def test_trusted_ppo_loss_is_the_token_mean_the_server_normalization_reproduces():
    datum = objective_datum(weights=[0.0, 1.0, 1.0], logprobs=[0.0, -0.25, -0.5],
                            advantages=[0.0, -0.75, -0.75])
    current = [0.0, -0.9, -0.1]
    measured = driver_module.trusted_ppo_loss([datum], response(current), CLIP)
    recover = driver_module._float32
    assert measured == pytest.approx(math.fsum(
        objective.ppo_token_loss(recover(value), recover(old), recover(-0.75), CLIP)
        for value, old in zip(current[1:], [-0.25, -0.5], strict=True)) / 2, rel=1e-12)
    # `optimizer_steps` pre-scales advantages by the minibatch denominator and lets the server sum
    # the result; that substitution only matches a token mean because the objective is homogeneous.
    scaled = objective_datum(weights=[0.0, 1.0, 1.0], logprobs=[0.0, -0.25, -0.5],
                             advantages=[0.0, -0.75 / 2, -0.75 / 2])
    assert driver_module.trusted_ppo_loss([scaled], response(current), CLIP) == pytest.approx(measured / 2)
    # Masked prompt positions stay out of both the numerator and the denominator.
    padded = objective_datum(weights=[0.0, 0.0, 1.0, 1.0], logprobs=[0.0, 0.0, -0.25, -0.5],
                             advantages=[0.0, 0.0, -0.75, -0.75])
    assert driver_module.trusted_ppo_loss([padded], response([0.0, *current]), CLIP) == pytest.approx(measured)


def test_trusted_ppo_loss_refuses_a_partial_mask_or_an_empty_denominator():
    for weights in ([0.0, 0.5], [0.0, 2.0], [0.0, -1.0]):
        datum = objective_datum(weights=weights, logprobs=[0.0, -0.25], advantages=[0.0, -0.75])
        with pytest.raises(ValueError, match="mask must contain 0/1"):
            driver_module.trusted_ppo_loss([datum], response([0.0, -0.3]), CLIP)
    empty = objective_datum(weights=[0.0, 0.0], logprobs=[0.0, 0.0], advantages=[0.0, 0.0])
    with pytest.raises(ValueError, match="zero valid response tokens"):
        driver_module.trusted_ppo_loss([empty], response([0.0, 0.0]), CLIP)
    with pytest.raises(ValueError, match="PPO current-forward output datum count"):
        driver_module.trusted_ppo_loss([empty], {"loss_fn_outputs": []}, CLIP)


def test_trusted_ppo_kl_loss_keeps_the_policy_and_kl_terms_separable():
    datum = objective_datum(weights=[0.0, 1.0, 1.0], logprobs=[0.0, -0.25, -0.5],
                            advantages=[0.0, -0.75, -0.75], reference=[0.0, -0.3, -0.4])
    current = [0.0, -0.9, -0.1]
    components = driver_module.trusted_ppo_kl_loss([datum], response(current), CLIP, 0.25)
    recover = driver_module._float32
    expected_kl = math.fsum(
        objective.low_var_kl(recover(value), recover(reference))
        for value, reference in zip(current[1:], [-0.3, -0.4], strict=True)) / 2
    assert components["policy_loss"] == pytest.approx(
        driver_module.trusted_ppo_loss([datum], response(current), CLIP))
    assert components["kl_loss"] == pytest.approx(expected_kl, rel=1e-12)
    # The k3 estimator is non-negative, so the total can never hide a dropped KL penalty.
    assert components["kl_loss"] >= 0.0
    assert components["loss"] == pytest.approx(components["policy_loss"] + 0.25 * components["kl_loss"])
    # A candidate that returns the reference logprobs exactly measures zero KL, not a negative one.
    matched = driver_module.trusted_ppo_kl_loss([datum], response([0.0, -0.3, -0.4]), CLIP, 0.25)
    assert matched["kl_loss"] == pytest.approx(0.0)
    assert matched["loss"] == pytest.approx(matched["policy_loss"])


# --- replaying the frozen schedule ----------------------------------------------------------


@pytest.mark.parametrize("backend, grad_key, grad_source", [
    ("skyrl-megatron", "skyrl.ai/grad_norm", base_protocol.GRAD_SOURCE),
    ("verl-tinker-fsdp", base_protocol.VERL_GRAD_KEY, base_protocol.VERL_GRAD_SOURCE),
])
def test_the_curve_replays_every_frozen_minibatch_in_schedule_order(backend, grad_key, grad_source):
    config = curve_config(backend=backend)
    signals, engine = replay(config, Engine(grad_key=grad_key))
    assert signals["schema"] == "rl-curve-signals/5"
    assert signals["loss_source"] == ppo_protocol.LOSS_SOURCE
    assert signals["grad_norm_source"] == grad_source
    assert signals["frozen_sha256"] == "ef" * 32 and signals["patch_sha256"] == PATCH_SHA
    assert signals["candidate_config_sha256"] == base_protocol.candidate_config_fingerprint(config)
    assert signals["completed"] is True
    # One optimizer step per frozen minibatch, in batch/epoch/offset order, each one complete.
    assert [(step["batch"], step["epoch"], step["offset"]) for step in signals["steps"]] == [
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
    assert [step["step"] for step in signals["steps"]] == list(range(8))
    assert all(step["completed"] is True and step["datum_count"] == 1 for step in signals["steps"])
    # Echoing the frozen training-side anchors makes every ratio 1, so each loss is -advantage.
    assert [step["loss"] for step in signals["steps"]] == pytest.approx(EXPECTED_LOSSES)
    assert [step["global_grad_norm"] for step in signals["steps"]] == GRAD_NORMS
    # The /5 contract carries no KL or forward-error columns.
    assert not {"policy_loss", "kl_loss", "kl_probe"} & set(signals) | {"actor_forward_error"} & set(
        signals["steps"][0])
    # Every submitted minibatch went through the PPO objective with the pinned clip parameters.
    assert [call["loss_fn"] for call in engine.submitted] == ["ppo"] * 8
    assert all(call["loss_fn_config"] == CLIP for call in engine.submitted)


def test_the_curve_anchors_the_replay_on_the_frozen_training_side_logprobs():
    _, engine = replay()
    submitted = [call["datums"][0].loss_fn_inputs for call in engine.submitted]
    frozen = ppo_protocol.Frozen.model_validate(frozen_asset())
    for inputs, index in zip(submitted, REPLAY_ORDER, strict=True):
        datum = frozen.batches[index // 2][index % 2]
        # One zero-weight shifted prompt position, then the recomputed pre-update anchors.
        assert inputs["logprobs"].data == [0.0, *datum.old_logprobs]
        assert inputs["logprobs"].data != [0.0, *datum.sampling_logprobs]
        assert inputs["weights"].data == [0.0, 1.0, 1.0]
        # The server computes a SUM, so advantages arrive pre-divided by the token denominator.
        assert inputs["advantages"].data == pytest.approx([0.0, *[datum.advantage / 2] * 2])


def test_the_curve_attaches_frozen_images_by_content_sha():
    _, engine = replay()
    chunks = {call["datums"][0].loss_fn_inputs["target_tokens"].data[0]: call["datums"][0].model_input.chunks
              for call in engine.submitted}
    # Only the first frozen datum references an image; its payload travels as a decoded chunk.
    images = {token: [chunk for chunk in value if chunk.kind == "image"] for token, value in chunks.items()}
    assert [(chunk.data, chunk.format) for chunk in images[12]] == [(IMAGE_BYTES, "png")]
    assert all(not value for token, value in images.items() if token != 12)


def test_the_curve_refuses_a_frozen_asset_that_disagrees_with_the_configuration():
    frozen = ppo_protocol.Frozen.model_validate(frozen_asset(data_version="other-data-v1"))
    driver = CurveDriver("http://fixture:8000", curve_config(), Path("."), service_client=Engine())
    with pytest.raises(ValueError, match="frozen/config identity mismatch"):
        driver_module.run_curve(driver, frozen, "ef" * 32, PATCH_SHA)


def test_the_curve_refuses_an_optimizer_loop_that_deviates_from_the_frozen_schedule():
    class Deviating(CurveDriver):
        """A loop that merges two frozen minibatches into one larger optimizer step."""

        def optimizer_steps(self, datums):
            for epoch, offset, minibatch, fwdbwd, optim in super().optimizer_steps(datums):
                yield epoch, offset, [*minibatch, *minibatch], fwdbwd, optim

    frozen = ppo_protocol.Frozen.model_validate(frozen_asset())
    driver = Deviating("http://fixture:8000", curve_config(), Path("."), service_client=Engine())
    with pytest.raises(ValueError, match="deviated from frozen schedule"):
        driver_module.run_curve(driver, frozen, "ef" * 32, PATCH_SHA)


def test_the_curve_refuses_a_grad_norm_the_engine_did_not_report_under_the_pinned_key():
    # The SkyRL key is not the verl-tinker key: reading either one blindly would score the wrong metric.
    with pytest.raises(ValueError, match="native pre-clip grad_norm"):
        replay(curve_config(backend="verl-tinker-fsdp"), Engine())
    with pytest.raises(ValueError, match="grad_norm cannot be negative"):
        replay(engine=Engine(grad_norms=[-1.0, *GRAD_NORMS[1:]]))


def test_the_curve_refuses_a_minibatch_loss_the_candidate_cannot_support():
    # A current forward that drops a token cannot be aligned with the frozen inputs.
    with pytest.raises(ValueError, match=r"current\[0\]"):
        replay(engine=Engine(current=lambda inputs: list(inputs["logprobs"].data)[:-1]))


# --- the driver entry point -----------------------------------------------------------------


def test_main_writes_the_gate_signals_the_host_reads(tmp_path, monkeypatch):
    config = admitted_curve_config(tmp_path)
    config_path = tmp_path / "verifier-config.json"
    config_path.write_text(json.dumps(config))
    engine = Engine()
    monkeypatch.setattr(driver_module, "curve_service", lambda endpoint: contextlib.nullcontext(engine))
    monkeypatch.setattr(driver_module, "RLDriver", CurveDriver)
    monkeypatch.setenv("TINKER_API_KEY", "operator-provided-key")
    output = tmp_path / "logs" / "gate"

    driver_module.main(["http://fixture:8000", str(output), str(config_path), "--patch-sha256", PATCH_SHA])

    signals = json.loads((output / "gate-signals.json").read_text())
    assert signals["schema"] == "rl-curve-signals/5"
    assert [step["loss"] for step in signals["steps"]] == pytest.approx(EXPECTED_LOSSES)
    assert signals["frozen_sha256"] == config["gate_policy"]["assets"]["frozen"]["sha256"]
    assert signals["patch_sha256"] == PATCH_SHA
    # The published signals are the validated contract, so the host can re-check them as-is.
    frozen, _ = ppo_protocol.load_curve_assets(config)
    ppo_protocol.validate_signals(signals, frozen, signals["frozen_sha256"])
    # An operator-provided credential is never overwritten by the configuration default.
    assert os.environ["TINKER_API_KEY"] == "operator-provided-key"


def test_main_refuses_a_tampered_asset_before_it_creates_an_output_directory(tmp_path, monkeypatch):
    config = admitted_curve_config(tmp_path)
    frozen_path = Path(config["gate_policy"]["assets"]["frozen"]["path"])
    frozen_path.write_bytes(frozen_path.read_bytes().replace(b"curve-fixture-v1", b"curve-fixture-v2"))
    config_path = tmp_path / "verifier-config.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(driver_module, "curve_service", lambda endpoint: contextlib.nullcontext(Engine()))
    monkeypatch.setattr(driver_module, "RLDriver", CurveDriver)
    output = tmp_path / "logs" / "gate"

    with pytest.raises(ValueError, match="SHA256/bytes mismatch"):
        driver_module.main(["http://fixture:8000", str(output), str(config_path), "--patch-sha256", PATCH_SHA])
    assert not output.exists()
