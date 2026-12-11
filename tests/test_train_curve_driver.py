"""Verify the trusted SFT/OPD curve driver replays the frozen schedule the gate scores.

`verify/training/train_curve_driver.py` is the driver `tasks/train-mimo-7b-sft-fp8` names for its gate
experiment: it rebuilds Tinker datums from an admitted frozen asset, replays the frozen optimizer
schedule against the candidate engine, and writes the `gate-signals.json` that `TrainVerifier` turns
into a PASS, FAIL, or INCONCLUSIVE verdict. `tests/test_train_curve_objectives.py` pins the trusted
recomputation itself; this module drives the replay around it offline, away from a cluster run: the
loss inputs each training kind declares, the minibatch order and learning rates the frozen schedule
demands, the refusals that keep a replay from quietly scoring something other than what was frozen (a
multimodal batch replayed without its pixels, an agent protocol the identity never pinned), and the
asset checks `main` runs before it creates an output directory.

The engine double echoes the frozen anchors of a sampled datum, which makes the measured importance
ratio exactly 1 and the expected loss exactly the masked advantage sum. It also reports a flattering
scalar loss metric alongside the per-token output, which the published curve must ignore.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from verify.resources import payload_module

driver_module = payload_module("train_curve_driver.py")
protocol = payload_module("train_curve_protocol.py")
sft_driver = payload_module("sft_train_driver.py")

PATCH_SHA = "2b" * 32
FROZEN_SHA = "ef" * 32
OPTIMIZER = {"learning_rate": 1e-5, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
             "weight_decay": 0.1, "max_grad_norm": 1.0}
ADAM = {"learning_rate": 1e-5, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8,
        "weight_decay": 0.1, "grad_clip_norm": 1.0}
LR_SCHEDULE = {"style": "cosine", "warmup_init": 0, "warmup_steps": 0, "min_lr": 1e-6, "total_steps": 16}
TEACHER = {"base_model_name": "fixture/Teacher-4B", "model_config_sha256": "c3" * 32}
DATASET = {"name": "fixture/curve-sft", "path": "data/curve-fixture.jsonl",
           "sha256": "d1" * 32, "datum_sha256": "d2" * 32, "renderer": "hf_chat_template",
           "train_on_what": "all_assistant_messages", "reduction": "batch_token_mean",
           "max_length": 1024}
FAMILIES = {name: {"comparison": "strict-relative", "paths": list(paths), "abs_floor": 0.0,
                   "rel_tol": 0.02, "scale_floor": 0.0, "pass_boundary": 1.0, "fail_boundary": 1.0}
            for name, paths in protocol.PRIMARY_PATHS.items()}
# One frozen image, carried by content SHA inside the datum that references it.
IMAGE_BYTES = b"\x89PNG\r\n\x1a\nfixture-image"
IMAGE_B64 = base64.b64encode(IMAGE_BYTES).decode()
IMAGE_SHA = hashlib.sha256(IMAGE_BYTES).hexdigest()
IMAGE_TOKEN = 151655
# A frozen SWE scaffold: the agent protocol the rollouts were produced under.
AGENT_PROTOCOL = b"# frozen SWE agent scaffold\nmax_turns: 40\ntools: [bash, edit]\n"
AGENT_SHA = hashlib.sha256(AGENT_PROTOCOL).hexdigest()
SCHEDULES = {
    # SFT executes one update over the whole batch; the sampled kinds replay two epochs of minibatches.
    "sft": {"batch_count": 2, "datums_per_batch": 2, "minibatch_size": 2, "ppo_epochs": 1},
    "opd": {"batch_count": 2, "datums_per_batch": 2, "minibatch_size": 1, "ppo_epochs": 2},
    "swe": {"batch_count": 2, "rollouts_per_batch": 2, "minibatch_size": 1, "ppo_epochs": 2},
}
# Advantage 0.5 - index, so a replayed sampled curve carries both signs.
ADVANTAGES = [0.5 - index for index in range(4)]
GRAD_NORMS = [0.5 + index for index in range(8)]
SFT_LOSSES = [0.75, 1.75]
MULTIMODAL_LOSSES = [0.375, 0.875]
# Schedule order: batch 0 (epochs 0 and 1 over datums 0 and 1), then batch 1 over datums 2 and 3.
REPLAY_ORDER = [0, 1, 0, 1, 2, 3, 2, 3]
SAMPLED_LOSSES = [-2 * ADVANTAGES[index] for index in REPLAY_ORDER]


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
    ImageChunk=lambda data, format, expected_tokens: SimpleNamespace(
        kind="image", data=data, format=format, expected_tokens=expected_tokens),
    AdamParams=lambda **fields: SimpleNamespace(**fields),
))


def tensor_payload(values) -> dict:
    """Raw TensorData JSON, the shape the engine returns over the validated HTTP boundary."""
    return {"data": list(values), "dtype": "float32", "shape": [len(list(values))]}


def engine_current(inputs) -> list[float]:
    """Current per-token logprobs the engine double reports for one submitted datum.

    A sampled datum carries frozen anchors, which the double echoes so the measured ratio is exactly
    1; an SFT datum carries none, so the double reports one value per datum derived from its last
    target token, which keeps the published curve from going flat.
    """
    targets = inputs["target_tokens"].data
    if "logprobs" in inputs:
        return list(inputs["logprobs"].data)
    return [-0.125 * (targets[-1] - 12)] * len(targets)


class Future:
    """Tinker future double recording when the driver awaited it."""

    def __init__(self, payload, events, label):
        self.payload, self.events, self.label = payload, events, label

    def result(self):
        self.events.append(self.label)
        return self.payload


class Engine:
    """Training-client double returning raw JSON responses and recording what it was asked to run."""

    def __init__(self, *, current=None, grad_norms=None, grad_key="skyrl.ai/grad_norm", futures=False):
        self.current = engine_current if current is None else current
        self.grad_norms = list(GRAD_NORMS if grad_norms is None else grad_norms)
        self.grad_key, self.futures = grad_key, futures
        self.submitted, self.optim_calls, self.events = [], [], []

    def _wrap(self, payload, label):
        return Future(payload, self.events, label) if self.futures else payload

    def forward_backward(self, datums, loss_fn):
        self.submitted.append({"loss_fn": loss_fn, "datums": list(datums)})
        self.events.append("forward_backward")
        # A candidate-reported scalar loss rides along with the response and must never be scored.
        return self._wrap({"metrics": {"loss": 999.0}, "loss_fn_outputs": [
            {"logprobs": tensor_payload(self.current(item.loss_fn_inputs))} for item in datums]},
            "await-forward_backward")

    def optim_step(self, adam):
        self.optim_calls.append(adam)
        self.events.append("optim_step")
        return self._wrap({"metrics": {self.grad_key: self.grad_norms[len(self.optim_calls) - 1],
                                       "skyrl.ai/learning_rate": 1e-5}}, "await-optim_step")


class Service:
    """ServiceClient double recording the training client the driver asked the engine for."""

    def __init__(self, engine):
        self.engine, self.requests = engine, []

    def create_lora_training_client(self, *, base_model, rank):
        self.requests.append({"base_model": base_model, "rank": rank})
        return self.engine


# --- frozen asset and configuration fixtures ------------------------------------------------


def frozen_datum(kind: str, index: int, *, images: bool = False) -> dict:
    """One frozen datum: next-token shifted token inputs with zero-weight prompt positions."""
    if images:
        model_input = [7 + index, IMAGE_TOKEN, IMAGE_TOKEN, 12 + index]
        weights = [0.0, 0.0, 0.0, 1.0]
    else:
        model_input = [10 + index, 11 + index, 12 + index]
        weights = [0.0, 1.0, 1.0]
    datum = {
        "id": f"batch-{index // 2}/datum-{index % 2}", "model_input": model_input,
        "target_tokens": [*model_input[1:], 13 + index], "weights": weights,
    }
    if kind in {"opd", "swe"}:
        datum["logprobs"] = [-0.25 - index / 8 if weight else 0.0 for weight in weights]
        datum["advantages"] = [ADVANTAGES[index] if weight else 0.0 for weight in weights]
    if images:
        datum["images"] = [{"offset": 1, "expected_tokens": 2, "token_id": IMAGE_TOKEN,
                            "data": IMAGE_B64, "format": "png", "sha256": IMAGE_SHA}]
    return datum


def frozen_for(config: dict, *, images: bool = False, **identity_overrides) -> dict:
    """Build the frozen asset a configuration admits, so the two agree unless a test says otherwise."""
    schedule = config["gate_policy"]["schedule"]
    per_batch = schedule.get("datums_per_batch") or schedule["rollouts_per_batch"]
    return {
        "schema": "train-curve-frozen/1",
        "identity": {**config["gate_policy"]["identity"], **identity_overrides},
        "schedule": dict(schedule),
        "batches": [[frozen_datum(config["training_kind"], batch * per_batch + offset, images=images)
                     for offset in range(per_batch)] for batch in range(schedule["batch_count"])],
    }


def curve_config(kind: str = "sft", *, backend: str = "skyrl-megatron",
                 renderer: str = "hf_chat_template", agent_config: str | None = None,
                 **identity_overrides) -> dict:
    """A gate configuration the train-curve/1 contract accepts for one training kind."""
    schedule = dict(SCHEDULES[kind])
    per_batch = schedule.get("datums_per_batch") or schedule["rollouts_per_batch"]
    identity = {
        "protocol": "train-curve/1", "training_kind": kind,
        "data_version": f"curve-fixture-{kind}-v1", "workload_sha256": "00" * 32,
        "base_model_name": "fixture/Model-4B", "model_config_sha256": "c0" * 32,
        "initial_state_sha256": "c1" * 32, "optimizer": dict(OPTIMIZER),
        "loss_fn": protocol.KIND_LOSS[kind][0], "loss_reduction": "sum", "training_seed": 11,
        "precision": "bf16", "forward_mode": "train", "backend": backend,
        "attention_mode": "pinned-fixture-bf16-no-packing", "auxiliary_losses": "disabled",
        "source_sha256": "c2" * 32,
    }
    workload = {"loss_fn": identity["loss_fn"], "lora_rank": 0, "precision": "bf16",
                "adam": dict(ADAM), "lr_schedule": dict(LR_SCHEDULE),
                "warmup_steps": 0, "timed_steps": 0}
    if kind == "sft":
        workload["batch_size"] = per_batch
    else:
        identity["sampling_seed"] = 7
        workload.update({"algorithm": "grpo", "sampling_seed": 7, "groups_per_batch": 1,
                         "group_size": per_batch, "minibatch_size": schedule["minibatch_size"],
                         "ppo_epochs": schedule["ppo_epochs"]})
    if kind == "opd":
        identity.update({"teacher_base_model_name": TEACHER["base_model_name"],
                         "teacher_config_sha256": TEACHER["model_config_sha256"]})
    if kind == "swe":
        identity["agent_config_sha256"] = AGENT_SHA
        workload["agent_config"] = agent_config
    identity.update(identity_overrides)
    config = {
        "training_kind": kind, "base_model_name": identity["base_model_name"],
        "model_config_sha256": identity["model_config_sha256"],
        "model_path": "models/fixture-model", "serve_node_count": 1, "serve_gpus_per_node": 8,
        "dataset": {**DATASET, "renderer": renderer},
        "launch_env": {"HARBOR_EVALUATION_PROFILE": "gate", "HARBOR_MODEL_PATH": "models/fixture-model"},
        "workload": workload,
        "gate": {"replay_steps": schedule["batch_count"], "replay_batch_size": per_batch,
                 "frozen_trajectories": ""},
        "gate_policy": {
            "version": "train-curve/1", "identity": identity, "schedule": schedule,
            "required_families": list(protocol.PRIMARY_PATHS),
            "semantic_families": {name: dict(rule) for name, rule in FAMILIES.items()},
            "quarantined": [],
        },
    }
    if kind == "opd":
        config["teacher"] = dict(TEACHER)
    identity["workload_sha256"] = protocol.workload_fingerprint(config)
    return config


def write_asset(path: Path, payload: dict) -> dict:
    """Persist one curve asset and describe it the way the gate policy pins it."""
    content = json.dumps(payload).encode()
    path.write_bytes(content)
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}


def admitted_sft_config(tmp_path: Path) -> tuple[dict, object]:
    """Write an admitted frozen/reference/calibration asset set and bind it into a configuration."""
    config = curve_config("sft")
    payload = frozen_for(config)
    frozen_descriptor = write_asset(tmp_path / "frozen.json", payload)
    frozen = protocol.Frozen.model_validate(payload)
    steps = protocol.step_inputs(frozen)
    reference = {
        "schema": "train-curve-reference/1", "admission": "unadmitted",
        "signals": {
            "schema": "train-curve-signals/1", "identity_sha256": frozen.identity_sha256,
            "frozen_sha256": frozen_descriptor["sha256"], "patch_sha256": "ab" * 32,
            "candidate_config_sha256": "ac" * 32, "loss_source": protocol.CE_LOSS_SOURCE,
            "grad_norm_source": protocol.grad_norm_contract("skyrl-megatron")[1], "completed": True,
            "steps": [{**step.model_dump(), "loss": loss, "global_grad_norm": norm, "completed": True}
                      for step, loss, norm in zip(steps, SFT_LOSSES, GRAD_NORMS, strict=False)],
        },
    }
    reference_descriptor = write_asset(tmp_path / "reference.json", reference)
    policy = config["gate_policy"]
    config["gate"]["frozen_trajectories"] = frozen_descriptor["path"]
    policy["reference"] = reference_descriptor["path"]
    policy["admission"] = {"status": "admitted", "calibration_id": "curve-fixture-sft-01"}
    policy["assets"] = {"frozen": frozen_descriptor, "reference": reference_descriptor}
    calibration = {
        "schema": "train-curve-calibration/1", "status": "admitted",
        "calibration_id": policy["admission"]["calibration_id"],
        "identity_sha256": frozen.identity_sha256, "frozen_sha256": frozen_descriptor["sha256"],
        "reference_sha256": reference_descriptor["sha256"],
        "policy_sha256": protocol.policy_fingerprint(policy),
        "baseline_runs": ["b1" * 32, "b2" * 32], "known_good_runs": ["b3" * 32],
        "no_update_runs": ["b4" * 32], "wrong_lr_runs": ["b5" * 32],
    }
    policy["assets"]["calibration"] = write_asset(tmp_path / "calibration.json", calibration)
    return config, frozen


def replay(config: dict, asset: dict | None = None, *, engine: Engine | None = None,
           learning_rate: float | None = None) -> tuple[dict, Engine]:
    """Run one full curve replay against the engine double and return the published signals."""
    engine = Engine() if engine is None else engine
    frozen = protocol.Frozen.model_validate(frozen_for(config) if asset is None else asset)
    signals = driver_module.run_curve(engine, SDK, config, frozen, FROZEN_SHA, PATCH_SHA, learning_rate)
    return signals, engine


# --- building one datum from a frozen record ------------------------------------------------


def test_build_datum_carries_only_the_loss_inputs_the_training_kind_declares():
    item = protocol.Frozen.model_validate(frozen_for(curve_config("sft"))).batches[0][0]
    datum = driver_module.build_datum(SDK, item)
    # A text SFT datum is a single token chunk; cross_entropy reads targets and weights only.
    assert [(chunk.kind, chunk.tokens) for chunk in datum.model_input.chunks] == [
        ("text", item.model_input)]
    assert set(datum.loss_fn_inputs) == {"target_tokens", "weights"}
    targets = datum.loss_fn_inputs["target_tokens"]
    assert (targets.data, targets.dtype, targets.shape) == (item.target_tokens, "int64", [3])
    weights = datum.loss_fn_inputs["weights"]
    assert (weights.data, weights.dtype, weights.shape) == (item.weights, "float32", [3])
    # A sampled datum adds exactly the two anchors the importance-sampling objective reads back.
    sampled = protocol.Frozen.model_validate(frozen_for(curve_config("opd"))).batches[0][0]
    inputs = driver_module.build_datum(SDK, sampled).loss_fn_inputs
    assert set(inputs) == {"target_tokens", "weights", "logprobs", "advantages"}
    assert (inputs["logprobs"].data, inputs["logprobs"].dtype) == (sampled.logprobs, "float32")
    assert (inputs["advantages"].data, inputs["advantages"].dtype) == (sampled.advantages, "float32")


def test_build_datum_attaches_frozen_images_in_place_by_content_sha():
    item = protocol.Frozen.model_validate(
        frozen_for(curve_config("sft", renderer="hf_processor"), images=True)).batches[0][0]
    chunks = driver_module.build_datum(SDK, item).model_input.chunks
    # The image replaces its expanded placeholder tokens in place rather than being appended.
    assert [chunk.kind for chunk in chunks] == ["text", "image", "text"]
    assert (chunks[0].tokens, chunks[2].tokens) == ([item.model_input[0]], [item.model_input[3]])
    assert (chunks[1].data, chunks[1].format, chunks[1].expected_tokens) == (IMAGE_BYTES, "png", 2)
    # The pixels travel as the bytes the frozen content SHA covers, never as a candidate-side path.
    assert hashlib.sha256(chunks[1].data).hexdigest() == item.images[0].sha256


# --- submitting the frozen optimizer schedule -----------------------------------------------


def test_optimizer_steps_submits_every_minibatch_in_schedule_order():
    config = curve_config("opd")
    schedule = protocol.Schedule.model_validate(config["gate_policy"]["schedule"])
    datums = [driver_module.build_datum(SDK, item)
              for item in protocol.Frozen.model_validate(frozen_for(config)).batches[0]]
    engine = Engine(futures=True)
    produced = list(driver_module.optimizer_steps(engine, SDK, config["workload"], schedule, datums,
                                                  step_offset=4))
    # Two epochs over two single-datum minibatches, in epoch-then-offset order, no datum skipped.
    assert [(epoch, offset, len(minibatch)) for epoch, offset, minibatch, _, _ in produced] == [
        (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1)]
    assert [minibatch[0] for _, _, minibatch, _, _ in produced] == [datums[index] for index in (0, 1, 0, 1)]
    assert [call["loss_fn"] for call in engine.submitted] == ["importance_sampling"] * 4
    # Both futures of one update are submitted before either is awaited, and what the loop yields is
    # the resolved response the trusted recomputation can read.
    assert engine.events[:4] == ["forward_backward", "optim_step",
                                 "await-forward_backward", "await-optim_step"]
    assert all(isinstance(fwdbwd, dict) and isinstance(optim, dict)
               for _, _, _, fwdbwd, optim in produced)
    # The requested rate continues the frozen schedule from the step the caller already replayed.
    assert [call.learning_rate for call in engine.optim_calls] == [
        sft_driver.scheduled_adam_params(config["workload"], step)["learning_rate"]
        for step in (4, 5, 6, 7)]


# --- replaying the frozen curve -------------------------------------------------------------


def test_the_curve_publishes_one_validated_step_per_frozen_sft_batch():
    config = curve_config("sft")
    signals, engine = replay(config)
    assert signals["schema"] == "train-curve-signals/1"
    assert signals["loss_source"] == protocol.CE_LOSS_SOURCE
    assert signals["grad_norm_source"] == protocol.grad_norm_contract("skyrl-megatron")[1]
    assert signals["identity_sha256"] == protocol.Frozen.model_validate(frozen_for(config)).identity_sha256
    assert (signals["frozen_sha256"], signals["patch_sha256"]) == (FROZEN_SHA, PATCH_SHA)
    assert signals["candidate_config_sha256"] == protocol.candidate_config_fingerprint(config)
    assert signals["completed"] is True
    # SFT runs one update per frozen batch, over the whole batch, with the pinned objective.
    assert [(step["step"], step["batch"], step["epoch"], step["offset"]) for step in signals["steps"]] == [
        (0, 0, 0, 0), (1, 1, 0, 0)]
    assert all(step["completed"] is True and step["datum_count"] == 2 for step in signals["steps"])
    assert [step["effective_token_count"] for step in signals["steps"]] == [4, 4]
    assert [call["loss_fn"] for call in engine.submitted] == ["cross_entropy"] * 2
    assert [len(call["datums"]) for call in engine.submitted] == [2, 2]
    # The published loss is the trusted recomputation, not the scalar metric the engine reported.
    assert [step["loss"] for step in signals["steps"]] == pytest.approx(SFT_LOSSES)
    assert [step["global_grad_norm"] for step in signals["steps"]] == GRAD_NORMS[:2]


def test_the_curve_anchors_a_sampled_replay_on_the_frozen_logprobs_and_advantages():
    config = curve_config("opd")
    signals, engine = replay(config)
    frozen = protocol.Frozen.model_validate(frozen_for(config))
    assert signals["loss_source"] == protocol.IS_LOSS_SOURCE
    assert [(step["batch"], step["epoch"], step["offset"]) for step in signals["steps"]] == [
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
    # Echoing the frozen anchors makes every ratio 1, so each loss is the masked advantage sum; a
    # replay that submitted anything but the frozen vectors would publish a different curve.
    assert [step["loss"] for step in signals["steps"]] == pytest.approx(SAMPLED_LOSSES)
    assert [call["loss_fn"] for call in engine.submitted] == ["importance_sampling"] * 8
    for call, index in zip(engine.submitted, REPLAY_ORDER, strict=True):
        item = frozen.batches[index // 2][index % 2]
        inputs = call["datums"][0].loss_fn_inputs
        assert inputs["logprobs"].data == item.logprobs
        assert inputs["advantages"].data == item.advantages
        assert inputs["weights"].data == item.weights


def test_the_curve_passes_a_calibration_control_rate_to_every_update():
    config = curve_config("sft")
    # The recorder drives the no-update control through this override; the step contract is unchanged.
    control = Engine()
    signals, _ = replay(config, engine=control, learning_rate=0.0)
    assert [call.learning_rate for call in control.optim_calls] == [0.0, 0.0]
    assert [step["step"] for step in signals["steps"]] == [0, 1]
    # Evaluation passes no override and replays the frozen schedule's own rates.
    evaluation = Engine()
    replay(config, engine=evaluation)
    assert [call.learning_rate for call in evaluation.optim_calls] == [
        sft_driver.scheduled_adam_params(config["workload"], step)["learning_rate"] for step in (0, 1)]
    assert all(rate > 0 for rate in [call.learning_rate for call in evaluation.optim_calls])


def test_the_curve_refuses_a_multimodal_batch_that_lost_its_frozen_pixels():
    config = curve_config("sft", renderer="hf_processor")
    signals, engine = replay(config, frozen_for(config, images=True))
    assert [step["loss"] for step in signals["steps"]] == pytest.approx(MULTIMODAL_LOSSES)
    assert all(any(chunk.kind == "image" for chunk in datum.model_input.chunks)
               for call in engine.submitted for datum in call["datums"])
    # Images are optional in the asset schema, so a frozen datum can lose them and still parse; only
    # the driver stands between that asset and a text-only replay of bare placeholder tokens.
    stripped = frozen_for(config, images=True)
    del stripped["batches"][0][1]["images"]
    assert protocol.Frozen.model_validate(stripped).batches[0][1].images == []
    with pytest.raises(ValueError, match="cannot fall back to text replay"):
        replay(config, stripped)


def test_the_curve_refuses_an_agent_protocol_the_identity_did_not_pin(tmp_path):
    path = tmp_path / "swe-agent.yaml"
    path.write_bytes(AGENT_PROTOCOL)
    config = curve_config("swe", agent_config=str(path))
    signals, _ = replay(config)
    assert signals["loss_source"] == protocol.IS_LOSS_SOURCE
    assert [step["loss"] for step in signals["steps"]] == pytest.approx(SAMPLED_LOSSES)
    # One edited scaffold line changes what the frozen rollouts mean, so the replay must stop.
    path.write_bytes(AGENT_PROTOCOL.replace(b"max_turns: 40", b"max_turns: 80"))
    with pytest.raises(ValueError, match="SWE agent protocol SHA mismatch"):
        replay(config)


def test_the_curve_resolves_a_relative_agent_config_against_the_payload_bundle(tmp_path, monkeypatch):
    bundle = tmp_path / "payload"
    (bundle / "agents").mkdir(parents=True)
    (bundle / "agents" / "swe.yaml").write_bytes(AGENT_PROTOCOL)
    monkeypatch.setattr(driver_module, "__file__", str(bundle / "train_curve_driver.py"))
    monkeypatch.chdir(tmp_path)
    config = curve_config("swe", agent_config="agents/swe.yaml")
    assert len(replay(config)[0]["steps"]) == 8
    # A relative path names the hash-checked payload bundle, not whatever the pod happens to sit in.
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "swe.yaml").write_bytes(AGENT_PROTOCOL.replace(b"40", b"80"))
    assert len(replay(config)[0]["steps"]) == 8


def test_the_curve_refuses_a_frozen_asset_that_disagrees_with_the_configuration():
    config = curve_config("sft")
    with pytest.raises(ValueError, match="frozen/config identity mismatch"):
        replay(config, frozen_for(config, data_version="curve-fixture-sft-v2"))
    # A shorter schedule than the configuration admitted would publish a truncated curve.
    asset = frozen_for(config)
    asset["schedule"] = {**asset["schedule"], "batch_count": 1}
    asset["batches"] = asset["batches"][:1]
    with pytest.raises(ValueError, match="frozen/config identity mismatch"):
        replay(config, asset)


def test_the_curve_refuses_an_optimizer_loop_that_deviates_from_the_frozen_schedule(monkeypatch):
    submit = driver_module.optimizer_steps

    def merged(*args, **kwargs):
        """A loop that submits each frozen minibatch twice over in one optimizer step."""
        for epoch, offset, minibatch, fwdbwd, optim in submit(*args, **kwargs):
            yield epoch, offset, [*minibatch, *minibatch], fwdbwd, optim

    monkeypatch.setattr(driver_module, "optimizer_steps", merged)
    with pytest.raises(ValueError, match="deviated from frozen schedule"):
        replay(curve_config("sft"))


def test_the_curve_refuses_a_grad_norm_the_engine_did_not_report_under_the_pinned_key():
    config = curve_config("sft", backend="verl-tinker-fsdp")
    signals, _ = replay(config, engine=Engine(grad_key="grad_norm:mean"))
    assert signals["grad_norm_source"] == protocol.grad_norm_contract("verl-tinker-fsdp")[1]
    # The SkyRL key is not the verl-tinker key: reading either one blindly would score another metric.
    with pytest.raises(ValueError, match="native pre-clip grad_norm"):
        replay(config)
    with pytest.raises(ValueError, match="grad_norm cannot be negative"):
        replay(curve_config("sft"), engine=Engine(grad_norms=[-1.0, *GRAD_NORMS[1:]]))


def test_the_curve_refuses_a_minibatch_loss_the_candidate_cannot_support():
    config = curve_config("sft")
    # A current forward that drops a token cannot be aligned with the frozen inputs.
    with pytest.raises(ValueError, match=r"current\[0\]"):
        replay(config, engine=Engine(current=lambda inputs: engine_current(inputs)[:-1]))
    # An engine reporting no forward output at all would otherwise publish a flat zero curve.
    with pytest.raises(ValueError, match="all supervised token logprobs are zero"):
        replay(config, engine=Engine(current=lambda inputs: [0.0] * len(inputs["target_tokens"].data)))


# --- the driver entry point -----------------------------------------------------------------


def test_main_writes_the_gate_signals_the_host_reads(tmp_path, monkeypatch):
    config, frozen = admitted_sft_config(tmp_path)
    config_path = tmp_path / "verifier-config.json"
    config_path.write_text(json.dumps(config))
    service = Service(Engine())
    monkeypatch.setitem(sys.modules, "tinker", SDK)
    monkeypatch.setattr(driver_module, "curve_service", lambda endpoint: contextlib.nullcontext(service))
    monkeypatch.setenv("TINKER_API_KEY", "operator-provided-key")
    output = tmp_path / "logs" / "gate"

    driver_module.main(["http://fixture:8000", str(output), str(config_path), "--patch-sha256", PATCH_SHA])

    signals = json.loads((output / "gate-signals.json").read_text())
    assert signals["schema"] == "train-curve-signals/1"
    assert [step["loss"] for step in signals["steps"]] == pytest.approx(SFT_LOSSES)
    assert signals["frozen_sha256"] == config["gate_policy"]["assets"]["frozen"]["sha256"]
    assert signals["patch_sha256"] == PATCH_SHA
    # The published signals are the validated contract, so the host can re-check them as they stand.
    protocol.validate_signals(signals, frozen, signals["frozen_sha256"])
    # The gate trains every parameter: rank 0 is a full-parameter client, not a LoRA adapter.
    assert service.requests == [{"base_model": config["base_model_name"], "rank": 0}]
    # An operator-provided credential is never overwritten by the configuration default.
    assert os.environ["TINKER_API_KEY"] == "operator-provided-key"


def test_main_falls_back_to_the_configured_api_key_when_the_operator_set_none(tmp_path, monkeypatch):
    config, _ = admitted_sft_config(tmp_path)
    config_path = tmp_path / "verifier-config.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setitem(sys.modules, "tinker", SDK)
    monkeypatch.setattr(driver_module, "curve_service",
                        lambda endpoint: contextlib.nullcontext(Service(Engine())))
    monkeypatch.delenv("TINKER_API_KEY", raising=False)

    driver_module.main(["http://fixture:8000", str(tmp_path / "gate"), str(config_path),
                        "--patch-sha256", PATCH_SHA])

    assert os.environ["TINKER_API_KEY"] == "tml-harbor-dummy"
    assert json.loads((tmp_path / "gate" / "gate-signals.json").read_text())["completed"] is True


def test_main_refuses_a_tampered_asset_before_it_creates_an_output_directory(tmp_path, monkeypatch):
    config, _ = admitted_sft_config(tmp_path)
    frozen_path = Path(config["gate_policy"]["assets"]["frozen"]["path"])
    frozen_path.write_bytes(frozen_path.read_bytes().replace(b"curve-fixture-sft-v1",
                                                             b"curve-fixture-sft-v2"))
    config_path = tmp_path / "verifier-config.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setitem(sys.modules, "tinker", SDK)
    monkeypatch.setattr(driver_module, "curve_service",
                        lambda endpoint: contextlib.nullcontext(Service(Engine())))
    output = tmp_path / "logs" / "gate"

    with pytest.raises(ValueError, match="SHA256/bytes mismatch"):
        driver_module.main(["http://fixture:8000", str(output), str(config_path),
                            "--patch-sha256", PATCH_SHA])
    assert not output.exists()
