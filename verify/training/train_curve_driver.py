"""Trusted train-curve/1 gate driver for fixed-input continuous SFT/OPD optimizer curves without sampling or checkpoints.

Args: endpoint, output_dir, config_path, and --patch-sha256 (OCI layer SHA256).
Example: python train_curve_driver.py http://server:8000 /logs/gate config.json --patch-sha256 <sha>
Reads admitted assets only; record fresh assets via scripts/calibration/train_record_curve.py.

Kind-agnostic: frozen datums carry token-level Tinker inputs (model_input/target_tokens/weights,
plus logprobs/advantages for OPD) so the driver needs no renderer/tokenizer/teacher; loss is
recomputed in float64 on trusted CPU and grad_norm is read from the raw optim_step response.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_curve_protocol import POLICY_BLOCK, grad_norm_contract
from rl_curve_transport import curve_service, field, native_grad_norm, vector
from sft_train_driver import resolve_future, write_json
from train_curve_protocol import (
    KIND_LOSS,
    Frozen,
    FrozenDatum,
    Schedule,
    candidate_config_fingerprint,
    load_curve_assets,
    read_json,
    step_inputs,
    validate_config,
    validate_signals,
)


def _float32(value: float) -> float:
    """Recover float32 loss_fn_inputs values before recomputing the objective in float64 on trusted CPU."""
    return struct.unpack("f", struct.pack("f", value))[0]


def build_datum(tinker: Any, item: FrozenDatum) -> Any:
    """Convert a frozen datum into a Tinker Datum with loss_fn_inputs keys matching training_kind."""
    def tensor(values: Sequence[float | int], dtype: str) -> Any:
        return tinker.types.TensorData(data=list(values), dtype=dtype, shape=[len(values)])

    inputs = {
        "target_tokens": tensor(item.target_tokens, "int64"),
        "weights": tensor(item.weights, "float32"),
    }
    if item.logprobs:
        inputs["logprobs"] = tensor(item.logprobs, "float32")
        inputs["advantages"] = tensor(item.advantages, "float32")
    from sft_multimodal import model_input_from_payload

    return tinker.types.Datum(
        model_input=model_input_from_payload(tinker, item.model_input, [image.model_dump() for image in item.images]),
        loss_fn_inputs=inputs,
    )


def trusted_ce_loss(datums: Sequence[Any], response: Any) -> float:
    """Recompute the Tinker cross_entropy objective -sum(w * logp) in float64.

    Uses current forward_backward.loss_fn_outputs[i].logprobs with exact per-datum target length
    alignment (no tail guessing or zero padding) and rejects all-zero logprobs on
    supervised tokens.
    """
    outputs = field(response, "loss_fn_outputs")
    if not isinstance(outputs, (list, tuple)) or len(outputs) != len(datums) or not datums:
        raise ValueError("current-forward per-datum output count or alignment missing")
    terms = []
    effective = []
    for index, (datum, output) in enumerate(zip(datums, outputs, strict=True)):
        inputs = field(datum, "loss_fn_inputs")
        length = len(field(inputs["target_tokens"], "data"))
        current = vector(field(output, "logprobs"), length, f"current[{index}]")
        mask = vector(inputs["weights"], length, f"mask[{index}]")
        for logp, weight in zip(current, mask, strict=True):
            term = -_float32(logp) * _float32(weight)
            if not math.isfinite(term):
                raise ValueError("non-finite value in cross_entropy objective")
            terms.append(term)
            if weight != 0:
                effective.append(logp)
    if effective and all(value == 0.0 for value in effective):
        raise ValueError("all supervised token logprobs are zero; missing real forward output")
    loss = math.fsum(terms)
    if not math.isfinite(loss):
        raise ValueError("non-finite cross_entropy weighted sum")
    return loss


def trusted_is_loss(datums: Sequence[Any], response: Any) -> float:
    """Recompute OPD importance-sampling masked SUM from current forward per-token logprobs.

    Self-contained math helper so SFT does not import the full RL sampler.
    """
    outputs = field(response, "loss_fn_outputs")
    if not isinstance(outputs, (list, tuple)) or len(outputs) != len(datums) or not datums:
        raise ValueError("current-forward per-datum output count or alignment missing")
    terms = []
    for index, (datum, output) in enumerate(zip(datums, outputs, strict=True)):
        inputs = field(datum, "loss_fn_inputs")
        length = len(field(inputs["target_tokens"], "data"))
        current = vector(field(output, "logprobs"), length, f"current[{index}]")
        old = vector(inputs["logprobs"], length, f"sampling[{index}]")
        advantages = vector(inputs["advantages"], length, f"advantages[{index}]")
        mask = vector(inputs["weights"], length, f"mask[{index}]")
        for logp, old_logp, advantage, weight in zip(current, old, advantages, mask, strict=True):
            try:
                term = -(math.exp(_float32(logp) - _float32(old_logp)) * _float32(advantage)) * _float32(weight)
            except OverflowError as error:
                # math.exp raises on overflow instead of returning inf, so the guard below cannot see it.
                raise ValueError("non-finite value in IS objective") from error
            if not math.isfinite(term):
                raise ValueError("non-finite value in IS objective")
            terms.append(term)
    try:
        # Terms that are each finite can still overflow the sum, and fsum raises instead of returning inf.
        return math.fsum(terms)
    except OverflowError as error:
        raise ValueError("non-finite IS masked sum") from error


TRUSTED_LOSS = {"cross_entropy": trusted_ce_loss, "importance_sampling": trusted_is_loss}


def optimizer_steps(training_client: Any, tinker: Any, workload: Mapping[str, Any], schedule: Schedule,
                    datums: Sequence[Any], learning_rate: float | None = None, *, step_offset: int = 0):
    """Submit forward_backward and optim_step per minibatch in exact schedule order and yield raw outputs.

    Slicing follows the validated curve schedule.
    learning_rate overrides are used only for calibration negative controls; evaluation keeps None.
    """
    from sft_train_driver import scheduled_adam_params

    update = step_offset
    for epoch in range(schedule.ppo_epochs):
        for start in range(0, len(datums), schedule.minibatch_size):
            minibatch = list(datums[start : start + schedule.minibatch_size])
            fwdbwd = training_client.forward_backward(minibatch, str(workload["loss_fn"]))
            adam = tinker.types.AdamParams(**scheduled_adam_params(workload, update, learning_rate))
            optim = training_client.optim_step(adam)
            update += 1
            yield epoch, start, minibatch, resolve_future(fwdbwd), resolve_future(optim)


def run_curve(training_client: Any, tinker: Any, config: Mapping[str, Any], frozen: Frozen,
              frozen_sha256: str, patch_sha256: str, learning_rate: float | None = None) -> dict[str, Any]:
    """Replay the frozen schedule and record per-step native grad norm and trusted CPU loss."""
    identity, schedule = validate_config(config, admitted=False)
    if identity.training_kind == "swe":
        agent_path = Path(config["workload"]["agent_config"])
        if not agent_path.is_absolute():
            agent_path = Path(__file__).parent / agent_path
        if hashlib.sha256(agent_path.read_bytes()).hexdigest() != identity.agent_config_sha256:
            raise ValueError("SWE agent protocol SHA mismatch")
    if frozen.identity != identity or frozen.schedule != schedule:
        raise ValueError("curve driver frozen/config identity mismatch")
    expected = step_inputs(frozen)
    grad_key, grad_source = grad_norm_contract(identity.backend)
    trusted_loss = TRUSTED_LOSS[identity.loss_fn]
    steps = []
    for batch in frozen.batches:
        if config["dataset"].get("renderer") == "hf_processor" and any(not item.images for item in batch):
            raise ValueError("multimodal SFT frozen asset missing images; cannot fall back to text replay")
        datums = [build_datum(tinker, item) for item in batch]
        for epoch, offset, minibatch, fwdbwd, optim in optimizer_steps(training_client, tinker, config["workload"], schedule, datums, learning_rate, step_offset=len(steps)):
            contract = expected[len(steps)]
            if epoch != contract.epoch or offset != contract.offset or len(minibatch) != contract.datum_count:
                raise ValueError("optimizer loop deviated from frozen schedule")
            norm = native_grad_norm(optim, grad_key)
            loss = trusted_loss(minibatch, fwdbwd)
            steps.append({**contract.model_dump(), "loss": loss, "global_grad_norm": norm, "completed": True})
    signals = {
        "schema": "train-curve-signals/1", "identity_sha256": frozen.identity_sha256,
        "frozen_sha256": frozen_sha256, "patch_sha256": patch_sha256,
        "candidate_config_sha256": candidate_config_fingerprint(config),
        "loss_source": KIND_LOSS[identity.training_kind][1], "grad_norm_source": grad_source,
        "steps": steps, "completed": True,
    }
    return validate_signals(signals, frozen, frozen_sha256).model_dump()


def training_client_for(service: Any, config: Mapping[str, Any]) -> Any:
    """Create a full-parameter (rank=0) training client."""
    return service.create_lora_training_client(
        base_model=str(config["base_model_name"]), rank=int(config["workload"]["lora_rank"])
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Verify all admission and asset checks before creating the training client."""
    parser = argparse.ArgumentParser(description="train-curve/1 correctness gate, no checkpoint IO")
    parser.add_argument("endpoint")
    parser.add_argument("output_dir")
    parser.add_argument("config_path")
    parser.add_argument("--patch-sha256", required=True)
    args = parser.parse_args(argv)
    config = read_json(Path(args.config_path))
    frozen, _ = load_curve_assets(config)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TINKER_API_KEY", str(config.get("api_key", "tml-harbor-dummy")))
    import tinker

    with curve_service(args.endpoint) as service:
        client = training_client_for(service, config)
        signals = run_curve(client, tinker, config, frozen, config[POLICY_BLOCK]["assets"]["frozen"]["sha256"], args.patch_sha256)
        write_json(output, "gate-signals.json", signals)


if __name__ == "__main__":
    main()
