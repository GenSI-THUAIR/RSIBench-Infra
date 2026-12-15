"""Trusted curve/4 gate driver: fixed-input continuous optimizer curve without checkpoint save/load.

Args: endpoint, output_dir, config_path, and --patch-sha256 binding the tested submission.
Example: python rl_curve_driver.py http://server:8000 /logs/gate config.json --patch-sha256 <sha>
Reads admitted assets only without implicit recording or fallback sampling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rl_curve_protocol import (
    LOSS_SOURCE,
    POLICY_FIELDS,
    Frozen,
    candidate_config_fingerprint,
    gate_block,
    grad_norm_contract,
    load_curve_assets,
    read_json,
    step_inputs,
    validate_config,
    validate_signals,
)
from rl_curve_transport import curve_service, field, native_grad_norm, vector
from rl_train_driver import RLDriver, write_json_artifact
import rl_curve_protocol
import rl_ppo_curve_protocol
import rl_ppo_kl_curve_protocol
from rl_objective import ppo_token_loss
from rl_performance_contract import require_frozen_coverage


def protocol_for(config):
    """Select the curve protocol the contract pins, naming the block it is pinned in.

    This is the first read of the per-branch file on the pod, so a contract that never declares a
    gate policy is refused here with the block named rather than as a bare key error in a log tail.
    """
    version = gate_block(config, "gate_policy", POLICY_FIELDS)["version"]
    if version == rl_curve_protocol.PROTOCOL:
        return rl_curve_protocol
    if version == rl_ppo_curve_protocol.PROTOCOL:
        return rl_ppo_curve_protocol
    if version == rl_ppo_kl_curve_protocol.PROTOCOL:
        return rl_ppo_kl_curve_protocol
    raise ValueError(f"unknown RL curve protocol: {version}")


def _float32(value: float) -> float:
    """Recover float32 loss_fn_inputs values before recomputing the objective in float64 on trusted CPU.

    A value beyond the float32 range saturates to an infinity here, which every objective below
    rejects rather than scoring, so a tensor declaring float32 cannot smuggle a float64 magnitude.
    """
    return struct.unpack("f", struct.pack("f", value))[0]


def trusted_is_loss(datums: Sequence[Any], response: Any) -> float:
    """Recompute masked SUM matching pinned Megatron ppo_utils.importance_sampling_loss.

    Uses current forward_backward.loss_fn_outputs[i].logprobs rather than sampling policy logprobs.
    build_datum uses full-sequence next-token shift with zero-weight prompt positions,
    so every output must match target length exactly with no tail guessing or zero padding.
    Reconstructs the policy IS objective without extra KL/entropy/MTP/MoE auxiliary losses.
    fp64 CPU math differs slightly from GPU fp32 reduction and is calibrated by reference/control runs.
    """
    outputs = field(response, "loss_fn_outputs")
    if not isinstance(outputs, (list, tuple)) or len(outputs) != len(datums) or not datums:
        raise ValueError("current-forward per-datum output count or alignment missing")
    terms = []
    for index, (datum, output) in enumerate(zip(datums, outputs, strict=True)):
        inputs = field(datum, "loss_fn_inputs")
        targets = field(inputs["target_tokens"], "data")
        length = len(targets)
        current = vector(field(output, "logprobs"), length, f"current[{index}]")
        old = vector(inputs["logprobs"], length, f"sampling[{index}]")
        advantages = vector(inputs["advantages"], length, f"advantages[{index}]")
        mask = vector(inputs["weights"], length, f"mask[{index}]")
        for logp, old_logp, advantage, weight in zip(current, old, advantages, mask, strict=True):
            # Keep masked SUM semantics and validate finite inputs/exp even where weight == 0.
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


def trusted_ppo_loss(datums, response, loss_config):
    """Recompute full minibatch token-mean PPO loss on trusted CPU from raw advantages."""
    outputs = field(response, "loss_fn_outputs")
    if not isinstance(outputs, (list, tuple)) or len(outputs) != len(datums) or not datums:
        raise ValueError("PPO current-forward output datum count mismatch")
    total, denominator = [], 0.0
    for index, (datum, output) in enumerate(zip(datums, outputs, strict=True)):
        inputs = field(datum, "loss_fn_inputs")
        length = len(field(inputs["target_tokens"], "data"))
        current = vector(field(output, "logprobs"), length, f"current[{index}]")
        old = vector(inputs["logprobs"], length, f"old[{index}]")
        adv = vector(inputs["advantages"], length, f"advantage[{index}]")
        mask = vector(inputs["weights"], length, f"mask[{index}]")
        for logp, old_logp, advantage, weight in zip(current, old, adv, mask, strict=True):
            if weight not in (0.0, 1.0):
                raise ValueError("PPO response mask must contain 0/1 values only")
            total.append(ppo_token_loss(_float32(logp), _float32(old_logp), _float32(advantage), loss_config) * weight)
            denominator += weight
    if denominator <= 0:
        raise ValueError("PPO minibatch has zero valid response tokens")
    return math.fsum(total) / denominator


def trusted_ppo_kl_loss(datums, response, loss_config, coefficient):
    """Reconstruct PG and k3 separately so cancellation cannot hide a missing KL term."""
    from rl_objective import low_var_kl

    policy = trusted_ppo_loss(datums, response, loss_config)
    terms, count = [], 0
    for index, (datum, output) in enumerate(zip(datums, field(response, "loss_fn_outputs"), strict=True)):
        inputs = field(datum, "loss_fn_inputs")
        length = len(field(inputs["target_tokens"], "data"))
        current = vector(field(output, "logprobs"), length, f"current[{index}]")
        reference = vector(inputs["ref_logprobs"], length, f"reference[{index}]")
        mask = vector(inputs["weights"], length, f"mask[{index}]")
        terms.extend(low_var_kl(_float32(p), _float32(q)) * m for p, q, m in zip(current, reference, mask, strict=True))
        count += sum(mask)
    kl = math.fsum(terms) / count
    return {"policy_loss": policy, "kl_loss": kl, "loss": policy + coefficient * kl}


def run_curve(driver: RLDriver, frozen: Frozen, frozen_sha256: str, patch_sha256: str) -> dict[str, Any]:
    """Replay the frozen schedule and record per-step native grad norm and trusted CPU loss."""
    protocol = protocol_for(driver.config)
    identity, schedule = protocol.validate_config(driver.config, admitted=False)
    if frozen.identity != identity or frozen.schedule != schedule:
        raise ValueError("curve driver frozen/config identity mismatch")
    require_frozen_coverage(frozen, driver.config)
    expected = protocol.step_inputs(frozen)
    grad_key, grad_source = grad_norm_contract(identity.backend)
    steps = []
    for batch in frozen.batches:
        # Attach frozen VL images by content SHA when present; text-only datums leave images empty.
        datums = [
            driver.build_datum(
                item.prompt_tokens, item.response_tokens,
                item.old_logprobs if identity.protocol in {"rl-curve/5", "rl-curve/6"} else item.sampling_logprobs, item.advantage,
                driver.image_chunks(frozen.image_payloads(item)),
            )
            for item in batch
        ]
        forward_errors = {}
        if identity.protocol == "rl-curve/6":
            datums = driver.attach_reference_logprobs(datums, [item.ref_logprobs for item in batch])
            # Exercise both forward APIs used in Performance rather than backward alone.
            actor_probe = driver.recompute_old_logprobs(datums)
            reference_probe = driver.recompute_reference_logprobs(datums)
            for key, values, name in (("logprobs", actor_probe, "actor_forward_error"),
                                      ("ref_logprobs", reference_probe, "reference_forward_error")):
                forward_errors[name] = max(
                    abs(_float32(a)-_float32(b))
                    for actual, expected_datum in zip(values, datums, strict=True)
                    for a, b in zip(actual.loss_fn_inputs[key].data, expected_datum.loss_fn_inputs[key].data, strict=True)
                )
        for epoch, offset, minibatch, fwdbwd, optim in driver.optimizer_steps(datums):
            contract = expected[len(steps)]
            if epoch != contract.epoch or offset != contract.offset or len(minibatch) != contract.datum_count:
                raise ValueError("optimizer loop deviated from frozen schedule")
            # Validate raw optim_step response first and ignore merged scalar metrics from forward_backward.
            norm = native_grad_norm(optim, grad_key)
            components = {}
            if identity.protocol == "rl-curve/6":
                components = trusted_ppo_kl_loss(minibatch, fwdbwd, identity.loss_fn_config.model_dump(), identity.kl.coefficient)
                loss = components.pop("loss")
            else:
                loss = (trusted_ppo_loss(minibatch, fwdbwd, identity.loss_fn_config.model_dump())
                        if identity.protocol == "rl-curve/5" else trusted_is_loss(minibatch, fwdbwd))
            steps.append({
                **contract.model_dump(), "loss": loss, "global_grad_norm": norm,
                "completed": True,
                **components,
                **forward_errors,
            })
            print(json.dumps({'phase':'curve-step', 'step':contract.step, 'loss':loss,
                              'global_grad_norm':norm}, allow_nan=False), flush=True)
    signals = {
        "schema": f"rl-curve-signals/{identity.protocol.rsplit('/', 1)[1]}", "identity_sha256": frozen.identity_sha256,
        "frozen_sha256": frozen_sha256, "patch_sha256": patch_sha256,
        "candidate_config_sha256": candidate_config_fingerprint(driver.config),
        "loss_source": protocol.LOSS_SOURCE, "grad_norm_source": grad_source,
        "steps": steps, "completed": True,
    }
    if identity.protocol == "rl-curve/6":
        source = expected[-1]
        probe, response, optim = driver.probe_kl_gradient(datums[-schedule.minibatch_size:])
        values = trusted_ppo_kl_loss(probe,response,identity.loss_fn_config.model_dump(),identity.kl.coefficient)
        signals["kl_probe"] = {
            "source_step":source.step,"source_input_sha256":source.input_sha256,
            "datum_count":source.datum_count,"effective_token_count":source.effective_token_count,
            "reference_offset":1.0,"learning_rate":0.0,
            "loss":values["loss"],"global_grad_norm":native_grad_norm(optim,grad_key),
        }
        print(json.dumps({"phase":"pure-kl-probe",**signals["kl_probe"]}),flush=True)
    return protocol.validate_signals(signals, frozen, frozen_sha256).model_dump()


def main(argv: Sequence[str] | None = None) -> None:
    """Verify all admission and asset checks before creating RLDriver; never record implicitly."""
    parser = argparse.ArgumentParser(description="RL curve/4 correctness gate, no checkpoint IO")
    parser.add_argument("endpoint")
    parser.add_argument("output_dir")
    parser.add_argument("config_path")
    parser.add_argument("--patch-sha256", required=True)
    args = parser.parse_args(argv)
    config = read_json(Path(args.config_path))
    frozen, _ = protocol_for(config).load_curve_assets(config)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TINKER_API_KEY", str(config.get("api_key", "tml-harbor-dummy")))
    with curve_service(args.endpoint) as service:
        driver = RLDriver(args.endpoint, config, output, service_client=service)
        signals = run_curve(driver, frozen, config["gate_policy"]["assets"]["frozen"]["sha256"], args.patch_sha256)
        write_json_artifact(output, "gate-signals.json", signals, indent=2)


if __name__ == "__main__":
    main()
