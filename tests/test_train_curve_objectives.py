"""Verify the SFT/OPD curve driver recomputes on trusted CPU exactly the loss the gate scores.

`verify/training/train_curve_driver.py` is the driver `tasks/train-mimo-7b-sft-fp8` names for its
gate experiment. It never trusts the scalar loss the candidate engine reports: it reads back the
per-token logprobs of the current forward pass and rebuilds the objective in float64, so these
functions produce every number the `train-curve/1` comparison later turns into a verdict. The
objectives are pinned here offline, away from a single-node cluster run, including the refusals that
must name a measurement the driver cannot reproduce instead of publishing it.
"""
from __future__ import annotations

import math

import pytest

from verify.resources import payload_module

driver_module = payload_module("train_curve_driver.py")
protocol = payload_module("train_curve_protocol.py")


def tensor(values, dtype="float32") -> dict:
    """Raw TensorData JSON, the shape the engine returns over the validated HTTP boundary."""
    return {"data": list(values), "dtype": dtype, "shape": [len(list(values))]}


def datum(*, weights, logprobs=None, advantages=None) -> dict:
    """One already-built frozen datum, as `optimizer_steps` hands it to the recomputation."""
    inputs = {
        "target_tokens": tensor(range(100, 100 + len(weights)), "int64"),
        "weights": tensor(weights),
    }
    if logprobs is not None:
        inputs["logprobs"] = tensor(logprobs)
        inputs["advantages"] = tensor(advantages)
    return {"loss_fn_inputs": inputs}


def response(*currents) -> dict:
    """The raw forward_backward response shape: one current-logprob tensor per submitted datum."""
    return {"loss_fn_outputs": [{"logprobs": tensor(values)} for values in currents]}


# --- trusted cross-entropy objective (published SFT workload) -------------------------------


def test_trusted_ce_loss_is_the_weighted_sum_over_supervised_tokens():
    supervised = datum(weights=[0.0, 1.0, 1.0])
    measured = driver_module.trusted_ce_loss([supervised], response([-7.0, -0.5, -1.5]))
    # Prompt positions carry weight 0, so only the two response tokens enter the sum.
    assert measured == pytest.approx(2.0, rel=1e-12)
    # The objective is a SUM, so a second identical datum doubles it rather than averaging it.
    doubled = driver_module.trusted_ce_loss(
        [supervised] * 2, response([-7.0, -0.5, -1.5], [-7.0, -0.5, -1.5]))
    assert doubled == pytest.approx(2 * measured, rel=1e-12)
    # Fractional weights are honoured exactly as the engine applied them.
    partial = datum(weights=[0.0, 0.25, 0.5])
    assert driver_module.trusted_ce_loss([partial], response([0.0, -0.5, -1.5])) == pytest.approx(0.875)


def test_trusted_ce_loss_refuses_a_current_forward_it_cannot_recompute():
    supervised = datum(weights=[0.0, 1.0, 1.0])
    current = [0.0, -0.5, -1.5]
    for outputs in ([], [{"logprobs": tensor(current)}] * 2, {"logprobs": tensor(current)}):
        with pytest.raises(ValueError, match="current-forward per-datum output"):
            driver_module.trusted_ce_loss([supervised], {"loss_fn_outputs": outputs})
    with pytest.raises(ValueError, match="current-forward per-datum output"):
        driver_module.trusted_ce_loss([], response())
    # Truncated, padded, or non-finite per-token vectors are rejected, not silently realigned.
    for values in ([-0.5], [0.0, -0.5, -1.5, 0.0], [0.0, -0.5, float("inf")], [0.0, -0.5, None]):
        with pytest.raises(ValueError, match=r"current\[0\]"):
            driver_module.trusted_ce_loss([supervised], response(values))


def test_trusted_ce_loss_refuses_an_engine_that_reports_no_forward_output():
    # An engine returning zeros would publish a flat zero loss curve; a prompt position that is
    # not zero cannot excuse supervised tokens that all are.
    with pytest.raises(ValueError, match="all supervised token logprobs are zero"):
        driver_module.trusted_ce_loss([datum(weights=[0.0, 1.0, 1.0])], response([-7.0, 0.0, 0.0]))
    # A single genuine supervised logprob is enough to show the forward pass ran.
    assert driver_module.trusted_ce_loss(
        [datum(weights=[0.0, 1.0, 1.0])], response([0.0, 0.0, -1.5])) == pytest.approx(1.5)
    # With every token masked out there is nothing to judge, and the masked sum stays zero.
    assert driver_module.trusted_ce_loss([datum(weights=[0.0, 0.0])], response([0.0, 0.0])) == 0.0


# --- trusted importance-sampling objective (OPD and SWE workloads) --------------------------


def test_trusted_is_loss_is_the_masked_sum_of_importance_weighted_advantages():
    sampled = datum(weights=[0.0, 1.0, 1.0], logprobs=[0.0, -0.25, -0.5], advantages=[0.0, 0.75, 0.75])
    measured = driver_module.trusted_is_loss([sampled], response([0.0, -0.1, -0.3]))
    recover = driver_module._float32
    assert measured == pytest.approx(
        -(math.exp(recover(-0.1) - recover(-0.25)) * recover(0.75))
        - (math.exp(recover(-0.3) - recover(-0.5)) * recover(0.75)), rel=1e-12)
    # The objective is a SUM over datums as well as tokens.
    doubled = driver_module.trusted_is_loss([sampled] * 2, response([0.0, -0.1, -0.3], [0.0, -0.1, -0.3]))
    assert doubled == pytest.approx(2 * measured, rel=1e-12)
    # Zero-weight prompt positions are validated but cannot move the value.
    loud = datum(weights=[0.0, 1.0, 1.0], logprobs=[9.0, -0.25, -0.5], advantages=[1e30, 0.75, 0.75])
    assert driver_module.trusted_is_loss([loud], response([-7.0, -0.1, -0.3])) == pytest.approx(measured)


def test_trusted_is_loss_refuses_a_measurement_it_cannot_reproduce():
    sampled = datum(weights=[0.0, 1.0], logprobs=[0.0, -0.25], advantages=[0.0, 0.75])
    for outputs in ([], [{"logprobs": tensor([0.0, -0.1])}] * 2):
        with pytest.raises(ValueError, match="current-forward per-datum output"):
            driver_module.trusted_is_loss([sampled], {"loss_fn_outputs": outputs})
    for values in ([0.0], [0.0, -0.1, 0.0], [0.0, float("nan")]):
        with pytest.raises(ValueError, match=r"current\[0\]"):
            driver_module.trusted_is_loss([sampled], response(values))
    # The ratio is not clipped here, so an exponent beyond float64 is reachable from engine output;
    # math.exp raises instead of returning infinity, so the finiteness guard alone would miss it.
    runaway = datum(weights=[0.0, 1.0], logprobs=[0.0, -1e30], advantages=[0.0, 0.75])
    with pytest.raises(ValueError, match="non-finite value in IS objective"):
        driver_module.trusted_is_loss([runaway], response([0.0, 1e30]))
    # A finite exponent scaled by a large advantage overflows the product instead, which does not raise.
    scaled = datum(weights=[0.0, 1.0], logprobs=[0.0, 0.0], advantages=[0.0, 1e30])
    with pytest.raises(ValueError, match="non-finite value in IS objective"):
        driver_module.trusted_is_loss([scaled], response([0.0, 709.0]))
    # Terms that are each finite can still overflow the sum, which fsum reports by raising.
    large = datum(weights=[0.0, 1.0], logprobs=[0.0, 0.0], advantages=[0.0, 1.0])
    current = [0.0, 709.0]
    assert math.isfinite(driver_module.trusted_is_loss([large] * 2, response(current, current)))
    with pytest.raises(ValueError, match="non-finite IS masked sum"):
        driver_module.trusted_is_loss([large] * 3, response(current, current, current))


# --- objective table ------------------------------------------------------------------------


def test_every_published_training_kind_has_a_trusted_recomputation():
    # run_curve indexes TRUSTED_LOSS by identity.loss_fn, so a kind without an entry would fail
    # the gate with a KeyError long after the cluster run started.
    declared = {loss_fn for loss_fn, _ in protocol.KIND_LOSS.values()}
    assert declared and declared <= set(driver_module.TRUSTED_LOSS)
    assert driver_module.TRUSTED_LOSS["cross_entropy"] is driver_module.trusted_ce_loss
    assert driver_module.TRUSTED_LOSS["importance_sampling"] is driver_module.trusted_is_loss
