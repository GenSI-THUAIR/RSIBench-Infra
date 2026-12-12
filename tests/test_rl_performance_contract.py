"""Verify per-step RL wall-time caps and unpadded long-sequence coverage."""

import copy
import asyncio
import json
from types import SimpleNamespace

import pytest

from verify.resources import payload_module

contract = payload_module("rl_performance_contract.py")


def example():
    workload = dict(groups_per_batch=64, group_size=8, minibatch_size=128, ppo_epochs=1,
                    max_prompt_tokens=2048, max_response_tokens=30720, timed_steps=3, warmup_steps=0)
    config = dict(workload=workload, performance_requirements=dict(
        max_step_seconds=1800, min_sequence_tokens=29492,
        min_long_sequences=52, min_median_sequence_tokens=16384))
    pairs = [[512, 30000]] * 52 + [[512, 16000]] * 460
    steps = [dict(step=i, elapsed_sec=1800, rollout_count=512, datum_count=512,
                  dropped_rollout_count=0, substep_count=4,
                  response_token_count=sum(r for _, r in pairs),
                  length_observations={"prompt_response_lengths": copy.deepcopy(pairs)}) for i in range(3)]
    return dict(timed_steps_sec=5400, timed_steps=steps), config


def test_exact_boundary_and_legacy():
    summary, config = example()
    assert contract.validate_requirements(summary, config) == []
    assert contract.validate_requirements({}, {"workload": {}}) == []


def test_one_actual_long_sample_without_a_median_gate():
    summary, config = example()
    config["performance_requirements"].pop("min_median_sequence_tokens")
    config["performance_requirements"]["min_long_sequences"] = 1
    for step in summary["timed_steps"]:
        pairs = [[512, 30000]] + [[512, 512]] * 511
        step["length_observations"]["prompt_response_lengths"] = pairs
        step["response_token_count"] = sum(r for _, r in pairs)
    assert contract.validate_requirements(summary, config) == []
    step = summary["timed_steps"][1]
    step["length_observations"]["prompt_response_lengths"][0] = [512, 512]
    step["response_token_count"] = 512 * 512
    assert contract.validate_requirements(summary, config) == [
        "timed_steps[1]: long sequence coverage 0 < 1"]


@pytest.mark.parametrize("key,value", [
    ("elapsed_sec", 1800.001), ("elapsed_sec", float("nan")), ("elapsed_sec", 0),
    ("rollout_count", 511), ("datum_count", 511), ("substep_count", 3),
    ("dropped_rollout_count", 1), ("step", 8), ("response_token_count", 0),
])
def test_each_step_enforces_contract(key, value):
    summary, config = example()
    summary["timed_steps"][1][key] = value
    # Even if the other two steps are fast, a single slow step must fail.
    summary["timed_steps"][0]["elapsed_sec"] = 1
    assert contract.validate_requirements(summary, config)


@pytest.mark.parametrize("pairs", [None, [], [[2048, 30720]] * 511,
    [[512, 512]] * 512, [[512, 30000]] * 51 + [[512, 16000]] * 461,
    [[512, 30000]] * 52 + [[512, 512]] * 460,
    [[2049, 30720]] * 512, [[512, 30721]] * 512,
])
def test_padding_caps_or_insufficient_coverage_cannot_pass(pairs):
    summary, config = example()
    summary["timed_steps"][0]["length_observations"] = {"prompt_response_lengths": pairs}
    assert contract.validate_requirements(summary, config)


def test_observations_use_unpadded_tokens():
    groups = [{"prompt_tokens": [1] * 5, "rollouts": [{"tokens": [2] * n} for n in (3, 4, 10)]}]
    measured = contract.length_observations(groups, 10)
    assert measured["prompt_response_lengths"] == [[5, 3], [5, 4], [5, 10]]
    assert measured["sequence_length_quantiles"]["p50"] == 9
    assert measured["response_at_limit_count"] == 1
    assert measured["truncation_rate_upper_bound"] == 1 / 3
    assert measured["truncation_rate"] is None


def test_observing_a_step_that_generated_nothing_is_refused():
    """Every published quantile and rate divides by the rollouts of the step, so a step with none
    has nothing to summarize; a zeroed observation would read as a measured short step instead."""
    groups = [{"prompt_tokens": [1] * 5, "rollouts": []}]
    with pytest.raises(ValueError, match="length observations require nonempty rollouts"):
        contract.length_observations(groups, 10)


def test_stop_reason_distinguishes_natural_stop_at_cap_from_truncation():
    groups = [{"prompt_tokens": [1] * 5, "rollouts": [
        {"tokens": [2] * 10, "stop_reason": "stop"},
        {"tokens": [2] * 10, "stop_reason": "length"},
    ]}]
    measured = contract.length_observations(groups, 10)
    assert measured["response_at_limit_count"] == 2
    assert measured["truncation_rate"] == .5
    assert measured["stop_reason_counts"] == {"stop": 1, "length": 1}


def test_missing_step_and_total_time_accounting():
    summary, config = example()
    summary["timed_steps_sec"] = 5399
    assert contract.validate_requirements(summary, config)
    summary["timed_steps"].pop()
    assert contract.validate_requirements(summary, config)


def test_frozen_coverage_checks_every_batch_without_performance_timing():
    summary, config = example()
    config["gate_policy"] = {"schedule": {"batch_count": 3}}
    config["workload"]["timed_steps"] = 0
    batches = [[SimpleNamespace(prompt_tokens=range(p), response_tokens=range(r))
                for p, r in step["length_observations"]["prompt_response_lengths"]]
               for step in summary["timed_steps"]]
    frozen = SimpleNamespace(batches=batches)
    contract.require_frozen_coverage(frozen, config)
    batches[1] = [SimpleNamespace(prompt_tokens=range(128), response_tokens=range(1024))] * 512
    with pytest.raises(ValueError, match=r"unmet: frozen_batches\[1\]: long sequence coverage 0 < 52"):
        contract.require_frozen_coverage(frozen, config)
    frozen.batches = batches[:2]
    with pytest.raises(ValueError, match="incomplete batch count"):
        contract.require_frozen_coverage(frozen, config)
    contract.require_frozen_coverage(None, {})


def test_both_frozen_coverage_rejections_lead_with_the_same_stem():
    """One of the two rejections joins per-batch texts and so has no fixed message of its own. Both
    therefore lead with one stem, which is the fragment the route guide quotes for either of them
    and the fragment an operator greps a gate driver log for."""
    config = example()[1]
    config["gate_policy"] = {"schedule": {"batch_count": 1}}
    short = [SimpleNamespace(prompt_tokens=range(128), response_tokens=range(1024))] * 512
    raised = []
    for batches in ([], [short]):
        with pytest.raises(ValueError) as error:
            contract.require_frozen_coverage(SimpleNamespace(batches=batches), config)
        raised.append(str(error.value))
    assert [text.startswith("frozen length coverage") for text in raised] == [True, True], \
        f"both frozen coverage rejections must name the check they come from: {raised}"
    assert raised[0] != raised[1], "an incomplete asset and an unmet one are different rejections"


def test_sequential_experiments_finish_one_before_starting_next():
    from verify.training.train_verifier import run_isolated_experiments

    events = []

    async def run(name):
        events.append((name, "start"))
        await asyncio.sleep(0)
        events.append((name, "end"))
        if name == "gate":
            raise ValueError("gate failed")
        return name

    results = asyncio.run(run_isolated_experiments(run, parallel=False))
    assert events == [("gate", "start"), ("gate", "end"), ("performance", "start"), ("performance", "end")]
    assert isinstance(results["gate"], ValueError)
    assert results["performance"] == "performance"


@pytest.mark.parametrize("initialize_inference", [True, False])
def test_lazy_inference_initializes_before_timed_steps_without_extra_updates(
    tmp_path, monkeypatch, initialize_inference
):
    perf = payload_module("rl_perf_driver.py")
    events = []
    workload = dict(warmup_steps=0, timed_steps=3, temperature=1.0, top_p=1.0)
    config = dict(model_path="/pinned/model", dataset={}, workload=workload)
    if initialize_inference:
        config["performance_requirements"] = {"max_step_seconds": 1800}

    def step(index):
        events.append(f"step-{index}")
        return dict(elapsed_sec=1.0, substep_count=4, rollout_count=512, datum_count=512,
                    dropped_rollout_count=0, response_token_count=1000)

    driver = SimpleNamespace(workload=workload, group_size=8, groups_per_batch=64,
        max_prompt_tokens=2048, max_response_tokens=30720, run_rl_step=step,
        sampler=lambda name: events.append(name))
    monkeypatch.setattr(perf, "RLDriver", lambda *args, **kwargs: driver)
    monkeypatch.setattr(perf, "load_config", lambda path: config)
    perf.main(["http://example.invalid", str(tmp_path), "config.json",
               "--patch-sha256", "a" * 64])
    expected = ["performance-initialization"] if initialize_inference else []
    assert events == [*expected, "step-0", "step-1", "step-2"]
    summary = json.loads((tmp_path / "performance-summary.json").read_text())
    assert summary["execution_manifest"]["optimizer_update_count"] == 12
    assert summary["warmup_step_count"] == 0
