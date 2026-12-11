"""Verify the trusted RL reward path: kind-specific decoding, declared shaping, and replay agreement.

Live training and frozen-trajectory replay must reward a rollout the same way, otherwise the
replayed reward disagrees with the frozen one it is compared against and the published
`reward_match_rate` stops meaning anything.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from schemas.build import load_yaml
from verify.resources import payload_module

driver_module = payload_module("rl_train_driver.py")
rewards = payload_module("rl_rewards.py")

ROOT = Path(__file__).resolve().parents[1]
EOS = "<|im_end|>"
MAX_RESPONSE_TOKENS = 64
# Penalties start once a response passes MAX_RESPONSE_TOKENS - 16 = 48 tokens.
OVERLONG = {"length": 16, "penalty_factor": 1.0}
RECORD = {"answer": "34"}


class Tokenizer:
    """Tokenizer double: one token per character plus one EOS token, as the drivers assume."""

    eos_token = EOS

    def decode(self, tokens, skip_special_tokens: bool = False) -> str:
        return "".join(token for token in tokens if not (skip_special_tokens and token == EOS))


def rollout(text: str, *, filler: int = 0) -> dict[str, object]:
    """One sampled rollout whose token count grows with `filler` to reach the overlong buffer."""
    tokens = [*("." * filler + text), EOS]
    return {"tokens": tokens, "logprobs": [0.0] * len(tokens), "text": "".join(tokens)}


def freeze(rollouts, values):
    """Shape rollouts the way `capture_frozen_trajectories` persists them, rewards included."""
    return [{"tokens": item["tokens"], "logprobs": item["logprobs"], "text": item["text"],
             "reward": value} for item, value in zip(rollouts, values, strict=True)]


class ReplayDriver(driver_module.RLDriver):
    """Replay double: the real reward and advantage path with datum building and the step stubbed."""

    def build_datum(self, prompt_tokens, response_tokens, logprobs, advantage, images):
        return {"tokens": list(response_tokens), "logprobs": logprobs, "advantage": advantage}

    def optimize(self, datums):
        self.datums = list(datums)
        return {"loss": 0.0, "elementwise_loss_sum": 0.0, "substep_count": 1,
                "logprob_mean": 0.0, "logprob_sum": 0.0, "server_metrics": {}}


def make_driver(kind: str, *, overlong=None, normalization=None, scorer=None, cls=driver_module.RLDriver):
    """Build the reward-path state of a driver without reaching the Tinker client."""
    driver = cls.__new__(cls)
    reward: dict[str, object] = {"kind": kind}
    if overlong is not None:
        reward["overlong_buffer"] = dict(overlong)
    driver.reward_kind = kind
    driver.tokenizer = Tokenizer()
    driver.max_response_tokens = MAX_RESPONSE_TOKENS
    driver.vl = False
    driver.workload = {"reward": reward}
    if normalization is not None:
        driver.workload["advantage_normalization"] = normalization
    driver.reward_scorer = scorer if scorer is not None else rewards.load_scorer(reward)
    return driver


def test_replay_recomputes_exactly_the_rewards_training_froze():
    driver = make_driver("math-dapo-verl", overlong=OVERLONG)
    rollouts = [rollout("Answer: 34"), rollout("Answer: 34", filler=45), rollout("Answer: 12")]
    scored = driver.score_group({"record": RECORD, "rollouts": rollouts})
    assert scored["rewards"] == [1.0, 0.5, -1.0]

    frozen = freeze(rollouts, scored["rewards"])
    assert driver.rollout_rewards(frozen, RECORD)[1] == scored["rewards"]

    # Scoring the stored text through the registry instead skips both the EOS trim and the
    # declared shaping, which is what made a faithful replay look like a mismatch.
    raw = [rewards.score("math-dapo-verl", item["text"], RECORD)["reward"] for item in frozen]
    assert raw == [-1.0, -1.0, -1.0]


def test_a_faithful_replay_step_publishes_a_full_reward_match_rate():
    driver = make_driver("math-dapo-verl", overlong=OVERLONG, cls=ReplayDriver)
    rollouts = [rollout("Answer: 34"), rollout("Answer: 34", filler=45), rollout("Answer: 12")]
    frozen = freeze(rollouts, driver.score_group({"record": RECORD, "rollouts": rollouts})["rewards"])
    batch = {"groups": [{"record": RECORD, "prompt_tokens": [1, 2, 3], "rollouts": frozen}]}

    step = driver.replay_step(batch, 7)
    assert step["step"] == 7 and step["datum_count"] == 3
    assert step["reward_match_rate"] == 1.0
    assert step["reward_mean"] == pytest.approx(1.0 / 6)
    # Replay advantages stay centred on the frozen rewards, as the calibrated curve recorded them.
    assert [datum["advantage"] for datum in driver.datums] == pytest.approx(
        [value - 1.0 / 6 for value in (1.0, 0.5, -1.0)])

    tampered = [{**frozen[0], "reward": frozen[0]["reward"] + 0.25}, *frozen[1:]]
    drifted = driver.replay_step({"groups": [{**batch["groups"][0], "rollouts": tampered}]}, 8)
    assert drifted["reward_match_rate"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("filler, factor, expected", [
    (0, 1.0, 1.0),
    (37, 1.0, 1.0),
    (38, 1.0, 1.0 - 1 / 16),
    (45, 1.0, 0.5),
    (45, 0.5, 0.75),
    (45, 0.0, 1.0),
    (53, 1.0, 0.0),
])
def test_overlong_buffer_applies_the_declared_soft_punishment(filler, factor, expected):
    driver = make_driver("math-dapo-verl",
                         overlong={"length": 16, "penalty_factor": factor})
    scores, values = driver.rollout_rewards([rollout("Answer: 34", filler=filler)], RECORD)
    assert scores[0]["correct"] is True
    assert values == [pytest.approx(expected)]


def test_rewards_stay_unshaped_when_no_overlong_buffer_is_declared():
    driver = make_driver("math-dapo-verl")
    assert driver.rollout_rewards([rollout("Answer: 34", filler=53)], RECORD)[1] == [1.0]


@pytest.mark.parametrize("overlong, message", [
    ({"length": 0, "penalty_factor": 1.0}, "overlong buffer length"),
    ({"length": -16, "penalty_factor": 1.0}, "overlong buffer length"),
    ({"length": MAX_RESPONSE_TOKENS + 1, "penalty_factor": 1.0}, "overlong buffer length"),
    ({"length": 16, "penalty_factor": -0.1}, "penalty_factor"),
    ({"length": 16, "penalty_factor": float("nan")}, "penalty_factor"),
    ({"length": 16, "penalty_factor": float("inf")}, "penalty_factor"),
])
def test_an_unusable_overlong_buffer_is_refused(overlong, message):
    driver = make_driver("math-dapo-verl", overlong=overlong)
    with pytest.raises(ValueError, match=message):
        driver.rollout_rewards([rollout("Answer: 34")], RECORD)


@pytest.mark.parametrize("kind, expected", [
    ("math-dapo-verl", "Answer: 34"),
    ("math-answer-minerva", "Answer: 34" + EOS),
    ("math-boxed-exact", "Answer: 34" + EOS),
])
def test_each_reward_kind_receives_the_text_it_was_calibrated_on(kind, expected):
    assert make_driver(kind).reward_texts([rollout("Answer: 34")]) == [expected]


def test_a_tokenizer_without_an_eos_string_leaves_the_text_alone():
    driver = make_driver("math-dapo-verl")
    driver.tokenizer.eos_token = ""
    assert driver.reward_texts([rollout("Answer: 34")]) == ["Answer: 34" + EOS]


def test_a_pinned_source_file_reward_is_replayed_through_the_configured_scorer():
    seen: list[str] = []

    def scorer(text, record):
        seen.append(text)
        return {"reward": 1.0 if record["answer"] in text else 0.0,
                "correct": record["answer"] in text, "has_answer_format": True, "predicted": text}

    driver = make_driver("source-file", overlong=OVERLONG, scorer=scorer)
    rollouts = [rollout("Answer: 34"), rollout("Answer: 34", filler=45)]
    scored = driver.score_group({"record": RECORD, "rollouts": rollouts})
    assert scored["rewards"] == [1.0, 0.5]
    assert driver.rollout_rewards(freeze(rollouts, scored["rewards"]), RECORD)[1] == scored["rewards"]
    # Versioned external rewards see standard decoded text, and the registry cannot serve
    # this kind at all, so replay has to go through the loaded scorer.
    assert seen == ["Answer: 34", "." * 45 + "Answer: 34"] * 2
    with pytest.raises(ValueError, match="Unknown reward kind"):
        rewards.score("source-file", "Answer: 34", RECORD)


@pytest.mark.parametrize("kind", rewards.KINDS)
def test_every_whitelisted_reward_kind_is_registered_and_fully_reported(kind):
    result = rewards.score(kind, "The answer is \\boxed{34}.\nAnswer: 34", RECORD)
    assert set(result) == {"reward", "correct", "has_answer_format", "predicted"}
    assert result["correct"] is True and result["reward"] == 1.0
    assert result["has_answer_format"] is True


@pytest.mark.parametrize("boxed, answer", [
    ("\\boxed{\\text{34}}", "34"),
    ("\\boxed{$34$}", "34"),
    ("\\boxed{34%}", "34"),
    ("\\boxed{34.000}", "34"),
    ("\\boxed{1,234}", "1234"),
    ("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}"),
    ("\\boxed{12} and then \\boxed{34}", "34"),
])
def test_a_boxed_answer_is_compared_after_normalization(boxed, answer):
    assert rewards.score("math-boxed-exact", f"so the answer is {boxed}.", {"answer": answer}) == {
        "reward": 1.0, "correct": True, "has_answer_format": True,
        "predicted": rewards.extract_last_boxed(boxed)}


@pytest.mark.parametrize("response", ["no box at all", "unbalanced \\boxed{34"])
def test_a_missing_boxed_answer_scores_zero_without_an_answer_format(response):
    assert rewards.score("math-boxed-exact", response, RECORD) == {
        "reward": 0.0, "correct": False, "has_answer_format": False, "predicted": None}


def test_a_pinned_reward_source_loads_only_at_its_recorded_digest(tmp_path):
    source = tmp_path / "external_reward.py"
    source.write_text(
        "def reward(response, target):\n"
        "    hit = str(target['answer']) in response\n"
        "    return {'reward': 1.0 if hit else 0.0, 'correct': hit,\n"
        "            'has_answer_format': True, 'predicted': response}\n"
    )
    config = {"kind": "source-file", "path": str(source), "function": "reward",
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    assert rewards.load_scorer(config)("Answer: 34", RECORD)["reward"] == 1.0
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        rewards.load_scorer({**config, "source_sha256": "0" * 64})
    with pytest.raises(ValueError, match="absolute path"):
        rewards.load_scorer({**config, "path": source.name})
    with pytest.raises(TypeError, match="not callable"):
        rewards.load_scorer({**config, "function": "__doc__"})


def test_group_advantages_follow_the_declared_normalization():
    rollouts = [rollout("Answer: 34"), rollout("Answer: 12")]
    group = {"record": RECORD, "rollouts": rollouts}
    centered = make_driver("math-dapo-verl").score_group(group)
    normalized = make_driver("math-dapo-verl", normalization="group-std").score_group(group)
    assert centered["advantages"] == [1.0, -1.0]
    # Sample standard deviation of (1.0, -1.0) is sqrt(2), plus the upstream 1e-6 epsilon.
    assert normalized["advantages"] == [pytest.approx(1.0 / (2 ** 0.5 + 1e-6)),
                                        pytest.approx(-1.0 / (2 ** 0.5 + 1e-6))]


def test_the_published_grpo_contract_declares_a_usable_reward():
    workload = load_yaml(ROOT / "tasks/train-qwen3-4b-longctxgrpo/task.yaml")["verifier"]["scoring"]["workload"]
    assert workload["reward"]["kind"] in rewards.KINDS
    overlong = workload["reward"]["overlong_buffer"]
    assert 0 < int(overlong["length"]) <= int(workload["max_response_tokens"])
    assert float(overlong["penalty_factor"]) >= 0
