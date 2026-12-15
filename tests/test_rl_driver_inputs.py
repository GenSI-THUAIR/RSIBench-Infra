"""Hold the trusted RL driver to every refusal a training contract meets before a rollout is sampled.

Arguments: none. Each case writes its own config and its own prompt file into a temporary directory,
so nothing reads a mounted volume and no case reaches the Tinker client.

Why this exists: `verify/training/rl/rl_train_driver.py` is entered by two routes, and only one of
them passes the contract through `load_config` first - the curve route reads the file itself and
hands it straight to the driver. Everything either route rejects about that contract is rejected
here, during construction, while the operator still has nothing but the compiled contract to read:
the blocks it left out or wrote as something other than an object - read back by the constructor as
well, because the route that skips the check reaches every one of them - the reward kind it named,
the rollout arithmetic, the dataset the digests pin, and the two fields a workload owes once it
switches batch balancing on. Each refusal is driven
by a case named for the contract defect it plants and read back against the refusals those two entry
points reach, so a reworded or newly added one cannot ship undriven.

Example:
  python3 -m pytest tests/test_rl_driver_inputs.py -q
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pytest

from tests.guide_tables import driven, imported_names, named_cases, reachable_rejections, stem
from verify.resources import PAYLOADS, payload_module

driver_module = payload_module("rl_train_driver.py")
loader = payload_module("trusted_source.py")

DRIVER = "verify/training/rl/rl_train_driver.py"
SUITE = "tests/test_rl_driver_inputs.py"
# The two names a route enters this driver through: the contract check the performance route runs,
# and the constructor both routes build their state with.
ENTRY_POINTS = ("load_config", "RLDriver.__init__")
ENDPOINT = "http://fixture:8000"
# The clip range the shipping GRPO contract declares, which `validate_ppo_workload` holds a PPO
# workload to; a case planting a defect elsewhere must still get past it.
CLIP = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.28, "clip_ratio_c": 10.0}
WORKLOAD = {
    "algorithm": "grpo", "reward": {"kind": "math-dapo-verl"},
    "group_size": 2, "groups_per_batch": 2, "minibatch_size": 4, "ppo_epochs": 1,
    "max_prompt_tokens": 64, "max_response_tokens": 64, "loss_fn": "ppo", "lora_rank": 0,
    "temperature": 1.0, "top_p": 1.0, "sampling_seed": 42, "warmup_steps": 0, "timed_steps": 1,
    "adam": {"learning_rate": 1e-5, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8},
    "loss_reduction": "token-mean", "loss_fn_config": dict(CLIP),
    "old_logprobs": "recompute-once-per-rollout-batch", "advantage_normalization": "group-std",
}
GATE = {
    "frozen_trajectories": "frozen.json", "baseline_signals": "baseline-signals.json",
    "baseline_fingerprint": "ab" * 32, "sampler_probe_prompts": 1, "sampler_probe_max_tokens": 8,
    "replay_steps": 1, "replay_batch_size": 2, "tolerances": {"reward_match_rate": 1.0},
}
# A batch order asset in the shape a read-only volume carries one into the job.
ORDER = (
    "def by_length(lengths, data_parallel_size, minibatch_size):\n"
    "    return sorted(range(len(lengths)), key=lambda index: lengths[index])\n"
)


def prompts(tmp_path: Path, count: int = 2, images: int = 0) -> Path:
    """Write a prompt file in the shape the frozen dataset carries it, `images` records with one."""
    path = tmp_path / "prompts.jsonl"
    records = [{"prompt": f"question {index}", "answer": str(index)} for index in range(count)]
    for record in records[:images]:
        record["image"] = "iVBORw0KGgo="
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def contract(tmp_path: Path, *, workload=None, gate=None, dataset=None, **overrides) -> dict:
    """The compiled contract of an RL run, scaled down to the smallest window it may declare."""
    path = tmp_path / "prompts.jsonl"
    config = {
        "base_model_name": "fixture/Model-1B", "model_path": str(tmp_path / "model"),
        "dataset": {"path": str(path), "prompt_start_index": 0,
                    **(dataset if dataset is not None else {})},
        "workload": {**WORKLOAD, **(workload if workload is not None else {})},
        "gate": {**GATE, **(gate if gate is not None else {})},
    }
    config.update(overrides)
    return config


def written(tmp_path: Path, config) -> Path:
    """Write one contract where the performance route's command line points the driver at it."""
    path = tmp_path / "verifier-config.json"
    path.write_text(json.dumps(config))
    return path


def asset(tmp_path: Path, body: str = ORDER) -> dict:
    """A trusted source block pinned to an asset, as a compiled contract pins the batch order."""
    path = tmp_path / "trusted_batch_order.py"
    path.write_text(body)
    return {"path": str(path), "function": "by_length",
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


class FakeTensor:
    """A submitted tensor, which carries its values under `data` as the Tinker client's does."""

    def __init__(self, data: list[int]) -> None:
        self.data = data


class FakeDatum:
    """The one field the reorder reads off a datum: the length of its target token run."""

    def __init__(self, length: int) -> None:
        self.loss_fn_inputs = {"target_tokens": FakeTensor([0] * length)}


# --- The blocks the contract is read key by key ---------------------------------------------


def test_a_contract_that_is_not_an_object_names_the_file_and_what_it_holds_instead(tmp_path):
    path = written(tmp_path, ["workload", "gate"])

    with pytest.raises(TypeError, match=re.escape(f"{path} must be a JSON object, not a list")):
        driver_module.load_config(path)


def test_a_contract_missing_a_top_level_block_names_the_blocks_it_left_out(tmp_path):
    config = contract(tmp_path)
    del config["gate"]
    path = written(tmp_path, config)

    with pytest.raises(ValueError, match=re.escape(f"{path} is missing fields ['gate']")):
        driver_module.load_config(path)


def test_a_workload_missing_a_required_field_names_the_workload_and_the_field(tmp_path):
    config = contract(tmp_path)
    del config["workload"]["adam"]
    path = written(tmp_path, config)

    with pytest.raises(ValueError, match=re.escape(
            f"{path} workload is missing fields ['adam']")):
        driver_module.load_config(path)


def test_a_workload_that_is_not_an_object_is_named_rather_than_read_key_by_key(tmp_path):
    config = contract(tmp_path)
    config["workload"] = ["grpo"]
    path = written(tmp_path, config)

    with pytest.raises(TypeError, match=re.escape(
            f"{path} workload must be a JSON object, not a list")):
        driver_module.load_config(path)


def test_a_gate_missing_a_required_field_names_the_gate_and_the_field(tmp_path):
    config = contract(tmp_path)
    del config["gate"]["tolerances"]
    path = written(tmp_path, config)

    with pytest.raises(ValueError, match=re.escape(f"{path} gate is missing fields ['tolerances']")):
        driver_module.load_config(path)


def test_a_contract_missing_a_top_level_block_is_named_on_the_route_that_skips_the_check(tmp_path):
    """The curve route hands the constructor the contract file it read itself, so the constructor
    reads the same top-level names back. Without that, a contract short of one of them reaches the
    read that needs it as a bare key error - naming the key and nothing about the contract it is
    missing from - and the two model names are not read until after the prompt file has been."""
    config = contract(tmp_path)
    del config["gate"]

    with pytest.raises(ValueError, match=re.escape("verifier config is missing fields ['gate']")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_every_top_level_name_either_route_checks_is_refused_by_the_constructor_too(tmp_path):
    """One tuple, read by both checks, so neither route can gain or drop a name in silence: the
    three blocks read key by key below, and the two model names the training client is created
    from. The fields *inside* a block stay with `load_config`, which knows the route."""
    assert driver_module.CONTRACT_KEYS == (
        "base_model_name", "model_path", "dataset", "workload", "gate")

    for name in driver_module.CONTRACT_KEYS:
        config = contract(tmp_path)
        del config[name]
        with pytest.raises(ValueError, match=re.escape(
                f"verifier config is missing fields ['{name}']")):
            driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_workload_the_constructor_cannot_read_key_by_key_is_named_rather_than_subscripted(tmp_path):
    config = contract(tmp_path)
    config["workload"] = ["grpo"]

    with pytest.raises(TypeError, match=re.escape(
            "verifier config workload must be a JSON object, not a list")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_gate_that_is_not_an_object_is_named_before_the_prompt_window_is_sized_from_it(tmp_path):
    """The gate is read for the replay steps and batch size the prompt window must also cover, so a
    list in its place would otherwise be a `TypeError` about list indices raised from the sizing."""
    config = contract(tmp_path)
    config["gate"] = ["frozen.json"]

    with pytest.raises(TypeError, match=re.escape(
            "verifier config gate must be a JSON object, not a list")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_dataset_written_as_the_prompt_path_itself_is_named_as_the_block(tmp_path):
    """A contract that writes the prompt file where the dataset block belongs is named as a block,
    because what the constructor asks that block for first is an optional image transform, and a
    string has no `get` at all."""
    config = contract(tmp_path)
    config["dataset"] = str(tmp_path / "prompts.jsonl")

    with pytest.raises(TypeError, match=re.escape(
            "verifier config dataset must be a JSON object, not a str")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_workload_that_declares_no_reward_names_the_workload_and_what_it_did_declare(tmp_path):
    """The performance route reads this as one of the fields a workload owes whole. The curve route
    reaches the constructor with whatever the file held, and the reward block is read there before
    anything is sampled, so the workload that left it out is named instead of the key."""
    config = contract(tmp_path)
    del config["workload"]["reward"]

    with pytest.raises(ValueError, match=re.escape(
            "verifier config workload declares no reward: [")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_curve_gate_passes_the_constructor_check_and_reaches_the_reads_below_it(tmp_path):
    """What the constructor reads back is the top-level names and nothing inside them: the fields a
    gate owes differ by route - a curve gate declares three where the legacy one declares eight - so
    a contract in the shipping curve shape is refused for the defect it was planted with instead."""
    replay = {key: GATE[key] for key in ("frozen_trajectories", "replay_steps", "replay_batch_size")}
    config = contract(tmp_path, gate_policy={"version": "rl-curve/5"},
                      workload={"balance_batch": True, "batch_order": asset(tmp_path)})
    config["gate"] = replay

    with pytest.raises(ValueError, match=re.escape(
            "verifier config workload declares no data_parallel_size")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_curve_protocol_gate_owes_only_the_three_fields_its_replay_reads(tmp_path):
    """The shipping GRPO contract declares a curve protocol, and its gate carries exactly these
    three: the probe fields belong to the legacy gate, which a curve run never samples."""
    replay = {key: GATE[key] for key in ("frozen_trajectories", "replay_steps", "replay_batch_size")}
    config = contract(tmp_path, gate=replay, gate_policy={"version": "rl-curve/5"})
    config["gate"] = replay

    assert driver_module.load_config(written(tmp_path, config))["gate"] == replay

    del config["gate"]["replay_steps"]
    path = written(tmp_path, config)
    with pytest.raises(ValueError, match=re.escape(
            f"{path} gate is missing fields ['replay_steps']")):
        driver_module.load_config(path)


def test_the_version_a_gate_policy_pins_is_read_under_the_name_the_protocol_binds(tmp_path):
    """The one read every route asking which protocol a contract pins goes through.

    Which fields a gate owes, whether probe prompts count towards the prompt total, and whether the
    legacy checkpoint command refuses the run all turn on this answer, and the performance driver
    beside this one asks it too, so the block is named through the constant the curve protocol binds
    rather than spelled once per reader. A legacy contract declares no policy at all, which is why
    the read has to answer for an absent block instead of raising on it.
    """
    policy = payload_module("rl_curve_protocol.py").POLICY_BLOCK
    config = contract(tmp_path, gate_policy={"version": "rl-curve/5"})

    assert policy in config
    assert driver_module.pinned_curve_version(config) == "rl-curve/5"

    del config[policy]
    assert driver_module.pinned_curve_version(config) is None


# --- The reward the contract names -----------------------------------------------------------


def test_a_reward_block_that_declares_no_kind_names_the_block_and_what_it_did_declare(tmp_path):
    config = contract(tmp_path, workload={"reward": {"overlong_buffer": {"length": 8}}})
    path = written(tmp_path, config)

    with pytest.raises(ValueError, match=re.escape(
            f"{path} workload.reward declares no kind: ['overlong_buffer']")):
        driver_module.load_config(path)


def test_a_reward_block_written_as_the_kind_itself_is_named_as_the_block(tmp_path):
    """A contract that writes the kind where the block belongs reads as a block with no kind in it,
    because `in` on a string answers about substrings; the block is named instead."""
    path = written(tmp_path, contract(tmp_path, workload={"reward": "math-dapo-verl"}))

    with pytest.raises(TypeError, match=re.escape(
            f"{path} workload.reward must be a JSON object, not a str")):
        driver_module.load_config(path)


def test_a_reward_kind_outside_the_registry_is_refused_by_the_kind_it_named(tmp_path):
    path = written(tmp_path, contract(tmp_path, workload={"reward": {"kind": "math-answer-gpt"}}))

    with pytest.raises(ValueError, match="workload.reward.kind must be one of"):
        driver_module.load_config(path)


def test_a_source_file_reward_is_admitted_without_the_registry_knowing_its_kind(tmp_path):
    """The kind a trusted source asset answers for is not in the registry, by construction."""
    config = contract(tmp_path, workload={"reward": {"kind": "source-file", **asset(tmp_path)}})

    assert driver_module.load_config(written(tmp_path, config))["workload"]["reward"]["kind"] == \
        "source-file"


# --- The rollout arithmetic --------------------------------------------------------------------


def test_rollouts_that_do_not_divide_into_minibatches_are_refused_with_both_counts(tmp_path):
    path = written(tmp_path, contract(tmp_path, workload={"minibatch_size": 3}))

    with pytest.raises(ValueError, match=re.escape(
            "Rollouts per step (4) must be divisible by minibatch_size (3)")):
        driver_module.load_config(path)


# --- The dataset the digests pin ----------------------------------------------------------------


def test_a_prompt_file_whose_bytes_disagree_with_the_pinned_digest_is_refused(tmp_path):
    prompts(tmp_path)
    config = contract(tmp_path, dataset={"jsonl_sha256": "0" * 64})

    with pytest.raises(ValueError,
                       match="Training dataset JSONL SHA256 disagrees with pinned asset digest"):
        driver_module.load_prompts(config)


def test_a_prompt_file_whose_row_count_disagrees_with_the_pinned_count_is_refused(tmp_path):
    prompts(tmp_path, count=3)
    config = contract(tmp_path, dataset={"row_count": 2})

    with pytest.raises(ValueError,
                       match="Training dataset row_count disagrees with pinned asset count"):
        driver_module.load_prompts(config)


def test_a_prompt_file_that_cannot_fill_the_declared_window_is_refused_by_the_counts(tmp_path):
    """Two groups of one timed step need two prompts; the start index is part of what is short."""
    prompts(tmp_path, count=2)
    config = contract(tmp_path, dataset={"prompt_start_index": 1})

    with pytest.raises(ValueError, match=re.escape(
            "Insufficient dataset prompts: need 2 starting at 1, got 1")):
        driver_module.load_prompts(config)


def test_the_pinned_digest_and_count_admit_the_frozen_prompt_file_unchanged(tmp_path):
    path = prompts(tmp_path, count=4)
    config = contract(tmp_path, dataset={
        "jsonl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "row_count": 4})

    # The window is the two prompts the warmup and timed steps consume, taken from the start.
    assert [record["answer"] for record in driver_module.load_prompts(config)] == ["0", "1"]


def test_a_dataset_mixing_records_with_and_without_images_is_refused_at_construction(tmp_path):
    prompts(tmp_path, count=2, images=1)

    with pytest.raises(ValueError, match="Dataset mixes records with and without image fields"):
        driver_module.RLDriver(ENDPOINT, contract(tmp_path), tmp_path / "out")


# --- The two fields a workload owes once it balances batches -------------------------------------


def test_a_workload_that_balances_without_declaring_the_order_names_the_block(tmp_path):
    prompts(tmp_path)
    config = contract(tmp_path, workload={"balance_batch": True, "data_parallel_size": 2})

    with pytest.raises(ValueError, match=re.escape("workload declares no batch_order: [")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_workload_that_balances_without_declaring_the_parallel_width_is_refused(tmp_path):
    config = contract(tmp_path, workload={"balance_batch": True, "batch_order": asset(tmp_path)})

    with pytest.raises(ValueError, match=re.escape("workload declares no data_parallel_size: [")):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_the_parallel_width_is_read_before_the_prompts_a_step_would_sample_are(tmp_path):
    """The reorder it is read for runs once a step has sampled and scored its rollouts, so a
    workload short of it is refused while the contract is still the only thing anyone is holding.
    This contract is short of prompts as well, and that is not the refusal it gets."""
    prompts(tmp_path, count=1)
    config = contract(tmp_path, workload={"balance_batch": True, "batch_order": asset(tmp_path)})

    with pytest.raises(ValueError, match="declares no data_parallel_size"):
        driver_module.RLDriver(ENDPOINT, config, tmp_path / "out")


def test_a_declared_order_and_width_reorder_the_datums_the_asset_was_given(tmp_path):
    """The two fields are read together because the reorder takes both; what the asset returns is
    then the logical update order, which `balanced_indices` holds to a permutation."""
    block = asset(tmp_path)
    driver = driver_module.RLDriver.__new__(driver_module.RLDriver)
    driver.workload = {**WORKLOAD, "balance_batch": True, "batch_order": block,
                       "data_parallel_size": 2}
    driver.batch_order = loader.load_function(block)

    datums = [FakeDatum(length) for length in (3, 1, 2)]
    assert driver.balanced_indices(datums) == [1, 2, 0]

    del driver.workload["data_parallel_size"]
    with pytest.raises(ValueError, match="declares no data_parallel_size"):
        driver.balanced_indices(datums)


# --- What the refusals above are worded for ------------------------------------------------------


def test_only_one_of_the_two_routes_into_the_driver_runs_the_contract_check_first():
    """Every refusal above names a block of the contract rather than the call that reached it, and
    the constructor repeats reads `load_config` already made, because only one route makes that
    check: the curve route imports the driver without it and builds one from the contract file it
    read itself. A third route is a third thing to answer that question for."""
    reaching = {name: imported_names(f"verify/{PAYLOADS[name]}", "rl_train_driver.py")
                for name in sorted(PAYLOADS) if name.endswith(".py")}

    assert {name: sorted(names) for name, names in reaching.items() if names} == {
        # The curve route builds a driver from the contract it read itself, check and all skipped.
        "rl_curve_driver.py": ["RLDriver", "write_json_artifact"],
        # The performance route checks the contract, builds a driver from what it returned, and
        # asks the same route the check does which curve version the gate policy pins, so the block
        # that question reads is named once rather than once per reader.
        "rl_perf_driver.py": ["RLDriver", "load_config", "pinned_curve_version",
                              "write_json_artifact"],
    }
    assert set(ENTRY_POINTS) == {"load_config", f"{driver_module.RLDriver.__name__}.__init__"}, \
        "the refusals read below are the ones those two imported names reach"


def test_every_refusal_a_contract_meets_before_a_rollout_is_sampled_is_driven_by_a_named_case():
    """What an operator holds when one of these arrives is the compiled contract and nothing else:
    no rollout has been sampled, no client exists, and no artifact of the run explains any of it.
    Each refusal is therefore driven here by a case named for the contract defect it plants, read
    back against the refusals the two entry points reach, so a reworded or newly added one cannot
    ship undriven. The refusals of a step that is already running are not read here - they are
    reached with a trial to triage from, which is what the troubleshooting tables are for."""
    found = driven(reachable_rejections(DRIVER, ENTRY_POINTS), named_cases(SUITE))

    assert found.read, f"{DRIVER} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}
