"""Hold the SFT performance driver to the shipping task shape: chat masks, LR schedule, epoch counts.

The MiMo FP8 task renders supervision with the HF chat template and declares a cosine `lr_schedule`
plus an MTP block, so these checks drive `sft_perf_driver` end to end against deterministic fakes and
feed the summary it publishes to the host-side performance contract. A synthetic tokenizer stands in
for `transformers`: a constant prefix, then one role header, one token per character, and one end
token per turn, which is enough to exercise the trusted turn-by-turn mask construction.

Example: python -m pytest tests/test_sft_perf_driver.py
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from verify.resources import payload_dir
from verify.training.sft.sft_performance_contract import (
    CONFIG_FIELDS,
    DATASET_FIELDS,
    WORKLOAD_FIELDS,
    validate_sft_performance_manifest,
)

sys.path.insert(0, str(payload_dir()))

import sft_perf_driver
from sft_train_driver import HFChatRenderer, SFTDriver, scheduled_adam_params, sha256_file

from test_sft_driver_inputs import section_fields
from test_sft_multimodal import SDK
from test_sft_train_driver import ADAM, FakeTrainingClient, fake_modules, messages

BATCH_SIZE = 2
WARMUP_STEPS = 2
TIMED_STEPS = 3
TOTAL_STEPS = WARMUP_STEPS + TIMED_STEPS
VALIDATION_STEPS = 6
RECORD_COUNT = BATCH_SIZE * VALIDATION_STEPS
ENDPOINT = "http://[::1]:8000"
PATCH = "layer-sha256"
FINGERPRINT = "candidate-config-fingerprint"
HOST_CONTRACT = "verify/training/sft/sft_performance_contract.py"

SYSTEM_TOKENS = [1, 2]
ROLE_HEADER = {"system": 12, "user": 10, "assistant": 11}
TURN_END = 9
SEPARATOR = 8
ALL_ROLES = tuple(ROLE_HEADER)


def encode(text: str) -> list[int]:
    """Map characters to content tokens that never collide with headers, separators, or the prefix."""
    return [100 + ord(character) % 50 for character in text]


class FakeTokenizer:
    """Chat template double; the keyword flags build the malformed templates the renderer must reject."""

    def __init__(self, *, mapping: bool = False, separator: bool = False, single: bool = False,
                 rewrite: bool = False, drift: bool = False, prefix_roles: tuple[str, ...] = ALL_ROLES,
                 generation_header: int | None = ROLE_HEADER["assistant"]) -> None:
        self.mapping = mapping
        self.separator = separator
        self.single = single
        self.rewrite = rewrite
        self.drift = drift
        self.prefix_roles = prefix_roles
        self.generation_header = generation_header

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        if not tokenize:
            raise AssertionError("the trusted renderer always asks for token ids")
        turns = list(messages)[:1] if self.single else list(messages)
        tokens: list[int] = []
        if turns and turns[0]["role"] in self.prefix_roles:
            tokens.extend(SYSTEM_TOKENS)
        for index, message in enumerate(turns):
            if self.separator and index:
                tokens.append(SEPARATOR)
            tokens.extend([ROLE_HEADER[message["role"]], *encode(message["content"]), TURN_END])
        if self.drift and len(turns) > 2:
            # A template that marks the end of a long conversation breaks turn-by-turn equivalence.
            tokens.append(TURN_END)
        if add_generation_prompt:
            if self.rewrite:
                tokens[0] = 0
            if self.generation_header is not None:
                tokens.append(self.generation_header)
        return {"input_ids": tokens} if self.mapping else tokens


class ScheduledTrainingClient(FakeTrainingClient):
    """Report the learning rate SkyRL applied, the metric the trusted driver cross-checks every step."""

    def __init__(self, learning_rate_offset: float = 0.0) -> None:
        super().__init__()
        self.learning_rate_offset = learning_rate_offset
        self.batch_sizes: list[int] = []

    def forward_backward(self, data, loss_fn):
        self.batch_sizes.append(len(data))
        return super().forward_backward(data, loss_fn)

    def optim_step(self, adam):
        result = super().optim_step(adam)
        result.metrics["skyrl.ai/learning_rate"] = adam.learning_rate + self.learning_rate_offset
        return result


def transformers_module(state: SimpleNamespace) -> ModuleType:
    """Serve the fake tokenizer currently selected, and assert the renderer never reaches the network."""
    def from_pretrained(path, local_files_only=False, trust_remote_code=False):
        if not local_files_only:
            raise AssertionError("the trusted renderer must load the tokenizer offline")
        return state.tokenizer

    module = ModuleType("transformers")
    module.AutoTokenizer = SimpleNamespace(from_pretrained=from_pretrained)
    return module


@pytest.fixture
def sdk(monkeypatch):
    """Install the fake tinker SDK, tokenizer, and fingerprint stub so the trusted driver runs offline."""
    state = SimpleNamespace(clients=[], learning_rate_offset=0.0, tokenizer=FakeTokenizer())

    class ServiceClient:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        def create_lora_training_client(self, base_model: str, rank: int) -> ScheduledTrainingClient:
            state.clients.append(ScheduledTrainingClient(state.learning_rate_offset))
            return state.clients[-1]

    modules = fake_modules()
    modules["tinker"].ServiceClient = ServiceClient
    modules["tinker"].types = SDK.types
    modules["transformers"] = transformers_module(state)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sft_perf_driver, "candidate_config_fingerprint", lambda config: FINGERPRINT)
    return state


def model_directory(root: Path) -> tuple[Path, dict[str, str]]:
    """Write the tokenizer files the renderer verifies and return their digests."""
    model = root / "model"
    model.mkdir()
    contents = {"tokenizer.json": '{"version": "1.0"}\n', "tokenizer_config.json": '{"chat_template": "x"}\n'}
    for name, text in contents.items():
        (model / name).write_text(text)
    return model, {name: sha256_file(model / name) for name in contents}


def chat_dataset(digests: dict[str, str], **overrides) -> dict[str, object]:
    """Build the dataset section the HF chat renderer accepts."""
    return {"renderer": "hf_chat_template", "train_on_what": "all_assistant_messages",
            "reduction": "batch_token_mean", "max_length": 64, "tokenizer_files": digests, **overrides}


def shipping_config(root: Path, **workload) -> dict[str, object]:
    """Mirror the shipping SFT contract: chat-template masks, cosine schedule, MTP, full-dataset validation."""
    model, digests = model_directory(root)
    path = root / "messages.jsonl"
    path.write_text("".join(json.dumps(messages(index)) + "\n" for index in range(RECORD_COUNT)))
    return {
        "base_model_name": "fixture-model",
        "model_path": str(model),
        "model_config_sha256": "model-config-sha",
        "api_key": "fixture-key",
        "dataset": chat_dataset(
            digests,
            path=str(path),
            sha256=sha256_file(path),
            datum_sha256="pending",
            start_index=0,
            validation_steps=VALIDATION_STEPS,
        ),
        "workload": {
            "batch_size": BATCH_SIZE,
            "warmup_steps": WARMUP_STEPS,
            "timed_steps": TIMED_STEPS,
            "loss_fn": "cross_entropy",
            "lora_rank": 0,
            "precision": "fp8",
            "adam": dict(ADAM),
            "lr_schedule": {"style": "cosine", "warmup_init": 0, "warmup_steps": WARMUP_STEPS,
                            "min_lr": 1e-6, "total_steps": TOTAL_STEPS},
            "mtp": {"num_layers": 1, "loss": "hard_cross_entropy", "loss_scaling_factor": 0.1,
                    "reduction": "microbatch_token_mean"},
            **workload,
        },
        "gate": {"frozen_trajectories": "/unused", "replay_steps": 8, "replay_batch_size": BATCH_SIZE},
    }


def freeze_dataset(config: dict[str, object]) -> dict[str, object]:
    """Fill the Datum digest and token counts the host contract pins, the way asset freezing does."""
    driver = SFTDriver(ENDPOINT, config)
    datums = driver.build_datums([messages(index) for index in range(RECORD_COUNT)])
    counts = driver.validate_datums(datums)
    config["dataset"]["datum_sha256"] = driver.datum_sha256(datums)
    config["dataset"].update({key: counts[key] for key in ("input_token_count", "supervised_token_count")})
    return config


def run_driver(root: Path, config: dict[str, object]) -> dict[str, object]:
    """Write the profile config, run the trusted driver, and return the summary it published."""
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config))
    sft_perf_driver.main([ENDPOINT, str(root / "out"), str(config_path), "--patch-sha256", PATCH])
    return json.loads((root / "out" / "performance-summary.json").read_text())


def test_shipping_shape_summary_satisfies_the_host_contract(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    original = copy.deepcopy(config)
    summary = run_driver(tmp_path, config)
    manifest = summary["execution_manifest"]
    validation = manifest["dataset_validation"]

    assert config == original, "the driver must not rewrite the frozen profile config"
    assert (summary["warmup_step_count"], summary["timed_step_count"]) == (WARMUP_STEPS, TIMED_STEPS)
    assert summary["timed_step_count"] == config["workload"]["timed_steps"]
    assert len(summary["step_seconds"]) == TIMED_STEPS and all(value >= 0 for value in summary["step_seconds"])
    assert (manifest["forward_backward_count"], manifest["optimizer_update_count"]) == (TOTAL_STEPS, TOTAL_STEPS)
    assert manifest["training_datum_count"] == TOTAL_STEPS * BATCH_SIZE
    assert manifest["candidate_config_sha256"] == FINGERPRINT
    # Every frozen batch is validated, while only the executed prefix is accounted as training volume.
    assert [batch["datum_count"] for batch in validation] == [BATCH_SIZE] * VALIDATION_STEPS
    assert manifest["input_token_count"] == sum(batch["input_token_count"] for batch in validation[:TOTAL_STEPS])
    assert manifest["input_token_count"] < config["dataset"]["input_token_count"]
    assert sum(batch["supervised_token_count"] for batch in validation) == config["dataset"][
        "supervised_token_count"]
    assert [sdk.clients[-1].batch_sizes] == [[BATCH_SIZE] * TOTAL_STEPS]
    assert validate_sft_performance_manifest(summary, config, PATCH) == []


def test_published_learning_rates_follow_the_trusted_schedule(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    workload = config["workload"]
    summary = run_driver(tmp_path, config)
    manifest = summary["execution_manifest"]
    rates = manifest["learning_rates"]

    assert manifest["lr_schedule"] == workload["lr_schedule"] and manifest["mtp"] == workload["mtp"]
    assert rates == [scheduled_adam_params(workload, step)["learning_rate"] for step in range(TOTAL_STEPS)]
    # Cosine warming up from zero: the first update does not move, the peak lands on the warmup step.
    assert rates[0] == 0.0 and rates[WARMUP_STEPS] == workload["adam"]["learning_rate"]
    assert rates[WARMUP_STEPS:] == sorted(rates[WARMUP_STEPS:], reverse=True)
    assert [request.learning_rate for request in sdk.clients[-1].adam_requests] == rates


def test_host_contract_rejects_a_tampered_schedule_or_volume(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    summary = run_driver(tmp_path, config)
    mutations = {
        "learning_rates": lambda data: data["learning_rates"].insert(0, data["learning_rates"].pop()),
        "lr_schedule": lambda data: data["lr_schedule"].update(min_lr=0.0),
        "mtp": lambda data: data["mtp"].update(loss_scaling_factor=1.0),
        "dataset_validation": lambda data: data["dataset_validation"][0].update(datum_count=BATCH_SIZE + 1),
    }
    for field, mutate in mutations.items():
        broken = copy.deepcopy(summary)
        mutate(broken["execution_manifest"])
        failures = validate_sft_performance_manifest(broken, config, PATCH)
        assert failures and field in failures[0], (field, failures)


def test_scored_total_accounts_for_every_published_step_time(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    summary = run_driver(tmp_path, config)

    # The reward is computed from timed_steps_sec, so the per-step evidence beside it must add up.
    assert summary["timed_steps_sec"] >= sum(summary["step_seconds"]) > 0
    assert summary["warmup_steps_sec"] > 0
    assert summary["total_train_steps_sec"] == pytest.approx(
        summary["warmup_steps_sec"] + summary["timed_steps_sec"])
    assert validate_sft_performance_manifest(summary, config, PATCH) == []


@pytest.mark.parametrize("overrides,error", [
    ({"step_seconds": [0.5] * TIMED_STEPS, "timed_steps_sec": 0.5},
     "timed_steps_sec is smaller than the sum of individual step times"),
    ({"timed_steps_sec": 0.0}, "timed_steps_sec is not a positive measurement"),
    ({"timed_steps_sec": "12.0"}, "timed_steps_sec is not a positive measurement"),
    ({"step_seconds": [0.1] * (TIMED_STEPS - 1)}, "step_seconds must hold"),
    ({"step_seconds": [-0.1, *[0.1] * (TIMED_STEPS - 1)]}, "step_seconds must hold"),
    ({"step_seconds": [float("inf"), *[0.1] * (TIMED_STEPS - 1)]}, "step_seconds must hold"),
    ({"step_seconds": sum([0.1] * TIMED_STEPS)}, "step_seconds must hold"),
    ({"warmup_step_count": WARMUP_STEPS - 1}, "warmup_step_count"),
    ({"warmup_step_count": float(WARMUP_STEPS)}, "warmup_step_count"),
])
def test_host_contract_rejects_tampered_step_timing(sdk, tmp_path, overrides, error):
    config = freeze_dataset(shipping_config(tmp_path))
    summary = run_driver(tmp_path, config)
    summary.update(overrides)
    failures = validate_sft_performance_manifest(summary, config, PATCH)
    assert len(failures) == 1 and error in failures[0], failures


@pytest.mark.parametrize("summary,profile,error", [
    ({"step_seconds": []}, {}, "performance summary missing execution_manifest"),
    ({"execution_manifest": {}}, {}, "profile config missing workload/dataset"),
])
def test_host_contract_refuses_a_summary_or_profile_it_cannot_read(summary, profile, error):
    assert validate_sft_performance_manifest(summary, profile, PATCH) == [error]


@pytest.mark.parametrize("section,field", [
    (None, "model_path"),
    (None, "model_config_sha256"),
    ("dataset", "datum_sha256"),
    ("dataset", "input_token_count"),
    ("dataset", "supervised_token_count"),
    ("workload", "timed_steps"),
    ("workload", "precision"),
    ("workload", "adam"),
], ids=["model-path", "model-config-digest", "datum-digest", "frozen-input-tokens",
        "frozen-supervised-tokens", "timed-steps", "precision", "adam"])
def test_a_profile_section_that_owes_this_comparison_a_field_is_named(sdk, tmp_path, section, field):
    """This comparison runs in the host process, once the branch it is scoring has already run.

    The trusted driver refuses a contract that owes its own route a field before the first step, so
    most of these are reached here only by a contract whose performance driver is some other
    module - but the two frozen token counts are read by nothing else at all, and a contract
    declaring neither is one every route of the branch accepts. Read as a bare key error, such a
    contract ends the trial from inside the verifier, after a whole timed window has been paid for,
    as an infrastructure error naming neither the document nor the section; and `max_length`,
    `warmup_steps` and `reduction` are each declared under more than one section of it, so the
    section is named as well as the field.
    """
    config = freeze_dataset(shipping_config(tmp_path))
    summary = run_driver(tmp_path, config)
    (config if section is None else config[section]).pop(field)
    where = "profile config" if section is None else f"profile config {section}"

    assert validate_sft_performance_manifest(summary, config, PATCH) == [
        f"{where} is missing the fields this comparison reads: [{field!r}]"]


def test_no_field_the_host_contract_reads_off_a_profile_section_is_one_it_lets_through():
    """What the required sets are for, read over the module that is handed the compiled contract
    rather than the one that loads it: a field read off a section without a default is a field the
    contract owes, and this is the last reader of it - a run is already paid for by the time a
    missing one is reached, so the check that names it is all the operator gets.

    Read in both directions, so a required field is one this comparison still reads rather than one
    the tuples have outlived. The two image counts are left out of the reading: they are read
    through the same tuple that requires them, under a key this reading cannot resolve, and the
    processor-rendered branch drives them in tests/test_sft_multimodal_driver.py.
    """
    required = {"profile_config": set(CONFIG_FIELDS), "dataset": set(DATASET_FIELDS),
                "workload": set(WORKLOAD_FIELDS)}

    assert {section: sorted(section_fields(HOST_CONTRACT, section)) for section in required} == \
        {section: sorted(fields) for section, fields in required.items()}


def test_optimizer_learning_rate_must_match_the_trusted_schedule(sdk, tmp_path):
    sdk.learning_rate_offset = 1e-12
    config = freeze_dataset(shipping_config(tmp_path))
    with pytest.raises(ValueError, match="trusted scheduler"):
        run_driver(tmp_path, config)


def test_schedule_too_short_fails_before_the_first_step(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    config["workload"]["lr_schedule"]["total_steps"] = TOTAL_STEPS - 1
    with pytest.raises(ValueError, match="exceeds fixed schedule length"):
        run_driver(tmp_path, config)
    assert all(not client.batch_sizes for client in sdk.clients), "no step may run under an unusable schedule"


def test_consistent_epoch_workload_is_published_and_validated(sdk, tmp_path):
    config = freeze_dataset(shipping_config(
        tmp_path, steps_per_epoch=1, warmup_epochs=WARMUP_STEPS, timed_epochs=TIMED_STEPS
    ))
    summary = run_driver(tmp_path, config)
    manifest = summary["execution_manifest"]

    assert (manifest["steps_per_epoch"], manifest["warmup_epochs"], manifest["timed_epochs"]) == (
        1, WARMUP_STEPS, TIMED_STEPS)
    assert validate_sft_performance_manifest(summary, config, PATCH) == []


@pytest.mark.parametrize("epochs", [
    {"steps_per_epoch": 2, "warmup_epochs": 1, "timed_epochs": 1},
    {"warmup_epochs": WARMUP_STEPS, "timed_epochs": TIMED_STEPS},
    {"steps_per_epoch": None, "warmup_epochs": WARMUP_STEPS, "timed_epochs": TIMED_STEPS},
    {"steps_per_epoch": 1, "warmup_epochs": WARMUP_STEPS},
])
def test_partial_or_inconsistent_epoch_workload_is_rejected(sdk, tmp_path, epochs):
    config = freeze_dataset(shipping_config(tmp_path, **epochs))
    with pytest.raises(ValueError, match="Epoch workload"):
        run_driver(tmp_path, config)


def test_chat_template_supervises_assistant_content_without_the_generation_header(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    renderer = HFChatRenderer(str(model), chat_dataset(digests))
    rendered = renderer.render(messages(0))
    weights = rendered["weights"]
    answer = messages(0)["messages"][1]["content"]

    assert len(rendered["model_input"]) == len(rendered["target_tokens"]) == len(weights)
    assert rendered["images"] == []
    # The assistant header is the only assistant token left unsupervised; the end token is supervised.
    header = rendered["target_tokens"].index(ROLE_HEADER["assistant"])
    assert weights[header] == 0.0
    assert weights[:header] == [0.0] * header
    assert weights[header + 1:] == [1.0] * (len(answer) + 1)


def test_mapping_tokenizer_output_renders_identically(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    listed = HFChatRenderer(str(model), chat_dataset(digests)).render(messages(3))
    sdk.tokenizer = FakeTokenizer(mapping=True)
    assert HFChatRenderer(str(model), chat_dataset(digests)).render(messages(3)) == listed


@pytest.mark.parametrize("tokenizer,error", [
    (FakeTokenizer(single=True), "turn-by-turn concatenation"),
    (FakeTokenizer(rewrite=True), "generation prompt altered"),
    (FakeTokenizer(generation_header=None), "missing assistant generation header"),
])
def test_unusable_chat_template_is_rejected_at_construction(sdk, tmp_path, tokenizer, error):
    model, digests = model_directory(tmp_path)
    sdk.tokenizer = tokenizer
    with pytest.raises(ValueError, match=error):
        HFChatRenderer(str(model), chat_dataset(digests))


def test_renderer_requires_its_frozen_semantics_and_tokenizer_files(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    with pytest.raises(ValueError, match="all_assistant_messages/batch_token_mean"):
        HFChatRenderer(str(model), chat_dataset(digests, reduction="mean"))
    with pytest.raises(ValueError, match="tokenizer file SHA mismatch"):
        HFChatRenderer(str(model), chat_dataset({**digests, "tokenizer.json": "0" * 64}))


def test_a_dataset_selecting_this_renderer_and_pinning_no_tokenizer_files_is_named(sdk, tmp_path):
    """No required-field check reaches this block: `tokenizer_files` is read by this renderer
    alone, so a contract selecting it and pinning no digests is a contract no `load_config` refuses.
    Every supervision mask is built with that tokenizer, which is why the renderer verifies the
    files rather than trusting the model directory - and why a section short of them is refused by a
    message naming the section and the renderer's own field, not by a bare key error."""
    model, digests = model_directory(tmp_path)
    dataset = chat_dataset(digests)
    del dataset["tokenizer_files"]

    with pytest.raises(ValueError, match=re.escape(
            "verifier config dataset declares no tokenizer_files")):
        HFChatRenderer(str(model), dataset)
    with pytest.raises(TypeError, match=re.escape(
            "verifier config dataset.tokenizer_files must be a JSON object, not a list")):
        HFChatRenderer(str(model), chat_dataset(digests, tokenizer_files=list(digests)))


@pytest.mark.parametrize("tokenizer,record,dataset,error", [
    (FakeTokenizer(separator=True), messages(0), {}, "assistant header disagrees"),
    (FakeTokenizer(prefix_roles=("system", "user")), messages(0), {}, "system prefix mismatch"),
    (FakeTokenizer(drift=True), {"messages": [*messages(0)["messages"], *messages(1)["messages"]]}, {},
     "turn-by-turn tokenization disagrees"),
    (FakeTokenizer(), {"messages": [{"role": "user", "content": "unanswered"}]}, {},
     "no assistant supervised tokens"),
    (FakeTokenizer(), messages(1), {"max_length": 8}, "exceeds max_length"),
])
def test_malformed_render_is_rejected(sdk, tmp_path, tokenizer, record, dataset, error):
    model, digests = model_directory(tmp_path)
    sdk.tokenizer = tokenizer
    renderer = HFChatRenderer(str(model), chat_dataset(digests, **dataset))
    with pytest.raises(ValueError, match=error):
        renderer.render(record)


def fake_datum(targets: list[int], weights: list[float]):
    """Build the Datum shape the SDK submits, so the trusted validator sees a real request object."""
    tokens = list(range(len(targets)))
    return SDK.types.Datum(
        model_input=SDK.types.ModelInput.from_ints(tokens),
        loss_fn_inputs={
            "target_tokens": SDK.types.TensorData(data=targets, dtype="int64", shape=[len(targets)]),
            "weights": SDK.types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
        },
    )


@pytest.mark.parametrize("targets,weights,error", [
    ([2, 3], [1.0], "length mismatch"),
    ([2, 3], [1.0, -1.0], "negative or non-finite"),
    ([2, 3], [float("inf"), 1.0], "negative or non-finite"),
    ([2, 3], [0.0, 0.0], "no assistant supervised tokens"),
])
def test_malformed_datum_is_rejected_before_training(sdk, tmp_path, targets, weights, error):
    driver = SFTDriver(ENDPOINT, shipping_config(tmp_path))
    with pytest.raises(ValueError, match=error):
        driver.validate_datums([fake_datum(targets, weights)])


def test_non_text_content_is_rejected_by_the_text_renderer(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    renderer = HFChatRenderer(str(model), chat_dataset(digests))
    with pytest.raises(TypeError, match="string content only"):
        renderer.render({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})
