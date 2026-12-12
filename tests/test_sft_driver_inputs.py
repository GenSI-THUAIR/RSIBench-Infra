"""Hold the trusted SFT driver to the inputs it accepts and the rejections it names.

`sft_train_driver` is the trusted side of every SFT run: it loads the frozen dataset, reads the
profile config, selects the replayed window, and validates what the engine answers. Each refusal
below is reachable from a malformed contract, a damaged dataset, or a misbehaving engine, so each
one is driven here against deterministic doubles. The Parquet loader is included because the
shipping MiMo FP8 contract freezes its dataset as Parquet; `pyarrow` is not a repository
dependency, so the loader is driven through a double that preserves the two calls it makes.

Example: python -m pytest tests/test_sft_driver_inputs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from verify.resources import payload_dir

sys.path.insert(0, str(payload_dir()))

from sft_train_driver import (
    SFTDriver,
    datum_payload,
    load_config,
    load_performance_datums,
    load_records,
    sha256_file,
    tensor_values,
)

from test_sft_train_driver import ADAM, FakeDatum, FakeModelInput, FakeTensor, FakeTrainingClient, fake_modules, messages

BATCH_SIZE = 2
RECORD_COUNT = 4
ENDPOINT = "http://fixture:8000"


@pytest.fixture
def cookbook(monkeypatch):
    """Install the tinker-cookbook doubles so the trusted driver renders Datums offline."""
    for name, module in fake_modules().items():
        monkeypatch.setitem(sys.modules, name, module)


class FakeTable:
    """The only part of a pyarrow table the trusted loader touches."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows

    def to_pylist(self) -> list[dict]:
        return [dict(row) for row in self.rows]


@pytest.fixture
def parquet(monkeypatch):
    """Return a writer for Parquet rows, served back through a double for `read_table`."""
    module = ModuleType("pyarrow.parquet")
    module.read_table = lambda path: FakeTable(json.loads(Path(path).read_text()))
    package = ModuleType("pyarrow")
    package.parquet = module
    monkeypatch.setitem(sys.modules, "pyarrow", package)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", module)

    def write(root: Path, rows: list[dict]) -> Path:
        path = root / "train.parquet"
        path.write_text(json.dumps(rows))
        return path

    return write


class FixtureService:
    """Hand the driver the training client a test selected instead of dialing an endpoint."""

    def __init__(self, client: FakeTrainingClient) -> None:
        self.client = client

    def create_lora_training_client(self, base_model: str, rank: int) -> FakeTrainingClient:
        return self.client


class MisbehavingClient(FakeTrainingClient):
    """Return the forward or optimizer response an engine must never be scored on."""

    def __init__(self, fault: str) -> None:
        super().__init__()
        self.fault = fault

    def forward_backward(self, data, loss_fn):
        output = super().forward_backward(data, loss_fn)
        if self.fault == "datum_count":
            output.loss_fn_outputs = output.loss_fn_outputs[:-1]
        elif self.fault == "outputs_shape":
            output.loss_fn_outputs = {"logprobs": FakeTensor([0.0], "float32", [1])}
        elif self.fault == "missing_logprobs":
            output.loss_fn_outputs = [{"loss": FakeTensor([0.0], "float32", [1])} for _ in data]
        elif self.fault == "short_logprobs":
            for entry in output.loss_fn_outputs:
                entry["logprobs"].data = entry["logprobs"].data[:-1]
        elif self.fault == "nonfinite_logprobs":
            for entry in output.loss_fn_outputs:
                entry["logprobs"].data[0] = float("nan")
        elif self.fault == "overflowing_logprobs":
            # Every value stays finite, yet the weighted sum the trusted driver computes cannot.
            for entry in output.loss_fn_outputs:
                entry["logprobs"].data = [1e308] * len(entry["logprobs"].data)
        return output

    def optim_step(self, adam):
        result = super().optim_step(adam)
        if self.fault == "metrics_shape":
            result.metrics = [("skyrl.ai/grad_norm", 0.5)]
        elif self.fault == "nonfinite_metrics":
            result.metrics["skyrl.ai/grad_norm"] = float("inf")
        elif self.fault == "no_metrics":
            result.metrics = None
        return result


def write_jsonl(root: Path, count: int = RECORD_COUNT) -> Path:
    """Freeze a JSONL dataset of chat records, the shape the loader accepts without Parquet."""
    path = root / "messages.jsonl"
    path.write_text("".join(json.dumps(messages(index)) + "\n" for index in range(count)))
    return path


def profile_config(root: Path, *, path: Path | None = None, dataset=None, workload=None) -> dict:
    """Build the smallest profile config the tinker-cookbook renderer route accepts."""
    data = write_jsonl(root) if path is None else path
    return {
        "base_model_name": "fixture-model",
        "model_path": "/fixture",
        "model_config_sha256": "model-config-sha",
        "dataset": {
            "path": str(data),
            "sha256": sha256_file(data),
            "datum_sha256": "pending",
            "renderer": "fixture",
            "train_on_what": "all_assistant_messages",
            "reduction": "mean",
            "max_length": 16,
            **(dataset or {}),
        },
        "workload": {
            "batch_size": BATCH_SIZE,
            "warmup_steps": 1,
            "timed_steps": 1,
            "lora_rank": 0,
            "loss_fn": "cross_entropy",
            "precision": "bf16",
            "adam": dict(ADAM),
            **(workload or {}),
        },
        "gate": {"frozen_trajectories": "/unused", "replay_steps": 8, "replay_batch_size": BATCH_SIZE},
    }


def frozen_driver(root: Path, *, client: FakeTrainingClient | None = None, **overrides) -> SFTDriver:
    """Return a driver whose config pins the Datum digest of the dataset it was built from."""
    config = profile_config(root, **overrides)
    service = FixtureService(client) if client is not None else None
    driver = SFTDriver(ENDPOINT, config, service_client=service)
    records = load_records(Path(config["dataset"]["path"]))
    config["dataset"]["datum_sha256"] = driver.datum_sha256(driver.build_datums(records))
    return driver


def test_parquet_rows_load_like_their_jsonl_twin(parquet, tmp_path):
    records = [messages(index) for index in range(RECORD_COUNT)]

    assert load_records(parquet(tmp_path, records)) == records
    # A frozen dataset may JSON-encode the messages column to keep mixed content types intact.
    encoded = [{"messages": json.dumps(record["messages"])} for record in records]
    assert load_records(parquet(tmp_path, encoded)) == records
    assert load_records(write_jsonl(tmp_path)) == records


def test_a_parquet_dataset_drives_the_window_like_a_jsonl_one(cookbook, parquet, tmp_path):
    records = [messages(index) for index in range(RECORD_COUNT)]
    data = parquet(tmp_path, [{"messages": json.dumps(record["messages"])} for record in records])
    config = profile_config(tmp_path, path=data)
    driver = SFTDriver(ENDPOINT, config)
    config["dataset"]["datum_sha256"] = driver.datum_sha256(driver.build_datums(records))

    batches, counts = load_performance_datums(driver)

    assert [len(batch) for batch in batches] == [BATCH_SIZE] * (RECORD_COUNT // BATCH_SIZE)
    assert counts["datum_count"] == RECORD_COUNT


@pytest.mark.parametrize("rows,error", [
    ([{"text": "no messages column"}], r"train\.parquet:1 must contain a messages column"),
    ([{"messages": "{not json"}], r"train\.parquet:1 messages is not valid JSON"),
    ([{"messages": 7}], r"train\.parquet:1 messages must be a list or JSON-encoded list"),
    ([messages(0), {"messages": json.dumps({"role": "user"})}],
     r"train\.parquet:2 messages must be a list or JSON-encoded list"),
    ([{"messages": json.dumps([{"role": "user", "content": "q"}, "answer"])}],
     r"train\.parquet:1 messages\[1\] must be a conversation turn, not a str"),
])
def test_a_malformed_parquet_row_is_named(parquet, tmp_path, rows, error):
    with pytest.raises((TypeError, ValueError), match=error):
        load_records(parquet(tmp_path, rows))


@pytest.mark.parametrize("line,error", [
    ("{not json", r"messages\.jsonl:3 is not valid JSON"),
    (json.dumps({"messages": {"role": "user"}}), r"messages\.jsonl:3 must contain a messages list"),
    (json.dumps(["messages"]), r"messages\.jsonl:3 must contain a messages list"),
])
def test_a_malformed_jsonl_line_is_named(tmp_path, line, error):
    path = tmp_path / "messages.jsonl"
    path.write_text(f"{json.dumps(messages(0))}\n\n{line}\n{json.dumps(messages(1))}\n")
    with pytest.raises((TypeError, ValueError), match=error):
        load_records(path)


def turns(*conversation: object) -> str:
    """Return one JSONL record carrying exactly the turns a case hands it."""
    return json.dumps({"messages": list(conversation)})


@pytest.mark.parametrize("record,error", [
    (turns({"content": "who asked?"}), r"messages\[0\] is missing conversation fields \['role'\]"),
    (turns({"role": "user"}), r"messages\[0\] is missing conversation fields \['content'\]"),
    (turns({}), r"messages\[0\] is missing conversation fields \['role', 'content'\]"),
    (turns({"role": "user", "content": "q"}, ["answer"]),
     r"messages\[1\] must be a conversation turn, not a list"),
    (turns({"role": "user", "content": [{"type": "text", "text": "q"}, "pixels"]}),
     r"messages\[0\] content\[1\] must be a content part, not a str"),
    (turns({"role": "user", "content": [{"text": "q"}]}),
     r"messages\[0\] content\[0\] is missing content fields \['type'\]"),
    (turns({"role": "user", "content": [{"type": "image"}]}),
     r"messages\[0\] content\[0\] is missing content fields \['image'\]"),
])
def test_a_turn_a_renderer_cannot_read_is_named_with_its_row(tmp_path, record, error):
    """Both renderers index this skeleton, and neither knows which row a turn came from. A record
    that is missing a key one of them reads a turn by would otherwise reach an operator as a bare
    `KeyError` - in the performance branch while a cluster is already held - so the loader that
    still knows the row rejects it, naming the row, the turn, and the content part."""
    path = tmp_path / "messages.jsonl"
    path.write_text(f"{json.dumps(messages(0))}\n{record}\n")
    with pytest.raises((TypeError, ValueError), match=rf"messages\.jsonl:2 {error}"):
        load_records(path)


@pytest.mark.parametrize("content,shape", [
    ({"text": "describe it"}, "dict"),
    (None, "NoneType"),
    (7, "int"),
    (True, "bool"),
])
def test_a_turn_whose_content_is_neither_text_nor_parts_is_named(tmp_path, content, shape):
    """Each renderer reads one content shape and nothing else - the text renderer a string, the
    processor renderer a list of parts - so a turn carrying anything else is trainable by neither.
    The text renderer does name such a turn, but the processor renderer skips what it cannot index
    and would refuse the record only at the end, for carrying no images, naming no turn at all. The
    loader, which still knows the row, names the row, the turn, and the shape it found."""
    record = json.dumps({"messages": [{"role": "user", "content": content},
                                      {"role": "assistant", "content": "a fixture"}]})
    path = tmp_path / "messages.jsonl"
    path.write_text(f"{json.dumps(messages(0))}\n{record}\n")
    with pytest.raises(TypeError, match=rf"messages\.jsonl:2 messages\[0\] content must be text or "
                                        rf"a list of content parts, not a {shape}$"):
        load_records(path)


def test_a_parquet_row_whose_content_is_a_struct_is_named(parquet, tmp_path):
    """The same shape arrives on the Parquet side from a converted dataset: a content column read
    back as a struct becomes a mapping, which the row-wise loader names by its row."""
    rows = [{"messages": json.dumps([{"role": "user", "content": {"text": "describe it"}},
                                     {"role": "assistant", "content": "a fixture"}])}]
    with pytest.raises(TypeError, match=r"train\.parquet:1 messages\[0\] content must be text"):
        load_records(parquet(tmp_path, rows))


def test_a_record_the_renderers_read_survives_the_skeleton_check(tmp_path):
    """The other direction: the loader holds turns to what the renderers read and nothing more, so
    the keys a frozen dataset carries beside them - a tool name, an image part's own metadata, a
    text part - stay in the record the renderer is handed."""
    record = {"messages": [
        {"role": "user", "name": "asker", "content": [
            {"type": "text", "text": "what is in this image?"},
            {"type": "image", "image": "data:image/png;base64,AAA=", "detail": "high"},
        ]},
        {"role": "assistant", "content": "a fixture"},
    ]}
    path = tmp_path / "messages.jsonl"
    path.write_text(f"{json.dumps(record)}\n")
    assert load_records(path) == [record]


def test_blank_jsonl_lines_are_skipped_without_shifting_line_numbers(tmp_path):
    path = tmp_path / "messages.jsonl"
    path.write_text(f"\n{json.dumps(messages(0))}\n\n{json.dumps(messages(1))}\n")
    assert load_records(path) == [messages(0), messages(1)]


def test_the_profile_config_the_driver_runs_reads_back_unchanged(tmp_path):
    config = profile_config(tmp_path)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    assert load_config(path) == config


@pytest.mark.parametrize("mutate,error", [
    (lambda config: config.pop("model_config_sha256"), r"missing fields \['model_config_sha256'\]"),
    (lambda config: config.update(dataset=[{"path": "x"}]), "dataset must be a JSON object, not a list"),
    (lambda config: config.update(workload=4), "workload must be a JSON object, not a int"),
    (lambda config: config["dataset"].pop("datum_sha256"), r"dataset missing fields \['datum_sha256'\]"),
    (lambda config: config["workload"].pop("adam"), r"workload missing fields \['adam'\]"),
    (lambda config: config["workload"].update(loss_fn="mse"), "workload.loss_fn must be cross_entropy"),
])
def test_an_unreadable_profile_config_is_rejected(tmp_path, mutate, error):
    config = profile_config(tmp_path)
    mutate(config)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises((TypeError, ValueError), match=error):
        load_config(path)


def test_a_profile_config_that_is_not_an_object_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(["dataset", "workload"]))
    with pytest.raises(TypeError, match="must be a JSON object"):
        load_config(path)


class FakeArray:
    """A tensor that hands out its values only through tolist(), the way an array does."""

    def __init__(self, values: list[int]) -> None:
        self.values = values

    def tolist(self) -> list[int]:
        return list(self.values)


def test_a_tensor_is_read_through_tolist():
    assert tensor_values(FakeTensor(FakeArray([10, 11]), "int64", [2])) == [10.0, 11.0]


@pytest.mark.parametrize("data", ["10,11", 11, None])
def test_anything_but_a_one_dimensional_tensor_is_rejected(data):
    with pytest.raises(TypeError, match="expected 1D tensor"):
        tensor_values(FakeTensor(data, "int64", [1]))


def test_a_datum_without_mapped_loss_inputs_is_rejected():
    datum = FakeDatum(FakeModelInput([1, 10]), [("target_tokens", [10, 11])])
    with pytest.raises(TypeError, match="loss_fn_inputs must be a mapping"):
        datum_payload(datum)


@pytest.mark.parametrize("fault,error", [
    ("datum_count", "forward returned datum count disagrees with request"),
    ("outputs_shape", "forward returned datum count disagrees with request"),
    ("missing_logprobs", "forward output missing logprobs"),
    ("short_logprobs", "logprobs: expected_length=2, actual_length=1"),
    ("nonfinite_logprobs", "nonfinite_count=1"),
    ("overflowing_logprobs", "forward logprobs overflow the trusted loss"),
    ("metrics_shape", "optim_step.metrics must be a mapping"),
    ("nonfinite_metrics", "optim_step.metrics contains non-finite values"),
])
def test_a_misbehaving_engine_response_is_rejected(cookbook, tmp_path, fault, error):
    driver = frozen_driver(tmp_path, client=MisbehavingClient(fault))
    batches, _ = load_performance_datums(driver)
    with pytest.raises((TypeError, ValueError), match=error):
        driver.accumulated_update(batches[:1])


def test_an_engine_that_reports_no_metrics_still_completes_a_step(cookbook, tmp_path):
    driver = frozen_driver(tmp_path, client=MisbehavingClient("no_metrics"))
    batches, _ = load_performance_datums(driver)

    step = driver.accumulated_update(batches[:1])

    assert (step["batch_count"], step["datum_count"]) == (1, BATCH_SIZE)
    assert "learning_rate" not in step, "a workload without lr_schedule publishes no rate"


def test_a_batch_without_positive_weights_cannot_be_scored(cookbook, tmp_path):
    driver = frozen_driver(tmp_path)
    datum = FakeDatum(FakeModelInput([1, 10]), {
        "target_tokens": FakeTensor([10, 11], "int64", [2]),
        "weights": FakeTensor([0.0, 0.0], "float32", [2]),
    })
    with pytest.raises(ValueError, match="no positive loss weights"):
        driver.accumulated_update([[datum]])


def test_a_batch_whose_weights_are_not_a_number_cannot_be_scored(cookbook, tmp_path):
    """A weight that is not a number passes the positive-total test, so the loss must refuse it."""
    driver = frozen_driver(tmp_path)
    datum = FakeDatum(FakeModelInput([1, 10]), {
        "target_tokens": FakeTensor([10, 11], "int64", [2]),
        "weights": FakeTensor([0.0, float("nan")], "float32", [2]),
    })
    with pytest.raises(ValueError, match="compute_mean_nll returned non-finite value"):
        driver.accumulated_update([[datum]])


def test_a_damaged_frozen_dataset_is_rejected(cookbook, tmp_path):
    driver = frozen_driver(tmp_path)
    Path(str(driver.dataset["path"])).write_text(json.dumps(messages(9)) + "\n")
    with pytest.raises(ValueError, match="dataset SHA256 mismatch"):
        load_performance_datums(driver)


@pytest.mark.parametrize("dataset,workload,error", [
    ({"validation_steps": 1}, {}, "sft_validation_steps must be a positive integer"),
    ({"validation_steps": 2.0}, {}, "sft_validation_steps must be a positive integer"),
    ({"start_index": -1}, {}, "start_index must be a non-negative integer, not -1"),
    ({"start_index": 1.0}, {}, "start_index must be a non-negative integer, not 1.0"),
    ({"start_index": True}, {}, "start_index must be a non-negative integer, not True"),
    ({}, {"timed_steps": 2}, "does not have enough records"),
])
def test_an_unusable_replay_window_is_rejected(cookbook, tmp_path, dataset, workload, error):
    driver = frozen_driver(tmp_path, dataset=dataset, workload=workload)
    with pytest.raises(ValueError, match=error):
        load_performance_datums(driver)


def test_a_later_start_index_selects_a_later_window(cookbook, tmp_path):
    # Records of increasing turn counts, so a Datum digest tells one window from another.
    records = [{"messages": messages(index)["messages"] * (index + 1)}
               for index in range(RECORD_COUNT + BATCH_SIZE)]
    path = tmp_path / "messages.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    config = profile_config(tmp_path, path=path, dataset={"start_index": BATCH_SIZE})
    driver = SFTDriver(ENDPOINT, config)
    window = records[BATCH_SIZE : BATCH_SIZE + RECORD_COUNT]
    config["dataset"]["datum_sha256"] = driver.datum_sha256(driver.build_datums(window))

    batches, counts = load_performance_datums(driver)

    assert counts["datum_count"] == RECORD_COUNT
    assert [len(batch) for batch in batches] == [BATCH_SIZE] * (RECORD_COUNT // BATCH_SIZE)
    # The digest pins the window, so the default start would not have satisfied this contract.
    assert driver.datum_sha256(driver.build_datums(records[:RECORD_COUNT])) != config["dataset"]["datum_sha256"]
    # A window must fit entirely after its start; what is left of the dataset is not enough.
    config["dataset"]["start_index"] = BATCH_SIZE + 1
    with pytest.raises(ValueError, match="does not have enough records"):
        load_performance_datums(driver)
