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

import ast
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.guide_tables import driven, named_cases, parsed, reachable_rejections, stem
from verify.resources import payload_dir

sys.path.insert(0, str(payload_dir()))

from sft_train_driver import (
    CONTRACT,
    CONTRACT_KEYS,
    DATASET_KEYS,
    SFTDriver,
    WORKLOAD_KEYS,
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
DRIVER = "verify/training/sft/sft_train_driver.py"
PERF_DRIVER = "verify/training/sft/sft_perf_driver.py"
SUITE = "tests/test_sft_driver_inputs.py"
# The two names a route enters this driver through: the contract check the performance route runs,
# and the constructor both routes build their state with.
ENTRY_POINTS = ("load_config", "SFTDriver.__init__")
# The top-level names the constructor itself reads, which is what makes them refusable on the
# recorder route as well. The other two of `CONTRACT_KEYS` belong to the performance branch - the
# model config digest it fingerprints and the gate block the replay reads - and are checked there.
CONSTRUCTED_FROM = ("dataset", "workload", "model_path", "base_model_name")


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


def written(root: Path, config: dict) -> Path:
    """Freeze one profile config to the file the driver is started with."""
    path = root / "config.json"
    path.write_text(json.dumps(config))
    return path


def test_the_profile_config_the_driver_runs_reads_back_unchanged(tmp_path):
    config = profile_config(tmp_path)
    assert load_config(written(tmp_path, config)) == config


def test_a_document_short_of_the_names_every_run_is_driven_from_lists_what_it_missed(tmp_path):
    """The outermost block is named by the path the driver was started with, and every name it
    missed is listed rather than the first one checked, so one recompile answers all of them."""
    config = profile_config(tmp_path)
    del config["model_config_sha256"]
    del config["gate"]
    path = written(tmp_path, config)

    with pytest.raises(ValueError, match=re.escape(
            f"{path} is missing fields ['model_config_sha256', 'gate']")):
        load_config(path)


@pytest.mark.parametrize("mutate,error", [
    (lambda config: config.update(dataset=[{"path": "x"}]), "dataset must be a JSON object, not a list"),
    (lambda config: config.update(workload=4), "workload must be a JSON object, not a int"),
    (lambda config: config["dataset"].pop("datum_sha256"), r"dataset is missing fields \['datum_sha256'\]"),
    (lambda config: config["workload"].pop("adam"), r"workload is missing fields \['adam'\]"),
    (lambda config: config["workload"].pop("precision"), r"workload is missing fields \['precision'\]"),
    (lambda config: config["workload"].update(loss_fn="mse"), "workload.loss_fn must be cross_entropy"),
], ids=[
    "a_dataset_section_written_as_a_list_of_sections",
    "a_workload_section_written_as_a_scalar",
    "a_dataset_section_short_of_a_digest_the_replay_window_is_pinned_by",
    "a_workload_short_of_the_adam_block_every_update_is_applied_with",
    "a_workload_short_of_the_precision_the_performance_manifest_reports",
    "a_workload_asking_for_an_objective_the_trusted_side_cannot_recompute",
])
def test_an_unreadable_profile_config_is_rejected(tmp_path, mutate, error):
    config = profile_config(tmp_path)
    mutate(config)
    with pytest.raises((TypeError, ValueError), match=error):
        load_config(written(tmp_path, config))


def test_a_profile_config_that_is_not_an_object_is_rejected(tmp_path):
    """The file is the outermost block, and is refused in the words every block inside it is: the
    path the driver was started with, and the shape that path held where an object belongs."""
    path = written(tmp_path, ["dataset", "workload"])
    with pytest.raises(TypeError, match=re.escape(f"{path} must be a JSON object, not a list")):
        load_config(path)


def test_every_top_level_name_the_constructor_reads_is_refused_without_the_contract_check(
        cookbook, tmp_path):
    """The recorder of a frozen curve asset reads the configuration file itself and builds a driver
    out of it, so `load_config` never ran and being a name every SFT contract must declare is not by
    itself a promise this route was handed it. Read as bare key errors, these four arrive naming the
    key and nothing about the document it is missing from - two of them only after the renderer has
    been built - while the branch is already holding a cluster."""
    assert set(CONSTRUCTED_FROM) <= set(CONTRACT_KEYS), (
        "the constructor reads top-level names the contract check requires, not names of its own")

    for name in CONSTRUCTED_FROM:
        config = profile_config(tmp_path)
        del config[name]
        with pytest.raises(ValueError, match=re.escape(f"{CONTRACT} declares no {name}")):
            SFTDriver(ENDPOINT, config)


def test_a_section_the_constructor_cannot_read_key_by_key_is_named_rather_than_subscripted(
        cookbook, tmp_path):
    config = profile_config(tmp_path)
    config["dataset"] = [{"renderer": "fixture"}]

    with pytest.raises(TypeError, match=re.escape(
            f"{CONTRACT} dataset must be a JSON object, not a list")):
        SFTDriver(ENDPOINT, config)


def test_every_section_field_the_constructor_reads_is_named_with_the_section_it_belongs_to(
        cookbook, tmp_path):
    """The same route, one level down: the renderer the driver selects, the supervision target the
    cookbook renderer is built with, and the LoRA rank the training client is created at are read
    off their sections during construction. Each field name belongs to more than one block of a
    compiled configuration, so the section is in the message beside it."""
    for section, field in (("dataset", "renderer"), ("dataset", "train_on_what"),
                           ("workload", "lora_rank")):
        config = profile_config(tmp_path)
        del config[section][field]
        with pytest.raises(ValueError, match=re.escape(
                f"{CONTRACT} {section} declares no {field}")):
            SFTDriver(ENDPOINT, config)


def test_the_dataset_fields_a_window_is_built_with_are_named_rather_than_handed_over_positionally(
        cookbook, tmp_path):
    """`build_datums` is reached by both routes, and the cookbook renderer takes these two as
    positional arguments - a length and a reduction - so a section short of either would fail inside
    the renderer, naming neither the field nor the section it was owed by."""
    for field in ("max_length", "reduction"):
        config = profile_config(tmp_path)
        driver = SFTDriver(ENDPOINT, config)
        del config["dataset"][field]
        with pytest.raises(ValueError, match=re.escape(
                f"{CONTRACT} dataset declares no {field}")):
            driver.build_datums(load_records(Path(config["dataset"]["path"])))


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


# --- What the refusals above are worded for ------------------------------------------------------


def section_fields(module: str, section: str) -> set[str]:
    """Return the fields one module reads off a configuration section by name and with no default.

    By the name the section is bound to, local or attribute, which is how this route writes every
    one of these reads. A key resolved from a variable is left out because no reading here can say
    which field it names, and so is one reached through `.get` or guarded by a membership test:
    those are the optional fields, and the point of this reading is the ones that are not.
    """
    found: set[str] = set()
    for node in ast.walk(parsed(module)):
        if (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
                and section in (getattr(node.value, "id", None), getattr(node.value, "attr", None))):
            found.add(node.slice.value)
    return found


def test_no_field_this_route_reads_off_a_contract_section_is_one_the_check_lets_through():
    """What the required sets are for: a field read without a default is a field the contract owes,
    and the check that reads them back is the only place a run is refused before it is paid for. A
    field read by one of these modules and required by neither set reaches an operator as a bare key
    error - which is how `workload.precision`, reported by every performance manifest and required
    by nothing, would have ended a branch after its timed window rather than before its first step.

    Read over the modules where these names are the contract's own sections. The host contract reads
    a `dataset` block off the performance manifest under the same name, and the multimodal renderer
    reads the processor digests that only its own renderer selects - the way the chat renderer reads
    `dataset.tokenizer_files`, which is named at the read instead of required of every contract."""
    required = {"dataset": set(DATASET_KEYS), "workload": set(WORKLOAD_KEYS)}
    unrequired = {f"{module} {section}": sorted(section_fields(module, section) - fields)
                  for module in (DRIVER, PERF_DRIVER) for section, fields in required.items()}

    assert {name: fields for name, fields in unrequired.items() if fields} == {}, (
        "every field these modules read off a contract section without a default is required of "
        "the section by CONTRACT_KEYS, DATASET_KEYS, or WORKLOAD_KEYS"
    )
    # Read in both directions, so a required field is one some route needs rather than one the
    # tuples have outlived: the manifest reports the whole workload the branch was scored under.
    assert section_fields(PERF_DRIVER, "workload") == set(WORKLOAD_KEYS)


def test_every_refusal_a_configuration_meets_before_the_first_step_is_driven_by_a_named_case():
    """What an operator holds when one of these arrives is the compiled configuration and nothing
    else: no step has run, no artifact of the branch exists, and the driver log is the only receipt.
    Each refusal is therefore driven above by a case named for the contract defect it plants, read
    back against the refusals the two entry points reach, so a reworded or newly added one cannot
    ship undriven. The refusals of a run that is already stepping are not read here - those are
    reached with a trial to triage from, which is what the troubleshooting tables are for."""
    found = driven(reachable_rejections(DRIVER, ENTRY_POINTS), named_cases(SUITE))

    assert found.read, f"{DRIVER} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}
