"""Verify the train-curve/1 recorder freezes the window its dataset pins and refuses the rest.

`scripts/calibration/train_record_curve.py` is the operator entry point that produces the frozen and
reference assets a later admission round binds into `tasks/train-mimo-7b-sft-fp8`: it renders the
frozen SFT window, writes `curve-frozen.json`, replays it against a clean endpoint, and publishes
`curve-signals.json` beside an `admission=unadmitted` `curve-reference.json`. A recorder that froze
the wrong records would still produce a self-consistent asset set, because every downstream check
compares datum digests against the asset itself, so this module drives the recorder offline over a
renderer stand-in whose tokens name the record they came from: the replay window it must resolve the
same way the trusted performance driver does, the datasets and windows it names as unusable before it
asks for a training client, and the invocations it refuses before it creates the output directory it
was told to record into.

Example: python -m pytest tests/test_train_record_curve.py
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from verify.resources import payload_module

protocol = payload_module("train_curve_protocol.py")
sft_driver = payload_module("sft_train_driver.py")

from scripts.calibration import train_record_curve as recorder
from test_sft_multimodal import SDK as MULTIMODAL_SDK
from test_train_curve_driver import GRAD_NORMS, PATCH_SHA, Engine, Service, curve_config, frozen_for, write_asset
from tests.guide_tables import driven, named_cases, rejections, stem

ENDPOINT = "http://fixture:8000"
RECORDER = "scripts/calibration/train_record_curve.py"
SUITE = "tests/test_train_record_curve.py"
# The recorder replays what it captures, so the SDK double needs both the chunked ModelInput the
# renderer builds and the optimizer parameters the replay submits.
SDK = SimpleNamespace(types=SimpleNamespace(**vars(MULTIMODAL_SDK.types),
                                           AdamParams=lambda **fields: SimpleNamespace(**fields)))


class StubRenderer:
    """Renderer stand-in rendering one supervised sample per record, keyed by the record's position.

    The tokens carry the record index so a frozen asset says which records were rendered into it;
    a tokenizer-backed renderer would make every record of the fixture look alike.
    """

    def __init__(self, model_path: str, dataset):
        self.model_path, self.dataset = model_path, dataset

    def render(self, record):
        index = int(record["messages"][0]["content"].split()[-1])
        tokens = [10 + index, 11 + index, 12 + index, 13 + index]
        return {"model_input": tokens[:-1], "target_tokens": tokens[1:],
                "weights": [0.0, 1.0, 1.0], "images": []}


def install_doubles(monkeypatch) -> None:
    """Stand in for the Tinker SDK, the tokenizer-backed renderer, and an operator credential."""
    monkeypatch.setitem(sys.modules, "tinker", SDK)
    monkeypatch.setattr(sft_driver, "HFChatRenderer", StubRenderer)
    monkeypatch.setenv("TINKER_API_KEY", "operator-provided-key")


def connect(monkeypatch, engine: Engine | None = None) -> tuple[Service, list[str]]:
    """Patch the recorder transport so a run reaches the engine double, recording each connection."""
    service = Service(Engine() if engine is None else engine)
    opened: list[str] = []

    @contextlib.contextmanager
    def curve_service(endpoint):
        opened.append(endpoint)
        yield service

    monkeypatch.setattr(recorder, "curve_service", curve_service)
    return service, opened


def recording_config(tmp_path: Path, *, record_count: int = 4, **dataset_overrides) -> dict:
    """A recorder configuration bound to a JSONL dataset the renderer stand-in can identify."""
    config = curve_config("sft")
    path = tmp_path / "curve-fixture.jsonl"
    path.write_text("".join(json.dumps(
        {"messages": [{"role": "user", "content": f"question {index}"},
                      {"role": "assistant", "content": f"answer {index}"}]}) + "\n"
        for index in range(record_count)))
    config["dataset"].update(path=str(path), sha256=sft_driver.sha256_file(path), **dataset_overrides)
    config["gate_policy"]["identity"]["workload_sha256"] = protocol.workload_fingerprint(config)
    return config


def write_config(tmp_path: Path, config: dict) -> Path:
    """Persist the standalone gate-profile copy the recorder is pointed at."""
    path = tmp_path / "gate-profile.json"
    path.write_text(json.dumps(config))
    return path


# --- freezing the replay window -------------------------------------------------------------


def test_capture_freezes_the_scheduled_window_in_dataset_order(tmp_path, monkeypatch):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path)
    service = Service(Engine())

    client, identity, schedule, batches = recorder.capture_sft(ENDPOINT, config, service, tmp_path)

    # The recorder trains every parameter: rank 0 is a full-parameter client, not a LoRA adapter.
    assert client is service.engine
    assert service.requests == [{"base_model": config["base_model_name"], "rank": 0}]
    assert [[item["id"] for item in batch] for batch in batches] == [
        ["batch-0/datum-0", "batch-0/datum-1"], ["batch-1/datum-0", "batch-1/datum-1"]]
    assert [[item["model_input"] for item in batch] for batch in batches] == [
        [[10, 11, 12], [11, 12, 13]], [[12, 13, 14], [13, 14, 15]]]
    # The asset `main` assembles from the capture validates as the frozen contract, with the batch
    # token mean the shipping reduction declares rather than a per-sample mean.
    frozen = protocol.Frozen.model_validate({
        "schema": "train-curve-frozen/1", "identity": identity.model_dump(),
        "schedule": schedule.model_dump(), "batches": batches})
    assert [sum(sum(item.weights) for item in batch) for batch in frozen.batches] == pytest.approx([1.0, 1.0])
    # Cross-entropy reads targets and weights only; the sampled anchors stay off an SFT asset.
    assert all(item.logprobs == [] and item.advantages == []
               for batch in frozen.batches for item in batch)


def test_capture_starts_the_window_at_the_index_the_dataset_pins(tmp_path, monkeypatch):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path, record_count=6, start_index=2)

    _, _, _, batches = recorder.capture_sft(ENDPOINT, config, Service(Engine()), tmp_path)

    # Record i renders tokens starting at 10 + i, so the frozen window names its own first record.
    assert [[item["model_input"][0] for item in batch] for batch in batches] == [[12, 13], [14, 15]]
    # The recorder and the performance branch resolve the same first record of the same dataset.
    assert sft_driver.start_index(config["dataset"]) == 2


@pytest.mark.parametrize("value", [1.0, True, "2", -1, None])
def test_capture_refuses_a_start_index_the_trusted_driver_would_reject(tmp_path, monkeypatch, value):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path, record_count=6, start_index=value)
    service = Service(Engine())

    with pytest.raises(ValueError) as recorded:
        recorder.capture_sft(ENDPOINT, config, service, tmp_path)
    with pytest.raises(ValueError) as trusted:
        sft_driver.start_index(config["dataset"])

    # One rule, one message: a start index the gate run would refuse never reaches a frozen asset,
    # and a coerced one never silently swaps the window the reference was recorded over.
    assert str(recorded.value) == str(trusted.value)
    assert "dataset.start_index must be a non-negative integer" in str(recorded.value)
    assert service.requests == []


def test_capture_refuses_a_dataset_whose_bytes_drifted_from_the_pinned_digest(tmp_path, monkeypatch):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path)
    path = Path(config["dataset"]["path"])
    path.write_text(path.read_text() + json.dumps(
        {"messages": [{"role": "user", "content": "question 4"},
                      {"role": "assistant", "content": "answer 4"}]}) + "\n")
    service = Service(Engine())

    with pytest.raises(ValueError, match="dataset SHA256 mismatch"):
        recorder.capture_sft(ENDPOINT, config, service, tmp_path)
    assert service.requests == []


@pytest.mark.parametrize("record_count,start", [(3, 0), (5, 2)])
def test_capture_refuses_a_window_the_schedule_cannot_fill(tmp_path, monkeypatch, record_count, start):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path, record_count=record_count, start_index=start)
    service = Service(Engine())

    with pytest.raises(ValueError, match="does not have enough records"):
        recorder.capture_sft(ENDPOINT, config, service, tmp_path)
    # The window is resolved before the recorder asks for a training client, so a dataset that
    # cannot fill the schedule is named without occupying the endpoint it was pointed at.
    assert service.requests == []


def test_frozen_datum_carries_the_sampled_anchors_only_when_the_datum_declares_them():
    def datum(**extra):
        inputs = {"target_tokens": SDK.types.TensorData(data=[11, 12, 13], dtype="int64", shape=[3]),
                  "weights": SDK.types.TensorData(data=[0.0, 0.25, 0.25], dtype="float32", shape=[3]),
                  **extra}
        return SDK.types.Datum(model_input=SDK.types.ModelInput.from_ints([10, 11, 12]),
                               loss_fn_inputs=inputs)

    supervised = recorder.frozen_from_datum("batch-0/datum-0", datum())
    assert supervised == {"id": "batch-0/datum-0", "model_input": [10, 11, 12],
                          "target_tokens": [11, 12, 13], "weights": [0.0, 0.25, 0.25]}
    sampled = recorder.frozen_from_datum("batch-0/datum-1", datum(
        logprobs=SDK.types.TensorData(data=[0.0, -0.25, -0.5], dtype="float32", shape=[3]),
        advantages=SDK.types.TensorData(data=[0.0, 0.5, 0.5], dtype="float32", shape=[3])))
    assert sampled["logprobs"] == [0.0, -0.25, -0.5] and sampled["advantages"] == [0.0, 0.5, 0.5]


# --- the recorder entry point ---------------------------------------------------------------


def test_main_publishes_an_unadmitted_reference_beside_the_asset_it_captured(tmp_path, monkeypatch):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path)
    config_path = write_config(tmp_path, config)
    service, opened = connect(monkeypatch)
    output = tmp_path / "logs" / "record"

    recorder.main([ENDPOINT, str(output), str(config_path), "--patch-sha256", PATCH_SHA])

    content = (output / "curve-frozen.json").read_bytes()
    signals = json.loads((output / "curve-signals.json").read_text())
    reference = json.loads((output / "curve-reference.json").read_text())
    assert opened == [ENDPOINT]
    # The published curve is bound to the bytes of the asset that was just written, not to the
    # in-memory capture, so a later replay of the same file reproduces the same signals.
    assert signals["frozen_sha256"] == hashlib.sha256(content).hexdigest()
    assert signals["patch_sha256"] == PATCH_SHA and signals["completed"] is True
    assert [step["global_grad_norm"] for step in signals["steps"]] == GRAD_NORMS[:2]
    frozen = protocol.Frozen.model_validate(json.loads(content))
    protocol.validate_signals(signals, frozen, signals["frozen_sha256"])
    # Recording publishes evidence; only a later admission round may promote it.
    assert reference == {"schema": "train-curve-reference/1", "admission": "unadmitted",
                         "signals": signals}
    # The replay runs the scheduled learning rate: a recording is never a negative control.
    assert [adam.learning_rate for adam in service.engine.optim_calls] == [
        sft_driver.scheduled_adam_params(config["workload"], step, None)["learning_rate"]
        for step in range(2)]


def test_main_replaying_a_frozen_asset_publishes_signals_without_recording_a_reference(tmp_path, monkeypatch):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path)
    config_path = write_config(tmp_path, config)
    asset = write_asset(tmp_path / "curve-frozen.json", frozen_for(config))
    service, _ = connect(monkeypatch)
    output = tmp_path / "logs" / "known-good"

    recorder.main([ENDPOINT, str(output), str(config_path), "--patch-sha256", PATCH_SHA,
                   "--frozen", asset["path"]])

    assert sorted(path.name for path in output.iterdir()) == ["curve-signals.json"]
    signals = json.loads((output / "curve-signals.json").read_text())
    assert signals["frozen_sha256"] == asset["sha256"]
    # A replay scores an existing asset; it never renders the dataset or asks for a second client.
    assert service.requests == [{"base_model": config["base_model_name"], "rank": 0}]


@pytest.mark.parametrize("control,factor", [("no_update", 0.0), ("wrong_lr", 10.0)])
def test_main_control_overrides_the_request_learning_rate_and_nothing_else(tmp_path, monkeypatch, control, factor):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path)
    config_path = write_config(tmp_path, config)
    asset = write_asset(tmp_path / "curve-frozen.json", frozen_for(config))
    service, _ = connect(monkeypatch)
    output = tmp_path / "logs" / control

    recorder.main([ENDPOINT, str(output), str(config_path), "--patch-sha256", PATCH_SHA,
                   "--frozen", asset["path"], "--control", control])

    assert [adam.learning_rate for adam in service.engine.optim_calls] == pytest.approx([
        factor * sft_driver.scheduled_adam_params(config["workload"], step, None)["learning_rate"]
        for step in range(2)])
    # A control replays the admitted inputs under a broken request, so the curve it publishes stays
    # bound to the same frozen asset the baseline runs were recorded over.
    signals = json.loads((output / "curve-signals.json").read_text())
    assert signals["frozen_sha256"] == asset["sha256"]
    assert not (output / "curve-reference.json").exists()


def test_main_refuses_a_control_without_a_frozen_asset_before_it_creates_anything(tmp_path, monkeypatch, capsys):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path)
    config_path = write_config(tmp_path, config)
    asset = write_asset(tmp_path / "curve-frozen.json", frozen_for(config))
    service, opened = connect(monkeypatch)
    output = tmp_path / "logs" / "no-update"

    with pytest.raises(SystemExit) as error:
        recorder.main([ENDPOINT, str(output), str(config_path), "--patch-sha256", PATCH_SHA,
                       "--control", "no_update"])

    assert error.value.code == 2
    assert "Negative controls must replay an existing --frozen asset" in capsys.readouterr().err
    assert not output.exists() and opened == [] and service.requests == []
    # Nothing was left behind, so the corrected invocation still records into the directory it named.
    recorder.main([ENDPOINT, str(output), str(config_path), "--patch-sha256", PATCH_SHA,
                   "--frozen", asset["path"], "--control", "no_update"])
    assert json.loads((output / "curve-signals.json").read_text())["completed"] is True


@pytest.mark.parametrize("kind,patch_sha256,message", [
    ("sft", "deadbeef", "--patch-sha256 must be the verified canonical layer SHA256"),
    ("opd", PATCH_SHA, "This recorder only supports SFT tasks"),
])
def test_main_refuses_an_unusable_invocation_before_it_creates_anything(tmp_path, monkeypatch, capsys,
                                                                       kind, patch_sha256, message):
    install_doubles(monkeypatch)
    config = recording_config(tmp_path) if kind == "sft" else curve_config("opd")
    config_path = write_config(tmp_path, config)
    _, opened = connect(monkeypatch)
    output = tmp_path / "logs" / "record"

    with pytest.raises(SystemExit) as error:
        recorder.main([ENDPOINT, str(output), str(config_path), "--patch-sha256", patch_sha256])

    assert error.value.code == 2
    assert message in capsys.readouterr().err
    assert not output.exists() and opened == []


def test_every_refusal_of_the_recorder_is_driven_by_a_named_case():
    """A refusal no case names cannot be cited, so a reworded or newly added one cannot ship undriven.

    The recorder is run by hand against a clean endpoint, and what it refuses is evidence rather than
    a run: a dataset whose bytes drifted and a window the schedule cannot fill both produce assets
    that read as self-consistent afterwards, so the sentence each one leads with is what tells its
    operator which of the two they are holding.

    The reading covers what the recorder raises. The three unusable invocations it rejects at the
    command line are argparse errors rather than raised messages - they are driven by the two cases
    above that read them off stderr and assert the output directory was never created.
    """
    found = driven(rejections(RECORDER), named_cases(SUITE))
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}
