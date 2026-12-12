"""Verify multimodal image positions, freeze/replay integrity, batch token mean, and short performance accounting.

Example: python -m pytest tests/test_sft_multimodal.py
"""
import ast
import base64
import copy
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from verify.resources import payload_dir, source_file
sys.path.insert(0, str(payload_dir()))
from sft_multimodal import build_batch_datums, model_input_from_payload, model_input_payload, validate_images
from sft_train_driver import datum_payload
from train_curve_protocol import FrozenDatum, FrozenImageInput
from train_curve_driver import build_datum


class ModelInput:
    def __init__(self, chunks):
        self.chunks = chunks

    @classmethod
    def from_ints(cls, tokens):
        return cls([SimpleNamespace(type="encoded_text", tokens=tokens)])

    def to_ints(self):
        if any(c.type != "encoded_text" for c in self.chunks):
            raise ValueError("images cannot be converted with to_ints")
        return [t for c in self.chunks for t in c.tokens]


SDK = SimpleNamespace(types=SimpleNamespace(
    ModelInput=ModelInput, EncodedTextChunk=lambda **kw: SimpleNamespace(type="encoded_text", **kw),
    ImageChunk=lambda **kw: SimpleNamespace(type="image", **kw),
    Datum=lambda **kw: SimpleNamespace(**kw), TensorData=lambda **kw: SimpleNamespace(**kw),
))


def payload():
    data = b"fixture-image-content"
    image = {"offset": 2, "expected_tokens": 3, "token_id": 99,
             "data": base64.b64encode(data).decode(), "format": "jpeg", "sha256": hashlib.sha256(data).hexdigest()}
    return {"model_input": [1, 2, 99, 99, 99, 3, 4], "target_tokens": [2, 99, 99, 99, 3, 4, 5],
            "weights": [0., 0., 0., 0., 0., 1., 1.], "images": [image]}


def test_image_interleaves_and_curve_replay_preserves_actual_request():
    items = [payload() for _ in range(4)]
    datum = build_batch_datums(SDK, items, 4)[0]
    assert [c.type for c in datum.model_input.chunks] == ["encoded_text", "image", "encoded_text"]
    actual = datum_payload(datum)
    frozen = FrozenDatum.model_validate({"id": "real-input", **actual})
    replay = build_datum(SDK, frozen)
    assert datum_payload(replay) == actual
    assert frozen.inputs() == actual
    assert actual["images"][0]["offset"] == 2


def test_batch_token_mean_is_not_per_sample_mean():
    items = [payload() for _ in range(4)]
    items[1]["weights"][-2] = 0.
    datums = build_batch_datums(SDK, items, 4)
    assert sum(sum(d.loss_fn_inputs["weights"].data) for d in datums) == pytest.approx(1.)
    assert datums[0].loss_fn_inputs["weights"].data[-1] == pytest.approx(1 / 7)
    assert datums[1].loss_fn_inputs["weights"].data[-1] == pytest.approx(1 / 7)
    with pytest.raises(ValueError, match="complete fixed batch"):
        build_batch_datums(SDK, items[:3], 4)


@pytest.mark.parametrize("key,value", [("data", "Y29ycnVwdA=="), ("sha256", "0" * 64),
                                        ("offset", 3), ("expected_tokens", 4), ("token_id", 98)])
def test_frozen_image_tamper_rejected(key, value):
    item = payload()
    item["images"][0][key] = value
    with pytest.raises(ValueError):
        FrozenDatum.model_validate({"id": "tampered", **item})


def test_tail_appended_images_are_not_accepted_as_native_tinker_input():
    item = payload()
    mi = model_input_from_payload(SDK, item["model_input"], item["images"])
    mi.chunks = [mi.chunks[0], mi.chunks[2], mi.chunks[1]]
    with pytest.raises(ValueError, match="shift"):
        model_input_payload(mi, item["target_tokens"])


def test_unknown_chunk_and_overlapping_images_fail():
    item = payload()
    with pytest.raises(ValueError, match="overlap"):
        validate_images(item["model_input"], item["images"] * 2)
    mi = model_input_from_payload(SDK, item["model_input"], item["images"])
    mi.chunks.append(SimpleNamespace(type="image_asset_pointer"))
    with pytest.raises(ValueError, match="unsupported"):
        model_input_payload(mi, item["target_tokens"])


@pytest.mark.parametrize("key,value", [("offset", 2.0), ("expected_tokens", True), ("token_id", 99.0)])
def test_non_integer_image_position_is_rejected(key, value):
    item = payload()
    item["images"][0][key] = value
    with pytest.raises(ValueError, match="must be integers"):
        validate_images(item["model_input"], item["images"])


def test_unsupported_image_format_is_rejected():
    item = payload()
    item["images"][0]["format"] = "webp"
    with pytest.raises(ValueError, match="unsupported image format"):
        validate_images(item["model_input"], item["images"])


@pytest.mark.parametrize("drop_leading_text", [True, False])
def test_input_that_does_not_start_with_text_tokens_is_rejected(drop_leading_text):
    item = payload()
    mi = model_input_from_payload(SDK, item["model_input"], item["images"])
    if drop_leading_text:
        mi.chunks = mi.chunks[1:]
    else:
        mi.chunks[0].tokens = []
    with pytest.raises(ValueError, match="must start with text tokens"):
        model_input_payload(mi, item["target_tokens"])


@pytest.mark.parametrize("count", [None, 2.0, 0, 99])
def test_image_chunk_token_count_must_be_a_positive_in_range_integer(count):
    item = payload()
    mi = model_input_from_payload(SDK, item["model_input"], item["images"])
    mi.chunks[1].expected_tokens = count
    with pytest.raises(ValueError, match="expected_tokens missing or out of range"):
        model_input_payload(mi, item["target_tokens"])


def test_chunks_that_cover_less_than_the_targets_are_rejected():
    item = payload()
    mi = model_input_from_payload(SDK, item["model_input"], item["images"])
    mi.chunks.pop()
    with pytest.raises(ValueError, match="input/target length mismatch"):
        model_input_payload(mi, item["target_tokens"])


def test_batch_without_supervised_tokens_is_rejected():
    items = [payload() for _ in range(2)]
    for item in items:
        item["weights"] = [0.0] * len(item["weights"])
    with pytest.raises(ValueError, match="no supervised tokens"):
        build_batch_datums(SDK, items, 2)


def image_keys_read(*functions: str) -> set[str]:
    """Return the keys the named module-level functions read off one image mapping by subscript."""
    module = ast.parse(source_file("sft_multimodal.py").read_text())
    bodies = [node for node in module.body
              if isinstance(node, ast.FunctionDef) and node.name in functions]
    assert {node.name for node in bodies} == set(functions)
    return {node.slice.value for body in bodies for node in ast.walk(body)
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == "item" and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)}


def test_every_image_field_a_replay_reads_is_required_by_the_frozen_schema():
    """Both functions read a frozen image by subscript, so a mapping that lacked one of those keys
    would abort a replay with a bare `KeyError` naming neither the image nor the datum. Nothing
    guards against that in either function because nothing has to: every replay reaches them
    through `FrozenImageInput`. The two sets are held equal so neither side can drift - a key read
    with no field behind it regains that `KeyError`, and a field nothing reads would travel into a
    frozen asset unchecked."""
    assert image_keys_read("validate_images", "model_input_from_payload") == {
        name for name, field in FrozenImageInput.model_fields.items() if field.is_required()}


@pytest.mark.parametrize("key", ["offset", "expected_tokens", "token_id", "data", "format", "sha256"])
def test_a_frozen_image_missing_a_field_is_named_before_any_replay_reads_it(key):
    """The same claim read as behaviour: the schema rejects an incomplete image while the frozen
    asset is being parsed - before a training client is asked for or a cluster is held - and names
    the datum's image and the field it lacks."""
    item = payload()
    item["images"][0].pop(key)
    with pytest.raises(ValueError, match=rf"images\.0\.{key}\n  Field required"):
        FrozenDatum.model_validate({"id": "incomplete-image", **item})


def test_text_assets_do_not_gain_fields_or_change_input_hashes():
    item = payload()
    item.pop("images")
    frozen = FrozenDatum.model_validate({"id": "old-text", **item})
    assert frozen.model_dump().keys() == {"id", "model_input", "target_tokens", "weights", "logprobs", "advantages"}
    assert frozen.inputs() == item
    assert datum_payload(build_datum(SDK, frozen)) == item
