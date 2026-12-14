"""Drive the multimodal (`hf_processor`) SFT branch end to end against stand-ins.

Both published training tasks render supervision with `hf_chat_template`, so the HF processor branch
of `sft_train_driver`, `sft_perf_driver` and the host-side SFT performance contract had no case
driving it in the shape a shipping run would take. This module supplies that case: a processor
stand-in expands every frozen image into a placeholder run whose length it derives from the decoded
image, so the trusted renderer's placeholder scan, the image-grid cross-check, the per-batch image
accounting, the manifest the performance driver publishes, and the host contract that reads those
counts back are all exercised against the same numbers.

Two packages the task image provides are absent from a CPU test environment, so this module installs
stand-ins for them while its own cases run:

* `transformers` is stood in by a processor that applies a synthetic chat template (one role header
  per turn, one token per character, one end token) beside an image processor that reports a merge
  size. That is enough to exercise prompt/full alignment, placeholder expansion and the grid
  cross-check without model weights, and the keyword flags build the malformed outputs the trusted
  renderer must reject.
* `PIL.Image` is stood in by a reader for the container framing of the images written here: a
  non-interlaced 8-bit RGB PNG, whose IDAT stream is decompressed to confirm it is a complete image
  of the declared size, and the JPEG frame header. Pixel decoding stays Pillow's responsibility;
  what matters here is that the frozen bytes reach a decoder instead of reaching the processor as a
  data URI, so the stand-in processor refuses anything that is not an open RGB surface.

Example: python -m pytest tests/test_sft_multimodal_driver.py -q
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from verify.resources import payload_dir
from verify.training.sft.sft_performance_contract import IMAGE_FIELDS, validate_sft_performance_manifest

sys.path.insert(0, str(payload_dir()))

import sft_perf_driver
from sft_multimodal import HFProcessorRenderer, UntrainableSample, model_input_from_payload
from sft_train_driver import SFTDriver, datum_payload, sha256_file, validate_messages

from test_sft_multimodal import SDK
from test_sft_train_driver import ADAM, FakeTrainingClient, fake_modules

BATCH_SIZE = 2
WARMUP_STEPS = 2
TIMED_STEPS = 3
TOTAL_STEPS = WARMUP_STEPS + TIMED_STEPS
VALIDATION_STEPS = 6
RECORD_COUNT = BATCH_SIZE * VALIDATION_STEPS
ENDPOINT = "http://[::1]:8000"
PATCH = "layer-sha256"
FINGERPRINT = "candidate-config-fingerprint"

IMAGE_TOKEN = 7
ROLE_HEADER = {"system": 2, "user": 3, "assistant": 5}
TURN_END = 6
SEPARATOR = 9
PATCH_SIZE = 2
MERGE_SIZE = 2
# The two frozen images of every record: 8x8 expands to four placeholder tokens, 8x4 to two.
IMAGE_SIZES = ((8, 8), (8, 4))
IMAGE_TOKENS_PER_RECORD = 6
PROMPT_TEXT = "frame"
BRIDGE_TEXT = "and"


def encode(text: str) -> list[int]:
    """Map characters to content tokens that never collide with headers, separators, or image tokens."""
    return [100 + ord(character) % 50 for character in text]


def _png_chunk(tag: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))


def png_bytes(width: int, height: int, colour: tuple[int, int, int]) -> bytes:
    """Encode a solid-colour non-interlaced 8-bit RGB PNG with the standard library alone."""
    raw = b"".join(b"\x00" + bytes(colour) * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(raw, 9))
        + _png_chunk(b"IEND", b"")
    )


def jpeg_bytes(width: int, height: int) -> bytes:
    """Encode the JPEG framing a decoder reads the dimensions from, with no entropy-coded scan."""
    frame = bytes([8]) + struct.pack(">HH", height, width) + bytes([1, 1, 0x11, 0])
    return b"\xff\xd8" + b"\xff\xc0" + struct.pack(">H", len(frame) + 2) + frame + b"\xff\xd9"


def data_uri(raw: bytes, mime: str = "png") -> str:
    """Wrap frozen image bytes the way the frozen dataset carries them."""
    return f"data:image/{mime};base64," + base64.b64encode(raw).decode()


def image_dimensions(blob: bytes) -> tuple[int, int]:
    """Read the declared size out of the PNG or JPEG framing, rejecting anything else."""
    if blob[:8] == b"\x89PNG\r\n\x1a\n":
        offset, compressed, header = 8, b"", None
        while offset < len(blob):
            length = struct.unpack(">I", blob[offset:offset + 4])[0]
            tag = blob[offset + 4:offset + 8]
            body = blob[offset + 8:offset + 8 + length]
            if tag == b"IHDR":
                header = struct.unpack(">IIBBBBB", body)
            elif tag == b"IDAT":
                compressed += body
            offset += 12 + length
        if header is None:
            raise ValueError("PNG stream has no IHDR")
        width, height, depth, colour, compression, filtering, interlace = header
        if (depth, colour, compression, filtering, interlace) != (8, 2, 0, 0, 0):
            raise ValueError(f"unsupported PNG variant: {header}")
        if len(zlib.decompress(compressed)) != height * (width * 3 + 1):
            raise ValueError("PNG image data is truncated")
        return width, height
    if blob[:2] == b"\xff\xd8":
        offset = 2
        while offset + 4 <= len(blob):
            if blob[offset] != 0xFF:
                raise ValueError("JPEG segment is not marker aligned")
            marker, length = blob[offset + 1], struct.unpack(">H", blob[offset + 2:offset + 4])[0]
            if marker in {0xC0, 0xC1, 0xC2}:
                height, width = struct.unpack(">HH", blob[offset + 5:offset + 9])
                return width, height
            offset += 2 + length
        raise ValueError("JPEG stream has no frame header")
    raise ValueError("cannot identify image file")


class StandInImage:
    """The slice of the Pillow surface the trusted renderer and the processor touch."""

    def __init__(self, size: tuple[int, int], mode: str) -> None:
        self.size, self.mode, self.closed = size, mode, False

    def convert(self, mode: str) -> StandInImage:
        return StandInImage(self.size, mode)

    def __enter__(self) -> StandInImage:
        return self

    def __exit__(self, *exception: object) -> None:
        self.closed = True


class FakeArray:
    """The slice of a tensor surface the trusted renderer touches: `tolist()` only."""

    def __init__(self, values: list[object]) -> None:
        self.values = values

    def tolist(self) -> list[object]:
        return copy.deepcopy(self.values)


class FakeProcessor:
    """Chat-template double; the keyword flags build the processor outputs the renderer must reject."""

    def __init__(self, *, merge_size: int = MERGE_SIZE, patch_size: int = PATCH_SIZE,
                 grid_scale: int = 1, extra_placeholder: bool = False, drop_placeholders: bool = False,
                 sequences: int = 1, token_ids: list[object] | None = None, arrays: bool = True,
                 misalign: bool = False, assistant_end: bool = True) -> None:
        self.image_processor = SimpleNamespace(merge_size=merge_size)
        self.patch_size = patch_size
        self.grid_scale = grid_scale
        self.extra_placeholder = extra_placeholder
        self.drop_placeholders = drop_placeholders
        self.sequences = sequences
        self.token_ids = token_ids
        self.arrays = arrays
        self.misalign = misalign
        self.assistant_end = assistant_end

    def _parts(self, content: object) -> list[dict[str, object]]:
        return list(content) if isinstance(content, list) else [{"type": "text", "text": content}]

    def apply_chat_template(self, messages, *, add_generation_prompt: bool = False,
                            tokenize: bool = False, return_dict: bool = False) -> dict[str, object]:
        if not tokenize or not return_dict:
            raise AssertionError("the trusted renderer always asks for a token dict")
        tokens: list[int] = []
        grids: list[list[int]] = []
        for message in messages:
            tokens.append(ROLE_HEADER[message["role"]])
            for part in self._parts(message["content"]):
                if part["type"] == "text":
                    tokens.extend(encode(str(part["text"])))
                    continue
                width, height = self._surface(part["image"])
                grid = [1, height // self.patch_size, width // self.patch_size]
                count = grid[0] * grid[1] * grid[2] // (self.image_processor.merge_size ** 2)
                if not self.drop_placeholders:
                    tokens.extend([IMAGE_TOKEN] * count)
                grids.append([grid[0], grid[1] * self.grid_scale, grid[2]])
            if message["role"] == "user" and self.extra_placeholder:
                tokens.extend([IMAGE_TOKEN] * 2)
            if message["role"] != "assistant" or self.assistant_end:
                tokens.append(TURN_END)
        if add_generation_prompt:
            tokens.append(ROLE_HEADER["assistant"])
        elif self.misalign:
            # A template whose full rendering rewrites the prompt breaks the shift the masks rely on.
            tokens[0] = SEPARATOR
        ids: list[object] = tokens if self.token_ids is None else list(self.token_ids)
        batched = [ids for _ in range(self.sequences)]
        return {
            "input_ids": FakeArray(batched) if self.arrays else ids,
            "image_grid_thw": FakeArray(grids) if self.arrays else grids,
        }

    def _surface(self, image: object) -> tuple[int, int]:
        """Refuse anything but the open RGB surface the renderer is required to hand over."""
        if not isinstance(image, StandInImage):
            raise AssertionError(f"the processor must receive a decoded image, not {type(image).__name__}")
        if image.mode != "RGB" or image.closed:
            raise AssertionError(f"the processor needs an open RGB surface, got {image.mode}, closed={image.closed}")
        return image.size


class RecordingTrainingClient(FakeTrainingClient):
    """Record the shape of every submitted batch, the evidence behind the manifest's counts."""

    def __init__(self) -> None:
        super().__init__()
        self.batch_sizes: list[int] = []
        self.image_chunks: list[int] = []

    def forward_backward(self, data, loss_fn):
        self.batch_sizes.append(len(data))
        self.image_chunks.append(sum(1 for datum in data for chunk in datum.model_input.chunks
                                     if chunk.type == "image"))
        return super().forward_backward(data, loss_fn)


def transformers_module(state: SimpleNamespace) -> ModuleType:
    """Serve the processor and image-token id currently selected, offline only."""
    def from_pretrained(path, local_files_only=False, trust_remote_code=False):
        if not local_files_only:
            raise AssertionError("the trusted renderer must load the processor offline")
        return state.processor

    def config_from_pretrained(path, local_files_only=False, trust_remote_code=False):
        if not local_files_only:
            raise AssertionError("the trusted renderer must load the model config offline")
        return SimpleNamespace(image_token_id=state.image_token_id)

    module = ModuleType("transformers")
    module.AutoProcessor = SimpleNamespace(from_pretrained=from_pretrained)
    module.AutoConfig = SimpleNamespace(from_pretrained=config_from_pretrained)
    return module


def pil_modules(state: SimpleNamespace) -> dict[str, ModuleType]:
    """Build the `PIL.Image` stand-in and record every frozen blob it is asked to decode."""
    def open_image(stream):
        blob = stream.read()
        size = image_dimensions(blob)
        state.opened.append({"size": size, "byte_count": len(blob)})
        return StandInImage(size, "RGBA")

    image = ModuleType("PIL.Image")
    image.open = open_image
    pil = ModuleType("PIL")
    pil.Image = image
    return {"PIL": pil, "PIL.Image": image}


@pytest.fixture
def sdk(monkeypatch):
    """Install the fake tinker SDK, processor, image decoder, and fingerprint stub for offline runs."""
    state = SimpleNamespace(clients=[], processor=FakeProcessor(), opened=[], image_token_id=IMAGE_TOKEN)

    class ServiceClient:
        def __init__(self, base_url: str) -> None:
            self.base_url = base_url

        def create_lora_training_client(self, base_model: str, rank: int) -> RecordingTrainingClient:
            state.clients.append(RecordingTrainingClient())
            return state.clients[-1]

    modules = fake_modules()
    modules["tinker"].ServiceClient = ServiceClient
    modules["tinker"].types = SDK.types
    modules["transformers"] = transformers_module(state)
    modules.update(pil_modules(state))
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sft_perf_driver, "candidate_config_fingerprint", lambda config: FINGERPRINT)
    return state


def model_directory(root: Path) -> tuple[Path, dict[str, str]]:
    """Write the processor files the renderer verifies and return their digests."""
    model = root / "model"
    model.mkdir()
    contents = {"preprocessor_config.json": '{"merge_size": 2}\n',
                "tokenizer.json": '{"version": "1.0"}\n'}
    for name, text in contents.items():
        (model / name).write_text(text)
    return model, {name: sha256_file(model / name) for name in contents}


def processor_dataset(digests: dict[str, str], **overrides) -> dict[str, object]:
    """Build the dataset section the HF processor renderer accepts."""
    return {"renderer": "hf_processor", "train_on_what": "last_assistant_message",
            "reduction": "batch_token_mean", "max_length": 64, "processor_files": digests, **overrides}


def multimodal_record(index: int, *, sizes=IMAGE_SIZES, mime: str = "png",
                      answer: str | None = None) -> dict[str, object]:
    """Build one frozen record whose user turn interleaves text and image data URIs."""
    content: list[dict[str, object]] = [{"type": "text", "text": f"{PROMPT_TEXT} {index}"}]
    for number, (width, height) in enumerate(sizes):
        raw = (jpeg_bytes(width, height) if mime == "jpeg"
               else png_bytes(width, height, (index * 7 % 256, 128, number * 9 % 256)))
        content.append({"type": "image", "image": data_uri(raw, mime)})
        content.append({"type": "text", "text": BRIDGE_TEXT})
    return {"messages": [{"role": "user", "content": content},
                         {"role": "assistant", "content": f"answer {index}" if answer is None else answer}]}


def shipping_config(root: Path, **dataset_overrides) -> dict[str, object]:
    """Mirror a multimodal SFT contract: processor-rendered masks over a frozen image dataset."""
    model, digests = model_directory(root)
    path = root / "messages.jsonl"
    path.write_text("".join(json.dumps(multimodal_record(index)) + "\n" for index in range(RECORD_COUNT)))
    return {
        "base_model_name": "fixture-vlm",
        "model_path": str(model),
        "model_config_sha256": "model-config-sha",
        "api_key": "fixture-key",
        "dataset": processor_dataset(
            digests,
            path=str(path),
            sha256=sha256_file(path),
            datum_sha256="pending",
            start_index=0,
            validation_steps=VALIDATION_STEPS,
            **dataset_overrides,
        ),
        "workload": {
            "batch_size": BATCH_SIZE,
            "warmup_steps": WARMUP_STEPS,
            "timed_steps": TIMED_STEPS,
            "loss_fn": "cross_entropy",
            "lora_rank": 0,
            "precision": "bf16",
            "adam": dict(ADAM),
        },
        "gate": {"frozen_trajectories": "/unused", "replay_steps": 8, "replay_batch_size": BATCH_SIZE},
    }


FROZEN_COUNT_KEYS = ("input_token_count", "supervised_token_count", "image_count", "image_token_count")


def freeze_dataset(config: dict[str, object]) -> dict[str, object]:
    """Fill the Datum digest and the token/image counts the host contract pins, as freezing does."""
    driver = SFTDriver(ENDPOINT, config)
    datums = driver.build_datums([multimodal_record(index) for index in range(RECORD_COUNT)])
    counts = driver.validate_datums(datums)
    config["dataset"]["datum_sha256"] = driver.datum_sha256(datums)
    config["dataset"].update({key: counts[key] for key in FROZEN_COUNT_KEYS})
    return config


def run_driver(root: Path, config: dict[str, object]) -> dict[str, object]:
    """Write the profile config, run the trusted driver, and return the summary it published."""
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config))
    sft_perf_driver.main([ENDPOINT, str(root / "out"), str(config_path), "--patch-sha256", PATCH])
    return json.loads((root / "out" / "performance-summary.json").read_text())


def test_shipping_multimodal_summary_satisfies_the_host_contract(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    original = copy.deepcopy(config)
    summary = run_driver(tmp_path, config)
    manifest = summary["execution_manifest"]
    validation = manifest["dataset_validation"]

    assert config == original, "the driver must not rewrite the frozen profile config"
    assert manifest["renderer"] == "hf_processor"
    assert len(validation) == VALIDATION_STEPS
    assert (manifest["forward_backward_count"], manifest["optimizer_update_count"]) == (TOTAL_STEPS, TOTAL_STEPS)
    assert sdk.clients[-1].batch_sizes == [BATCH_SIZE] * TOTAL_STEPS
    # Every submitted request really carries image chunks: two frozen images per record.
    assert sdk.clients[-1].image_chunks == [BATCH_SIZE * len(IMAGE_SIZES)] * TOTAL_STEPS
    assert validate_sft_performance_manifest(summary, config, PATCH) == []


def test_published_image_counts_cover_the_executed_prefix_only(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    dataset = config["dataset"]
    summary = run_driver(tmp_path, config)
    manifest = summary["execution_manifest"]
    validation = manifest["dataset_validation"]

    assert dataset["image_count"] == RECORD_COUNT * len(IMAGE_SIZES)
    assert dataset["image_token_count"] == RECORD_COUNT * IMAGE_TOKENS_PER_RECORD
    assert [batch["image_count"] for batch in validation] == [BATCH_SIZE * len(IMAGE_SIZES)] * VALIDATION_STEPS
    assert [batch["image_token_count"] for batch in validation] == [
        BATCH_SIZE * IMAGE_TOKENS_PER_RECORD] * VALIDATION_STEPS
    # The whole frozen dataset is validated, while only the executed window is accounted as volume.
    assert manifest["image_count"] == sum(batch["image_count"] for batch in validation[:TOTAL_STEPS])
    assert manifest["image_token_count"] == sum(
        batch["image_token_count"] for batch in validation[:TOTAL_STEPS])
    assert manifest["image_count"] < dataset["image_count"]
    assert manifest["image_token_count"] < dataset["image_token_count"]
    assert sum(batch["image_count"] for batch in validation) == dataset["image_count"]
    assert validate_sft_performance_manifest(summary, config, PATCH) == []


def test_image_counts_are_published_only_for_processor_rendered_datasets(sdk, tmp_path):
    config = freeze_dataset(shipping_config(tmp_path))
    driver = SFTDriver(ENDPOINT, config)
    datums = driver.build_datums([multimodal_record(0), multimodal_record(1)])
    multimodal = driver.validate_datums(datums)

    driver.multimodal = False
    text_only = driver.validate_datums(datums)

    assert multimodal["image_count"] == len(datums) * len(IMAGE_SIZES)
    assert multimodal["image_token_count"] == len(datums) * IMAGE_TOKENS_PER_RECORD
    assert multimodal["datum_count"] == len(datums)
    # The same Datums carry the same images; only an hf_processor dataset accounts for them.
    assert "image_count" not in text_only and "image_token_count" not in text_only


@pytest.mark.parametrize("key", ["image_count", "image_token_count"])
@pytest.mark.parametrize("offset", [1, -1, None])
def test_host_contract_rejects_tampered_image_counts(sdk, tmp_path, key, offset):
    config = freeze_dataset(shipping_config(tmp_path))
    summary = run_driver(tmp_path, config)
    manifest = summary["execution_manifest"]
    if offset is None:
        manifest.pop(key)
    else:
        manifest[key] += offset

    failures = validate_sft_performance_manifest(summary, config, PATCH)
    assert len(failures) == 1 and failures[0].startswith(f"execution_manifest.{key}:"), failures


@pytest.mark.parametrize("key", list(IMAGE_FIELDS))
def test_a_processor_rendered_dataset_that_freezes_no_image_count_is_named(sdk, tmp_path, key):
    """These two counts are required of a dataset that selects this renderer and of no other.

    A text-rendered contract declares neither - the shipping SFT task is one, and the comparison
    accepts it - so they cannot be asked of every contract, and nothing the branch itself does
    reads them: the driver measures the images it rendered and publishes its own counts. The frozen
    total is what those are measured against, so a processor-rendered dataset that freezes neither
    reached this comparison as a bare key error, raised in the host process once the branch had
    already run, naming no document and no section.
    """
    config = freeze_dataset(shipping_config(tmp_path))
    summary = run_driver(tmp_path, config)
    config["dataset"].pop(key)

    assert validate_sft_performance_manifest(summary, config, PATCH) == [
        f"profile config dataset is missing the fields this comparison reads: [{key!r}]"]


@pytest.mark.parametrize("key", ["image_count", "image_token_count"])
def test_host_contract_rejects_per_batch_image_evidence_that_does_not_add_up(sdk, tmp_path, key):
    config = freeze_dataset(shipping_config(tmp_path))
    summary = run_driver(tmp_path, config)
    batches = summary["execution_manifest"]["dataset_validation"]

    moved = copy.deepcopy(summary)
    # Moving volume between batches keeps the frozen total, yet changes the executed prefix.
    moved["execution_manifest"]["dataset_validation"][0][key] += 1
    moved["execution_manifest"]["dataset_validation"][-1][key] -= 1
    assert validate_sft_performance_manifest(moved, config, PATCH) == [
        f"execution_manifest.{key}: measured={summary['execution_manifest'][key]!r}, "
        f"expected={summary['execution_manifest'][key] + 1!r}"]

    shortened = copy.deepcopy(summary)
    shortened["execution_manifest"]["dataset_validation"][-1][key] -= 1
    assert validate_sft_performance_manifest(shortened, config, PATCH) == [
        f"SFT dataset_validation.{key} disagrees with frozen dataset"]

    invalid = copy.deepcopy(summary)
    invalid["execution_manifest"]["dataset_validation"][0][key] = float(batches[0][key])
    assert validate_sft_performance_manifest(invalid, config, PATCH) == [
        "SFT dataset_validation per-batch Datum/token counts are invalid"]


def test_driver_selects_the_processor_renderer_for_an_hf_processor_dataset(sdk, tmp_path):
    config = shipping_config(tmp_path)
    driver = SFTDriver(ENDPOINT, config)

    assert driver.multimodal is True
    assert isinstance(driver.renderer, HFProcessorRenderer)
    assert driver.renderer.image_token_id == IMAGE_TOKEN
    assert driver.renderer.max_length == config["dataset"]["max_length"]
    # The cookbook renderer path stays untouched: no tokenizer or conversation collator is bound.
    assert not hasattr(driver, "conversation_to_datum")


def test_placeholders_become_ordered_image_chunks_in_place(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    record = multimodal_record(0)
    rendered = HFProcessorRenderer(str(model), processor_dataset(digests)).render(record)
    images = rendered["images"]
    first = 1 + len(f"{PROMPT_TEXT} 0")

    assert [item["expected_tokens"] for item in images] == [4, 2]
    assert [item["offset"] for item in images] == [first, first + 4 + len(BRIDGE_TEXT)]
    assert [item["token_id"] for item in images] == [IMAGE_TOKEN, IMAGE_TOKEN]
    assert [item["format"] for item in images] == ["png", "png"]
    for item in images:
        raw = base64.b64decode(item["data"], validate=True)
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        assert image_dimensions(raw) == IMAGE_SIZES[images.index(item)]
        window = rendered["model_input"][item["offset"]:item["offset"] + item["expected_tokens"]]
        assert window == [IMAGE_TOKEN] * item["expected_tokens"]

    # The images sit where the placeholders were, not appended after the text.
    model_input = model_input_from_payload(SDK, rendered["model_input"], images)
    assert [chunk.type for chunk in model_input.chunks] == [
        "encoded_text", "image", "encoded_text", "image", "encoded_text"]
    assert [chunk.expected_tokens for chunk in model_input.chunks if chunk.type == "image"] == [4, 2]
    assert [chunk.format for chunk in model_input.chunks if chunk.type == "image"] == ["png", "png"]


def test_rendered_datum_round_trips_through_the_submitted_request(sdk, tmp_path):
    config = shipping_config(tmp_path)
    driver = SFTDriver(ENDPOINT, config)
    rendered = driver.renderer.render(multimodal_record(0))
    datum = driver.build_datums([multimodal_record(0), multimodal_record(1)])[0]
    payload = datum_payload(datum)

    assert payload["model_input"] == rendered["model_input"]
    assert payload["target_tokens"] == rendered["target_tokens"]
    assert payload["images"] == rendered["images"]
    # batch_token_mean scales the batch to one; the mask positions survive the scaling.
    assert [value > 0 for value in payload["weights"]] == [value > 0 for value in rendered["weights"]]


def test_weights_supervise_only_the_last_assistant_message(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    rendered = HFProcessorRenderer(str(model), processor_dataset(digests)).render(multimodal_record(3))
    weights = rendered["weights"]
    answer = f"answer {3}"
    supervised = len(answer) + 1

    assert len(rendered["model_input"]) == len(rendered["target_tokens"]) == len(weights)
    assert weights[-supervised:] == [1.0] * supervised
    assert weights[:-supervised] == [0.0] * (len(weights) - supervised)
    # No image token is ever supervised: every placeholder sits inside the prompt.
    assert all(weight == 0.0 for token, weight in zip(rendered["target_tokens"], weights)
               if token == IMAGE_TOKEN)


def test_frozen_record_is_decoded_before_the_processor_and_left_unchanged(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    record = multimodal_record(0)
    frozen = copy.deepcopy(record)
    HFProcessorRenderer(str(model), processor_dataset(digests)).render(record)

    assert record == frozen, "the renderer must not rewrite the frozen record"
    assert [entry["size"] for entry in sdk.opened] == list(IMAGE_SIZES)
    assert all(entry["byte_count"] > 0 for entry in sdk.opened)


def test_jpeg_data_uri_keeps_its_format_through_the_request(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    record = multimodal_record(0, mime="jpeg")
    rendered = HFProcessorRenderer(str(model), processor_dataset(digests)).render(record)
    model_input = model_input_from_payload(SDK, rendered["model_input"], rendered["images"])

    assert [item["format"] for item in rendered["images"]] == ["jpeg", "jpeg"]
    assert [chunk.format for chunk in model_input.chunks if chunk.type == "image"] == ["jpeg", "jpeg"]
    assert [chunk.data[:2] for chunk in model_input.chunks if chunk.type == "image"] == [b"\xff\xd8"] * 2


def test_plain_list_processor_output_renders_identically(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    batched = HFProcessorRenderer(str(model), processor_dataset(digests)).render(multimodal_record(2))
    sdk.processor = FakeProcessor(arrays=False)
    assert HFProcessorRenderer(str(model), processor_dataset(digests)).render(multimodal_record(2)) == batched


def test_renderer_requires_its_frozen_semantics(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    for overrides in ({"train_on_what": "all_assistant_messages"}, {"reduction": "mean"}):
        with pytest.raises(ValueError, match="last_assistant_message / batch_token_mean"):
            HFProcessorRenderer(str(model), processor_dataset(digests, **overrides))


@pytest.mark.parametrize("name,error", [
    ("/etc/processor.json", "relative path inside the model directory"),
    ("../processor.json", "relative path inside the model directory"),
    ("nested/../../processor.json", "relative path inside the model directory"),
])
def test_processor_file_outside_the_model_directory_is_rejected(sdk, tmp_path, name, error):
    model, _ = model_directory(tmp_path)
    with pytest.raises(ValueError, match=error):
        HFProcessorRenderer(str(model), processor_dataset({name: "0" * 64}))


def test_processor_file_digest_must_match(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    with pytest.raises(ValueError, match="processor file SHA256 mismatch: tokenizer.json"):
        HFProcessorRenderer(str(model), processor_dataset({**digests, "tokenizer.json": "0" * 64}))


@pytest.mark.parametrize("record,error", [
    ({"messages": []}, "must end with an assistant message"),
    ({"messages": [{"role": "user", "content": [{"type": "text", "text": "unanswered"}]}]},
     "must end with an assistant message"),
])
def test_sample_must_end_with_an_assistant_turn(sdk, tmp_path, record, error):
    model, digests = model_directory(tmp_path)
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    with pytest.raises(ValueError, match=error):
        renderer.render(record)


@pytest.mark.parametrize("image,error", [
    ("data:image/gif;base64,R0lGODlhAQABAAAAACw=", "JPEG/PNG data URIs"),
    ("data:image/png,plain", "JPEG/PNG data URIs"),
    ("https://example.invalid/frame.png", r"JPEG/PNG data URIs: messages\[0\] content\[1\]"),
    (None, r"JPEG/PNG data URIs: messages\[0\] content\[1\]"),
    ({"bytes": None, "path": "frame.png"}, r"JPEG/PNG data URIs: messages\[0\] content\[1\]"),
])
def test_image_that_is_not_a_frozen_data_uri_is_rejected(sdk, tmp_path, image, error):
    """A value that is not text at all lands here too, named by the turn and the part it sits in:
    a dataset converted from one of the image column layouts that carry a path beside the pixels
    reaches the renderer with a mapping where a data URI belongs, and partitioning a non-string
    would otherwise end the run on an attribute error that names nothing."""
    model, digests = model_directory(tmp_path)
    record = multimodal_record(0)
    record["messages"][0]["content"][1]["image"] = image
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    with pytest.raises(ValueError, match=error):
        renderer.render(record)


def test_frozen_image_bytes_that_base64_cannot_decode_are_named(sdk, tmp_path):
    """The header can be right while the payload beside it is not base64 - a truncated copy, or a
    URI reassembled by a tool that broke it across lines. `binascii` names neither the record nor
    the part, so the renderer wraps it: the pixels this sample was frozen with cannot be recovered
    and the record has to be frozen again."""
    model, digests = model_directory(tmp_path)
    record = multimodal_record(0)
    record["messages"][0]["content"][1]["image"] = "data:image/png;base64,iVBOR!!"
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    with pytest.raises(ValueError, match=r"not valid base64 at messages\[0\] content\[1\]"):
        renderer.render(record)


def test_text_only_sample_is_rejected_by_the_multimodal_renderer(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    with pytest.raises(ValueError, match="missing images"):
        renderer.render({"messages": [{"role": "user", "content": "describe it"},
                                      {"role": "assistant", "content": "a frame"}]})


def test_a_turn_this_renderer_cannot_index_is_held_by_the_loader_instead(sdk, tmp_path):
    """Why the content shape is held one step earlier, in the loader: this renderer walks only the
    turns whose content is a list of parts, so a turn carrying a mapping - what a dataset converted
    from a layout that nests its content reads back as - is skipped rather than refused, and the
    record ends on the same message a text-only one does. That message names no turn, and sends
    whoever froze the dataset looking for images in a record whose shape was the problem. The
    loader still knows the row, and names the row, the turn, and the shape."""
    model, digests = model_directory(tmp_path)
    record = multimodal_record(0)
    record["messages"][0]["content"] = {"parts": record["messages"][0]["content"]}
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))

    with pytest.raises(ValueError, match="^multimodal SFT sample is missing images$"):
        renderer.render(record)
    with pytest.raises(TypeError, match=r"^train\.jsonl:4 messages\[0\] content must be text or a "
                                        r"list of content parts, not a dict$"):
        validate_messages(record["messages"], "train.jsonl:4")


def test_overlong_sample_is_dropped_instead_of_truncated(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests, max_length=12))
    with pytest.raises(UntrainableSample, match="drop during freezing instead of truncating"):
        renderer.render(multimodal_record(0))


def test_sample_without_assistant_target_tokens_is_dropped(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    sdk.processor = FakeProcessor(assistant_end=False)
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    with pytest.raises(UntrainableSample, match="no assistant target tokens"):
        renderer.render(multimodal_record(0, answer=""))


@pytest.mark.parametrize("processor,error", [
    (FakeProcessor(misalign=True), "prompt/full alignment mismatch"),
    (FakeProcessor(grid_scale=2), "image grid disagrees with token count"),
    (FakeProcessor(extra_placeholder=True), "more image placeholders than image payloads"),
    (FakeProcessor(drop_placeholders=True), "placeholder count disagrees with image payloads"),
    (FakeProcessor(sequences=2), "multiple sequences for a single message"),
    (FakeProcessor(token_ids=[], arrays=False), "did not return a valid token sequence"),
    (FakeProcessor(token_ids=[3, 4.5, 5], arrays=False), "did not return a valid token sequence"),
])
def test_unusable_processor_output_is_rejected(sdk, tmp_path, processor, error):
    model, digests = model_directory(tmp_path)
    sdk.processor = processor
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    with pytest.raises(ValueError, match=error):
        renderer.render(multimodal_record(0))


def test_adjacent_placeholders_cannot_absorb_a_second_frozen_image(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    record = multimodal_record(0)
    # Drop the text that separates the two images: one merged run cannot stand for two payloads.
    record["messages"][0]["content"].pop(2)
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    with pytest.raises(ValueError, match="placeholder count disagrees with image payloads"):
        renderer.render(record)


def test_image_token_id_from_the_model_config_decides_the_placeholder_run(sdk, tmp_path):
    model, digests = model_directory(tmp_path)
    sdk.image_token_id = IMAGE_TOKEN + 1
    renderer = HFProcessorRenderer(str(model), processor_dataset(digests))
    # The processor still expands the frozen image token, which the config no longer names.
    with pytest.raises(ValueError, match="placeholder count disagrees with image payloads"):
        renderer.render(multimodal_record(0))
