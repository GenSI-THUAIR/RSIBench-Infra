"""Trusted multimodal SFT inputs rendered via HF processor, preserving image positions and next-token alignment.

Configured by SFT driver dataset/model_path without network access or model weights.
Example: HFProcessorRenderer(model_path, dataset).render(record).
Images replace expanded placeholder tokens in place as ordered ImageChunks rather than being appended at the end.
"""
from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import io
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class UntrainableSample(ValueError):
    """Sample explicitly dropped upstream as overlong or targetless; caught only during asset freezing."""


def validate_images(tokens: Sequence[int], images: Sequence[Mapping[str, Any]]) -> None:
    """Verify image contents, order, non-overlap, and expanded placeholders in shifted model_input coordinates."""
    end = 0
    for item in images:
        offset, count, token = item["offset"], item["expected_tokens"], item["token_id"]
        if any(type(v) is not int for v in (offset, count, token)):
            raise ValueError("image position and token count must be integers")
        if offset < end or count <= 0 or offset + count > len(tokens):
            raise ValueError("image positions overlap, are out of order, or exceed token bounds")
        if list(tokens[offset:offset + count]) != [token] * count:
            raise ValueError("image placeholder mismatches expanded tokens")
        if item["format"] not in {"jpeg", "png"}:
            raise ValueError("unsupported image format")
        data = base64.b64decode(item["data"], validate=True)
        if not data or hashlib.sha256(data).hexdigest() != item["sha256"]:
            raise ValueError("image SHA256 mismatch")
        end = offset + count


def model_input_from_payload(tinker: Any, tokens: Sequence[int], images: Sequence[Mapping[str, Any]]) -> Any:
    if not images:
        return tinker.types.ModelInput.from_ints(list(tokens))
    validate_images(tokens, images)
    chunks = []
    start = 0
    for item in images:
        offset = item["offset"]
        if offset > start:
            chunks.append(tinker.types.EncodedTextChunk(tokens=list(tokens[start:offset])))
        chunks.append(tinker.types.ImageChunk(
            data=base64.b64decode(item["data"], validate=True), format=item["format"],
            expected_tokens=item["expected_tokens"],
        ))
        start = offset + item["expected_tokens"]
    if start < len(tokens):
        chunks.append(tinker.types.EncodedTextChunk(tokens=list(tokens[start:])))
    return tinker.types.ModelInput(chunks=chunks)


def model_input_payload(model_input: Any, targets: Sequence[int]) -> dict[str, Any]:
    """Reconstruct canonical token and image proofs from SDK requests while preserving text-only byte semantics."""
    chunks = getattr(model_input, "chunks", [])
    if not any(getattr(chunk, "type", None) == "image" for chunk in chunks):
        return {"model_input": [int(token) for token in model_input.to_ints()]}
    if not chunks or getattr(chunks[0], "type", None) != "encoded_text" or not chunks[0].tokens:
        raise ValueError("multimodal SFT input must start with text tokens")
    tokens = [chunks[0].tokens[0], *targets[:-1]]
    images = []
    offset = 0
    for chunk in chunks:
        if chunk.type == "encoded_text":
            text = list(chunk.tokens)
            if tokens[offset:offset + len(text)] != text:
                raise ValueError("multimodal SFT text/target shift mismatch")
            offset += len(text)
        elif chunk.type == "image":
            count = chunk.expected_tokens
            if type(count) is not int or count <= 0 or offset + count > len(tokens):
                raise ValueError("ImageChunk expected_tokens missing or out of range")
            data = bytes(chunk.data)
            images.append({"offset": offset, "expected_tokens": count, "token_id": tokens[offset],
                           "data": base64.b64encode(data).decode(), "format": chunk.format,
                           "sha256": hashlib.sha256(data).hexdigest()})
            offset += count
        else:
            raise ValueError(f"unsupported ModelInput chunk: {chunk.type}")
    if offset != len(tokens):
        raise ValueError("multimodal input/target length mismatch")
    validate_images(tokens, images)
    return {"model_input": tokens, "images": images}


def _ids(value: Any) -> list[int]:
    values = value.tolist() if hasattr(value, "tolist") else value
    if values and isinstance(values[0], list):
        if len(values) != 1:
            raise ValueError("processor returned multiple sequences for a single message")
        values = values[0]
    if not values or any(type(token) is not int for token in values):
        raise ValueError("processor did not return a valid token sequence")
    return values


class HFProcessorRenderer:
    """Dual prompt/full rendering matching upstream SFT last-assistant semantics without truncation."""

    def __init__(self, model_path: str, dataset: Mapping[str, Any]):
        from transformers import AutoConfig, AutoProcessor

        if dataset["train_on_what"] != "last_assistant_message" or dataset["reduction"] != "batch_token_mean":
            raise ValueError("HF processor SFT requires last_assistant_message / batch_token_mean")
        for name, sha in dataset["processor_files"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("processor file must be a relative path inside the model directory")
            if hashlib.sha256((Path(model_path) / name).read_bytes()).hexdigest() != sha:
                raise ValueError(f"processor file SHA256 mismatch: {name}")
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.image_token_id = AutoConfig.from_pretrained(model_path, local_files_only=True).image_token_id
        self.max_length = int(dataset["max_length"])

    def render(self, record: Mapping[str, Any]) -> dict[str, Any]:
        from PIL import Image

        messages = copy.deepcopy(record["messages"])
        if not messages or messages[-1]["role"] != "assistant":
            raise ValueError("SFT sample must end with an assistant message")
        payloads = []
        for index, message in enumerate(messages):
            content = message["content"]
            if isinstance(content, list):
                for position, part in enumerate(content):
                    if part["type"] == "image":
                        where = f"messages[{index}] content[{position}]"
                        # Partition rather than unpack a split, and name the turn and the part the
                        # pixels were read from: a record that was never frozen into a data URI (a
                        # bare path or URL has no comma, and an image column converted from another
                        # layout holds no text at all), or one whose payload base64 cannot decode,
                        # must be named here instead of leaving an unpacking error or a bare
                        # binascii message for whoever is freezing the assets.
                        uri = part["image"] if isinstance(part["image"], str) else ""
                        header, _, data = uri.partition(",")
                        if header not in {"data:image/jpeg;base64", "data:image/png;base64"}:
                            raise ValueError(f"frozen images must use JPEG/PNG data URIs: {where}")
                        try:
                            raw = base64.b64decode(data, validate=True)
                        except binascii.Error as error:
                            raise ValueError(f"frozen image data is not valid base64 at {where}: {error}") from error
                        payloads.append({"data": data, "format": header.split("/")[1].split(";")[0],
                                         "sha256": hashlib.sha256(raw).hexdigest()})
                        # Decode frozen images explicitly via PIL so the processor avoids URL fetches or torchvision JPEG builds.
                        with Image.open(io.BytesIO(raw)) as image:
                            part["image"] = image.convert("RGB")
        if not payloads:
            raise ValueError("multimodal SFT sample is missing images")
        prompt = self.processor.apply_chat_template(messages[:-1], add_generation_prompt=True,
                                                    tokenize=True, return_dict=True)
        full = self.processor.apply_chat_template(messages, add_generation_prompt=False,
                                                  tokenize=True, return_dict=True)
        tokens, prefix = _ids(full["input_ids"]), _ids(prompt["input_ids"])
        if len(tokens) > self.max_length:
            raise UntrainableSample("VLM sample exceeds max_length; drop during freezing instead of truncating at runtime")
        if len(prefix) >= len(tokens):
            raise UntrainableSample("VLM sample has no assistant target tokens")
        if tokens[:len(prefix)] != prefix:
            raise ValueError("processor prompt/full alignment mismatch")
        images = []
        offset = 0
        while offset < len(tokens) - 1:
            if tokens[offset] != self.image_token_id:
                offset += 1
                continue
            end = offset + 1
            while end < len(tokens) - 1 and tokens[end] == self.image_token_id:
                end += 1
            if len(images) >= len(payloads):
                raise ValueError("more image placeholders than image payloads")
            images.append({**payloads[len(images)], "offset": offset,
                           "expected_tokens": end - offset, "token_id": self.image_token_id})
            offset = end
        if len(images) != len(payloads):
            raise ValueError("image placeholder count disagrees with image payloads")
        grid = full["image_grid_thw"]
        grid = grid.tolist() if hasattr(grid, "tolist") else grid
        merge = self.processor.image_processor.merge_size
        counts = [int(t) * int(h) * int(w) // (merge * merge) for t, h, w in grid]
        if counts != [item["expected_tokens"] for item in images]:
            raise ValueError("processor image grid disagrees with token count")
        validate_images(tokens[:-1], images)
        return {"model_input": tokens[:-1], "target_tokens": tokens[1:], "images": images,
                "weights": [0.0] * (len(prefix) - 1) + [1.0] * (len(tokens) - len(prefix))}


def build_batch_datums(tinker: Any, payloads: Sequence[Mapping[str, Any]], batch_size: int) -> list[Any]:
    """Normalize effective tokens uniformly across each optimizer batch to match upstream DefaultCollator scaling."""
    if batch_size <= 0 or len(payloads) % batch_size:
        raise ValueError("multimodal SFT requires a complete fixed batch")
    datums = []
    for start in range(0, len(payloads), batch_size):
        batch = payloads[start:start + batch_size]
        total = sum(sum(item["weights"]) for item in batch)
        if total <= 0:
            raise ValueError("SFT batch has no supervised tokens")
        for item in batch:
            targets = item["target_tokens"]
            # Tinker TensorData 0.19 canonicalizes float32 weights before the
            # Datum SHA; do the same explicitly so CPU freeze and remote Driver
            # produce identical hashes.
            weights = [struct.unpack("f", struct.pack("f", v / total))[0] for v in item["weights"]]
            datums.append(tinker.types.Datum(
                model_input=model_input_from_payload(tinker, item["model_input"], item["images"]),
                loss_fn_inputs={
                    "target_tokens": tinker.types.TensorData(data=targets, dtype="int64", shape=[len(targets)]),
                    "weights": tinker.types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
                },
            ))
    return datums
