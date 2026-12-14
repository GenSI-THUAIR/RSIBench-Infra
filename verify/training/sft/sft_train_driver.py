"""Trusted Tinker client for SFT performance runs and curve recording.

Receives ``endpoint config`` from callers, loads frozen messages, builds Datums via
tinker-cookbook or HF chat templates, validates forward responses, and runs cross-entropy/Adam;
all model, dataset, and resource constants come from task configuration without checkpoint save/load.

Example:
    python3 sft_perf_driver.py http://[::1]:8000 /logs/verifier verifier-config.json \
        --patch-sha256 <sha256>
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# How a refusal names the document every block below is read out of. The operator meeting one is
# holding the compiled per-branch configuration and nothing else, and the recorder of a frozen
# curve asset reaches this driver with a configuration `load_config` never saw, so the block is
# named at the read as well as at the check.
CONTRACT = "verifier config"
# The top-level names every SFT run is driven from, and the fields each section owes. Read back by
# `load_config` for the performance route, and quoted by the host contract that recomputes the same
# rates, so the performance manifest cannot report a field no route requires.
CONTRACT_KEYS = ("base_model_name", "model_path", "model_config_sha256", "dataset", "workload", "gate")
DATASET_KEYS = ("path", "sha256", "datum_sha256", "renderer", "train_on_what", "reduction", "max_length")
WORKLOAD_KEYS = ("batch_size", "warmup_steps", "timed_steps", "lora_rank", "adam", "loss_fn", "precision")


def resolve_future(value: object) -> Any:
    """Wait for a Tinker future, or return immediately if already resolved."""
    getter = getattr(value, "result", None)
    return getter() if callable(getter) else value


def tensor_values(value: object) -> list[float]:
    """Convert TensorData or list into a list of floats, failing loudly on type mismatch."""
    data = getattr(value, "data", value)
    listed = getattr(data, "tolist", None)
    data = listed() if callable(listed) else data
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
        raise TypeError(f"expected 1D tensor, got {type(data)!r}")
    return [float(item) for item in data]


def sha256_file(path: Path) -> str:
    """Compute file SHA256 in streaming chunks to avoid duplicating large files in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(payload: object) -> str:
    """Compute canonical JSON SHA256."""
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_json(output_dir: Path, name: str, payload: object) -> Path:
    """Write a driver artifact JSON to output_dir and return its path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return path


def validate_messages(messages: Sequence[Any], where: str) -> None:
    """Hold one record's turns to the skeleton both renderers read, naming the turn and the part.

    A frozen dataset is pinned by its digest alone, so a turn that is missing a key a renderer
    reads it by travels all the way into the run and reaches an operator as a bare ``KeyError``
    naming neither the record nor the turn - in the performance branch while a cluster is already
    held. Both renderers index the same skeleton, and a loader is the last place that still knows
    which row a turn came from, so the shape is checked here instead of in either renderer. That
    includes the shape of the content itself: a turn neither renderer can read is refused here
    rather than reaching one of them, which no longer knows the row and, for the processor
    renderer, cannot say which turn it skipped.
    """
    for index, message in enumerate(messages):
        turn = f"{where} messages[{index}]"
        if not isinstance(message, Mapping):
            raise TypeError(f"{turn} must be a conversation turn, not a {type(message).__name__}")
        absent = [key for key in ("role", "content") if key not in message]
        if absent:
            raise ValueError(f"{turn} is missing conversation fields {absent}")
        content = message["content"]
        # Each renderer reads one of these two shapes and nothing else: the text renderer tokenizes
        # a string turn by turn, the processor renderer walks a list of content parts. Anything
        # else - a mapping left by a converted dataset, the null content of a tool call, a number -
        # is trainable by neither, and the processor renderer skips what it cannot index, so such a
        # record would be refused only at the end, for carrying no images, by a message that names
        # no turn. Name the turn and the shape here instead.
        if not isinstance(content, (str, list)):
            shape = type(content).__name__
            raise TypeError(f"{turn} content must be text or a list of content parts, not a {shape}")
        if isinstance(content, str):
            continue
        for position, part in enumerate(content):
            item = f"{turn} content[{position}]"
            if not isinstance(part, Mapping):
                raise TypeError(f"{item} must be a content part, not a {type(part).__name__}")
            expected = ("type", "image") if part.get("type") == "image" else ("type",)
            absent = [key for key in expected if key not in part]
            if absent:
                raise ValueError(f"{item} is missing content fields {absent}")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load ``{"messages": [...]}`` JSONL records, failing immediately on malformed lines."""
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error
        if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
            raise TypeError(f"{path}:{line_number} must contain a messages list")
        validate_messages(record["messages"], f"{path}:{line_number}")
        records.append(record)
    return records


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load Parquet records whose messages column may be JSON-encoded strings to preserve mixed content types."""
    if path.suffix != ".parquet":
        return load_jsonl(path)
    import pyarrow.parquet as pq

    records = pq.read_table(path).to_pylist()
    # Name the offending row the same way the JSONL loader names a line: a frozen dataset holds
    # thousands of rows and the replayed window is selected by index, so an unlocated rejection
    # leaves a contributor no way to find the record that has to be repaired.
    for row, record in enumerate(records, start=1):
        if "messages" not in record:
            raise TypeError(f"{path}:{row} must contain a messages column")
        if isinstance(record["messages"], str):
            try:
                record["messages"] = json.loads(record["messages"])
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{row} messages is not valid JSON: {error}") from error
        if not isinstance(record["messages"], list):
            raise TypeError(f"{path}:{row} messages must be a list or JSON-encoded list")
        validate_messages(record["messages"], f"{path}:{row}")
    return records


def json_object(block: Any, where: str) -> Mapping[str, Any]:
    """Return one block of a compiled configuration once it is an object, naming one that is not.

    Every block read through here is then read key by key. A list or a scalar in place of one would
    otherwise report each of its required fields as missing, or raise an unnamed membership
    `TypeError`, and in the performance branch that verdict arrives only after the engine has
    loaded the model weights.
    """
    if not isinstance(block, Mapping):
        raise TypeError(f"{where} must be a JSON object, not a {type(block).__name__}")
    return block


def complete(block: Any, fields: Sequence[str], where: str) -> Mapping[str, Any]:
    """Return one block of a compiled configuration once it declares every field it owes.

    One spelling for the document and for each section inside it, so the block a field is missing
    from is named in the message rather than implied by which check caught it. Three wordings that
    differ only by the block in front of a shared stem leave a troubleshooting row, and a case
    written for one of them, standing for all three: a section refusal reworded into the document
    one would read the same way to every reader of this repository.
    """
    found = json_object(block, where)
    missing = [field for field in fields if field not in found]
    if missing:
        raise ValueError(f"{where} is missing fields {missing}")
    return found


def declared(block: Any, field: str, where: str) -> Any:
    """Return one field of a configuration block, naming the block that declares it nowhere.

    The fields read through here are the ones a route can reach with the field left out: the sets
    a whole route owes are read back by `load_config`, which knows the route, while a block this
    driver indexes on its own - the tokenizer files only one renderer reads, the Adam block and the
    rates inside it, the fields of an optional learning-rate schedule - is named where it is read.
    Read as a bare key error, the same field name appears under more than one block of the compiled
    configuration the operator is holding, and the recorder of a frozen curve asset builds a driver
    from a configuration no required-field check ever saw.
    """
    if field not in json_object(block, where):
        raise ValueError(f"{where} declares no {field}: {sorted(map(str, block))}")
    return block[field]


def load_config(path: Path) -> dict[str, Any]:
    """Load SFT verifier config and validate required top-level fields."""
    config = json.loads(path.read_text())
    # The file is the outermost block, read like every block inside it: the shape it arrived as is
    # named here too, and the sets each section owes are read back here rather than where they are
    # used, because this is the route that knows a performance branch is what asked for them.
    complete(config, CONTRACT_KEYS, str(path))
    complete(config["dataset"], DATASET_KEYS, f"{path} dataset")
    complete(config["workload"], WORKLOAD_KEYS, f"{path} workload")
    if config["workload"]["loss_fn"] != "cross_entropy":
        raise ValueError(f"{path} workload.loss_fn must be cross_entropy")
    return config


def datum_payload(datum: object) -> dict[str, object]:
    """Extract token/target/weight arrays from a Datum as a canonical cross-job input proof."""
    from sft_multimodal import model_input_payload

    inputs = datum.loss_fn_inputs
    if not isinstance(inputs, Mapping):
        raise TypeError("Datum.loss_fn_inputs must be a mapping")
    targets = [int(value) for value in tensor_values(inputs["target_tokens"])]
    return {
        **model_input_payload(datum.model_input, targets),
        "target_tokens": targets,
        "weights": tensor_values(inputs["weights"]),
    }


def scheduled_adam_params(workload: Mapping[str, Any], step: int,
                          peak_learning_rate: float | None = None) -> dict[str, Any]:
    """Return Adam parameters for 0-indexed optimizer update step, aligned with Megatron pre-update scheduling.

    Negative controls scale peak LR proportionally across the warmup/cosine curve. Tasks without
    an explicit lr_schedule keep a constant learning rate.
    """
    if type(step) is not int or step < 0:
        raise ValueError("optimizer step must be a non-negative integer")
    where = f"{CONTRACT} workload"
    adam = dict(json_object(declared(workload, "adam", where), f"{where}.adam"))
    peak = float(declared(adam, "learning_rate", f"{where}.adam"))
    override = peak if peak_learning_rate is None else float(peak_learning_rate)
    if not math.isfinite(override) or override < 0:
        raise ValueError("learning rate must be finite and non-negative")
    schedule = workload.get("lr_schedule")
    if schedule is None:
        adam["learning_rate"] = override
        return adam
    # A declared schedule is read field by field, and this is the last place that knows the rates
    # are a schedule rather than the peak beside it: both `lr_schedule.warmup_steps` and
    # `workload.warmup_steps` exist, so a bare key error would name a field the operator can find
    # under either block.
    where = f"{where}.lr_schedule"
    if declared(schedule, "style", where) != "cosine" or declared(schedule, "warmup_init", where) != 0:
        raise ValueError("only cosine scheduler warming up from 0 is supported")
    warmup = declared(schedule, "warmup_steps", where)
    total = declared(schedule, "total_steps", where)
    minimum = float(declared(schedule, "min_lr", where))
    if (type(warmup) is not int or type(total) is not int
            or not 0 <= warmup < total or not 0 <= minimum <= peak or peak <= 0):
        raise ValueError("invalid cosine scheduler parameters")
    if step >= total:
        raise ValueError("optimizer step exceeds fixed schedule length")
    if warmup and step <= warmup:
        rate = peak * step / warmup
    else:
        progress = (step - warmup) / (total - warmup)
        rate = minimum + (peak - minimum) * (1 + math.cos(math.pi * progress)) / 2
    adam["learning_rate"] = rate * override / peak
    return adam


class HFChatRenderer:
    """Build all-assistant masks turn by turn via HF chat template and verify equivalence with full tokenization.

    Aligns with verl MultiTurnSFTDataset text-only semantics without truncation or custom system
    prompts, excluding assistant headers from supervision.
    """

    def __init__(self, model_path: str, dataset: Mapping[str, Any]):
        from transformers import AutoTokenizer

        where = f"{CONTRACT} dataset"
        # Read once, like the processor renderer beside it: `render` is reached once per frozen
        # record, and the length a sample is refused against belongs to the section, not the record.
        self.max_length = int(declared(dataset, "max_length", where))
        if (declared(dataset, "train_on_what", where) != "all_assistant_messages"
                or declared(dataset, "reduction", where) != "batch_token_mean"):
            raise ValueError("hf_chat_template requires all_assistant_messages/batch_token_mean")
        # No required-field check reaches this block: `tokenizer_files` is read by this renderer
        # alone, so a contract that selects it and pins no digests would otherwise be refused by a
        # bare key error naming neither the renderer that wanted them nor the section they belong to.
        files = json_object(declared(dataset, "tokenizer_files", where), f"{where}.tokenizer_files")
        for name, expected in files.items():
            if sha256_file(Path(model_path) / name) != expected:
                raise ValueError(f"tokenizer file SHA mismatch: {name}")
        # Custom-architecture tokenizers may load local AutoConfig; the model directory is pinned by asset SHA.
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
        user = [{"role": "user", "content": ""}]
        one, two = self.tokens(user), self.tokens(user * 2)
        turn_length = len(two) - len(one)
        if turn_length <= 0:
            raise ValueError("chat template does not support turn-by-turn concatenation")
        self.system = one[:-turn_length]
        with_generation = self.tokens(user, generation=True)
        if with_generation[:len(one)] != one:
            raise ValueError("generation prompt altered existing user tokens")
        self.generation = with_generation[len(one):]
        if not self.generation:
            raise ValueError("chat template is missing assistant generation header")

    def tokens(self, messages, *, generation=False):
        result = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generation)
        return list(result["input_ids"] if isinstance(result, Mapping) else result)

    def render(self, record: Mapping[str, Any]) -> dict[str, Any]:
        messages = list(record["messages"])
        tokens, mask = [], []
        for index, message in enumerate(messages):
            if not isinstance(message["content"], str):
                raise TypeError(f"text renderer accepts string content only: messages[{index}]")
            turn = self.tokens([message])
            if index and message["role"] != "system":
                if turn[:len(self.system)] != self.system:
                    raise ValueError("chat template system prefix mismatch")
                turn = turn[len(self.system):]
            if message["role"] == "assistant":
                if turn[:len(self.generation)] != self.generation:
                    raise ValueError("assistant header disagrees with generation prefix")
                mask.extend([0.0] * len(self.generation) + [1.0] * (len(turn) - len(self.generation)))
            else:
                mask.extend([0.0] * len(turn))
            tokens.extend(turn)
        if tokens != self.tokens(messages):
            raise ValueError("turn-by-turn tokenization disagrees with full chat template")
        if len(tokens) > self.max_length:
            raise ValueError(f"sample length {len(tokens)} exceeds max_length (truncation=error)")
        if not any(mask[1:]):
            raise ValueError("conversation has no assistant supervised tokens")
        return {"model_input": tokens[:-1], "target_tokens": tokens[1:], "weights": mask[1:], "images": []}


class SFTDriver:
    """Hold client state, frozen Datums, and call accounting for one SFT experiment."""

    def __init__(self, endpoint: str, config: Mapping[str, Any], *, service_client: Any | None = None):
        self.config = config
        # Named here rather than left to `load_config`, because only the performance route runs that
        # check: the recorder of a frozen curve asset reads the configuration file itself and builds
        # a driver out of it, so being a name every SFT configuration must declare is not by itself
        # a promise it is there.
        self.dataset = json_object(declared(config, "dataset", CONTRACT), f"{CONTRACT} dataset")
        self.workload = json_object(declared(config, "workload", CONTRACT), f"{CONTRACT} workload")
        model_path = str(declared(config, "model_path", CONTRACT))
        self.calls: list[str] = []

        import tinker
        self.tinker = tinker
        renderer = str(declared(self.dataset, "renderer", f"{CONTRACT} dataset"))
        self.multimodal = renderer == "hf_processor"
        if self.multimodal:
            from sft_multimodal import HFProcessorRenderer

            self.renderer = HFProcessorRenderer(model_path, self.dataset)
        elif renderer == "hf_chat_template":
            self.renderer = HFChatRenderer(model_path, self.dataset)
        else:
            from tinker_cookbook import renderers
            from tinker_cookbook.renderers import TrainOnWhat
            from tinker_cookbook.supervised.data import conversation_to_datum
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            self.conversation_to_datum = conversation_to_datum
            self.train_on_what = TrainOnWhat(
                str(declared(self.dataset, "train_on_what", f"{CONTRACT} dataset"))
            )
            tokenizer = get_tokenizer(model_path)
            self.renderer = renderers.get_renderer(renderer, tokenizer)
        # This task fixes all-assistant SFT semantics; suppress per-Datum repeated warnings.
        logging.getLogger("tinker_cookbook.renderers.base").setLevel(logging.ERROR)
        service = service_client if service_client is not None else tinker.ServiceClient(base_url=endpoint)
        self.training_client = service.create_lora_training_client(
            base_model=str(declared(config, "base_model_name", CONTRACT)),
            rank=int(declared(self.workload, "lora_rank", f"{CONTRACT} workload")),
        )

    def build_datums(self, records: Sequence[Mapping[str, Any]]) -> list[Any]:
        """Convert frozen messages into cookbook 0.4.x mean-reduced Datums."""
        where = f"{CONTRACT} dataset"
        if self.multimodal or self.dataset["renderer"] == "hf_chat_template":
            from sft_multimodal import build_batch_datums

            return build_batch_datums(self.tinker, [self.renderer.render(record) for record in records],
                                      int(self.workload["batch_size"]))
        # Read once for the whole window, and named: the recorder route reaches this builder with a
        # dataset section no required-field check read, and the cookbook renderer is handed both of
        # these as positional arguments it would fail on without naming either.
        max_length = int(declared(self.dataset, "max_length", where))
        reduction = str(declared(self.dataset, "reduction", where))
        return [
            self.conversation_to_datum(
                list(record["messages"]),
                self.renderer,
                max_length,
                self.train_on_what,
                reduction=reduction,
            )
            for record in records
        ]

    def datum_sha256(self, datums: Sequence[object]) -> str:
        """Compute canonical SHA256 over a list of Datums."""
        return canonical_sha256([datum_payload(datum) for datum in datums])

    def validate_datums(self, datums: Sequence[object]) -> dict[str, int | bool]:
        """Validate shifted target lengths, masks, and finite weights, returning deterministic token counts."""
        input_tokens = 0
        supervised_tokens = 0
        zero_weight_tokens = 0
        image_count = 0
        image_token_count = 0
        for datum in datums:
            payload = datum_payload(datum)
            targets = payload["target_tokens"]
            weights = payload["weights"]
            model_input = payload["model_input"]
            if len(model_input) != len(targets) or len(targets) != len(weights):
                raise ValueError("Datum input/target/weight length mismatch")
            if not all(math.isfinite(float(value)) and float(value) >= 0 for value in weights):
                raise ValueError("Datum weights contain negative or non-finite values")
            if not any(float(value) > 0 for value in weights):
                raise ValueError("Datum has no assistant supervised tokens")
            input_tokens += len(model_input)
            supervised_tokens += sum(float(value) > 0 for value in weights)
            zero_weight_tokens += sum(float(value) == 0 for value in weights)
            for item in payload.get("images", []):
                image_count += 1
                image_token_count += item["expected_tokens"]
        counts = {
            "datum_count": len(datums),
            "input_token_count": input_tokens,
            "supervised_token_count": supervised_tokens,
            "zero_weight_token_count": zero_weight_tokens,
            "has_masked_tokens": zero_weight_tokens > 0,
        }
        if self.multimodal:
            counts.update(image_count=image_count, image_token_count=image_token_count)
        return counts

    def _validate_forward(self, result: object, datums: Sequence[object]) -> dict[str, Any]:
        """Validate forward output schema/lengths/finiteness and compute diagnostic trusted NLL."""
        outputs = getattr(result, "loss_fn_outputs", None)
        if not isinstance(outputs, Sequence) or len(outputs) != len(datums):
            raise ValueError("forward returned datum count disagrees with request")
        logprob_tensors: list[Any] = []
        logprob_values: list[float] = []
        for index, (datum, output) in enumerate(zip(datums, outputs, strict=True)):
            if not isinstance(output, Mapping) or "logprobs" not in output:
                raise ValueError("forward output missing logprobs")
            logprobs = tensor_values(output["logprobs"])
            expected = len(tensor_values(datum.loss_fn_inputs["target_tokens"]))
            if len(logprobs) != expected or not all(math.isfinite(value) for value in logprobs):
                raise ValueError(f"forward datum[{index}] logprobs: expected_length={expected}, "
                                 f"actual_length={len(logprobs)}, nonfinite_count="
                                 f"{sum(not math.isfinite(value) for value in logprobs)}")
            logprob_tensors.append(output["logprobs"])
            logprob_values.extend(logprobs)
        weights = [tensor_values(datum.loss_fn_inputs["weights"]) for datum in datums]
        total_weight = math.fsum(v for row in weights for v in row)
        if total_weight <= 0:
            raise ValueError("forward batch has no positive loss weights")
        try:
            weighted_nll = math.fsum(
                lp * weight for output, row in zip(logprob_tensors, weights, strict=True)
                for lp, weight in zip(tensor_values(output), row, strict=True)
            )
        except OverflowError as error:
            # Each logprob is finite on its own, yet their weighted sum is not representable.
            raise ValueError(f"forward logprobs overflow the trusted loss: {error}") from error
        mean_nll = -weighted_nll / total_weight
        if not math.isfinite(mean_nll):
            raise ValueError("compute_mean_nll returned non-finite value")
        return {
            "datum_count": len(datums),
            "logprob_count": len(logprob_values),
            "logprob_sum": float(sum(logprob_values)),
            "logprob_mean": statistics.fmean(logprob_values),
            "mean_nll": mean_nll,
        }

    def adam_params(self) -> Any:
        """Build Tinker AdamParams (including weight_decay and grad_clip_norm) from task config."""
        return self.tinker.AdamParams(**scheduled_adam_params(self.workload, self.calls.count("optim_step")))

    def accumulated_update(self, batches: Sequence[Sequence[object]]) -> dict[str, Any]:
        """Submit forward_backward calls followed by one optimizer update."""
        futures: list[tuple[object, Sequence[object]]] = []
        for batch in batches:
            self.calls.append("forward_backward")
            futures.append(
                (self.training_client.forward_backward(list(batch), loss_fn="cross_entropy"), batch)
            )
        adam = self.adam_params()
        optim_future = self.training_client.optim_step(adam)
        self.calls.append("optim_step")
        results = [self._validate_forward(resolve_future(future), batch) for future, batch in futures]
        optim_result = resolve_future(optim_future)
        metrics = getattr(optim_result, "metrics", {})
        if metrics is not None and not isinstance(metrics, Mapping):
            raise TypeError("optim_step.metrics must be a mapping")
        if isinstance(metrics, Mapping) and any(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and not math.isfinite(float(value))
            for value in metrics.values()
        ):
            raise ValueError("optim_step.metrics contains non-finite values")
        result = {
            "batch_count": len(batches),
            "datum_count": sum(int(result["datum_count"]) for result in results),
            "mean_nll": statistics.fmean(float(result["mean_nll"]) for result in results),
            "logprob_sum": sum(float(result["logprob_sum"]) for result in results),
        }
        if "lr_schedule" in self.workload:
            if not isinstance(metrics, Mapping) or metrics.get("skyrl.ai/learning_rate") != adam.learning_rate:
                raise ValueError("optimizer returned learning_rate disagrees with trusted scheduler")
            result["learning_rate"] = adam.learning_rate
        return result


def start_index(dataset: Mapping[str, Any]) -> int:
    """Resolve the first frozen record of the replayed window as a non-negative index."""
    value = dataset.get("start_index", 0)
    if type(value) is not int or value < 0:
        raise ValueError(f"dataset.start_index must be a non-negative integer, not {value!r}")
    return value


def load_performance_datums(driver: SFTDriver) -> tuple[list[list[Any]], dict[str, Any]]:
    """Validate full frozen dataset first; CI may run a prefix while recording per-batch counts for host audit."""
    path = Path(str(driver.dataset["path"]))
    actual_sha = sha256_file(path)
    if actual_sha != str(driver.dataset["sha256"]):
        raise ValueError(f"dataset SHA256 mismatch: {actual_sha}")
    records = load_records(path)
    batch_size = int(driver.workload["batch_size"])
    step_count = int(driver.workload["warmup_steps"]) + int(driver.workload["timed_steps"])
    validation_steps = driver.config.get("sft_validation_steps", driver.dataset.get("validation_steps", step_count))
    if type(validation_steps) is not int or validation_steps < max(1, step_count):
        raise ValueError("sft_validation_steps must be a positive integer covering all executed steps")
    start = start_index(driver.dataset)
    selected = records[start : start + batch_size * validation_steps]
    if len(selected) != batch_size * validation_steps:
        raise ValueError("frozen SFT dataset does not have enough records for warmup/timed steps")
    datums = driver.build_datums(selected)
    actual_datum_sha = driver.datum_sha256(datums)
    if actual_datum_sha != str(driver.dataset["datum_sha256"]):
        raise ValueError(f"Datum SHA256 mismatch: {actual_datum_sha}")
    counts = driver.validate_datums(datums)
    batches = [datums[index : index + batch_size] for index in range(0, len(datums), batch_size)]
    if "sft_validation_steps" in driver.config or "validation_steps" in driver.dataset:
        validated_batches = [driver.validate_datums(batch) for batch in batches]
        counts = driver.validate_datums(datums[:batch_size * step_count])
        counts["dataset_validation"] = validated_batches
        batches = batches[:step_count]
    return batches, counts


def configure_api_key(config: Mapping[str, Any]) -> None:
    """Configure the fixed API key required by the Tinker SDK client."""
    os.environ.setdefault("TINKER_API_KEY", str(config.get("api_key", "tml-harbor-dummy")))
