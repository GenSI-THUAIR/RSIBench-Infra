"""Drive a complete RL training evaluation from an unpatched clean environment using the trusted Tinker client.

The system under test is a remote Tinker API server (SkyRL for these tasks). This script is the trusted side:
prompts, random seeds, rewards, advantages, loss definitions, step counts, and timing all live here
outside agent control. It calls only public Tinker primitives so any Tinker-compatible
backend works without engine-specific assumptions.

VL multimodal mode (enabled when all dataset records carry an image field):

    - Prompts use a pre-expanded view (N_i contiguous <|image_pad|> tokens per image,
      computed by the same HF image_processor grid as the server). Both sampling and training
      send the expanded view so vLLM prompt_logprobs indices and teacher-forced probe
      offsets stay aligned while the engine deduplicates image tokens before vLLM.
      
    - ModelInput = EncodedTextChunk(expanded tokens) + N ImageChunks (base64 PNG),
      matching the verl_tinker wire contract; server processor mismatches fail fast
      with HTTP 422 rather than drifting silently.
    - max_prompt_tokens is accounted against the expanded token length.

Phases (single training client, fixed order):

    P0  save_state           Snapshot pristine state
    P1  deterministic gate   Sampling probes, teacher-forced logprob probes,
                             and frozen-trajectory replay recording all signals
    P2  load_state           Restore pristine P0 state
    P3  warmup               Untimed live RL steps producing statistical diagnostics
    P4  timed                Timed live RL steps measuring throughput

Cross-run comparison happens on the host verifier; this driver records raw signals.
Frozen trajectories provide fixed inputs and baseline signals provide expected
outputs from calibration runs (`--record`).

Args:
    endpoint      Target Tinker API server URL
    output_dir    Output artifact directory
    config_path   Task verifier-config.json path
    --record      Calibration mode: sample frozen trajectories when absent and write
                  recorded signals to baseline-signals.json
    --durable-output-root
                  Calibration only: atomically mirror artifacts to ROOT/$HARBOR_TRIAL_ID
                  to prevent loss if pods recycle after completion

Outputs:
    gate-signals.json    Recorded gate signals and checkpoint paths
    train-summary.json   Timing summary and per-step breakdown
    frozen-trajectories.json / baseline-signals.json  (--record only)

Example:
    python3 rl_train_driver.py 'http://[2605:340::1]:8000' \
        /logs/verifier /logs/verifier/verifier-config.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import statistics
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import rl_rewards
from rl_curve_protocol import POLICY_BLOCK
from rl_performance_contract import length_observations
from rl_objective import group_advantages as _group_advantages, validate_ppo_workload, validate_ppo_kl_workload

# The top-level names of a contract this driver reads on either route: the three blocks it reads
# key by key, and the two model names it creates the training client with. Shared by the contract
# check the performance route runs and the one the constructor runs, so the two cannot name
# different sets; the fields *inside* a block stay with the check that knows the route, because a
# curve gate legally declares a different set of them than a legacy one does.
CONTRACT_KEYS = ("base_model_name", "model_path", "dataset", "workload", "gate")
# What a refusal reached from the constructor names, since only the performance route arrives with
# a file path to quote: both routes are handed the compiled contract of the run under this name.
CONTRACT = "verifier config"
WORKLOAD_KEYS = (
    "reward",
    "group_size",
    "groups_per_batch",
    "max_prompt_tokens",
    "max_response_tokens",
    "minibatch_size",
    "ppo_epochs",
    "loss_fn",
    "lora_rank",
    "temperature",
    "top_p",
    "sampling_seed",
    "warmup_steps",
    "timed_steps",
    "adam",
)
GATE_KEYS = (
    "frozen_trajectories",
    "baseline_signals",
    "baseline_fingerprint",
    "sampler_probe_prompts",
    "sampler_probe_max_tokens",
    "replay_steps",
    "replay_batch_size",
    "tolerances",
)
SIGNALS_SCHEMA = "rl-gate-signals/1"
# Curve protocols (consecutive optimizer steps on fixed inputs): rl-curve/4..6 and train-curve/1.
# They omit legacy probe/replay keys and need only frozen path and schedule.
CURVE_PROTOCOLS = frozenset({"rl-curve/4", "rl-curve/5", "rl-curve/6", "train-curve/1"})
SEED_MODULUS = 2**31 - 1


def write_json_artifact(
    output_dir: Path,
    name: str,
    payload: Any,
    *,
    indent: int | None = None,
    durable_output_dir: Path | None = None,
) -> Path:
    """Write JSON atomically via temp file and rename when durable_output_dir is configured."""
    text = json.dumps(payload, indent=indent) + "\n"
    output = output_dir / name
    output.write_text(text)
    if durable_output_dir is not None:
        durable_output_dir.mkdir(parents=True, exist_ok=True)
        durable = durable_output_dir / name
        temporary = durable_output_dir / f".{name}.{os.getpid()}.tmp"
        temporary.write_text(text)
        os.replace(temporary, durable)
        print(
            json.dumps({"phase": "durable", "artifact": name, "path": str(durable)}),
            flush=True,
        )
    return output


# --------------------------------------------------------------------------- #
# Tinker SDK compatibility layer
#
# Tinker result field names vary across SDK versions (for example samples vs
# sequences). Centralize lookups here and fail loudly with observed fields rather
# than silently falling back to defaults.
#
# --------------------------------------------------------------------------- #


def first_attr(value: object, names: Sequence[str], what: str) -> Any:
    """Read the first matching attribute from candidate names, failing loudly with observed fields."""
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    raise RuntimeError(
        f"Tinker {what} is missing all of {list(names)}; observed fields: "
        f"{sorted(name for name in dir(value) if not name.startswith('_'))}"
    )


def resolve_future(value: object) -> Any:
    """Wait uniformly on either a Tinker APIFuture or ConcurrentFuture."""
    getter = getattr(value, "result", None)
    return getter() if callable(getter) else value


def sampled_sequences(response: object) -> list[Any]:
    """Return all sequences produced by one sample call."""
    return list(first_attr(response, ("sequences", "samples"), "SampleResponse"))


def as_floats(values: object) -> list[float]:
    """Normalize list, numpy array, or optional logprob entries into a list of floats."""
    listed = getattr(values, "tolist", None)
    items = listed() if callable(listed) else values
    if not isinstance(items, Sequence):
        raise TypeError(f"Expected a sequence, got {type(items)!r}")
    return [0.0 if value is None else float(value) for value in items]


def sequence_tokens(sequence: object) -> list[int]:
    """Extract token IDs from a sampled sequence."""
    return [int(token) for token in first_attr(sequence, ("tokens",), "sample")]


def sequence_logprobs(sequence: object) -> list[float]:
    """Extract per-token logprobs from a sampled sequence."""
    return as_floats(first_attr(sequence, ("logprobs",), "sample"))


def datum_tensor(loss_fn_output: Mapping[str, Any] | object, key: str) -> list[float]:
    """Extract per-datum tensors from forward_backward outputs, returning empty lists when absent.

    `loss_fn_outputs[i]` is a `dict[str, TensorData]` whose keys vary by backend
    (`logprobs`, `elementwise_loss`, `values`), so missing keys are expected.
    
    """
    container: Mapping[str, Any] = (
        loss_fn_output
        if isinstance(loss_fn_output, Mapping)
        else getattr(loss_fn_output, "__dict__", {})
    )
    if key not in container:
        return []
    return as_floats(container[key])


def sanitize_metric_name(name: str) -> str:
    """Normalize server metric keys into dot-safe gate paths.

    Replaces `.` and `:` with `_` (for example `skyrl.ai/grad_norm` -> `skyrl_ai/grad_norm`).
    
    
    """
    return name.replace(".", "_").replace(":", "_")


def scalar_metrics(response: object) -> dict[str, float]:
    """Collect all finite scalar metrics from a Tinker response with path-safe key names.

    Both `ForwardBackwardOutput` and `OptimStepResponse` expose backend-dependent
    keys in `metrics: dict[str, float]`, so all finite scalars are preserved.
    
    
    """
    metrics_attr = (
        response.get("metrics")
        if isinstance(response, Mapping)
        else getattr(response, "metrics", None)
    )
    if metrics_attr is None:
        return {}
    if not isinstance(metrics_attr, Mapping):
        raise TypeError(f"Tinker metrics is not a mapping: {type(metrics_attr)!r}")
    metrics: dict[str, float] = {}
    for name, value in metrics_attr.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        number = float(value)
        if math.isfinite(number):
            metrics[sanitize_metric_name(str(name))] = number
    return metrics


def restore_state(training_client: object, path: str) -> None:
    """Restore the training client to a checkpoint including optimizer state."""
    for name in ("load_state_with_optimizer", "load_state"):
        method = getattr(training_client, name, None)
        if method is not None:
            resolve_future(method(path))
            return
    raise RuntimeError("TrainingClient exposes neither load_state_with_optimizer nor load_state")


def checkpoint_path(response: object) -> str:
    """Extract the checkpoint path returned by save_state."""
    return str(first_attr(response, ("path",), "SaveStateResponse"))


# --------------------------------------------------------------------------- #
# Configuration and dataset loading
# --------------------------------------------------------------------------- #


def json_object(block: Any, where: str) -> Mapping[str, Any]:
    """Return one block of a compiled contract once it is an object, naming one that is not.

    Every block below is read key by key. A list or a scalar in place of one would otherwise report
    each of its required fields as missing, or raise a membership `TypeError` naming nothing at all,
    and the operator reading either is holding the compiled contract the block came from.
    """
    if not isinstance(block, Mapping):
        raise TypeError(f"{where} must be a JSON object, not a {type(block).__name__}")
    return block


def complete(block: Any, fields: Sequence[str], where: str) -> Mapping[str, Any]:
    """Return one block of a compiled contract once it declares every field, naming what it omits."""
    missing = [field for field in fields if field not in json_object(block, where)]
    if missing:
        raise ValueError(f"{where} is missing fields {missing}")
    return block


def declared(block: Any, field: str, where: str) -> Any:
    """Return one field of a compiled contract block, naming the block that leaves it out.

    The blocks read through here are the ones a route can reach with a field left out: a workload
    names the reward it is scored by, that reward names its kind, and a workload that switches batch
    balancing on owes the order and the parallel width it is balanced across, while a set of fields
    a whole route owes is read back by `complete` instead. Read where they are used, a bare key
    error names the field and nothing else, while the operator is holding a compiled contract in
    which the same field name appears under more than one block - and the curve route reaches this
    driver with a config `load_config` never saw, so being the required field of a block is not by
    itself a promise it is there.
    """
    if field not in json_object(block, where):
        raise ValueError(f"{where} declares no {field}: {sorted(map(str, block))}")
    return block[field]


def pinned_curve_version(config: Mapping[str, Any]) -> Any:
    """Return the protocol version the gate policy of a contract pins, or None when it pins none.

    Three reads of this driver and one of the performance driver beside it turn on the answer -
    which fields the gate block owes, whether probe prompts count towards the prompt total, and
    whether the legacy checkpoint CLI refuses the run - and a legacy contract declares no policy at
    all, so every one of them asks for a block that may be absent. Asking once is what keeps the
    block named through `POLICY_BLOCK` in one place rather than four; the shape of a policy that is
    present is settled by the protocol this name comes from, not here.
    """
    return config.get(POLICY_BLOCK, {}).get("version")


def load_config(config_path: Path) -> dict[str, Any]:
    """Load task config and validate every required field, failing loudly on omissions."""
    config = json.loads(config_path.read_text())
    complete(config, CONTRACT_KEYS, str(config_path))
    complete(config["workload"], WORKLOAD_KEYS, f"{config_path} workload")
    gate_keys = GATE_KEYS
    if pinned_curve_version(config) in CURVE_PROTOCOLS or config.get("diagnostic_only") is True:
        gate_keys = ("frozen_trajectories", "replay_steps", "replay_batch_size")
    complete(config["gate"], gate_keys, f"{config_path} gate")
    reward_kind = declared(config["workload"]["reward"], "kind", f"{config_path} workload.reward")
    if reward_kind not in (*rl_rewards.KINDS, "source-file"):
        raise ValueError(
            f"workload.reward.kind must be one of {rl_rewards.KINDS}, got {reward_kind}"
        )
    minibatch = int(config["workload"]["minibatch_size"])
    rollouts = int(config["workload"]["groups_per_batch"]) * int(
        config["workload"]["group_size"]
    )
    if rollouts % minibatch:
        raise ValueError(
            f"Rollouts per step ({rollouts}) must be divisible by minibatch_size ({minibatch})"
        )
    if config["workload"]["loss_fn"] == "ppo":
        validate_ppo_workload(config["workload"])
    if config["workload"]["loss_fn"] == "custom_from_config":
        validate_ppo_kl_workload(config["workload"])
    return config


def load_prompts(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Load evaluation prompts in deterministic order.

    Prompts stay byte-identical between baseline and candidate runs; when
    `dataset.shuffle_seed` is set, apply one deterministic shuffle.
    """
    dataset = config["dataset"]
    # Split JSONL strictly on \n because str.splitlines() splits on Unicode line separators
    # such as U+2028 found in math prompts.
    contents = Path(str(dataset["path"])).read_bytes()
    if dataset.get("jsonl_sha256") is not None and hashlib.sha256(contents).hexdigest() != dataset["jsonl_sha256"]:
        raise ValueError("Training dataset JSONL SHA256 disagrees with pinned asset digest")
    records = [
        json.loads(line)
        for line in contents.decode().split("\n")
        if line.strip()
    ]
    if dataset.get("row_count") is not None and len(records) != dataset["row_count"]:
        raise ValueError("Training dataset row_count disagrees with pinned asset count")
    if dataset.get("shuffle_seed") is not None:
        if dataset.get("shuffle_kind") == "torch-randperm":
            import torch
            generator = torch.Generator().manual_seed(int(dataset["shuffle_seed"]))
            records = [records[i] for i in torch.randperm(len(records), generator=generator).tolist()]
        else:
            random.Random(int(dataset["shuffle_seed"])).shuffle(records)
    workload = config["workload"]
    performance_total = int(workload["groups_per_batch"]) * (
        int(workload["warmup_steps"]) + int(workload["timed_steps"])
    )
    gate = config["gate"]
    groups_per_replay = max(
        1,
        (int(gate["replay_batch_size"]) + int(workload["group_size"]) - 1)
        // int(workload["group_size"]),
    )
    gate_total = int(gate["replay_steps"]) * groups_per_replay
    if pinned_curve_version(config) not in CURVE_PROTOCOLS and config.get("diagnostic_only") is not True:
        # Probes belong to legacy v1/v2; curve record/perf only loads training prompts.
        gate_total = max(gate_total, int(gate["sampler_probe_prompts"]))
    # The gate profile sets warmup and timed steps to 0 and runs only frozen replay,
    # so prompt count must cover both performance and gate consumers.
    #
    total = max(performance_total, gate_total)
    start = int(dataset["prompt_start_index"])
    selected = records[start : start + total]
    if len(selected) != total:
        raise ValueError(
            f"Insufficient dataset prompts: need {total} starting at {start}, got "
            f"{len(selected)}"
        )
    return selected


# --------------------------------------------------------------------------- #
# GRPO: trusted-side reward, advantage, and return calculation
# --------------------------------------------------------------------------- #


def group_advantages(rewards: Sequence[float], *, normalize: bool = False) -> list[float]:
    """Per-group GRPO reward centering.

    With a single terminal undiscounted reward, returns equal rewards and advantages
    subtract the group mean without dividing by standard deviation (matching tinker-cookbook).
    
    """
    return _group_advantages(rewards, normalize=normalize)


def stats(values: Sequence[float]) -> dict[str, float]:
    """Summary statistics for a numeric sequence, returning zeros for empty inputs."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "sum": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "sum": float(sum(values)),
        "min": min(values),
        "max": max(values),
    }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


class RLDriver:
    """Full evaluation state: client, renderer, prompts, and accumulated signals."""

    def __init__(
        self,
        endpoint: str,
        config: Mapping[str, Any],
        output_dir: Path,
        durable_output_dir: Path | None = None,
        *,
        service_client: Any | None = None,
    ):
        # Repeated here rather than left to `load_config`, because only the performance route runs
        # that check: the curve route reads the contract file itself and builds a driver from it,
        # so being a name every contract must declare is not by itself a promise it is there.
        # Only the top-level names are read back - the fields of a block belong to the route that
        # knows which set that block owes.
        complete(config, CONTRACT_KEYS, CONTRACT)
        self.config = config
        self.output_dir = output_dir
        self.durable_output_dir = durable_output_dir
        self.workload = json_object(config["workload"], f"{CONTRACT} workload")
        self.gate_config = json_object(config["gate"], f"{CONTRACT} gate")
        dataset = json_object(config["dataset"], f"{CONTRACT} dataset")
        reward = declared(self.workload, "reward", f"{CONTRACT} workload")
        self.reward_kind = str(declared(reward, "kind", f"{CONTRACT} workload.reward"))
        self.reward_scorer = rl_rewards.load_scorer(reward)
        self.batch_order = None
        if self.workload.get("balance_batch"):
            from trusted_source import load_function
            self.batch_order = load_function(
                declared(self.workload, "batch_order", f"{CONTRACT} workload")
            )
            # Read here as well as at the reorder itself: the reorder runs once a step has sampled
            # and scored its rollouts, so a workload that balances without declaring the width it
            # balances across would otherwise end a scored run after paying for the rollouts.
            declared(self.workload, "data_parallel_size", f"{CONTRACT} workload")
        self.image_transform = None
        if dataset.get("image_transform") is not None:
            from trusted_source import load_function
            self.image_transform = load_function(dataset["image_transform"])
        self.group_size = int(self.workload["group_size"])
        self.groups_per_batch = int(self.workload["groups_per_batch"])
        self.max_prompt_tokens = int(self.workload["max_prompt_tokens"])
        self.max_response_tokens = int(self.workload["max_response_tokens"])
        self.prompts = load_prompts(config)

        # VL mode: all records carry an image field (base64 PNG) or none do;
        # reject mixed datasets.
        image_flags = ["image" in record for record in self.prompts]
        if any(image_flags) and not all(image_flags):
            raise ValueError(
                "Dataset mixes records with and without image fields; VL and text-only records cannot be combined"
            )
        self.vl = bool(image_flags) and all(image_flags)

        import tinker
        from tinker_cookbook import renderers
        from tinker_cookbook.model_info import get_recommended_renderer_name
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self.tinker = tinker
        if self.workload["loss_fn"] == "custom_from_config":
            from tinker_extensions import enable_recipe_loss
            enable_recipe_loss(tinker)
        if self.vl:
            # VL: load the HF processor directly as the sole tokenizer and image-grid source
            # so pre-expanded <|image_pad|> tokens match the verl/vLLM server wire contract.
            #
            #
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(str(config["model_path"]))
            self.tokenizer = self.processor.tokenizer
            self.image_token_id = int(
                self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            )
            self.renderer = None
        else:
            self.tokenizer = get_tokenizer(str(config["model_path"]))
            if config.get("renderer_name") == "hf-chat-template":
                self.renderer = None
            else:
                renderer_name = str(
                    config.get("renderer_name")
                    or get_recommended_renderer_name(str(config["base_model_name"]))
                )
                self.renderer = renderers.get_renderer(renderer_name, self.tokenizer)
        service = service_client if service_client is not None else self.tinker.ServiceClient(base_url=endpoint)
        self.training_client = service.create_lora_training_client(
            base_model=str(config["base_model_name"]),
            rank=int(self.workload["lora_rank"]),
        )

    # -- prompt / datum ----------------------------------------------------- #

    def model_input(self, tokens: Sequence[int], images: Sequence[Any] = ()) -> Any:
        """Build a ModelInput, appending ImageChunks after the text chunk in VL mode."""
        if images:
            chunks: list[Any] = [self.tinker.types.EncodedTextChunk(tokens=list(tokens))]
            chunks.extend(images)
            return self.tinker.types.ModelInput(chunks=chunks)
        return self.tinker.types.ModelInput.from_ints(list(tokens))

    def record_images(self, record: Mapping[str, Any]) -> list[dict[str, str]]:
        """Convert a dataset record into image payloads ([{data: b64, format}]), or [] in text mode."""
        if not self.vl:
            return []
        data = str(record["image"])
        if self.image_transform is not None:
            transformed = self.image_transform(base64.b64decode(data, validate=True))
            if not isinstance(transformed, bytes) or not transformed.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("trusted image transform must return PNG bytes")
            data = base64.b64encode(transformed).decode()
        return [{"data": data, "format": "png"}]

    def image_chunks(self, payload: Sequence[Mapping[str, Any]]) -> list[Any]:
        """Decode base64 image payloads into Tinker ImageChunk objects."""
        return [
            self.tinker.types.ImageChunk(
                data=base64.b64decode(str(item["data"])), format=str(item["format"])
            )
            for item in payload
        ]

    def expand_image_tokens(
        self, tokens: Sequence[int], images: Sequence[Any]
    ) -> list[int]:
        """Expand each single <|image_pad|> placeholder run into N_i image tokens per image.

        N_i = t*h*w/merge^2 is computed by the same image_processor used on the server.
        Mismatches fail fast with HTTP 422.
        """
        import io

        from PIL import Image

        pil_images = [
            Image.open(io.BytesIO(chunk.data)).convert("RGB") for chunk in images
        ]
        features = self.processor.image_processor(images=pil_images, return_tensors="pt")
        merge = int(self.processor.image_processor.merge_size)
        grid = features["image_grid_thw"]
        expected = [
            int(t) * int(h) * int(w) // (merge * merge) for t, h, w in grid.tolist()
        ]
        expanded: list[int] = []
        image_index = 0
        in_run = False
        for token in tokens:
            if int(token) == self.image_token_id:
                if not in_run:  # Start of run: emit all expanded tokens for this image
                    if image_index >= len(expected):
                        raise ValueError(
                            f"Prompt has more <|image_pad|> runs than images ({len(expected)})"
                        )
                    expanded.extend([self.image_token_id] * expected[image_index])
                    image_index += 1
                    in_run = True
            else:
                expanded.append(int(token))
                in_run = False
        if image_index != len(expected):
            raise ValueError(
                f"Prompt <|image_pad|> run count ({image_index}) disagrees with image count "
                f"({len(expected)})"
            )
        return expanded

    def tensor(self, values: Sequence[float | int], dtype: str) -> Any:
        """Construct a Tinker TensorData object for loss_fn_inputs."""
        return self.tinker.types.TensorData(
            data=list(values), dtype=dtype, shape=[len(values)]
        )

    def prompt_tokens(self, record: Mapping[str, Any]) -> list[int]:
        """Render one dataset record into prompt token IDs (pre-expanded in VL mode).

        In VL mode, apply the HF chat template with tokenize=False before encoding and expanding.
        
        """
        if self.vl:
            rendered = self.processor.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": str(record["prompt"])},
                        ],
                    }
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            tokens = [
                int(token)
                for token in self.tokenizer(rendered, add_special_tokens=False)[
                    "input_ids"
                ]
            ]
            tokens = self.expand_image_tokens(
                tokens, self.image_chunks(self.record_images(record))
            )
        elif self.config.get("renderer_name") == "hf-chat-template":
            messages = record["prompt"]
            if not isinstance(messages, list):
                raise ValueError("hf-chat-template records must retain the original prompt message list")
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            # Match verl RLHFDataset by explicitly disabling extra special-token insertion.
            tokens = self.tokenizer(rendered, add_special_tokens=False)["input_ids"]
        else:
            rendered = self.renderer.build_generation_prompt(
                [{"role": "user", "content": str(record["prompt"])}]
            )
            to_ints = getattr(rendered, "to_ints", None)
            tokens = [
                int(token) for token in (to_ints() if callable(to_ints) else rendered)
            ]
        if len(tokens) > self.max_prompt_tokens:
            if self.config["dataset"].get("truncation") == "left":
                return tokens[-self.max_prompt_tokens:]
            raise ValueError(
                f"Prompt exceeds max_prompt_tokens={self.max_prompt_tokens}: "
                f"{len(tokens)} tokens"
            )
        return tokens

    def build_datum(
        self,
        prompt_tokens: Sequence[int],
        response_tokens: Sequence[int],
        sampled_logprobs: Sequence[float],
        advantage: float,
        images: Sequence[Any] = (),
    ) -> Any:
        """Build one training datum shifted by one token for next-token prediction.

        Position i predicts `all_tokens[i + 1]`, so weights and advantages are nonzero
        only for indices >= len(prompt) - 1. In VL mode, `prompt_tokens` is pre-expanded
        and `images` are attached as ImageChunks on `model_input`.
        

        `loss_fn_inputs` follows the Tinker importance-sampling contract:
        target_tokens, weights, logprobs, and advantages as TensorData.
        
        """
        all_tokens = [*prompt_tokens, *response_tokens]
        prefix = len(prompt_tokens) - 1
        length = len(all_tokens) - 1
        weights = [0.0] * prefix + [1.0] * (length - prefix)
        advantages = [0.0] * prefix + [advantage] * (length - prefix)
        logprobs = [0.0] * prefix + list(sampled_logprobs)
        if len(logprobs) != length:
            raise ValueError(
                f"Sampled logprob count ({len(sampled_logprobs)}) disagrees with response token count "
                f"({len(response_tokens)})"
            )
        return self.tinker.types.Datum(
            model_input=self.model_input(all_tokens[:-1], images),
            loss_fn_inputs={
                "target_tokens": self.tensor(all_tokens[1:], "int64"),
                "weights": self.tensor(weights, "float32"),
                "advantages": self.tensor(advantages, "float32"),
                "logprobs": self.tensor(logprobs, "float32"),
            },
        )

    # -- Sampling and scoring --------------------------------------------- #

    def sampling_params(self, seed: int, max_tokens: int, temperature: float) -> Any:
        return self.tinker.types.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=float(self.workload["top_p"]),
            # Seeds must stay nonnegative (servers expect uint32), so fold negative probe
            # step indices into uint32.
            seed=seed % SEED_MODULUS,
        )

    def sampler(self, name: str) -> Any:
        """Create a sampling client bound to the current weights (explicit weight-sync boundary)."""
        return resolve_future(
            self.training_client.save_weights_and_get_sampling_client(name=name)
        )

    def sample_batch(
        self,
        records: Sequence[Mapping[str, Any]],
        step_index: int,
        temperature: float | None = None,
        num_samples: int | None = None,
        max_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Sample one batch of prompts concurrently and return a rollout group per prompt.

        Seeds depend solely on (step_index, prompt index within batch) so baseline and
        candidate runs share identical seeds while exercising server batching.
        
        """
        sampling_client = self.sampler(f"sampler-step-{step_index}")
        base_seed = int(self.workload["sampling_seed"])
        prompts = [self.prompt_tokens(record) for record in records]
        images = [self.image_chunks(self.record_images(record)) for record in records]
        params = [
            self.sampling_params(
                base_seed + step_index * 100_000 + index,
                max_tokens if max_tokens is not None else self.max_response_tokens,
                temperature
                if temperature is not None
                else float(self.workload["temperature"]),
            )
            for index in range(len(prompts))
        ]
        with ThreadPoolExecutor(max_workers=max(1, len(prompts))) as pool:
            futures = [
                pool.submit(
                    sampling_client.sample,
                    prompt=self.model_input(tokens, record_images),
                    num_samples=num_samples or self.group_size,
                    sampling_params=param,
                )
                for tokens, record_images, param in zip(
                    prompts, images, params, strict=True
                )
            ]
            responses = [resolve_future(future.result()) for future in futures]

        groups: list[dict[str, Any]] = []
        for record, tokens, response in zip(records, prompts, responses, strict=True):
            rollouts = []
            for sequence in sampled_sequences(response):
                response_tokens = sequence_tokens(sequence)
                rollouts.append(
                    {
                        "tokens": response_tokens,
                        "logprobs": sequence_logprobs(sequence),
                        "text": self.tokenizer.decode(response_tokens),
                        "stop_reason": (sequence.get("stop_reason") if isinstance(sequence, Mapping)
                                        else getattr(sequence, "stop_reason", None)),
                    }
                )
            groups.append(
                {"record": record, "prompt_tokens": tokens, "rollouts": rollouts}
            )
        return groups

    def reward_texts(self, rollouts: Sequence[Mapping[str, Any]]) -> list[str]:
        """Decode each rollout the way its reward kind expects to receive it."""
        if self.reward_kind == "source-file":
            # Versioned external rewards receive standard decoded text;
            # legacy built-in scorers keep historical decoding.
            return [self.tokenizer.decode(rollout["tokens"], skip_special_tokens=True)
                    for rollout in rollouts]
        texts = [rollout["text"] for rollout in rollouts]
        if self.reward_kind == "math-dapo-verl":
            eos = self.tokenizer.eos_token
            if eos:
                texts = [text[:-len(eos)] if text.endswith(eos) else text for text in texts]
        return texts

    def rollout_rewards(
        self, rollouts: Sequence[Mapping[str, Any]], record: Mapping[str, Any]
    ) -> tuple[list[Mapping[str, Any]], list[float]]:
        """Score rollouts with the configured scorer, then apply declared overlong-buffer shaping.

        Live training and frozen-trajectory replay both reward rollouts through here, so a
        replayed reward stays comparable with the frozen reward it is checked against.
        """
        scorer = getattr(self, "reward_scorer", lambda text, item: rl_rewards.score(self.reward_kind, text, item))
        scores = [
            scorer(text, record)
            for text in self.reward_texts(rollouts)
        ]
        rewards = [float(score["reward"]) for score in scores]
        overlong = self.workload.get("reward", {}).get("overlong_buffer")
        if overlong is not None:
            buffer = int(overlong["length"])
            if not 0 < buffer <= self.max_response_tokens:
                raise ValueError("overlong buffer length must lie in (0, max_response_tokens]")
            factor = float(overlong["penalty_factor"])
            if not math.isfinite(factor) or factor < 0:
                raise ValueError("overlong penalty_factor must be finite and nonnegative")
            rewards = [reward + min(-(len(rollout["tokens"]) - (self.max_response_tokens - buffer)) / buffer * factor, 0.0)
                       for reward, rollout in zip(rewards, rollouts, strict=True)]
        return scores, rewards

    def score_group(self, group: Mapping[str, Any]) -> dict[str, Any]:
        """Compute rewards and GRPO advantages/returns for one rollout group."""
        scores, rewards = self.rollout_rewards(group["rollouts"], group["record"])
        return {
            "scores": scores,
            "rewards": rewards,
            "advantages": group_advantages(rewards, normalize=self.workload.get("advantage_normalization") == "group-std"),
        }

    def recompute_old_logprobs(self, datums: Sequence[Any]) -> list[Any]:
        """Recompute training-side old-logprob anchors once before updates (forward-only, no gradients)."""
        from rl_curve_transport import field, vector

        result = resolve_future(self.training_client.forward(list(datums), "cross_entropy"))
        outputs = field(result, "loss_fn_outputs")
        if len(outputs) != len(datums):
            raise ValueError("old-logprob forward output datum count mismatch")
        anchored = []
        for index, (datum, output) in enumerate(zip(datums, outputs, strict=True)):
            inputs = dict(datum.loss_fn_inputs)
            weights = list(inputs["weights"].data)
            logprobs = vector(field(output, "logprobs"), len(weights), f"old_logprobs[{index}]")
            inputs["logprobs"] = self.tensor([value if mask else 0.0 for value, mask in zip(logprobs, weights, strict=True)], "float32")
            anchored.append(self.tinker.types.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
        return anchored

    def balanced_indices(self, datums):
        """Return the trusted recipe logical update order, rejecting dropped or duplicated indices."""
        if self.batch_order is None:
            return list(range(len(datums)))
        lengths = [len(d.loss_fn_inputs["target_tokens"].data) + 1 for d in datums]
        data_parallel_size = int(
            declared(self.workload, "data_parallel_size", f"{CONTRACT} workload")
        )
        indices = self.batch_order(lengths, data_parallel_size, int(self.workload["minibatch_size"]))
        if any(type(i) is not int for i in indices) or sorted(indices) != list(range(len(datums))):
            raise ValueError("batch balancing must retain every datum exactly once")
        return indices

    # -- Optimization ----------------------------------------------------- #

    def attach_reference_logprobs(self, datums, response_logprobs):
        """Attach frozen reference logprobs to each datum at aligned next-token positions."""
        result = []
        for datum, values in zip(datums, response_logprobs, strict=True):
            inputs = dict(datum.loss_fn_inputs)
            mask = inputs["weights"].data
            if len(values) != sum(mask):
                raise ValueError("reference logprob count disagrees with response mask")
            iterator = iter(values)
            inputs["ref_logprobs"] = self.tensor([next(iterator) if m else 0.0 for m in mask], "float32")
            result.append(self.tinker.types.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
        return result

    def recompute_reference_logprobs(self, datums):
        """Run an explicit reference-only forward pass preserving original ImageChunks."""
        from rl_curve_transport import field, vector

        requests = []
        for datum in datums:
            inputs = {**datum.loss_fn_inputs, "reference_only": self.tensor([1], "int64")}
            requests.append(self.tinker.types.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
        outputs = field(resolve_future(self.training_client.forward(requests, "cross_entropy")), "loss_fn_outputs")
        if len(outputs) != len(datums):
            raise ValueError("reference forward returned unexpected item count")
        responses = []
        for index, (datum, output) in enumerate(zip(datums, outputs, strict=True)):
            mask = datum.loss_fn_inputs["weights"].data
            values = vector(field(output, "logprobs"), len(mask), f"ref[{index}]")
            responses.append([p for p, m in zip(values, mask, strict=True) if m])
        return self.attach_reference_logprobs(datums, responses)

    def optimizer_steps(self, datums: Sequence[Any]):
        """Yield (epoch, offset, minibatch, raw forward_backward, raw optim) tuples without probes."""
        minibatch_size = int(self.workload["minibatch_size"])
        adam = self.tinker.types.AdamParams(**dict(self.workload["adam"]))
        for epoch in range(int(self.workload["ppo_epochs"])):
            for start in range(0, len(datums), minibatch_size):
                minibatch = list(datums[start : start + minibatch_size])
                submitted = minibatch
                loss_kwargs = {}
                if self.workload["loss_fn"] == "custom_from_config":
                    validate_ppo_kl_workload(self.workload)
                    denominator = sum(sum(d.loss_fn_inputs["weights"].data) for d in minibatch)
                    if denominator <= 0:
                        raise ValueError("PPO+KL logical batch has no valid response tokens")
                    loss_kwargs["loss_fn_config"] = {
                        **self.workload["loss_fn_config"],
                        "kl_loss_coef": self.workload["kl"]["coefficient"],
                        "response_token_count": denominator,
                    }
                    if getattr(self, "calibration_control", None) == "no_kl":
                        loss_kwargs["loss_fn_config"]["kl_loss_coef"] = 0.0
                if self.workload["loss_fn"] == "ppo":
                    validate_ppo_workload(self.workload)
                    # Fix the logical minibatch denominator before SDK chunking; the server computes SUM.
                    denominator = sum(sum(d.loss_fn_inputs["weights"].data) for d in minibatch)
                    if denominator <= 0:
                        raise ValueError("PPO minibatch has no valid response tokens")
                    submitted = []
                    for datum in minibatch:
                        inputs = dict(datum.loss_fn_inputs)
                        inputs["advantages"] = self.tensor([value / denominator for value in inputs["advantages"].data], "float32")
                        submitted.append(self.tinker.types.Datum(model_input=datum.model_input, loss_fn_inputs=inputs))
                    loss_kwargs["loss_fn_config"] = dict(self.workload["loss_fn_config"])
                # Preserve legacy submit/await order; curve consumers inspect raw responses after yield.
                fwdbwd = self.training_client.forward_backward(
                    submitted, str(self.workload["loss_fn"]), **loss_kwargs
                )
                if self.workload["loss_fn"] in {"ppo", "custom_from_config"}:
                    # Do not advance the optimizer if configuration or any chunked forward_backward call fails.
                    fwdbwd_result = resolve_future(fwdbwd)
                    optim_result = resolve_future(self.training_client.optim_step(adam))
                else:
                    optim = self.training_client.optim_step(adam)
                    fwdbwd_result = resolve_future(fwdbwd)
                    optim_result = resolve_future(optim)
                yield epoch, start, minibatch, fwdbwd_result, optim_result

    def probe_kl_gradient(self, datums):
        """End-of-gate pure-KL primitive probe (zero advantage, ref=current-1, LR=0; excluded from throughput)."""
        validate_ppo_kl_workload(self.workload)
        anchored = self.recompute_old_logprobs(datums)
        probe = []
        for datum in anchored:
            inputs = dict(datum.loss_fn_inputs)
            mask = inputs["weights"].data
            inputs["advantages"] = self.tensor([0.0]*len(mask),"float32")
            inputs["ref_logprobs"] = self.tensor([p-1.0 if m else 0.0 for p,m in zip(inputs["logprobs"].data,mask,strict=True)],"float32")
            probe.append(self.tinker.types.Datum(model_input=datum.model_input,loss_fn_inputs=inputs))
        denominator = sum(sum(d.loss_fn_inputs["weights"].data) for d in probe)
        if denominator <= 0:
            raise ValueError("KL probe has no valid response tokens")
        spec = {**self.workload["loss_fn_config"],"response_token_count":denominator,
                "kl_loss_coef":0.0 if getattr(self,"calibration_control",None)=="no_kl" else self.workload["kl"]["coefficient"]}
        result = resolve_future(self.training_client.forward_backward(probe,"custom_from_config",loss_fn_config=spec))
        adam = self.tinker.types.AdamParams(**{**self.workload["adam"],"learning_rate":0.0})
        optim = resolve_future(self.training_client.optim_step(adam))
        return probe,result,optim

    def optimize(self, datums: Sequence[Any]) -> dict[str, Any]:
        """Legacy and performance aggregate diagnostics (not used as trusted loss source by curve gates).

        Curve gates consume raw per-step responses from `optimizer_steps`.
        This aggregate fallback is kept only for performance timing and legacy CLI output.

        `ForwardBackwardOutput` has no top-level `loss` field, so fall back from
        per-datum `elementwise_loss` to server `total_loss_sum`, failing loudly if
        neither is reported.
        
        
        
        """
        logprobs: list[float] = []
        elementwise_loss: list[float] = []
        server_metrics: dict[str, float] = {}
        substep_count = 0
        for _, _, _, fwdbwd_result, optim_result in self.optimizer_steps(datums):
            substep_count += 1
            for output in first_attr(fwdbwd_result, ("loss_fn_outputs",), "fwdbwd"):
                logprobs.extend(datum_tensor(output, "logprobs"))
                elementwise_loss.extend(datum_tensor(output, "elementwise_loss"))
            server_metrics.update(scalar_metrics(fwdbwd_result))
            server_metrics.update(scalar_metrics(optim_result))
        logprob_stats = stats(logprobs)
        loss_stats = stats(elementwise_loss)
        if elementwise_loss:
            loss = loss_stats["mean"]
        elif "total_loss_sum" in server_metrics:
            loss = server_metrics["total_loss_sum"]
        else:
            raise RuntimeError(
                "Server returned neither per-datum elementwise_loss nor total_loss_sum "
                f"metrics; observed metric keys: {sorted(server_metrics)}"
            )
        return {
            "loss": loss,
            "substep_count": substep_count,
            "logprob_mean": logprob_stats["mean"],
            "logprob_sum": logprob_stats["sum"],
            "elementwise_loss_sum": loss_stats["sum"],
            "server_metrics": server_metrics,
        }

    # -- Live RL step ----------------------------------------------------- #

    def trainable_rollout(self, rollout: Mapping[str, Any]) -> bool:
        """Return whether a rollout is trainable (non-empty response without stray <|image_pad|> tokens).

        Dropping empty or stray-image-pad rollouts preserves group-centered advantages
        computed in `score_group` while avoiding VL image-token count mismatches.
        
        
        
        
        """
        tokens = rollout["tokens"]
        if not tokens:
            return False
        if self.workload.get("loss_fn") == "custom_from_config":
            return True
        return not (self.vl and self.image_token_id in tokens)

    def training_datums(
        self,
        groups: Sequence[Mapping[str, Any]],
        scored: Sequence[Mapping[str, Any]],
    ) -> list[Any]:
        """Convert rollout groups into training datums, dropping untrainable rollouts.

        Empty rollouts contribute zero gradient and stray <|image_pad|> rollouts
        break VL actor forward; both are dropped while keeping group reward centering.
        
        
        
        
        """
        datums = [
            self.build_datum(
                group["prompt_tokens"],
                rollout["tokens"],
                rollout["logprobs"],
                advantage,
                self.image_chunks(self.record_images(group["record"])),
            )
            for group, item in zip(groups, scored, strict=True)
            for rollout, advantage in zip(
                group["rollouts"], item["advantages"], strict=True
            )
            if self.trainable_rollout(rollout)
        ]
        if not datums:
            raise RuntimeError(
                "Every sampled response in the batch is untrainable (empty or containing stray "
                "<|image_pad|> tokens); no trainable "
                "datums remain"
            )
        return datums

    def run_rl_step(self, step_index: int) -> dict[str, Any]:
        """Execute one complete RL step and return per-step signals and phase timings."""
        step_started = time.perf_counter()
        start = step_index * self.groups_per_batch
        records = self.prompts[start : start + self.groups_per_batch]
        sample_started = time.perf_counter()
        groups = self.sample_batch(records, step_index)
        sample_sec = time.perf_counter() - sample_started

        reward_started = time.perf_counter()
        scored = [self.score_group(group) for group in groups]
        reward_sec = time.perf_counter() - reward_started

        prepare_started = time.perf_counter()
        datums = self.training_datums(groups, scored)
        datums = [datums[i] for i in self.balanced_indices(datums)]
        prepare_sec = time.perf_counter() - prepare_started
        anchor_started = time.perf_counter()
        if self.workload.get("old_logprobs") == "recompute-once-per-rollout-batch":
            if len(datums) != self.groups_per_batch * self.group_size:
                raise ValueError("PPO must not drop rollouts or change effective workload via tail batches")
            datums = self.recompute_old_logprobs(datums)
        if self.workload["loss_fn"] == "custom_from_config":
            datums = self.recompute_reference_logprobs(datums)
        anchor_sec = time.perf_counter() - anchor_started
        optimize_started = time.perf_counter()
        optimized = self.optimize(datums)
        optimize_sec = time.perf_counter() - optimize_started

        rollout_logprobs = [
            value
            for group in groups
            for rollout in group["rollouts"]
            for value in rollout["logprobs"]
        ]
        rewards = [reward for item in scored for reward in item["rewards"]]
        advantages = [value for item in scored for value in item["advantages"]]
        lengths = [
            float(len(rollout["tokens"]))
            for group in groups
            for rollout in group["rollouts"]
        ]
        correct = [
            1.0 if score["correct"] else 0.0
            for item in scored
            for score in item["scores"]
        ]
        rollout_stats = stats(rollout_logprobs)
        advantage_stats = stats(advantages)
        length_stats = stats(lengths)
        summary = {
            "step": step_index,
            "rollout_logprob_mean": rollout_stats["mean"],
            "rollout_logprob_std": rollout_stats["std"],
            "reward_mean": stats(rewards)["mean"],
            "correct_rate": stats(correct)["mean"],
            "advantage_mean": advantage_stats["mean"],
            "advantage_std": advantage_stats["std"],
            "return_mean": stats(rewards)["mean"],
            "response_len_mean": length_stats["mean"],
            "response_len_max": length_stats["max"],
            "rollout_count": len(rewards),
            "datum_count": len(datums),
            # Untrainable rollouts are excluded from training and recorded in the manifest
            # for exact verifier accounting.
            "dropped_rollout_count": len(rewards) - len(datums),
            "response_token_count": int(sum(lengths)),
            "length_observations": length_observations(groups, self.max_response_tokens),
            "loss": optimized["loss"],
            "logprob_mean": optimized["logprob_mean"],
            "substep_count": optimized["substep_count"],
            "server_metrics": optimized["server_metrics"],
            "timing_sec": {
                "sample": sample_sec,
                "reward": reward_sec,
                "prepare_datums": prepare_sec,
                "old_logprob": anchor_sec,
                "optimize": optimize_sec,
            },
        }
        summary["elapsed_sec"] = time.perf_counter() - step_started
        return summary

    # -- Deterministic gate ----------------------------------------------- #

    def sampler_probe(self, probes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Greedy sampling probe (temperature 0, fixed seed) checking both tokens and logprobs."""
        sampling_client = self.sampler("gate-sampler-probe")
        max_tokens = int(self.gate_config["sampler_probe_max_tokens"])
        matches: list[float] = []
        diffs: list[float] = []
        measured: list[float] = []
        for index, item in enumerate(probes):
            response = resolve_future(
                sampling_client.sample(
                    prompt=self.model_input(
                        item["prompt_tokens"],
                        self.image_chunks(item.get("images") or []),
                    ),
                    num_samples=1,
                    sampling_params=self.sampling_params(
                        int(self.workload["sampling_seed"]) + index, max_tokens, 0.0
                    ),
                )
            )
            sequence = sampled_sequences(response)[0]
            tokens = sequence_tokens(sequence)
            logprobs = sequence_logprobs(sequence)
            expected_tokens = [int(token) for token in item["tokens"]]
            expected_logprobs = as_floats(item["logprobs"])
            shared = min(len(tokens), len(expected_tokens))
            matched = sum(
                1
                for left, right in zip(tokens[:shared], expected_tokens[:shared])
                if left == right
            )
            matches.append(matched / max(len(expected_tokens), 1))
            measured.extend(logprobs[:shared])
            diffs.extend(
                abs(left - right)
                for left, right in zip(
                    logprobs[:shared], expected_logprobs[:shared], strict=False
                )
            )
        diff_stats = stats(diffs)
        measured_stats = stats(measured)
        return {
            "probe_count": len(probes),
            "token_match_rate": stats(matches)["mean"],
            "logprob_sum": measured_stats["sum"],
            "logprob_mean": measured_stats["mean"],
            "logprob_max_abs_diff": diff_stats["max"],
            "logprob_mean_abs_diff": diff_stats["mean"],
        }

    def teacher_forced_probe(
        self, probes: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        """Compute teacher-forced logprobs for frozen (prompt + response) sequences."""
        sampling_client = self.sampler("gate-teacher-forced")
        measured: list[float] = []
        diffs: list[float] = []
        for item in probes:
            prompt_tokens = [int(token) for token in item["prompt_tokens"]]
            response_tokens = [int(token) for token in item["tokens"]]
            response = resolve_future(
                sampling_client.sample(
                    prompt=self.model_input(
                        [*prompt_tokens, *response_tokens],
                        self.image_chunks(item.get("images") or []),
                    ),
                    num_samples=1,
                    sampling_params=self.sampling_params(0, 1, 0.0),
                    include_prompt_logprobs=True,
                )
            )
            # prompt_logprobs[i] corresponds to input token i (index 0 is None),
            # so response token j is at len(prompt) + j.
            prompt_logprobs = as_floats(
                first_attr(response, ("prompt_logprobs",), "SampleResponse")
            )
            offset = len(prompt_tokens)
            forced = prompt_logprobs[offset : offset + len(response_tokens)]
            expected = as_floats(item["logprobs"])[: len(forced)]
            measured.extend(forced)
            diffs.extend(
                abs(left - right) for left, right in zip(forced, expected, strict=False)
            )
        measured_stats = stats(measured)
        diff_stats = stats(diffs)
        return {
            "probe_count": len(probes),
            "token_count": len(measured),
            "logprob_sum": measured_stats["sum"],
            "logprob_mean": measured_stats["mean"],
            "logprob_max_abs_diff": diff_stats["max"],
            "logprob_mean_abs_diff": diff_stats["mean"],
        }

    def forced_rollout(
        self,
        sampling_client: Any,
        prompt_tokens: Sequence[int],
        text: str,
        images: Sequence[Any] = (),
    ) -> dict[str, Any]:
        """Freeze current-policy teacher-forced logprobs for configured response templates."""
        response_tokens = [
            int(token)
            for token in self.tokenizer.encode(text, add_special_tokens=False)
        ]
        if not response_tokens:
            raise ValueError("gate replay response template must encode to at least one token")
        if len(response_tokens) > self.max_response_tokens:
            raise ValueError(
                "gate replay response template exceeds max_response_tokens="
                f"{self.max_response_tokens}: {len(response_tokens)} tokens"
            )
        response = resolve_future(
            sampling_client.sample(
                prompt=self.model_input([*prompt_tokens, *response_tokens], images),
                num_samples=1,
                sampling_params=self.sampling_params(0, 1, 0.0),
                include_prompt_logprobs=True,
            )
        )
        all_logprobs = as_floats(
            first_attr(response, ("prompt_logprobs",), "SampleResponse")
        )
        offset = len(prompt_tokens)
        logprobs = all_logprobs[offset : offset + len(response_tokens)]
        if len(logprobs) != len(response_tokens):
            raise ValueError(
                "teacher-forced response logprob count disagrees with token count: "
                f"{len(logprobs)} != {len(response_tokens)}"
            )
        return {"tokens": response_tokens, "logprobs": logprobs, "text": text}

    def template_replay_groups(
        self,
        records: Sequence[Mapping[str, Any]],
        step_index: int,
        templates: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Build frozen replay groups with positive and negative templates."""
        if self.group_size < 2 or len(templates) < 2:
            raise ValueError(
                "template replay requires group_size >= 2 and at least two response templates"
            )
        sampling_client = self.sampler(f"gate-template-replay-{step_index}")
        groups: list[dict[str, Any]] = []
        for record in records:
            prompt_tokens = self.prompt_tokens(record)
            record_images = self.image_chunks(self.record_images(record))
            rollouts = [
                self.forced_rollout(
                    sampling_client,
                    prompt_tokens,
                    template.format(answer=str(record["answer"])),
                    record_images,
                )
                for template in (
                    templates[index % len(templates)]
                    for index in range(self.group_size)
                )
            ]
            groups.append(
                {
                    "record": record,
                    "prompt_tokens": prompt_tokens,
                    "rollouts": rollouts,
                }
            )
        return groups

    def replay_step(self, batch: Mapping[str, Any], index: int) -> dict[str, Any]:
        """Run one frozen-trajectory replay step with deterministic inputs for tight comparison."""
        datums: list[Any] = []
        rewards: list[float] = []
        advantages: list[float] = []
        reward_matches: list[float] = []
        for group in batch["groups"]:
            frozen_rewards = [float(rollout["reward"]) for rollout in group["rollouts"]]
            _, recomputed = self.rollout_rewards(group["rollouts"], group["record"])
            reward_matches.extend(
                1.0 if abs(left - right) < 1e-12 else 0.0
                for left, right in zip(frozen_rewards, recomputed, strict=True)
            )
            group_adv = group_advantages(frozen_rewards)
            rewards.extend(frozen_rewards)
            advantages.extend(group_adv)
            datums.extend(
                self.build_datum(
                    group["prompt_tokens"],
                    rollout["tokens"],
                    as_floats(rollout["logprobs"]),
                    advantage,
                    self.image_chunks(self.record_images(group["record"])),
                )
                for rollout, advantage in zip(group["rollouts"], group_adv, strict=True)
            )
        optimized = self.optimize(datums)
        advantage_stats = stats(advantages)
        return {
            "step": index,
            "loss": optimized["loss"],
            "elementwise_loss_sum": optimized["elementwise_loss_sum"],
            "substep_count": optimized["substep_count"],
            "logprob_mean": optimized["logprob_mean"],
            "logprob_sum": optimized["logprob_sum"],
            "reward_mean": stats(rewards)["mean"],
            "reward_match_rate": stats(reward_matches)["mean"],
            "advantage_mean": advantage_stats["mean"],
            "advantage_std": advantage_stats["std"],
            "return_mean": stats(rewards)["mean"],
            "datum_count": len(datums),
            "server_metrics": optimized["server_metrics"],
        }

    # -- Frozen trajectories ---------------------------------------------- #

    def load_frozen_trajectories(self, record_mode: bool) -> dict[str, Any]:
        """Load frozen trajectories, sampling and writing them first in calibration mode when absent."""
        path = Path(str(self.gate_config["frozen_trajectories"]))
        if path.is_file():
            frozen = json.loads(path.read_text())
            if not isinstance(frozen, dict):
                raise TypeError(f"{path} must be a JSON object")
            # Even when reusing persisted frozen trajectories, calibration runs emit the full
            # artifact set including durable copies.
            #
            if record_mode:
                output = write_json_artifact(
                    self.output_dir,
                    "frozen-trajectories.json",
                    frozen,
                    durable_output_dir=self.durable_output_dir,
                )
                print(
                    json.dumps(
                        {"phase": "record", "frozen": str(output), "source": str(path)}
                    ),
                    flush=True,
                )
            return frozen
        if not record_mode:
            raise FileNotFoundError(
                f"Missing frozen trajectories at {path} (generate with --record and stage to shared asset storage)"
            )
        frozen = self.capture_frozen_trajectories()
        output = write_json_artifact(
            self.output_dir,
            "frozen-trajectories.json",
            frozen,
            durable_output_dir=self.durable_output_dir,
        )
        print(json.dumps({"phase": "record", "frozen": str(output)}), flush=True)
        return frozen

    def capture_frozen_trajectories(self) -> dict[str, Any]:
        """Calibration mode: sample and freeze replay batches and probe inputs.

        Replay batches use the live training temperature while probes use temperature 0.
        
        """
        groups_per_replay = max(
            1,
            (int(self.gate_config["replay_batch_size"]) + self.group_size - 1)
            // self.group_size,
        )
        replay_batches: list[dict[str, Any]] = []
        for index in range(int(self.gate_config["replay_steps"])):
            start = index * groups_per_replay
            records = self.prompts[start : start + groups_per_replay]
            templates = self.gate_config.get("replay_response_templates")
            if templates is None:
                groups = self.sample_batch(records, -1 - index)
            else:
                if not isinstance(templates, list) or not all(
                    isinstance(template, str) for template in templates
                ):
                    raise TypeError("gate.replay_response_templates must be a list of strings")
                groups = self.template_replay_groups(records, -1 - index, templates)
            scored = [self.score_group(group) for group in groups]
            replay_batches.append(
                {
                    "groups": [
                        {
                            "record": group["record"],
                            "prompt_tokens": group["prompt_tokens"],
                            "rollouts": [
                                {
                                    "tokens": rollout["tokens"],
                                    "logprobs": rollout["logprobs"],
                                    "text": rollout["text"],
                                    "reward": reward,
                                }
                                for rollout, reward in zip(
                                    group["rollouts"], item["rewards"], strict=True
                                )
                            ],
                        }
                        for group, item in zip(groups, scored, strict=True)
                    ]
                }
            )
        probe_groups = self.sample_batch(
            self.prompts[: int(self.gate_config["sampler_probe_prompts"])],
            -1000,
            temperature=0.0,
            num_samples=1,
            max_tokens=int(self.gate_config["sampler_probe_max_tokens"]),
        )
        probes = [
            {
                "prompt_tokens": group["prompt_tokens"],
                "tokens": group["rollouts"][0]["tokens"],
                "logprobs": group["rollouts"][0]["logprobs"],
                "images": self.record_images(group["record"]),
            }
            for group in probe_groups
        ]
        return {"replay_batches": replay_batches, "probes": probes}

    # -- Full lifecycle --------------------------------------------------- #

    def run(self, record_mode: bool) -> dict[str, Any]:
        """Run phases P0..P4 and return gate signals and timing summary."""
        pristine = checkpoint_path(
            resolve_future(self.training_client.save_state(name="pristine"))
        )
        print(json.dumps({"phase": "P0", "pristine": pristine}), flush=True)

        frozen = self.load_frozen_trajectories(record_mode)
        probes = frozen["probes"]
        deterministic = {
            "sampler_probe": self.sampler_probe(probes),
            "teacher_forced": self.teacher_forced_probe(probes),
            "replay_steps": [
                self.replay_step(batch, index)
                for index, batch in enumerate(frozen["replay_batches"])
            ],
        }
        gate_checkpoint = checkpoint_path(
            resolve_future(self.training_client.save_state(name="gate"))
        )
        print(json.dumps({"phase": "P1", "checkpoint": gate_checkpoint}), flush=True)

        restore_state(self.training_client, pristine)
        print(json.dumps({"phase": "P2", "restored": pristine}), flush=True)

        warmup_steps = int(self.workload["warmup_steps"])
        warmup = [self.run_rl_step(index) for index in range(warmup_steps)]
        print(json.dumps({"phase": "P3", "warmup_steps": len(warmup)}), flush=True)

        timed_started = time.perf_counter()
        timed = [
            self.run_rl_step(warmup_steps + index)
            for index in range(int(self.workload["timed_steps"]))
        ]
        timed_steps_sec = time.perf_counter() - timed_started
        print(
            json.dumps({"phase": "P4", "timed_steps_sec": timed_steps_sec}), flush=True
        )

        signals = {
            "schema": SIGNALS_SCHEMA,
            "deterministic": deterministic,
            "statistical": {"warmup_steps": warmup},
            "checkpoint": {"path": gate_checkpoint},
        }
        summary = {
            "timed_steps_sec": timed_steps_sec,
            "timed_step_count": len(timed),
            "warmup_step_count": len(warmup),
            "timed_steps": timed,
            "warmup_steps": warmup,
            "workload": dict(self.workload),
        }
        if record_mode:
            baseline = write_json_artifact(
                self.output_dir,
                "baseline-signals.json",
                signals,
                indent=2,
                durable_output_dir=self.durable_output_dir,
            )
            print(
                json.dumps({"phase": "record", "baseline": str(baseline)}), flush=True
            )
        return {"signals": signals, "summary": summary}


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments, execute the evaluation, and write output artifacts."""
    parser = argparse.ArgumentParser(description="Trusted RL training evaluation driver")
    parser.add_argument("endpoint", help="Target Tinker API server URL")
    parser.add_argument("output_dir", help="Output artifact directory")
    parser.add_argument("config_path", help="Task verifier-config.json path")
    parser.add_argument(
        "--record", action="store_true", help="Calibration mode: emit frozen trajectories and baseline signals"
    )
    parser.add_argument(
        "--durable-output-root",
        help="Durable calibration root; writes artifacts under ROOT/$HARBOR_TRIAL_ID",
    )
    args = parser.parse_args(argv)

    if args.durable_output_root and not args.record:
        parser.error("--durable-output-root can only be used with --record")

    config = load_config(Path(args.config_path))
    if pinned_curve_version(config) in CURVE_PROTOCOLS:
        parser.error("Legacy v1 checkpoint CLI does not accept curve tasks; use rl_curve_driver.py")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Tinker SDK ApiKeyAuthProvider validates the tml- prefix during ServiceClient
    # construction, so keep a compliant default when api_key is omitted.
    #
    os.environ.setdefault(
        "TINKER_API_KEY", str(config.get("api_key", "tml-harbor-dummy"))
    )

    durable_output_dir = None
    if args.durable_output_root:
        trial_id = os.environ.get("HARBOR_TRIAL_ID")
        if not trial_id:
            parser.error("--durable-output-root requires HARBOR_TRIAL_ID")
        durable_output_dir = Path(args.durable_output_root) / trial_id

    result = RLDriver(
        args.endpoint, config, output_dir, durable_output_dir=durable_output_dir
    ).run(args.record)
    write_json_artifact(
        output_dir,
        "gate-signals.json",
        result["signals"],
        indent=2,
        durable_output_dir=durable_output_dir,
    )
    write_json_artifact(
        output_dir,
        "train-summary.json",
        result["summary"],
        indent=2,
        durable_output_dir=durable_output_dir,
    )
    print(
        json.dumps(
            {
                "timed_steps_sec": result["summary"]["timed_steps_sec"],
                "timed_step_count": result["summary"]["timed_step_count"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
