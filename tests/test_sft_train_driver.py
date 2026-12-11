"""Exercise the SFT performance pipeline and manifest validation using deterministic fakes.

Offline test covering Datum mask/shift, SHA verification, exact forward_backward + optim_step
counts, AdamParams request parameters, and manifest tamper rejection.

Example: python3 -m unittest tests.test_sft_train_driver -v
"""

from __future__ import annotations

from verify.resources import payload_dir
import copy
import json
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from verify.training.sft.sft_performance_contract import validate_sft_performance_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFIERS_DIR = payload_dir()
sys.path.insert(0, str(VERIFIERS_DIR))

from sft_train_driver import (
    SFTDriver,
    load_performance_datums,
    sha256_file,
)


@dataclass
class FakeTensor:
    data: list[float] | list[int]
    dtype: str
    shape: list[int]


@dataclass
class FakeModelInput:
    tokens: list[int]

    def to_ints(self) -> list[int]:
        return list(self.tokens)


@dataclass
class FakeDatum:
    model_input: FakeModelInput
    loss_fn_inputs: dict[str, FakeTensor]


@dataclass
class FakeOutput:
    loss_fn_outputs: list[dict[str, FakeTensor]]
    metrics: dict[str, float]


@dataclass
class FakeResult:
    metrics: dict[str, float]


@dataclass
class FakeAdam:
    learning_rate: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    grad_clip_norm: float


class FakeTrainingClient:
    """Minimal 1D parameter and gradient accumulator for verifying call order, counts, and params."""

    def __init__(self) -> None:
        self.weight = 0.0
        self.gradient = 0.0
        self.adam_requests: list[FakeAdam] = []

    def forward_backward(self, data: list[FakeDatum], loss_fn: str) -> FakeOutput:
        if loss_fn != "cross_entropy":
            raise AssertionError(loss_fn)
        outputs = []
        for datum in data:
            targets = datum.loss_fn_inputs["target_tokens"].data
            weights = datum.loss_fn_inputs["weights"].data
            logprobs = [-0.01 * float(token) + self.weight for token in targets]
            self.gradient += sum(float(weight) for weight in weights)
            outputs.append({"logprobs": FakeTensor(logprobs, "float32", [len(logprobs)])})
        return FakeOutput(outputs, {})

    def optim_step(self, adam: FakeAdam) -> FakeResult:
        self.adam_requests.append(adam)
        self.weight -= adam.learning_rate * self.gradient
        self.gradient = 0.0
        return FakeResult({"skyrl.ai/grad_norm": 0.5})


class FakeServiceClient:
    def __init__(self, base_url: str):
        self.base_url = base_url

    def create_lora_training_client(self, base_model: str, rank: int) -> FakeTrainingClient:
        return FakeTrainingClient()


def conversation_to_datum(messages, renderer, max_length, train_on_what, reduction):
    """Minimal one-token-per-message renderer reproducing right-shift and assistant masks."""
    del renderer, train_on_what
    full_tokens = [1, *range(10, 10 + len(messages))][:max_length]
    full_weights = [0.0, *[1.0 if item["role"] == "assistant" else 0.0 for item in messages]][:max_length]
    weights = full_weights[1:]
    if reduction == "mean":
        total = sum(weights)
        weights = [value / total for value in weights]
    return FakeDatum(
        FakeModelInput(full_tokens[:-1]),
        {
            "target_tokens": FakeTensor(full_tokens[1:], "int64", [len(full_tokens) - 1]),
            "weights": FakeTensor(weights, "float32", [len(weights)]),
        },
    )


def compute_mean_nll(logprobs, weights) -> float:
    numerator = sum(
        -float(logprob) * float(weight)
        for logprob_tensor, weight_tensor in zip(logprobs, weights, strict=True)
        for logprob, weight in zip(logprob_tensor.data, weight_tensor.data, strict=True)
    )
    denominator = sum(float(value) for tensor in weights for value in tensor.data)
    return numerator / denominator


def fake_modules() -> dict[str, types.ModuleType]:
    """Build the minimal module tree needed for SFTDriver dynamic imports."""
    tinker = types.ModuleType("tinker")
    tinker.ServiceClient = FakeServiceClient
    tinker.AdamParams = FakeAdam
    cookbook = types.ModuleType("tinker_cookbook")
    renderers = types.ModuleType("tinker_cookbook.renderers")

    class TrainOnWhat(str):
        ALL_ASSISTANT_MESSAGES = "all_assistant_messages"

    renderers.TrainOnWhat = TrainOnWhat
    renderers.get_renderer = lambda name, tokenizer: object()
    cookbook.renderers = renderers
    supervised = types.ModuleType("tinker_cookbook.supervised")
    common = types.ModuleType("tinker_cookbook.supervised.common")
    common.compute_mean_nll = compute_mean_nll
    data = types.ModuleType("tinker_cookbook.supervised.data")
    data.conversation_to_datum = conversation_to_datum
    tokenizers = types.ModuleType("tinker_cookbook.tokenizer_utils")
    tokenizers.get_tokenizer = lambda path: object()
    return {
        "tinker": tinker,
        "tinker_cookbook": cookbook,
        "tinker_cookbook.renderers": renderers,
        "tinker_cookbook.supervised": supervised,
        "tinker_cookbook.supervised.common": common,
        "tinker_cookbook.supervised.data": data,
        "tinker_cookbook.tokenizer_utils": tokenizers,
    }


def messages(index: int) -> dict[str, object]:
    return {
        "messages": [
            {"role": "user", "content": f"question {index}"},
            {"role": "assistant", "content": f"answer {index}"},
        ]
    }


ADAM = {"learning_rate": 0.01, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.1, "grad_clip_norm": 1.0}


class SFTDriverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.modules = patch.dict(sys.modules, fake_modules())
        self.modules.start()

    def tearDown(self) -> None:
        self.modules.stop()

    def base_config(self, root: Path) -> dict[str, object]:
        return {
            "base_model_name": "fake",
            "model_path": "/fake",
            "model_config_sha256": "model-sha",
            "dataset": {
                "path": str(root / "messages.jsonl"),
                "sha256": "pending",
                "datum_sha256": "pending",
                "renderer": "fake",
                "train_on_what": "all_assistant_messages",
                "reduction": "mean",
                "max_length": 16,
                "start_index": 0,
            },
            "workload": {
                "batch_size": 2,
                "warmup_steps": 1,
                "timed_steps": 1,
                "lora_rank": 0,
                "loss_fn": "cross_entropy",
                "precision": "bf16",
                "adam": dict(ADAM),
            },
            "gate": {"frozen_trajectories": "/unused", "replay_steps": 8, "replay_batch_size": 64},
        }

    def test_performance_data_sha_exact_counts_and_adam_request(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.base_config(root)
            path = Path(config["dataset"]["path"])
            path.write_text("".join(json.dumps(messages(index)) + "\n" for index in range(4)))
            config["dataset"]["sha256"] = sha256_file(path)
            driver = SFTDriver("http://fake", config)
            datums = driver.build_datums([messages(index) for index in range(4)])
            config["dataset"]["datum_sha256"] = driver.datum_sha256(datums)
            batches, counts = load_performance_datums(driver)
            self.assertEqual([len(batch) for batch in batches], [2, 2])
            self.assertEqual(counts["datum_count"], 4)
            self.assertTrue(counts["has_masked_tokens"])
            steps = [driver.accumulated_update([batch]) for batch in batches]
            self.assertEqual(driver.calls, ["forward_backward", "optim_step"] * 2)
            self.assertEqual(sum(step["datum_count"] for step in steps), 4)
            request = driver.training_client.adam_requests[0]
            self.assertEqual((request.weight_decay, request.grad_clip_norm, request.beta2), (0.1, 1.0, 0.999))
            config["dataset"]["datum_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Datum SHA256"):
                load_performance_datums(driver)

    def test_smoke_runs_one_step_after_full_datum_validation(self) -> None:
        import sft_perf_driver

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.base_config(root)
            config["training_kind"] = "sft"
            config["experiments"] = {"performance": {"overrides": {}}}
            records = [messages(index) for index in range(4)]
            path = Path(config["dataset"]["path"])
            path.write_text("".join(json.dumps(record) + "\n" for record in records))
            config["dataset"]["sha256"] = sha256_file(path)
            source_driver = SFTDriver("http://fake", config)
            datums = source_driver.build_datums(records)
            config["dataset"]["datum_sha256"] = source_driver.datum_sha256(datums)
            full_counts = source_driver.validate_datums(datums)
            config["dataset"].update({key: full_counts[key] for key in ("input_token_count", "supervised_token_count")})
            original_dataset = copy.deepcopy(config["dataset"])
            config["sft_validation_steps"] = config["workload"]["warmup_steps"] + config["workload"]["timed_steps"]
            config["workload"].update(warmup_steps=0, timed_steps=1)
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config))
            with patch.object(sft_perf_driver, "candidate_config_fingerprint", return_value="fixture"):
                sft_perf_driver.main(["http://fake", str(root / "out"), str(config_path), "--patch-sha256", "layer"])
            summary = json.loads((root / "out/performance-summary.json").read_text())
            manifest = summary["execution_manifest"]
            self.assertEqual((summary["warmup_step_count"], summary["timed_step_count"]), (0, 1))
            self.assertEqual((manifest["forward_backward_count"], manifest["optimizer_update_count"]), (1, 1))
            self.assertEqual(manifest["training_datum_count"], 2)
            self.assertEqual(len(manifest["dataset_validation"]), 2)
            selected_counts = source_driver.validate_datums(datums[:2])
            self.assertEqual(manifest["input_token_count"], selected_counts["input_token_count"])
            self.assertEqual(config["dataset"], original_dataset)
            self.assertEqual(validate_sft_performance_manifest(summary, config, "layer"), [])
            for mutation in ("missing_validation", "full_count", "executed_count", "updates"):
                broken = copy.deepcopy(summary)
                data = broken["execution_manifest"]
                if mutation == "missing_validation":
                    data.pop("dataset_validation")
                elif mutation == "full_count":
                    data["dataset_validation"][-1]["input_token_count"] += 1
                elif mutation == "executed_count":
                    data["input_token_count"] += 1
                else:
                    data["optimizer_update_count"] = 0
                with self.subTest(mutation=mutation):
                    self.assertTrue(validate_sft_performance_manifest(broken, config, "layer"))
            # Even when only a prefix executes, the remaining Datums must still pass hash verification.
            driver = SFTDriver("http://fake", config)
            damaged = copy.deepcopy(datums)
            damaged[-1].loss_fn_inputs["target_tokens"].data[-1] += 1
            driver.build_datums = lambda selected: damaged
            with self.assertRaisesRegex(ValueError, "Datum SHA256"):
                load_performance_datums(driver)


class SFTManifestTest(unittest.TestCase):
    def test_sft_manifest_tamper_is_reported(self) -> None:
        config = {
            "model_path": "/model", "model_config_sha256": "model-sha",
            "dataset": {"sha256": "data-sha", "datum_sha256": "datum-sha", "renderer": "qwen3", "train_on_what": "all_assistant_messages", "reduction": "mean", "max_length": 4096, "input_token_count": 1000, "supervised_token_count": 500},
            "workload": {"warmup_steps": 3, "timed_steps": 10, "batch_size": 64, "lora_rank": 0, "precision": "bf16", "loss_fn": "cross_entropy", "adam": dict(ADAM)},
        }
        manifest = {
            "patch_sha256": "layer", "model_path": "/model", "model_config_sha256": "model-sha",
            "dataset_sha256": "data-sha", "datum_sha256": "datum-sha", "renderer": "qwen3",
            "train_on_what": "all_assistant_messages", "reduction": "mean", "max_length": 4096,
            "batch_size": 64, "warmup_steps": 3, "timed_steps": 10, "forward_backward_count": 13,
            "optimizer_update_count": 13, "training_datum_count": 832, "loss_fn": "cross_entropy", "lora_rank": 0,
            "input_token_count": 1000, "supervised_token_count": 500, "precision": "bf16",
            "adam": dict(ADAM), "all_futures_completed": True,
        }
        # The summary the driver publishes around the manifest: one timing record per timed step.
        summary = {"execution_manifest": manifest, "step_seconds": [1.5] * 10,
                   "timed_steps_sec": 16.0, "warmup_step_count": 3}
        self.assertEqual(validate_sft_performance_manifest(summary, config, "layer"), [])
        manifest["training_datum_count"] = 831
        self.assertIn("training_datum_count", validate_sft_performance_manifest(summary, config, "layer")[0])
        manifest["training_datum_count"] = 832
        manifest["adam"] = {**ADAM, "weight_decay": 0.0}
        self.assertIn("adam", validate_sft_performance_manifest(summary, config, "layer")[0])


if __name__ == "__main__":
    unittest.main()
