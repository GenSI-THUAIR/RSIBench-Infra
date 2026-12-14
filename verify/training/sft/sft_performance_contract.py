"""Validate frozen data, optimizer settings, training volume, and step timing in SFT performance summaries.

Invoked by TrainVerifier before scoring; rejects candidate-declared summaries.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

# How a recorded failure names the document every section below is read out of: the per-branch
# configuration the host compiled, which is also the file the trusted driver was started with.
CONTRACT = "profile config"
# The fields this comparison reads off that document and off each section inside it. The driver
# refuses a contract that owes its own route a field before the first step, but these are read
# here, in the host process, once the branch has already run - and the frozen token counts the
# manifest is measured against are read by no other module, so no route the branch itself takes
# requires them.
CONFIG_FIELDS = ("model_path", "model_config_sha256")
DATASET_FIELDS = ("sha256", "datum_sha256", "renderer", "train_on_what", "reduction", "max_length",
                  "input_token_count", "supervised_token_count")
WORKLOAD_FIELDS = ("warmup_steps", "timed_steps", "batch_size", "loss_fn", "lora_rank", "precision",
                   "adam")
# The two counts only a processor-rendered dataset freezes, required of one that selects it.
IMAGE_FIELDS = ("image_count", "image_token_count")


def _undeclared(block: Mapping[str, object], fields: Sequence[str], where: str) -> list[str]:
    """Name one section of the per-branch configuration that owes this comparison a field.

    Read as a bare key error instead, a contract missing one of these ends the trial from inside
    the host verifier - after the branch has already run its whole timed window - as an
    infrastructure error naming neither the document nor the section it was missing from, and
    several of these field names are declared under more than one section of it.
    """
    absent = [field for field in fields if field not in block]
    return [f"{where} is missing the fields this comparison reads: {absent}"] if absent else []


def _timing_failures(summary: Mapping[str, object], warmup: int, timed: int) -> list[str]:
    """Reconcile the scored wall-clock total against the per-step times published beside it."""
    step_seconds = summary.get("step_seconds")
    if (not isinstance(step_seconds, list) or len(step_seconds) != timed
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in step_seconds)):
        return [f"summary.step_seconds must hold {timed} finite non-negative timed step times"]
    failures = []
    total = summary.get("timed_steps_sec")
    if type(total) not in (int, float) or not math.isfinite(cast(Any, total)) or cast(Any, total) <= 0:
        failures.append(f"summary.timed_steps_sec is not a positive measurement: {total!r}")
    elif cast(Any, total) < math.fsum(step_seconds):
        failures.append("summary.timed_steps_sec is smaller than the sum of individual step times")
    measured_warmup = summary.get("warmup_step_count")
    if type(measured_warmup) is not int or measured_warmup != warmup:
        failures.append(f"summary.warmup_step_count: measured={measured_warmup!r}, expected={warmup!r}")
    return failures


def validate_sft_performance_manifest(
    summary: Mapping[str, object],
    profile_config: Mapping[str, object],
    patch_sha256: str,
) -> list[str]:
    """Validate deterministic inputs, call counts, token counts, and step timing of an SFT performance branch."""
    manifest = summary.get("execution_manifest")
    if not isinstance(manifest, Mapping):
        return ["performance summary missing execution_manifest"]
    workload = profile_config.get("workload")
    dataset = profile_config.get("dataset")
    if not isinstance(workload, Mapping) or not isinstance(dataset, Mapping):
        return ["profile config missing workload/dataset"]
    # Not one fact below can be measured against a section that declares nothing to measure it
    # against, so the whole document is read for shape first and every section that owes this
    # comparison a field is named at once, rather than one failure per read.
    frozen = tuple(DATASET_FIELDS) + (IMAGE_FIELDS if dataset.get("renderer") == "hf_processor" else ())
    undeclared = (_undeclared(profile_config, CONFIG_FIELDS, CONTRACT)
                  + _undeclared(dataset, frozen, f"{CONTRACT} dataset")
                  + _undeclared(workload, WORKLOAD_FIELDS, f"{CONTRACT} workload"))
    if undeclared:
        return undeclared
    warmup = int(cast(Any, workload["warmup_steps"]))
    timed = int(cast(Any, workload["timed_steps"]))
    batch_size = int(cast(Any, workload["batch_size"]))
    total_steps = warmup + timed
    expected = {
        "patch_sha256": patch_sha256,
        "model_path": str(profile_config["model_path"]),
        "model_config_sha256": str(profile_config["model_config_sha256"]),
        "dataset_sha256": str(dataset["sha256"]),
        "datum_sha256": str(dataset["datum_sha256"]),
        "renderer": str(dataset["renderer"]),
        "train_on_what": str(dataset["train_on_what"]),
        "reduction": str(dataset["reduction"]),
        "max_length": int(cast(Any, dataset["max_length"])),
        "batch_size": batch_size,
        "warmup_steps": warmup,
        "timed_steps": timed,
        "forward_backward_count": total_steps,
        "optimizer_update_count": total_steps,
        "training_datum_count": total_steps * batch_size,
        "input_token_count": dataset["input_token_count"],
        "supervised_token_count": dataset["supervised_token_count"],
        "loss_fn": str(workload["loss_fn"]),
        "lora_rank": int(cast(Any, workload["lora_rank"])),
        "precision": str(workload["precision"]),
        "adam": workload["adam"],
        "all_futures_completed": True,
    }
    count_keys = ["input_token_count", "supervised_token_count"]
    for key in ("lr_schedule", "mtp"):
        if key in workload:
            expected[key] = workload[key]
    for key in ("steps_per_epoch", "warmup_epochs", "timed_epochs"):
        if key in workload:
            expected[key] = workload[key] or None
    if "lr_schedule" in workload:
        from verify.resources import payload_module
        scheduled_adam_params = payload_module("sft_train_driver.py").scheduled_adam_params

        expected["learning_rates"] = [scheduled_adam_params(workload, step)["learning_rate"]
                                      for step in range(total_steps)]
    if dataset["renderer"] == "hf_processor":
        count_keys.extend(IMAGE_FIELDS)
        expected.update({key: dataset[key] for key in IMAGE_FIELDS})
    if "sft_validation_steps" in profile_config or "validation_steps" in dataset:
        # Verify per-batch counts across the full frozen dataset, then sum the executed prefix independently.
        validation_steps = profile_config.get("sft_validation_steps", dataset.get("validation_steps"))
        batches = manifest.get("dataset_validation")
        if (type(validation_steps) is not int or validation_steps < max(1, total_steps)
                or not isinstance(batches, list) or len(batches) != validation_steps):
            return ["SFT dataset_validation does not cover the declared validation range"]
        for batch in batches:
            if (not isinstance(batch, Mapping)
                    or any(type(batch.get(key)) is not int or batch[key] < 0 for key in ["datum_count", *count_keys])
                    or batch["datum_count"] != batch_size
                    or not 0 < batch["supervised_token_count"] <= batch["input_token_count"]):
                return ["SFT dataset_validation per-batch Datum/token counts are invalid"]
        for key in count_keys:
            if sum(batch[key] for batch in batches) != dataset[key]:
                return [f"SFT dataset_validation.{key} disagrees with frozen dataset"]
            expected[key] = sum(batch[key] for batch in batches[:total_steps])
    return [
        f"execution_manifest.{key}: measured={manifest.get(key)!r}, expected={value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ] + _timing_failures(summary, warmup, timed)
