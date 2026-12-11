"""Execute fixed warmup + timed SFT steps and emit a verifiable performance manifest.

Args: ``endpoint output_dir config_path`` and required ``--patch-sha256`` (OCI layer SHA256).
All tokenization, file reads, and Datum hashing complete before the timed window starts;
train-curve/1 reference assets belong to the Gate branch only and never block performance.
sft_validation_steps preserves full dataset validation while executing only the workload prefix.
Epoch counts and the whole learning-rate schedule are resolved before the first step, so a workload
that no schedule can cover fails in seconds rather than after the timed window.

Example:
    python3 sft_perf_driver.py http://[::1]:8000 /logs/verifier config.json \
        --patch-sha256 <sha256>
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from sft_train_driver import (
    SFTDriver,
    configure_api_key,
    load_config,
    load_performance_datums,
    scheduled_adam_params,
    write_json,
)
from train_curve_protocol import candidate_config_fingerprint

SCHEMA = "sft-performance-summary/1"


def main(argv: Sequence[str] | None = None) -> None:
    """Build all Datums, run the fixed step window, and write performance-summary.json."""
    parser = argparse.ArgumentParser(description="Trusted SFT performance driver")
    parser.add_argument("endpoint")
    parser.add_argument("output_dir")
    parser.add_argument("config_path")
    parser.add_argument("--patch-sha256", required=True)
    args = parser.parse_args(argv)
    config = load_config(Path(args.config_path))
    configure_api_key(config)
    curve_config_sha = candidate_config_fingerprint(config)
    driver = SFTDriver(args.endpoint, config)
    batches, counts = load_performance_datums(driver)
    warmup_count = int(driver.workload["warmup_steps"])
    timed_count = int(driver.workload["timed_steps"])
    epoch_keys = ("steps_per_epoch", "warmup_epochs", "timed_epochs")
    steps_per_epoch = int(driver.workload.get("steps_per_epoch") or 0)
    warmup_epochs = int(driver.workload.get("warmup_epochs") or 0)
    timed_epochs = int(driver.workload.get("timed_epochs") or 0)
    # An epoch workload is declared all or nothing; a partial declaration would otherwise go unchecked.
    if any(driver.workload.get(key) is not None for key in epoch_keys):
        if (steps_per_epoch <= 0 or warmup_epochs <= 0 or timed_epochs <= 0
                or warmup_count != warmup_epochs * steps_per_epoch
                or timed_count != timed_epochs * steps_per_epoch):
            raise ValueError("Epoch workload must declare positive steps_per_epoch, warmup_epochs, "
                             "and timed_epochs that agree with warmup/timed step counts")
    # Resolve every step of the schedule now: a window no schedule can cover must fail here, in
    # seconds, instead of after the timed steps already ran.
    for step in range(warmup_count + timed_count):
        scheduled_adam_params(driver.workload, step)

    warmup_started = time.perf_counter()
    warmup = [driver.accumulated_update([batch]) for batch in batches[:warmup_count]]
    warmup_elapsed = time.perf_counter() - warmup_started
    timed: list[dict[str, object]] = []
    step_seconds: list[float] = []
    started = time.perf_counter()
    for batch in batches[warmup_count : warmup_count + timed_count]:
        step_started = time.perf_counter()
        timed.append(driver.accumulated_update([batch]))
        step_seconds.append(time.perf_counter() - step_started)
    elapsed = time.perf_counter() - started

    all_steps = [*warmup, *timed]
    dataset = driver.dataset
    workload = driver.workload
    manifest = {
        "patch_sha256": args.patch_sha256,
        "candidate_config_sha256": curve_config_sha,
        "model_path": str(config["model_path"]),
        "model_config_sha256": str(config["model_config_sha256"]),
        "dataset_sha256": str(dataset["sha256"]),
        "datum_sha256": str(dataset["datum_sha256"]),
        "renderer": str(dataset["renderer"]),
        "train_on_what": str(dataset["train_on_what"]),
        "reduction": str(dataset["reduction"]),
        "max_length": int(dataset["max_length"]),
        "batch_size": int(workload["batch_size"]),
        "warmup_steps": warmup_count,
        "timed_steps": timed_count,
        "steps_per_epoch": steps_per_epoch or None,
        "warmup_epochs": warmup_epochs or None,
        "timed_epochs": timed_epochs or None,
        "forward_backward_count": driver.calls.count("forward_backward"),
        "optimizer_update_count": driver.calls.count("optim_step"),
        "training_datum_count": sum(int(step["datum_count"]) for step in all_steps),
        "input_token_count": int(counts["input_token_count"]),
        "supervised_token_count": int(counts["supervised_token_count"]),
        "loss_fn": str(workload["loss_fn"]),
        "lora_rank": int(workload["lora_rank"]),
        "precision": str(workload["precision"]),
        "adam": dict(workload["adam"]),
        "all_futures_completed": True,
    }
    if "dataset_validation" in counts:
        manifest["dataset_validation"] = counts["dataset_validation"]
    for key in ("lr_schedule", "mtp"):
        if key in workload:
            manifest[key] = dict(workload[key])
    if "lr_schedule" in workload:
        # Each rate was already cross-checked against the optimizer metric the engine reported, and
        # the host contract recomputes the schedule from the same workload before scoring.
        manifest["learning_rates"] = [step["learning_rate"] for step in all_steps]
    if driver.multimodal:
        manifest.update(image_count=counts["image_count"], image_token_count=counts["image_token_count"])
    summary = {
        "schema": SCHEMA,
        "timed_steps_sec": elapsed,
        "warmup_steps_sec": warmup_elapsed,
        "total_train_steps_sec": warmup_elapsed + elapsed,
        "timed_step_count": len(timed),
        "warmup_step_count": len(warmup),
        "step_seconds": step_seconds,
        "warmup_steps": warmup,
        "timed_steps": timed,
        "execution_manifest": manifest,
    }
    write_json(Path(args.output_dir), "performance-summary.json", summary)
    print(json.dumps({"schema": SCHEMA, "timed_steps_sec": elapsed}), flush=True)


if __name__ == "__main__":
    main()
