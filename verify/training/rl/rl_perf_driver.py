"""Trusted RL performance driver executing warmup/timed steps and recording the execution manifest."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

from rl_train_driver import RLDriver, load_config, pinned_curve_version, write_json_artifact

SCHEMA = "rl-performance-summary/2"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="RL v2 performance driver")
    parser.add_argument("endpoint")
    parser.add_argument("output_dir")
    parser.add_argument("config_path")
    parser.add_argument("--patch-sha256", required=True)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--durable-output-root")
    parser.add_argument("--evaluate", action="store_true", help="Run standalone validation after timing (excluded from reward)")
    args = parser.parse_args(argv)
    config = load_config(Path(args.config_path))
    curve_config_sha = None
    if pinned_curve_version(config) in {"rl-curve/4", "rl-curve/5", "rl-curve/6"}:
        from rl_curve_protocol import candidate_config_fingerprint

        # Performance is independent of Gate reference assets; both bind the same candidate config.
        curve_config_sha = candidate_config_fingerprint(config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(
        "TINKER_API_KEY", str(config.get("api_key", "tml-harbor-dummy"))
    )
    durable = None
    if args.durable_output_root:
        trial_id = os.environ.get("HARBOR_TRIAL_ID")
        if not trial_id:
            parser.error("--durable-output-root requires HARBOR_TRIAL_ID")
        durable = Path(args.durable_output_root) / trial_id / "performance"

    initialization_started = time.perf_counter()
    driver = RLDriver(args.endpoint, config, output_dir, durable_output_dir=durable)
    inference_initialization_sec = 0.0
    if config.get("performance_requirements") is not None:
        # Colocated inference engines are lazy; initialize them without sampling or updates.
        inference_started = time.perf_counter()
        driver.sampler("performance-initialization")
        inference_initialization_sec = time.perf_counter() - inference_started
    initialization_sec = time.perf_counter() - initialization_started
    print(json.dumps({"phase": "initialization-complete", "elapsed_sec": initialization_sec,
                      "inference_initialization_sec": inference_initialization_sec}), flush=True)
    warmup_count = int(driver.workload["warmup_steps"])
    timed_count = int(driver.workload["timed_steps"])
    warmup_started = time.perf_counter()
    warmup = [driver.run_rl_step(index) for index in range(warmup_count)]
    warmup_sec = time.perf_counter() - warmup_started
    started = time.perf_counter()
    timed = []
    for index in range(timed_count):
        step_index = warmup_count + index
        print(json.dumps({"phase": "timed-step-start", "step": step_index}), flush=True)
        step = driver.run_rl_step(step_index)
        timed.append(step)
        write_json_artifact(output_dir, f"performance-step-{step_index}.json", step,
                            indent=2, durable_output_dir=durable)
        print(json.dumps({"phase": "timed-step-complete", "step": step_index,
                          "elapsed_sec": step["elapsed_sec"]}), flush=True)
    elapsed = time.perf_counter() - started
    summary = {
        "schema": SCHEMA,
        "driver_initialization_sec": initialization_sec,
        "inference_initialization_sec": inference_initialization_sec,
        "warmup_sec": warmup_sec,
        "timed_steps_sec": elapsed,
        "timed_step_count": len(timed),
        "warmup_step_count": len(warmup),
        "warmup_steps": warmup,
        "timed_steps": timed,
        "execution_manifest": {
            "patch_sha256": args.patch_sha256,
            "model_path": str(config["model_path"]),
            "model_config_sha256": str(config.get("model_config_sha256", "")),
            "prompt_start_index": int(config["dataset"].get("prompt_start_index", 0)),
            "group_size": driver.group_size,
            "groups_per_batch": driver.groups_per_batch,
            "max_prompt_tokens": driver.max_prompt_tokens,
            "max_response_tokens": driver.max_response_tokens,
            "temperature": float(driver.workload["temperature"]),
            "top_p": float(driver.workload["top_p"]),
            "optimizer_update_count": sum(
                int(step["substep_count"]) for step in [*warmup, *timed]
            ),
            "successful_rollout_count": sum(
                int(step["rollout_count"]) for step in [*warmup, *timed]
            ),
            "training_datum_count": sum(
                int(step["datum_count"]) for step in [*warmup, *timed]
            ),
            "dropped_rollout_count": sum(
                int(step["dropped_rollout_count"]) for step in [*warmup, *timed]
            ),
            "response_token_count": sum(
                int(step["response_token_count"]) for step in [*warmup, *timed]
            ),
            "warmup_steps": warmup_count,
            "timed_steps": timed_count,
        },
    }
    if curve_config_sha is not None:
        summary["execution_manifest"]["candidate_config_sha256"] = curve_config_sha
    write_json_artifact(
        output_dir,
        "performance-summary.json",
        summary,
        indent=2,
        durable_output_dir=durable,
    )
    print(json.dumps({"schema": SCHEMA, "timed_steps_sec": elapsed}), flush=True)
    if args.evaluate:
        from rl_validation import evaluate_validation
        write_json_artifact(output_dir, "validation-summary.json", evaluate_validation(driver),
                            indent=2, durable_output_dir=durable)


if __name__ == "__main__":
    main()
