"""Evaluate a remote target serving endpoint from a clean verifier job.

Arguments: endpoint (target service URL), data_path (frozen gate dataset),
output_dir (destination for gate/performance artifacts), and config_path
(task verifier-config.json).

Example:
    python3 clean_benchmark.py \
        'http://[2605:340::1]:8000' /mnt/rsibench/rsibench/gsm8k_test.jsonl \
        /logs/verifier /logs/verifier/verifier-config.json
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import gpqa_eval
import longbench_eval
import gsm8k_eval
import mmmu_eval

BENCH_KEYS = (
    "backend",
    "script_path",
    "dataset_name",
    "random_input_len",
    "random_output_len",
    "random_range_ratio",
    "max_concurrency",
    "num_prompts",
    "seed",
    "extra_args",
)


def load_bench_config(
    config: dict[str, object], config_path: Path
) -> dict[str, object]:
    """Load bench_serving backend and protocol options; fail loudly if missing."""
    bench = config["bench_serving"]
    if not isinstance(bench, dict):
        raise TypeError(f"bench_serving must be a JSON object: {config_path}")
    missing = [key for key in BENCH_KEYS if key not in bench]
    if missing:
        raise ValueError(f"bench_serving missing required fields {missing}: {config_path}")
    mode = bench.get("arrival_mode", "trace")
    if not isinstance(mode, str) or mode not in {"trace", "asap"}:
        raise ValueError("bench_serving.arrival_mode must be trace or asap")
    if "arrival_mode" in bench and bench["dataset_name"] != "mooncake":
        raise ValueError("bench_serving.arrival_mode is only valid for mooncake")
    reserved = {"--mooncake-arrival-mode"}
    if "arrival_mode" in bench:
        reserved.update({"--request-rate", "--use-trace-timestamps"})
    if any(str(arg).partition("=")[0] in reserved for arg in bench["extra_args"]):
        raise ValueError("arrival scheduling must be set by bench_serving.arrival_mode, not extra_args")
    return bench


def _last_json_object(path: Path) -> dict[str, object]:
    """Read the last JSON object from a bench_serving JSONL file."""
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"bench_serving wrote no results: {path}")
    value = json.loads(lines[-1])
    if not isinstance(value, dict):
        raise TypeError(f"bench_serving result is not a JSON object: {path}")
    return value


def _metric(result: dict[str, object], *names: str) -> float:
    """Extract a finite numeric metric by alias list, returning -1 if missing."""
    for name in names:
        value = result.get(name)
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                return number
    return -1.0


def _requested_count(bench: dict[str, object], num_prompts: int) -> int:
    """Return the actual request count denominator for request_success_rate (min of trace rows and num_prompts)."""
    if bench.get("dataset_name") != "mooncake":
        return num_prompts
    extra = [str(arg) for arg in bench.get("extra_args", [])]
    if "--dataset-path" not in extra:
        return num_prompts
    trace = Path(extra[extra.index("--dataset-path") + 1])
    try:
        lines = sum(1 for line in trace.read_text().splitlines() if line.strip())
    except OSError:
        return num_prompts
    if lines == 0:
        return num_prompts
    # bench_serving sends at most num_prompts requests when the trace is longer.
    return min(lines, num_prompts)


def _scalar_metrics(result: dict[str, object]) -> dict[str, object]:
    """Preserve all scalar summary metrics from bench_serving while dropping per-request arrays."""
    return {
        key: value
        for key, value in result.items()
        if isinstance(value, (int, float, str))
        and not isinstance(value, bool)
        and (not isinstance(value, str) or len(value) <= 200)
    }


def _window_performance(
    raw: dict[str, object], bench: dict[str, object]
) -> dict[str, object]:
    """Validate and summarize a fixed-window measurement; clean deadline cutoffs are not request failures."""
    if raw.get("status") not in {"deadline", "completed"}:
        raise ValueError(f"Fixed window did not end cleanly: {raw.get('status')}; {raw.get('error_type', '')}: {raw.get('error', '')}")
    if raw.get("measured") is not True or raw.get("counter_valid") is not True:
        raise ValueError("Fixed window missing valid measurement or token counter")
    if raw.get("error") or raw.get("error_type"):
        raise ValueError("Fixed window recorded an error and cannot be accepted")
    if type(bench.get("max_concurrency")) is not int or bench["max_concurrency"] != 1:
        raise ValueError("Fixed window supports explicit C1 concurrency only")
    duration = bench["window_duration_sec"]
    elapsed = raw.get("actual_elapsed_wall_sec")
    tokens = raw.get("actual_received_output_tokens")
    for name, value in (("window_duration_sec", duration), ("actual_elapsed_wall_sec", elapsed)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Fixed window {name} must be a finite positive number")
    if duration > 3600 or elapsed > duration + 1e-6:
        raise ValueError("Fixed window exceeded declared duration limit")
    if bench.get("window_full_duration", False) and not math.isclose(elapsed, duration, abs_tol=1e-6, rel_tol=0):
        raise ValueError("Full fixed window must cover the entire declared duration")
    if type(tokens) is not int or tokens < 0:
        raise ValueError("Fixed window output token count must be a non-negative integer")
    counts = raw.get("request_counts")
    names = {"finished", "partial_deadline", "partial_cancelled", "failure", "not_started", "running"}
    if not isinstance(counts, dict) or set(counts) != names:
        raise ValueError("Fixed window request status counts are incomplete")
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError("Fixed window request status counts must be non-negative integers")
    if counts["failure"] or counts["partial_cancelled"] or counts["running"]:
        raise ValueError("Fixed window contains failed, cancelled, or unfinished requests")
    if counts["partial_deadline"] > 1:
        raise ValueError("C1 fixed window cannot have multiple in-flight deadline cutoffs")
    selected = raw.get("selected_request_count", raw.get("trace_request_count"))
    if type(selected) is not int or selected <= 0 or selected != sum(counts.values()):
        raise ValueError("Fixed window request counts do not match selected request count")
    if selected > int(bench["num_prompts"]):
        raise ValueError("Fixed window exceeded configured num_prompts limit")
    if raw["status"] == "completed" and counts["finished"] != selected:
        raise ValueError("Early window completion is only allowed when all selected requests finish")
    if raw["status"] == "deadline" and not math.isclose(elapsed, duration, abs_tol=1e-6, rel_tol=0):
        raise ValueError("Deadline-ended window must cover the entire declared duration")
    attempted = counts["finished"] + counts["partial_deadline"]
    if tokens < counts["finished"]:
        raise ValueError("Output token total contradicts completed request count")
    if attempted == 0 and tokens != 0:
        raise ValueError("Reported output tokens with zero attempted requests")
    throughput = tokens / elapsed
    reported = raw.get("output_tps")
    if isinstance(reported, bool) or not isinstance(reported, (int, float)) or not math.isfinite(reported) or not math.isclose(reported, throughput, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Fixed window throughput disagrees with tokens/elapsed recomputation")
    mode = bench.get("arrival_mode", "trace")
    protocol = "c1-fixed-window-token-ids-asap-v1" if mode == "asap" else "c1-fixed-window-token-ids-v1"
    if raw.get("arrival_mode", "trace") != mode or raw.get("measurement_protocol", "c1-fixed-window-token-ids-v1") != protocol:
        raise ValueError("Fixed window arrival/protocol disagrees with configuration")
    if mode == "asap" and raw.get("request_rate") != "inf":
        raise ValueError("ASAP fixed window missing unthrottled request_rate evidence")
    return {
        "measurement_protocol": protocol,
        "arrival_mode": mode,
        "request_rate": "inf" if mode == "asap" else "trace",
        "num_prompts": int(bench["num_prompts"]),
        "requests_selected": selected,
        "requests_attempted": attempted,
        "max_concurrency": 1,
        "seed": int(bench["seed"]),
        "completed": counts["finished"],
        "partial_deadline": counts["partial_deadline"],
        "not_started": counts["not_started"],
        "request_failures": counts["failure"],
        # Denominator is requests started within the window; clean deadline cutoffs are not errors.
        "request_success_rate": 1.0 if attempted else 0.0,
        "request_success_definition": "error-free started requests; valid deadline partials accepted",
        "wall_time_sec": float(elapsed),
        "window_duration_sec": float(duration),
        "output_tokens": tokens,
        # Missing latency metrics keep the -1 sentinel rather than fabricating zero or window duration.
        "ttft_ms_p50": _metric(raw, "median_ttft_ms", "p50_ttft_ms"),
        "ttft_ms_p99": _metric(raw, "p99_ttft_ms"),
        "tpot_ms_p50": _metric(raw, "median_tpot_ms", "p50_tpot_ms"),
        "tpot_ms_p99": _metric(raw, "p99_tpot_ms"),
        "output_throughput": throughput,
        "raw": _scalar_metrics(raw),
        "window": raw,
    }


def main() -> None:
    """Execute gate and performance evaluation according to the task verifier-config.json protocol."""
    if len(sys.argv) != 5:
        raise SystemExit(
            "usage: clean_benchmark.py <endpoint> <gate-data> <output-dir> "
            "<verifier-config.json>"
        )
    endpoint, data_path, output_dir_raw, config_raw = sys.argv[1:]
    config_path = Path(config_raw)
    config = json.loads(config_path.read_text())
    output_dir = Path(output_dir_raw)
    output_dir.mkdir(parents=True, exist_ok=True)

    gate_kind = str(config["gate"]["kind"])
    window_enabled = isinstance(config.get("bench_serving"), dict) and "window_duration_sec" in config["bench_serving"]
    if window_enabled and (config.get("agentic_rollout") or gate_kind in (
        "video-reference", "action-reference", "realtime-video-reference", "audio-tts-reference", "tts-c1-wer",
    )):
        raise ValueError("Fixed window cannot be combined with rollout or reference evaluators")
    if gate_kind == "tts-c1-wer":
        import tts_c1_eval

        tts_c1_eval.preflight(config, output_dir)
        summary = tts_c1_eval.run(config, endpoint, output_dir)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return
    if gate_kind in ("video-reference", "action-reference", "realtime-video-reference"):
        if gate_kind == "video-reference":
            import video_eval as reference_eval
        elif gate_kind == "action-reference":
            import action_eval as reference_eval
        else:
            import realtime_video_eval as reference_eval

        summary = reference_eval.evaluate(endpoint, Path(data_path), output_dir, config_path)
        (output_dir / "gate-result.json").write_text(
            json.dumps(summary["gate"], indent=2) + "\n"
        )
        (output_dir / "benchmark-summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return

    model_path = str(config["model_path"])
    served_model_name = str(config["served_model_name"])
    bench = load_bench_config(config, config_path)
    num_prompts = int(bench["num_prompts"])
    window_performance = None
    if window_enabled:
        if gate_kind not in {*gsm8k_eval.GSM8K_KINDS, *gpqa_eval.GPQA_KINDS, *longbench_eval.LONGBENCH_KINDS, "mmmu-openai-chat"}:
            raise ValueError(f"Unknown gate.kind: {gate_kind}")
        from fixed_window_benchmark import run_window, wait_for_idle

        # Run explicit warmup and fixed window, then drain until idle before running the accuracy gate.
        with (output_dir / "performance.log").open("w") as log_file:
            with contextlib.redirect_stdout(log_file), contextlib.redirect_stderr(log_file):
                raw_window = run_window(endpoint, output_dir / "window", config)
                print(json.dumps(raw_window, ensure_ascii=False), flush=True)
        (output_dir / "performance-result.jsonl").write_text(json.dumps(raw_window, ensure_ascii=False) + "\n")
        window_performance = _window_performance(raw_window, bench)
        wait_for_idle(
            endpoint,
            output_dir / "window-idle-before-gate.json",
            expected_engines=bench["window_expected_engines"],
            timeout_sec=180,
            backend=bench.get("window_idle_backend", bench["backend"]),
        )
    if gate_kind in gsm8k_eval.GSM8K_KINDS:
        gate = gsm8k_eval.evaluate(
            endpoint, Path(data_path), gsm8k_eval.load_eval_config(config_path)
        )
    elif gate_kind in gpqa_eval.GPQA_KINDS:
        gate = gpqa_eval.evaluate(
            endpoint, Path(data_path), gpqa_eval.load_eval_config(config_path)
        )
    elif gate_kind in longbench_eval.LONGBENCH_KINDS:
        gate = longbench_eval.evaluate(
            endpoint, Path(data_path), longbench_eval.load_eval_config(config_path)
        )
    elif gate_kind == "mmmu-openai-chat":
        gate = mmmu_eval.evaluate(
            endpoint,
            Path(data_path),
            {
                "served_model_name": served_model_name,
                # Optional smoke question count; None evaluates all samples.
                "num_questions": config["gate"].get("num_questions"),
            },
        )
    else:
        raise ValueError(f"Unknown gate.kind: {gate_kind}")
    (output_dir / "gate-result.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps({"gate": gate}, ensure_ascii=False), flush=True)

    # In agentic rollout mode, host-side rollout measures performance; write gate-only summary here.
    if config.get("agentic_rollout"):
        summary = {"gate": gate, "performance": None, "mode": "gate-only"}
        (output_dir / "benchmark-summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return

    if window_performance is not None:
        summary = {"gate": gate, "performance": window_performance}
        (output_dir / "benchmark-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return

    bench_result_path = output_dir / "performance-result.jsonl"
    bench_log_path = output_dir / "performance.log"
    command = [
        sys.executable,
        str(Path(__file__).with_name("run_official_bench.py")),
        "--backend",
        str(bench["backend"]),
        "--base-url",
        endpoint,
        "--model",
        model_path,
        # Pass --served-model-name only for OpenAI-compatible backends so offline pods keep local model_path.
        *(
            []
            if str(bench["backend"]) == "sglang"
            else ["--served-model-name", served_model_name]
        ),
        "--tokenizer",
        model_path,
        "--dataset-name",
        str(bench["dataset_name"]),
        "--random-input-len",
        str(bench["random_input_len"]),
        "--random-output-len",
        str(bench["random_output_len"]),
        "--random-range-ratio",
        str(bench["random_range_ratio"]),
        "--max-concurrency",
        str(bench["max_concurrency"]),
        "--num-prompts",
        str(num_prompts),
        "--request-rate",
        "inf",
        "--seed",
        str(bench["seed"]),
        "--output-file",
        str(bench_result_path),
        "--output-details",
        *(["--mooncake-arrival-mode", bench["arrival_mode"]] if "arrival_mode" in bench else []),
        # Forward dataset-specific extra arguments verbatim.
        *[str(arg) for arg in bench["extra_args"]],
    ]
    process_env = {
        **os.environ,
        "NO_PROXY": "*",
        "no_proxy": "*",
        "OMP_NUM_THREADS": "1",
        "HARBOR_BENCH_SERVING": str(bench["script_path"]),
    }
    started_at = time.perf_counter()
    with bench_log_path.open("w") as log_file:
        completed = subprocess.run(
            command,
            env=process_env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            # Allow per-task benchmark timeout override for large models.
            timeout=int(bench.get("bench_timeout_sec", 5400)),
            check=False,
        )
    wall_time_sec = time.perf_counter() - started_at
    if completed.returncode != 0:
        raise RuntimeError(
            f"bench_serving failed with exit code {completed.returncode}:\n"
            f"{bench_log_path.read_text()}"
        )

    raw = _last_json_object(bench_result_path)
    arrival_metadata = {}
    if bench["dataset_name"] == "mooncake":
        mode = bench.get("arrival_mode", "trace")
        protocol = f"mooncake-full-replay-{mode}-v1"
        if raw.get("arrival_mode", "trace") != mode or raw.get("measurement_protocol", "mooncake-full-replay-trace-v1") != protocol:
            raise ValueError("Mooncake arrival/protocol disagrees with configuration")
        if mode == "asap" and raw.get("request_rate") != "inf":
            raise ValueError("ASAP replay missing unthrottled request_rate evidence")
        arrival_metadata = {"arrival_mode": mode, "measurement_protocol": protocol,
                            "request_rate": "inf" if mode == "asap" else "trace"}
    completed_requests = int(_metric(raw, "completed", "successful_requests"))
    requested = _requested_count(bench, num_prompts)
    summary = {
        "gate": gate,
        "performance": {
            **arrival_metadata,
            "num_prompts": num_prompts,
            "requests_attempted": requested,
            "max_concurrency": int(bench["max_concurrency"]),
            "random_input_len": int(bench["random_input_len"]),
            "random_output_len": int(bench["random_output_len"]),
            "seed": int(bench["seed"]),
            "completed": completed_requests,
            "request_success_rate": completed_requests / requested,
            "wall_time_sec": round(wall_time_sec, 3),
            "ttft_ms_p50": _metric(raw, "median_ttft_ms", "p50_ttft_ms"),
            "ttft_ms_p99": _metric(raw, "p99_ttft_ms"),
            "tpot_ms_p50": _metric(raw, "median_tpot_ms", "p50_tpot_ms"),
            "tpot_ms_p99": _metric(raw, "p99_tpot_ms"),
            "output_throughput": _metric(raw, "output_throughput"),
            "raw": _scalar_metrics(raw),
        },
    }
    (output_dir / "benchmark-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
