"""Validate inference baseline applicability against measurement conditions; source hashes serve provenance only.

Args: runtime spec and resolved scoring config. Example: baseline_conditions(runtime, scoring)
Update the protocol version or measurement config when semantics change instead of relying on source bytes.
"""
from copy import deepcopy


def baseline_conditions(runtime: dict, scoring: dict) -> dict:
    """Capture hardware, inputs, base image, and gate/benchmark settings while excluding paths and prose."""
    benchmark_key = {
        'video-reference': 'video_benchmark',
        'action-reference': 'action_benchmark',
        'realtime-video-reference': 'realtime_video_benchmark',
        'tts-c1-wer': 'tts_benchmark',
    }.get(scoring['gate']['kind'], 'bench_serving')
    benchmark = {key: value for key, value in scoring[benchmark_key].items()
                 if key not in {"script_path", "agent_script_path", "agent_script_pending",
                                "bench_timeout_sec"}}
    gate = {key: value for key, value in scoring["gate"].items() if key != "source"}
    resources = {key: runtime[key] for key in (
        "backend", "gpu", "gpus", "serve_cpus", "serve_memory_mb",
        "benchmark_cpus", "benchmark_memory_mb")}
    # Historical v1 baselines used CPU benchmark containers; include GPU allocations when present.
    if runtime.get('benchmark_gpus', 0):
        resources.update(benchmark_gpus=runtime['benchmark_gpus'],
                         benchmark_gpu_types=runtime['benchmark_gpu_types'])
    return deepcopy({
        "protocol": "inference-baseline/1",
        "resources": resources,
        "image": runtime["image"],
        "inputs": sorted([
            {key: group[key] for key in ("kind", "manifest_sha256")}
            for group in runtime["inputs"]
        ], key=lambda group: group["kind"]),
        "driver_env": runtime.get("driver_env", {}),
        "gate": gate,
        benchmark_key: benchmark,
    })


def require_matching_conditions(baseline: dict, conditions: dict) -> None:
    """Reject baseline reuse when measurement conditions are missing or differ from the current run."""
    if baseline.get("baseline_conditions") != conditions:
        raise ValueError("Baseline measurement conditions differ; calibrate for these conditions")


def check_baseline_policy(baseline: dict, conditions: dict, policy: str = 'strict') -> None:
    """Allow reusing a baseline under different CPU/memory allocations while keeping protocol, image, and inputs identical."""
    if policy == 'strict':
        require_matching_conditions(baseline, conditions)
    elif policy == 'reuse_resources':
        recorded = baseline.get('baseline_conditions')
        if not isinstance(recorded, dict) or not isinstance(recorded.get('resources'), dict):
            raise ValueError('Baseline has no recorded resource conditions')
        if recorded['resources']['backend'] != conditions['resources']['backend']:
            raise ValueError('Baseline backend differs; resource reuse cannot cross platforms')
        comparable = {**conditions, 'resources': recorded['resources']}
        require_matching_conditions(baseline, comparable)
    else:
        raise ValueError(f'Unknown baseline_policy: {policy}')
