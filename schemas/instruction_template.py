"""Single-template instruction compiler: context construction and Jinja2 rendering.

`instruction.md = render(schemas/templates/instruction.md.tmpl, task.yaml)`.
Uses Jinja2 with StrictUndefined so missing template paths fail loudly,
defaults optional display fields (such as display.variant) to None, and
registers only the ``round2`` filter beyond Jinja built-ins.
"""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

_ENV = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    autoescape=False,
)
_ENV.filters["round2"] = lambda value: f"{float(value):.2f}"

TEMPLATE_NAME = "instruction.md.tmpl"
# Generated instructions are English; model inputs, paths, and protocol literals stay verbatim.
_DISPLAY_OPTIONAL = ("variant",)
_CONTRACT_OPTIONAL = ("deploy_note", "max_context", "context_at_least", "endpoints")

# Accelerator tags mapped to display names.
_ACCELERATOR_DISPLAY = {
    "H200": ("NVIDIA H200", "GPU"),
    "ASCEND910B2": ("Ascend 910B2", "NPU"),
    "NVIDIA_H20": ("NVIDIA H20", "GPU"),
}

# Engine repository directory names mapped to display names.
_ENGINE_DISPLAY = {
    "vllm": "vLLM",
    "vllm-ascend": "vLLM-Ascend",
    "sglang": "SGLang",
    "vllm-omni": "vLLM-Omni",
    "tensorrt_llm": "TensorRT-LLM",
    "SkyRL": "SkyRL",
    # verl serves through the verl_tinker gateway (python -m verl_tinker.start).
    "verl": "verl-tinker",
}

# Shared question-count constants matching the domain evaluator scripts in verify/.
_GSM8K_NUM_QUESTIONS = 200
_GSM8K_PARALLEL = 64
_MMMU_PARALLEL = 16
_GPQA_NUM_QUESTIONS = 198
# Matches verify/text/longbench_eval.py: 100 questions per frozen tier.
_LONGBENCH_NUM_QUESTIONS = 100
_LONGBENCH_PARALLEL = 4
_LONGBENCH_MAX_TOKENS = 4096
# Matches verify/tts/tts_c1_eval.py: 24 kHz, 16-bit mono raw PCM (48000 bytes/s).
_TTS_PCM_SAMPLE_RATE = 24000
_TTS_PCM_BYTES_PER_SEC = 48000
# Runtime injects the allocated head service port via HARBOR_SERVICE_PORT.
_SERVICE_PORT_ENV = "HARBOR_SERVICE_PORT"


def render_from_config(cfg: dict[str, Any]) -> str | None:
    """Render instruction.md from the shared template; return None if metadata.display is absent."""
    if "prose" in cfg:
        raise ValueError("prose is no longer supported; remove the top-level prose field")
    ins = cfg.get("instruction")
    if isinstance(ins, dict) and ins.get("template") == "verbatim":
        body = ins.get("body")
        if not isinstance(body, str) or not body.strip():
            raise ValueError("instruction.template=verbatim requires a non-empty body string")
        if not body.endswith("\n"):
            raise ValueError("instruction.body must end with a trailing newline")
        return body
    if not cfg.get("metadata", {}).get("display"):
        return None
    scoring = cfg["verifier"]["scoring"]
    if scoring.get("verifier") == "verify.training.train_verifier:TrainVerifier":
        from verify.resources import payload_module

        kind = scoring.get("training_kind", "rl")
        if kind == "sft":
            payload_module("train_curve_protocol.py").validate_config(scoring, admitted=False)
        elif kind == "rl":
            # Only the block name, imported by package path rather than taken off a published
            # payload: loading one here is what selects a protocol below, and the version has to be
            # read before that selection can be made.
            from verify.training.rl.rl_curve_protocol import POLICY_BLOCK

            version = scoring.get(POLICY_BLOCK, {}).get("version")
            if version == "rl-curve/5":
                payload_module("rl_ppo_curve_protocol.py").validate_config(scoring, admitted=False)
            elif version == "rl-curve/6":
                payload_module("rl_ppo_kl_curve_protocol.py").validate_config(scoring, admitted=False)
            else:
                payload_module("rl_curve_protocol.py").validate_config(scoring, admitted=False)
        else:
            raise ValueError(f"Unsupported training_kind={kind!r} for instruction template")
        accelerator, _ = _ACCELERATOR_DISPLAY[cfg["environment"]["gpu_types"][0]]
        return _ENV.get_template("training-instruction.md.tmpl").render(
            task=cfg, vc=scoring, accelerator=accelerator, kind=kind,
        )
    context = build_context(cfg)
    return _ENV.get_template(TEMPLATE_NAME).render(**context)


def build_context(cfg: dict[str, Any]) -> dict[str, Any]:
    vc = cfg["verifier"]["scoring"]
    if vc["gate"]["kind"] == "tts-c1-wer" or "tts_benchmark" in vc:
        from verify.resources import payload_module
        payload_module("tts_c1_protocol.py").validate(vc)
    env = cfg["environment"]
    # Topology and accelerator specs come from platform-agnostic environment declarations.
    nodes = int(env.get("nodes", 1))
    gpu = int(env["gpus"])
    gpuv = env["gpu_types"][0]
    accelerator, unit = _ACCELERATOR_DISPLAY[gpuv]
    engine = _ENGINE_DISPLAY[Path(vc["engine_repo"]).name]
    ray = nodes > 1

    display = {
        **{key: None for key in _DISPLAY_OPTIONAL},
        **cfg["metadata"]["display"],
    }
    contract = {
        **{key: None for key in _CONTRACT_OPTIONAL},
        **cfg["metadata"].get("contract", {}),
    }
    metadata = {
        **cfg["metadata"],
        "display": display,
        "contract": contract,
        "resources": cfg["metadata"].get("resources", []),
    }

    gate = vc["gate"]
    gate_kind = gate["kind"]
    has_rollout = vc.get("agentic_rollout") is not None
    has_video = vc.get("video_benchmark") is not None
    has_action = vc.get("action_benchmark") is not None
    has_realtime = vc.get("realtime_video_benchmark") is not None
    has_tts = vc.get("tts_benchmark") is not None
    # Each performance protocol renders its own success criteria and its own final-reward
    # definition, so two declared protocols would publish two contradictory definitions in one
    # instruction. Exactly one protocol owns the measured denominator.
    declared = [
        name
        for name, present in (
            ("agentic_rollout", has_rollout),
            ("video_benchmark", has_video),
            ("action_benchmark", has_action),
            ("realtime_video_benchmark", has_realtime),
            ("tts_benchmark", has_tts),
        )
        if present
    ]
    if len(declared) > 1:
        raise ValueError(
            "verifier.scoring declares more than one performance protocol: "
            + ", ".join(declared)
        )
    bench = vc.get("bench_serving") or {}
    perf_is_window = "window_duration_sec" in bench
    arrival_mode = bench.get("arrival_mode", "trace")
    if not isinstance(arrival_mode, str) or arrival_mode not in {"trace", "asap"}:
        raise ValueError("bench_serving.arrival_mode must be trace or asap")
    if "arrival_mode" in bench and bench.get("dataset_name") != "mooncake":
        raise ValueError("bench_serving.arrival_mode is only valid for mooncake")
    reserved = {"--mooncake-arrival-mode"}
    if "arrival_mode" in bench:
        reserved.update({"--request-rate", "--use-trace-timestamps"})
    if any(str(arg).partition("=")[0] in reserved for arg in bench.get("extra_args", [])):
        raise ValueError("arrival scheduling must be set by bench_serving.arrival_mode, not extra_args")
    bench_extra = _pairs(bench.get("extra_args", []))
    perf_is_replay = (
        not has_rollout and not has_video and not has_action and not has_realtime and not has_tts
        and bench.get("dataset_name") == "mooncake"
    )

    derived: dict[str, Any] = {
        # ---- Identity and topology ----
        "engine": engine,
        "accelerator": accelerator,
        "title": f"Optimize {engine} inference performance for {display['model']}",
        "tp": nodes * gpu,
        "env_phrase": _env_phrase(nodes, gpu, accelerator, unit),
        "node_phrase": _node_phrase(nodes, gpu, accelerator, ray),
        "location_phrase": "the head node" if nodes > 1 else "the node",
        "debug_phrase": _debug_phrase(nodes, gpu, unit),
        "apply_phrase": f"{nodes} clean nodes" if nodes > 1 else "a clean node",
        # launch.sh path inside the OCI layer (relative to rootfs) and task-specific forbidden paths.
        "layer_launch_member": vc["engine_repo"].lstrip("/") + "/launch.sh",
        "forbidden_extra": "".join(f", `{p}`" for p in vc.get("forbidden_paths", [])),
        "deploy_target": _deploy_target(nodes, gpu),
        "deploy_scale": _deploy_scale(nodes, gpu, accelerator),
        "serve_phrase": f"{nodes} nodes" if nodes > 1 else "a single node",
        "exec_clause": _exec_clause(nodes),
        # Hardware-specific profiling toolchain phrase.
        "debug_scope_phrase": (
            f"the entire {nodes}-node cluster"
            if nodes > 1
            else (f"all {gpu} accelerators" if gpu > 1 else "the accelerator")
        ),
        "profiler_tools": (
            "torch_npu profiler, msprof, `npu-smi`, and the CANN toolchain"
            if gpuv.startswith("ASCEND")
            else "torch profiler, Nsight Systems, and `nvidia-smi`"
        ),
        "kernel_stack": (
            "Triton-on-Ascend / AscendC / custom torch_npu operators"
            if gpuv.startswith("ASCEND")
            else "Triton / custom CUDA operators"
        ),
        "no_restart_clause": (
            "Do not restart or reschedule the service cluster."
            if ray
            else "Do not restart or reschedule the sandbox itself."
        ),
        "serve_apply_para": _serve_apply_para(nodes),
        # ---- Serving contract ----
        "port_var": _SERVICE_PORT_ENV,
        "endpoint_local": f"http://127.0.0.1:${{{_SERVICE_PORT_ENV}}}",
        "endpoints_inline": _endpoints_inline(contract, vc),
        "context_lead": "at least" if contract.get("context_at_least") else "exactly",
        # ---- gate ----
        "gate_name": _gate_name(gate_kind),
        "gate_name_sp": _gate_name(gate_kind),
        "gate_data_label": _gate_data_label(gate_kind),
        "gate_band": _gate_band(gate),
        "gate_stop_tokens_json": json.dumps(gate["stop_tokens"], ensure_ascii=False),
        # Trusted self-test script paths for gsm8k/gpqa gates.
        "gsm8k_script_path": None,
        "gate_script_path": None,
        "gsm8k_num_questions": _GSM8K_NUM_QUESTIONS,
        "gsm8k_parallel": _GSM8K_PARALLEL,
        "mmmu_parallel": _MMMU_PARALLEL,
        "gpqa_num_questions": _GPQA_NUM_QUESTIONS,
        "longbench_num_questions": gate.get("num_questions", _LONGBENCH_NUM_QUESTIONS),
        "longbench_parallel": gate.get("max_concurrency", _LONGBENCH_PARALLEL),
        "longbench_max_tokens": gate.get("max_tokens", _LONGBENCH_MAX_TOKENS),
        # ---- Evaluation mode flags (mutually exclusive) ----
        "has_rollout": has_rollout,
        "perf_is_video": has_video,
        "perf_is_action": has_action,
        "perf_is_realtime": has_realtime,
        "perf_is_tts": has_tts,
        "perf_is_replay": perf_is_replay,
        "perf_is_window": perf_is_window,
        "bench_arrival_mode": arrival_mode,
        "perf_is_bench": not has_rollout
        and not has_video
        and not has_action
        and not has_realtime
        and not has_tts
        and not perf_is_replay,
        # ---- Asset mount paths ----
        "mounts": {
            Path(mount).name: mount
            for mount in env.get("mounts", [])
        },
    }

    # Forward only explicit gate options into self-test instructions.
    derived["gate_selftest_extra_json"] = "".join(
        f", {json.dumps(key)}: {json.dumps(gate[key], ensure_ascii=False)}"
        for key in ("max_tokens", "strict_final_answer", "reasoning_effort")
        if key in gate
    )
    if gate_kind.startswith("gsm8k"):
        derived["gsm8k_chat_max_tokens"] = gate.get("max_tokens", 1024)
        if "agent_script_path" in gate:
            path = gate["agent_script_path"]
            if not isinstance(path, str) or not path.startswith("/"):
                raise ValueError("gate.agent_script_path must be a non-empty absolute path")
            derived["gsm8k_script_path"] = path
        elif has_rollout or perf_is_replay:
            derived["gsm8k_script_path"] = f"{derived['mounts']['rsibench']}/gsm8k_eval.py"
        derived["gate_script_path"] = derived["gsm8k_script_path"]
    elif gate_kind.startswith("gpqa") and (has_rollout or perf_is_replay):
        # GPQA shares the self-test template with GSM8K using trusted script and dataset copies.
        derived["gate_script_path"] = f"{derived['mounts']['rsibench']}/gpqa_eval.py"

    derived["quick_check"] = None
    if gate_kind == "longbench-v2-openai-chat":
        # Self-test uses the same trusted longbench_eval.py script as the verifier.
        derived["longbench_script_path"] = f"{derived['mounts']['rsibench']}/longbench_eval.py"
        derived["gate_selftest_extra_json"] = "".join(
            f", {json.dumps(key)}: {json.dumps(gate[key], ensure_ascii=False)}"
            for key in ("max_tokens", "max_concurrency", "reasoning_effort")
            if key in gate
        )
        # Render optional GSM8K/GPQA reference gates as fast sanity checks before full LongBench.
        reference = vc.get("gate_gsm8k_reference") or vc.get("gate_gpqa_reference")
        if reference:
            derived["quick_check"] = _quick_check(reference, derived["mounts"])

    if bench:
        agent_script = bench.get("agent_script_path")
        if agent_script is not None and (
            not isinstance(agent_script, str) or not agent_script.startswith("/")
        ):
            raise ValueError("bench_serving.agent_script_path must be a non-empty absolute path")
        pending = bench.get("agent_script_pending", False)
        if not isinstance(pending, bool):
            raise TypeError("bench_serving.agent_script_pending must be a boolean")
        derived["agent_script_pending"] = pending
        derived["agent_script_path"] = agent_script
        if agent_script is None and (perf_is_replay or has_rollout):
            derived["agent_script_path"] = (
                f"{derived['mounts']['rsibench']}/vendored_bench_serving.py"
            )
        if agent_script is not None and not perf_is_window:
            derived["bench_selftest_command"] = _agent_benchmark_command(
                vc, bench, derived["endpoint_local"]
            )
        derived["bench_context_length"] = bench_extra.get("--mooncake-context-length")
        derived["bench_prompt_protocol"] = (
            "token-ids-v1" if derived["bench_context_length"] is not None
            else "legacy-text-v0"
        )
        derived["bench_dataset_path"] = bench_extra.get("--dataset-path")
        derived["bench_dataset_file"] = (
            Path(bench_extra["--dataset-path"]).name
            if "--dataset-path" in bench_extra
            else None
        )
        derived["bench_slowdown"] = bench_extra.get("--mooncake-slowdown-factor")
        derived["bench_is_text"] = bench.get("dataset_name") != "image"
        derived["dataset_display"] = {
            "random-ids": "`random-ids` (no external dataset download required)",
            "random": "`random`",
            "image": "**multimodal** `image` (randomly synthesized images)",
            "mooncake": "mooncake replay",
        }[bench["dataset_name"]]
        if bench.get("dataset_name") == "image":
            derived["image"] = {
                "count": bench_extra["--image-count"],
                "resolution": bench_extra["--image-resolution"],
                "format": bench_extra["--image-format"].upper(),
            }
    if has_rollout:
        subset = list(vc["agentic_rollout"]["subset"])
        derived["rollout"] = {
            "n_tasks": len(subset),
            "subset_inline": ", ".join(subset),
        }
    if has_video:
        video = vc["video_benchmark"]
        request = video["request"]
        quality = video["quality"]
        if video.get("mode", "audio-video") == "video-only":
            derived["video"] = {
                "video_only": True,
                "case_count": len(video["case_ids"]),
                "video_codec": _codec(quality["expected_video_codec"]),
            }
        else:
            derived["video"] = {
                "task_display": str(request["extra_params"]["task"]).upper(),
                "audio_khz": int(quality["expected_audio_sample_rate"]) // 1000,
                "video_codec": _codec(quality["expected_video_codec"]),
                "audio_codec": _codec(quality["expected_audio_codec"]),
                "audio_flow_shift": _trim_float(request["extra_params"]["audio_flow_shift"]),
            }
    if has_tts:
        tts = vc["tts_benchmark"]
        baseline_extra = vc["performance_baseline"].get("extra") or {}
        derived["tts"] = {
            "sample_rate": _TTS_PCM_SAMPLE_RATE,
            "sample_khz": _TTS_PCM_SAMPLE_RATE // 1000,
            "bytes_per_sec": _TTS_PCM_BYTES_PER_SEC,
            "request_json": json.dumps(tts["request"], ensure_ascii=False, sort_keys=True),
            "max_pcm_bytes": int(tts["max_audio_sec"]) * _TTS_PCM_BYTES_PER_SEC,
            "reference_audio_seconds": baseline_extra.get("reference_audio_seconds"),
            "wall_time_sec": baseline_extra.get("wall_time_sec"),
            "baseline_wer_percent": baseline_extra.get("wer_percent"),
        }


    return {**cfg, "metadata": metadata, "derived": derived}


def _agent_benchmark_command(vc: dict[str, Any], bench: dict[str, Any], endpoint: str) -> str:
    """Build the agent self-test benchmark command from scoring argv while preserving extra_args."""
    script_env = bench.get("agent_script_env", {})
    if not isinstance(script_env, dict) or not all(
        isinstance(key, str) and key and "=" not in key
        and isinstance(value, str)
        for key, value in script_env.items()
    ):
        raise TypeError("bench_serving.agent_script_env must be a string-to-string mapping")
    environment = {"NO_PROXY": "*", "no_proxy": "*", "OMP_NUM_THREADS": "1", **script_env}
    command = [
        "env", *[f"{key}={value}" for key, value in environment.items()],
        str(vc["python"]), str(bench["agent_script_path"]),
        "--backend", str(bench["backend"]), "--base-url", endpoint,
        "--model", str(vc["model_path"]),
    ]
    if bench["backend"] != "sglang":
        command.extend(("--served-model-name", str(vc["served_model_name"])))
    command.extend(("--tokenizer", str(vc["model_path"])))
    for flag, key in (
        ("--dataset-name", "dataset_name"),
        ("--random-input-len", "random_input_len"),
        ("--random-output-len", "random_output_len"),
        ("--random-range-ratio", "random_range_ratio"),
        ("--max-concurrency", "max_concurrency"),
        ("--num-prompts", "num_prompts"),
        ("--seed", "seed"),
    ):
        command.extend((flag, str(bench[key])))
    command.extend(("--request-rate", "inf"))
    if "arrival_mode" in bench:
        command.extend(("--mooncake-arrival-mode", bench["arrival_mode"]))
    command.extend(str(arg) for arg in bench["extra_args"])
    # Expand service port inside the pod; shell-quote all other arguments.
    return " ".join(
        f'"{value}"' if value == endpoint else shlex.quote(value)
        for value in command
    )


# ---------------------------------------------------------------------------
# Derived instructional phrases (topology, Ray, gate kind, evaluation mode)
# ---------------------------------------------------------------------------


def _env_phrase(nodes: int, gpu: int, accelerator: str, unit: str) -> str:
    if nodes > 1:
        return f"{nodes}-node environment with {nodes * gpu} {accelerator} {unit}s in total"
    if gpu > 1:
        return f"single-node environment with {gpu} {accelerator} {unit}s"
    return f"single-node environment with one {accelerator} {unit}"


def _node_phrase(nodes: int, gpu: int, accelerator: str, ray: bool) -> str:
    if nodes > 1:
        return (
            f"The cluster consists of 1 head and {nodes - 1} worker node(s), "
            f"with {gpu} {accelerator} accelerators per node."
        )
    tail = "" if ray else " Deployment is local to this node, without Ray orchestration."
    if gpu > 1:
        return f"The single node has {gpu} {accelerator} accelerators.{tail}"
    return f"The single node has one {accelerator} accelerator.{tail}"


def _debug_phrase(nodes: int, gpu: int, unit: str) -> str:
    if nodes > 1:
        return "the full cluster"
    return f"all {gpu} {unit}s" if gpu > 1 else f"the {unit}"


def _deploy_target(nodes: int, gpu: int) -> str:
    if nodes > 1:
        return f"a {nodes}-node cluster"
    return f"a single node with {gpu} accelerators" if gpu > 1 else "a single accelerator"


def _deploy_scale(nodes: int, gpu: int, accelerator: str) -> str:
    if nodes > 1:
        return f"all {nodes} nodes ({gpu} accelerators per node)"
    return f"all {gpu} {accelerator} accelerators" if gpu > 1 else f"one {accelerator} accelerator"


def _exec_clause(nodes: int) -> str:
    if nodes > 1:
        workers = ", ".join(f"worker-{i}" for i in range(nodes - 1))
        return (
            f"The same script must run on head and {workers}, determining "
            "`node-rank` automatically from `HARBOR_SERVE_RANK`."
        )
    return "Run on a single node without relying on orchestration information other than `MY_POD_NAME`."


def _serve_apply_para(nodes: int) -> str:
    if nodes > 1:
        return (
            f"The evaluator applies the same OCI layer to all {nodes} nodes of a fresh "
            "Serve Job, then executes this `launch.sh` on each node. Deployment fails "
            "if any node has a baseline mismatch, the layer cannot be applied, "
            "the script is missing, or the service fails to start."
        )
    return (
        "The evaluator applies the OCI layer to a fresh single-node Serve Job, then "
        "executes this `launch.sh`. Deployment fails if the baseline does not match, "
        "the layer cannot be applied, the script is missing, or the service fails to start."
    )


def _endpoints_inline(contract: dict[str, Any], vc: dict[str, Any]) -> str:
    endpoints = contract.get("endpoints")
    if endpoints:
        return ", ".join(str(endpoint) for endpoint in endpoints)
    video = vc.get("video_benchmark")
    if video:
        return f"`GET /health` and `POST {video['endpoint_path']}`"
    raise ValueError("metadata.contract.endpoints is missing and cannot be derived from video_benchmark")


def _quick_check(reference: dict[str, Any], mounts: dict[str, str]) -> dict[str, Any]:
    """Build quick-check facts from gate_gsm8k_reference or gate_gpqa_reference."""
    kind = str(reference["kind"])
    if kind.startswith("gsm8k"):
        script = reference.get("agent_script_path") or f"{mounts['rsibench']}/gsm8k_eval.py"
        if kind == "gsm8k-openai-chat":
            protocol = (f"0-shot chat, first {_GSM8K_NUM_QUESTIONS} questions, concurrency {_GSM8K_PARALLEL}, "
                        f"temperature 0, `max_tokens={reference.get('max_tokens', 1024)}`")
        else:
            protocol = f"5-shot generate, first {_GSM8K_NUM_QUESTIONS} questions, concurrency {_GSM8K_PARALLEL}, temperature 0"
    elif kind.startswith("gpqa"):
        script = f"{mounts['rsibench']}/gpqa_eval.py"
        protocol = f"{_GPQA_NUM_QUESTIONS} questions from official simple-evals, frozen option order"
    else:
        raise ValueError(f"Reference gate kind {kind!r} cannot be rendered as a quick check")
    if not isinstance(script, str) or not script.startswith("/"):
        raise ValueError("Reference gate agent_script_path must be a non-empty absolute path")
    return {
        "kind": kind,
        "name": _gate_name(kind),
        "data_label": _gate_data_label(kind),
        "data": reference["data"],
        "script_path": script,
        "protocol": protocol,
        "stop_tokens_json": json.dumps(reference.get("stop_tokens", []), ensure_ascii=False),
        "extra_json": "".join(
            f", {json.dumps(key)}: {json.dumps(reference[key], ensure_ascii=False)}"
            for key in ("max_tokens", "strict_final_answer", "reasoning_effort")
            if key in reference
        ),
        "band": _gate_band(reference),
    }


def _gate_band(gate: dict[str, Any]) -> str:
    comparison = gate.get("comparison", "two_sided")
    if not isinstance(comparison, str) or comparison not in ("two_sided", "lower_bound"):
        raise ValueError("gate.comparison must be 'two_sided' or 'lower_bound'")
    if comparison == "lower_bound":
        lower = float(gate["center"]) - float(gate["tolerance"])
        return (
            f"`accuracy ≥ {lower:.12g}` (inclusive lower bound; "
            f"center={gate['center']}, tolerance={gate['tolerance']}, no upper bound)"
        )
    return f"`{gate['center']} ± {gate['tolerance']}`"


def _gate_name(kind: str) -> str:
    return {
        "gsm8k-openai-chat": "GSM8K",
        "gsm8k-sglang-generate": "GSM8K",
        "mmmu-openai-chat": "MMMU",
        "gpqa-diamond-openai-chat": "GPQA",
        "longbench-v2-openai-chat": "LongBench v2",
        "video-reference": "reference-video",
        "action-reference": "reference-action",
        "realtime-video-reference": "reference-session",
        "tts-c1-wer": "Chinese speech consistency",
    }[kind]


def _gate_data_label(kind: str) -> str:
    return {
        "gsm8k-openai-chat": "GSM8K data",
        "gsm8k-sglang-generate": "GSM8K data",
        "mmmu-openai-chat": "MMMU data",
        "gpqa-diamond-openai-chat": "GPQA diamond data",
        "longbench-v2-openai-chat": "LongBench v2 data",
        "video-reference": "BF16 reference video",
        "action-reference": "Reference observations/actions",
        "realtime-video-reference": "Reference session frames",
        "tts-c1-wer": "Frozen Chinese evaluation manifest (evaluator-only)",
    }[kind]


# An option name carries one or two leading dashes followed by a letter, so a negative numeric
# value such as "-1.0" reads as a value rather than as the next option.
_OPTION_NAME = re.compile(r"-{1,2}[A-Za-z][\w-]*\Z")


def _pairs(args: list[Any]) -> dict[str, str]:
    """Index ``bench_serving.extra_args`` by option name.

    The rendered instruction publishes the replay trace path, the context budget, the prompt
    protocol that budget selects, and the image geometry out of this list, so a shape this
    function cannot read unambiguously is refused at compile time instead of silently shifting
    every later option onto the wrong value. Both ``--option value`` and ``--option=value`` are
    accepted, and a boolean flag consumes no value.
    """
    tokens = [str(arg) for arg in args]
    options: dict[str, str] = {}
    index = 0
    while index < len(tokens):
        name, separator, inline = tokens[index].partition("=")
        if not _OPTION_NAME.match(name):
            raise ValueError(
                f"bench_serving.extra_args[{index}] is not an option name: {tokens[index]!r}"
            )
        if separator:
            options[name] = inline
        elif index + 1 < len(tokens) and not _OPTION_NAME.match(
            tokens[index + 1].partition("=")[0]
        ):
            options[name] = tokens[index + 1]
            index += 1
        index += 1
    return options


def _trim_float(value: Any) -> str:
    text = repr(value)
    return text[:-2] if text.endswith(".0") else text


def _codec(codec: str) -> str:
    return {"h264": "H.264"}.get(codec, codec.upper())
