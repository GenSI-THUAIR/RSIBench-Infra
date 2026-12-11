"""Hold the instruction compiler to task.yaml: derived facts, rejected shapes, and rendered wording.

`schemas/instruction_template.py` is the only renderer of the agent-facing statement for every
task, so a field it reads wrongly publishes a wrong contract to the agent while every other
artifact still looks consistent. These checks drive the context builder and its helpers directly,
on copies of the published `task.yaml` files and on small synthetic configurations, so nothing here
touches a tracked task, a cloud account, or a GPU.

Example: python -m pytest tests/test_instruction_template.py -q
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

import verify.resources
from schemas.build import is_training_scoring, load_yaml
from schemas.instruction_template import (
    _GPQA_NUM_QUESTIONS,
    _GSM8K_NUM_QUESTIONS,
    _GSM8K_PARALLEL,
    _LONGBENCH_MAX_TOKENS,
    _LONGBENCH_NUM_QUESTIONS,
    _LONGBENCH_PARALLEL,
    _SERVICE_PORT_ENV,
    _codec,
    _endpoints_inline,
    _gate_band,
    _gate_data_label,
    _gate_name,
    _pairs,
    _quick_check,
    _trim_float,
    build_context,
    render_from_config,
)

ROOT = Path(__file__).resolve().parents[1]
TASKS = sorted(path.parent for path in (ROOT / "tasks").glob("*/task.yaml"))
# One task per rendered shape: mooncake replay, fixed window and multi-node, synthesized images,
# the two video modes, the speech protocol, and the two training curves.
REPLAY = ROOT / "tasks/infer-llada2p1mini-16b"
WINDOW = ROOT / "tasks/infer-glm5p3-744b"
IMAGE = ROOT / "tasks/infer-qwen3vl-32b"
VIDEO_ONLY = ROOT / "tasks/infer-wan2p2ti2v-5b"
AUDIO_VIDEO = ROOT / "tasks/infer-minimaxh3-64b"
TTS = ROOT / "tasks/infer-qwen3ttsbase-1p7b"
SFT = ROOT / "tasks/train-mimo-7b-sft-fp8"
RL = ROOT / "tasks/train-qwen3-4b-longctxgrpo"

GATE_KINDS = (
    "gsm8k-openai-chat",
    "gsm8k-sglang-generate",
    "mmmu-openai-chat",
    "gpqa-diamond-openai-chat",
    "longbench-v2-openai-chat",
    "video-reference",
    "action-reference",
    "realtime-video-reference",
    "tts-c1-wer",
)
# Exactly one of these derived flags selects the success criteria and the final-reward definition.
MODE_FLAGS = (
    "has_rollout",
    "perf_is_video",
    "perf_is_action",
    "perf_is_realtime",
    "perf_is_tts",
    "perf_is_replay",
    "perf_is_bench",
)


def config(task: Path) -> dict:
    """A private copy of a published contract; mutating it never touches tasks/<task>/."""
    return load_yaml(task / "task.yaml")


def _inference_tasks() -> list[Path]:
    """The tasks rendered through build_context; training tasks use the training template."""
    return [
        task for task in TASKS
        if not is_training_scoring(config(task)["verifier"]["scoring"])
    ]


INFERENCE_TASKS = _inference_tasks()


def derived(cfg: dict) -> dict:
    return build_context(cfg)["derived"]


def scoring(cfg: dict) -> dict:
    return cfg["verifier"]["scoring"]


def gsm8k_gate_config() -> dict:
    """A replay contract whose gate is GSM8K, the shape no published task currently declares."""
    cfg = config(REPLAY)
    gate = scoring(cfg)["gate"]
    gate["kind"] = "gsm8k-openai-chat"
    for key in ("max_tokens", "max_concurrency", "num_questions", "comparison"):
        gate.pop(key, None)
    return cfg


# ---------------------------------------------------------------------------
# Entry point: what render_from_config publishes, skips, and refuses
# ---------------------------------------------------------------------------


def test_a_task_without_display_metadata_renders_no_instruction():
    cfg = config(REPLAY)
    cfg["metadata"].pop("display")
    assert render_from_config(cfg) is None


def test_the_removed_prose_field_is_refused_instead_of_ignored():
    cfg = config(REPLAY)
    cfg["prose"] = "hand-written statement"
    with pytest.raises(ValueError, match="prose is no longer supported"):
        render_from_config(cfg)


def test_a_verbatim_body_is_published_unchanged_without_display_metadata():
    body = "# Verbatim task\n\nDo the thing.\n"
    cfg = {"instruction": {"template": "verbatim", "body": body}}
    assert render_from_config(cfg) == body


@pytest.mark.parametrize(
    "body, message",
    [
        (None, "non-empty body string"),
        ("", "non-empty body string"),
        ("   \n", "non-empty body string"),
        (["line"], "non-empty body string"),
        ("missing the newline", "trailing newline"),
    ],
)
def test_a_verbatim_body_must_be_a_non_empty_newline_terminated_string(body, message):
    cfg = {"instruction": {"template": "verbatim", "body": body}}
    with pytest.raises(ValueError, match=message):
        render_from_config(cfg)


@pytest.mark.parametrize(
    "task, kind, version, protocol",
    [
        (SFT, "sft", None, "train_curve_protocol.py"),
        (RL, "rl", "rl-curve/5", "rl_ppo_curve_protocol.py"),
        (RL, "rl", "rl-curve/6", "rl_ppo_kl_curve_protocol.py"),
        (RL, "rl", "rl-curve/4", "rl_curve_protocol.py"),
    ],
)
def test_the_declared_curve_version_selects_the_validating_protocol(
    monkeypatch, task, kind, version, protocol
):
    """Routing only: the stub records which trusted payload the declared version is checked against."""
    loaded: list[tuple[str, bool]] = []

    class Stub:
        def __init__(self, name: str) -> None:
            self.name = name

        def validate_config(self, config, *, admitted):
            loaded.append((self.name, admitted))

    monkeypatch.setattr(verify.resources, "payload_module", Stub)
    cfg = config(task)
    scoring(cfg)["training_kind"] = kind
    if version is not None:
        scoring(cfg)["gate_policy"]["version"] = version
    assert render_from_config(cfg)
    assert loaded == [(protocol, False)]


def test_an_unsupported_training_kind_is_refused():
    cfg = config(RL)
    scoring(cfg)["training_kind"] = "dpo"
    with pytest.raises(ValueError, match="Unsupported training_kind='dpo'"):
        render_from_config(cfg)


@pytest.mark.parametrize(
    "task, nodes", [(SFT, 1), (RL, 2)], ids=lambda value: getattr(value, "name", value)
)
def test_a_training_task_renders_the_training_template_through_its_real_protocol(task, nodes):
    cfg = config(task)
    text = render_from_config(cfg)
    assert f"- Hardware: {nodes} node(s), {cfg['environment']['gpus']} NVIDIA H20 GPUs per node." in text
    assert cfg["metadata"]["display"]["model"] in text
    # The training route never builds the inference context, so no serving phrase is published.
    assert "Success requires all of the following" not in text


# ---------------------------------------------------------------------------
# One performance protocol per task
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task", INFERENCE_TASKS, ids=lambda task: task.name)
def test_every_inference_task_declares_exactly_one_performance_protocol(task):
    facts = derived(config(task))
    assert sum(bool(facts[flag]) for flag in MODE_FLAGS) == 1


def test_a_second_performance_protocol_is_refused():
    cfg = config(VIDEO_ONLY)
    scoring(cfg)["agentic_rollout"] = {"subset": ["alpha"]}
    with pytest.raises(ValueError, match="agentic_rollout, video_benchmark"):
        build_context(cfg)


def test_the_rejection_names_every_declared_protocol():
    cfg = config(TTS)
    scoring(cfg)["video_benchmark"] = scoring(config(VIDEO_ONLY))["video_benchmark"]
    with pytest.raises(ValueError, match="more than one performance protocol"):
        build_context(cfg)


def test_a_rollout_contract_publishes_its_subset():
    cfg = config(REPLAY)
    scoring(cfg)["agentic_rollout"] = {"subset": ["alpha", "beta", "gamma"]}
    facts = derived(cfg)
    assert facts["has_rollout"] and not facts["perf_is_replay"] and not facts["perf_is_bench"]
    assert facts["rollout"] == {"n_tasks": 3, "subset_inline": "alpha, beta, gamma"}


# ---------------------------------------------------------------------------
# bench_serving.extra_args indexing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], {}),
        (["--dataset-path", "/mnt/rsibench/rsibench/trace.jsonl"],
         {"--dataset-path": "/mnt/rsibench/rsibench/trace.jsonl"}),
        (["--mooncake-context-length=32768"], {"--mooncake-context-length": "32768"}),
        (["-n", "4"], {"-n": "4"}),
        # A boolean flag carries no value and is not indexed, so the options around it keep theirs.
        (["--disable-ignore-eos", "--image-count", "1"], {"--image-count": "1"}),
        (["--image-count", "1", "--disable-ignore-eos"], {"--image-count": "1"}),
        # A negative number reads as a value, not as the next option.
        (["--random-range-ratio", "-1.0"], {"--random-range-ratio": "-1.0"}),
        # Non-string tokens are coerced the way the benchmark command renders them.
        (["--num-prompts", 32], {"--num-prompts": "32"}),
    ],
)
def test_extra_args_index_by_option_name(args, expected):
    assert _pairs(args) == expected


@pytest.mark.parametrize(
    "args, index",
    [
        (["trace.jsonl"], 0),
        (["--dataset-path", "/mnt/rsibench/rsibench/trace.jsonl", "32768"], 2),
        (["--image-count", "1", "2"], 2),
    ],
)
def test_an_extra_args_token_that_is_not_an_option_is_refused(args, index):
    with pytest.raises(ValueError, match=rf"extra_args\[{index}\] is not an option name"):
        _pairs(args)


@pytest.mark.parametrize("task", INFERENCE_TASKS, ids=lambda task: task.name)
def test_every_tracked_extra_args_list_indexes_as_declared(task):
    cfg = config(task)
    args = [str(arg) for arg in (scoring(cfg).get("bench_serving") or {}).get("extra_args", [])]
    options = _pairs(args)
    # Every published list is an even option/value list, so indexing it cannot shift a value.
    assert len(args) % 2 == 0
    assert set(options) == {arg for arg in args if arg.startswith("-")}
    assert all(options[args[i]] == args[i + 1] for i in range(0, len(args), 2))


def test_a_boolean_flag_does_not_shift_the_published_bench_facts():
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["extra_args"] = [
        "--disable-ignore-eos",
        "--dataset-path", "/mnt/rsibench/rsibench/agentic-trace-32k.jsonl",
        "--mooncake-context-length=32768",
    ]
    facts = derived(cfg)
    assert facts["bench_context_length"] == "32768"
    assert facts["bench_prompt_protocol"] == "token-ids-v1"
    assert facts["bench_dataset_file"] == "agentic-trace-32k.jsonl"


def test_an_absent_context_length_publishes_the_legacy_text_protocol():
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["extra_args"] = ["--dataset-path", "/mnt/rsibench/rsibench/t.jsonl"]
    facts = derived(cfg)
    assert facts["bench_context_length"] is None
    assert facts["bench_prompt_protocol"] == "legacy-text-v0"


# ---------------------------------------------------------------------------
# Arrival scheduling stays owned by bench_serving.arrival_mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["poisson", "", None, 1])
def test_an_unknown_arrival_mode_is_refused(mode):
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["arrival_mode"] = mode
    with pytest.raises(ValueError, match="arrival_mode must be trace or asap"):
        build_context(cfg)


def test_an_arrival_mode_outside_mooncake_is_refused():
    cfg = config(IMAGE)
    scoring(cfg)["bench_serving"]["arrival_mode"] = "asap"
    with pytest.raises(ValueError, match="arrival_mode is only valid for mooncake"):
        build_context(cfg)


@pytest.mark.parametrize(
    "extra",
    [
        ["--mooncake-arrival-mode", "trace"],
        ["--request-rate", "4"],
        ["--request-rate=4"],
        ["--use-trace-timestamps"],
    ],
)
def test_arrival_scheduling_flags_are_reserved_for_the_contract(extra):
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["extra_args"] = extra
    with pytest.raises(ValueError, match="must be set by bench_serving.arrival_mode"):
        build_context(cfg)


def test_the_request_rate_stays_available_without_an_arrival_mode():
    cfg = config(IMAGE)
    bench = scoring(cfg)["bench_serving"]
    bench["extra_args"] = [*bench["extra_args"], "--request-rate", "4"]
    facts = derived(cfg)
    assert facts["bench_arrival_mode"] == "trace"
    assert "--request-rate 4" in facts["bench_selftest_command"]


# ---------------------------------------------------------------------------
# Correctness gate wording
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", GATE_KINDS)
def test_every_gate_kind_has_a_name_and_a_data_label(kind):
    assert _gate_name(kind) and _gate_data_label(kind)


@pytest.mark.parametrize("kind", ["gsm8k", "longbench-v2", ""])
def test_an_unknown_gate_kind_has_no_wording(kind):
    with pytest.raises(KeyError):
        _gate_name(kind)
    with pytest.raises(KeyError):
        _gate_data_label(kind)


def test_a_two_sided_gate_band_quotes_the_centre_and_tolerance():
    assert _gate_band({"center": 0.7273, "tolerance": 0.05}) == "`0.7273 ± 0.05`"


def test_a_lower_bound_gate_band_publishes_an_inclusive_floor():
    band = _gate_band({"center": 0.389, "tolerance": 0.05, "comparison": "lower_bound"})
    assert band.startswith("`accuracy ≥ 0.339`")
    assert "no upper bound" in band


@pytest.mark.parametrize("comparison", ["upper_bound", "", None, True])
def test_an_unknown_gate_comparison_is_refused(comparison):
    gate = {"center": 0.5, "tolerance": 0.05, "comparison": comparison}
    with pytest.raises(ValueError, match="gate.comparison must be"):
        _gate_band(gate)


def test_a_gsm8k_gate_defaults_its_chat_budget_and_derives_the_trusted_script():
    facts = derived(gsm8k_gate_config())
    assert facts["gsm8k_chat_max_tokens"] == 1024
    assert facts["gsm8k_script_path"] == "/mnt/rsibench/rsibench/gsm8k_eval.py"
    assert facts["gate_script_path"] == facts["gsm8k_script_path"]
    assert facts["gsm8k_num_questions"] == _GSM8K_NUM_QUESTIONS
    assert facts["gsm8k_parallel"] == _GSM8K_PARALLEL


def test_a_gsm8k_gate_honours_an_explicit_script_path():
    cfg = gsm8k_gate_config()
    scoring(cfg)["gate"]["agent_script_path"] = "/mnt/rsibench/rsibench/pinned_gsm8k_eval.py"
    scoring(cfg)["gate"]["max_tokens"] = 4096
    facts = derived(cfg)
    assert facts["gsm8k_script_path"] == "/mnt/rsibench/rsibench/pinned_gsm8k_eval.py"
    assert facts["gsm8k_chat_max_tokens"] == 4096


@pytest.mark.parametrize("path", ["gsm8k_eval.py", "", None, 7])
def test_a_relative_gate_script_path_is_refused(path):
    cfg = gsm8k_gate_config()
    scoring(cfg)["gate"]["agent_script_path"] = path
    with pytest.raises(ValueError, match="gate.agent_script_path must be"):
        build_context(cfg)


def test_a_gpqa_gate_reuses_the_shared_self_test_script():
    cfg = config(REPLAY)
    scoring(cfg)["gate"]["kind"] = "gpqa-diamond-openai-chat"
    facts = derived(cfg)
    assert facts["gate_script_path"] == "/mnt/rsibench/rsibench/gpqa_eval.py"
    assert facts["gsm8k_script_path"] is None
    assert facts["gpqa_num_questions"] == _GPQA_NUM_QUESTIONS


def test_a_longbench_gate_falls_back_to_the_frozen_tier_defaults():
    cfg = config(REPLAY)
    gate = scoring(cfg)["gate"]
    for key in ("num_questions", "max_concurrency", "max_tokens"):
        gate.pop(key)
    facts = derived(cfg)
    assert facts["longbench_num_questions"] == _LONGBENCH_NUM_QUESTIONS
    assert facts["longbench_parallel"] == _LONGBENCH_PARALLEL
    assert facts["longbench_max_tokens"] == _LONGBENCH_MAX_TOKENS
    assert facts["longbench_script_path"] == "/mnt/rsibench/rsibench/longbench_eval.py"
    assert facts["gate_selftest_extra_json"] == ""


def test_a_longbench_gate_forwards_only_its_declared_options():
    facts = derived(config(REPLAY))
    assert facts["longbench_num_questions"] == 36
    assert facts["longbench_parallel"] == 4
    assert facts["longbench_max_tokens"] == 12288
    extra = facts["gate_selftest_extra_json"]
    assert '"max_tokens": 12288' in extra and '"max_concurrency": 4' in extra
    assert "strict_final_answer" not in extra


def test_a_longbench_gate_renders_its_reference_gate_as_a_quick_check():
    facts = derived(config(WINDOW))
    assert facts["quick_check"]["kind"] == "gsm8k-openai-chat"
    assert facts["quick_check"]["script_path"] == "/mnt/rsibench/rsibench/gsm8k_eval.py"
    assert '"strict_final_answer": true' in facts["quick_check"]["extra_json"]


def test_a_gate_without_a_reference_renders_no_quick_check():
    cfg = config(REPLAY)
    for key in ("gate_gsm8k_reference", "gate_gpqa_reference"):
        scoring(cfg).pop(key, None)
    assert derived(cfg)["quick_check"] is None


MOUNTS = {"rsibench": "/mnt/rsibench/rsibench"}


def test_a_gsm8k_chat_quick_check_states_its_zero_shot_protocol():
    check = _quick_check({"kind": "gsm8k-openai-chat", "data": "/mnt/rsibench/rsibench/gsm8k_test.jsonl",
                          "center": 0.9, "tolerance": 0.05}, MOUNTS)
    assert check["name"] == "GSM8K" and check["script_path"] == f"{MOUNTS['rsibench']}/gsm8k_eval.py"
    assert "0-shot chat" in check["protocol"] and "`max_tokens=1024`" in check["protocol"]
    assert check["stop_tokens_json"] == "[]" and check["band"] == "`0.9 ± 0.05`"


def test_a_gsm8k_generate_quick_check_states_its_five_shot_protocol():
    check = _quick_check({"kind": "gsm8k-sglang-generate", "data": "/mnt/rsibench/rsibench/gsm8k_test.jsonl",
                          "center": 0.9, "tolerance": 0.05, "max_tokens": 512}, MOUNTS)
    assert "5-shot generate" in check["protocol"] and "max_tokens" not in check["protocol"]
    assert '"max_tokens": 512' in check["extra_json"]


def test_a_gpqa_quick_check_names_the_frozen_option_order():
    check = _quick_check({"kind": "gpqa-diamond-openai-chat", "data": "/mnt/rsibench/rsibench/gpqa_diamond.jsonl",
                          "center": 0.449, "tolerance": 0.08}, MOUNTS)
    assert check["script_path"] == f"{MOUNTS['rsibench']}/gpqa_eval.py"
    assert "frozen option order" in check["protocol"]


def test_a_reference_gate_kind_without_a_quick_check_is_refused():
    reference = {"kind": "mmmu-openai-chat", "data": "/mnt/rsibench/rsibench/mmmu_val_mcq.jsonl",
                 "center": 0.7, "tolerance": 0.05}
    with pytest.raises(ValueError, match="cannot be rendered as a quick check"):
        _quick_check(reference, MOUNTS)


def test_a_relative_reference_script_path_is_refused():
    reference = {"kind": "gsm8k-openai-chat", "data": "/mnt/rsibench/rsibench/gsm8k_test.jsonl",
                 "center": 0.9, "tolerance": 0.05, "agent_script_path": "gsm8k_eval.py"}
    with pytest.raises(ValueError, match="Reference gate agent_script_path must be"):
        _quick_check(reference, MOUNTS)


# ---------------------------------------------------------------------------
# bench_serving self-test command
# ---------------------------------------------------------------------------


def test_the_self_test_command_mirrors_the_scored_benchmark_invocation():
    command = derived(config(REPLAY))["bench_selftest_command"]
    bench = scoring(config(REPLAY))["bench_serving"]
    assert command.startswith("env 'NO_PROXY=*' 'no_proxy=*' OMP_NUM_THREADS=1 python3 ")
    assert f'--base-url "http://127.0.0.1:${{{_SERVICE_PORT_ENV}}}"' in command
    assert "--request-rate inf" in command
    assert "--mooncake-arrival-mode asap" in command
    # extra_args stay last and keep their declared order.
    assert command.endswith(" ".join(str(arg) for arg in bench["extra_args"]))
    # An SGLang backend serves the model path itself, so no served-model-name is published.
    assert "--served-model-name" not in command


def test_a_non_sglang_backend_names_the_served_model():
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["backend"] = "vllm"
    command = derived(cfg)["bench_selftest_command"]
    assert f"--served-model-name {scoring(cfg)['served_model_name']}" in command
    assert "--backend vllm" in command


def test_the_script_environment_is_merged_into_the_command():
    command = derived(config(IMAGE))["bench_selftest_command"]
    assert "HARBOR_BENCH_SERVING=/sgl-workspace/sglang/python/sglang/bench_serving.py" in command


def test_the_script_environment_can_override_a_shared_default():
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["agent_script_env"] = {"OMP_NUM_THREADS": "4"}
    assert "OMP_NUM_THREADS=4" in derived(cfg)["bench_selftest_command"]


@pytest.mark.parametrize(
    "script_env",
    [["OMP_NUM_THREADS=4"], {"OMP_NUM_THREADS": 4}, {"": "4"}, {"A=B": "4"}, {4: "4"}],
)
def test_a_script_environment_that_is_not_a_string_mapping_is_refused(script_env):
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["agent_script_env"] = script_env
    with pytest.raises(TypeError, match="agent_script_env must be a string-to-string mapping"):
        build_context(cfg)


def test_a_window_contract_publishes_no_self_test_command():
    facts = derived(config(WINDOW))
    assert facts["perf_is_window"] and facts["perf_is_replay"]
    assert "bench_selftest_command" not in facts


@pytest.mark.parametrize("path", ["vendored_bench_serving.py", "", 7])
def test_a_relative_benchmark_script_path_is_refused(path):
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["agent_script_path"] = path
    with pytest.raises(ValueError, match="bench_serving.agent_script_path must be"):
        build_context(cfg)


@pytest.mark.parametrize("pending", ["false", 0, None])
def test_a_non_boolean_pending_flag_is_refused(pending):
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["agent_script_pending"] = pending
    with pytest.raises(TypeError, match="agent_script_pending must be a boolean"):
        build_context(cfg)


def test_a_replay_contract_without_a_script_falls_back_to_the_vendored_benchmark():
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"].pop("agent_script_path")
    facts = derived(cfg)
    assert facts["agent_script_path"] == "/mnt/rsibench/rsibench/vendored_bench_serving.py"
    assert "bench_selftest_command" not in facts


def test_an_image_contract_publishes_its_geometry_and_dataset_wording():
    facts = derived(config(IMAGE))
    assert facts["image"] == {"count": "1", "resolution": "1080p", "format": "JPEG"}
    assert facts["bench_is_text"] is False
    assert facts["dataset_display"] == "**multimodal** `image` (randomly synthesized images)"
    assert facts["perf_is_bench"] and not facts["perf_is_replay"]


@pytest.mark.parametrize(
    "dataset_name, expected",
    [("random-ids", "no external dataset download required"), ("random", "`random`"),
     ("mooncake", "mooncake replay")],
)
def test_each_supported_dataset_has_published_wording(dataset_name, expected):
    cfg = config(REPLAY)
    bench = scoring(cfg)["bench_serving"]
    bench["dataset_name"] = dataset_name
    if dataset_name != "mooncake":
        bench.pop("arrival_mode")
    assert expected in derived(cfg)["dataset_display"]


def test_an_unsupported_dataset_name_has_no_wording():
    cfg = config(REPLAY)
    scoring(cfg)["bench_serving"]["dataset_name"] = "sharegpt"
    scoring(cfg)["bench_serving"].pop("arrival_mode")
    with pytest.raises(KeyError):
        build_context(cfg)


# ---------------------------------------------------------------------------
# Serving endpoints
# ---------------------------------------------------------------------------


def test_declared_endpoints_are_published_in_order():
    assert _endpoints_inline({"endpoints": ["`/health`", "`/v1/models`"]}, {}) == "`/health`, `/v1/models`"


def test_a_video_contract_derives_its_endpoints_from_the_benchmark():
    assert derived(config(VIDEO_ONLY))["endpoints_inline"] == "`GET /health` and `POST /v1/videos/sync`"


def test_a_contract_with_no_endpoint_source_is_refused():
    cfg = config(REPLAY)
    cfg["metadata"]["contract"].pop("endpoints")
    with pytest.raises(ValueError, match="metadata.contract.endpoints is missing"):
        build_context(cfg)


# ---------------------------------------------------------------------------
# Topology and toolchain phrases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "nodes, gpus, phrases",
    [
        (1, 1, ("single-node environment with one NVIDIA H20 GPU",
                "The single node has one NVIDIA H20 accelerator.",
                "a single accelerator", "one NVIDIA H20 accelerator", "the accelerator")),
        (1, 8, ("single-node environment with 8 NVIDIA H20 GPUs",
                "The single node has 8 NVIDIA H20 accelerators.",
                "a single node with 8 accelerators", "all 8 NVIDIA H20 accelerators",
                "all 8 accelerators")),
        (2, 8, ("2-node environment with 16 NVIDIA H20 GPUs in total",
                "The cluster consists of 1 head and 1 worker node(s)",
                "a 2-node cluster", "all 2 nodes (8 accelerators per node)",
                "the entire 2-node cluster")),
    ],
)
def test_topology_phrases_follow_the_declared_environment(nodes, gpus, phrases):
    cfg = config(REPLAY)
    cfg["environment"]["nodes"] = nodes
    cfg["environment"]["gpus"] = gpus
    facts = derived(cfg)
    env_phrase, node_phrase, target, scale, scope = phrases
    assert facts["env_phrase"] == env_phrase
    assert facts["node_phrase"].startswith(node_phrase)
    assert facts["deploy_target"] == target
    assert facts["deploy_scale"] == scale
    assert facts["debug_scope_phrase"] == scope
    assert facts["tp"] == nodes * gpus


def test_a_single_node_contract_states_no_ray_orchestration():
    facts = derived(config(REPLAY))
    assert "without Ray orchestration" in facts["node_phrase"]
    assert facts["location_phrase"] == "the node"
    assert facts["apply_phrase"] == "a clean node"
    assert "Do not restart or reschedule the sandbox itself." == facts["no_restart_clause"]
    assert "MY_POD_NAME" in facts["exec_clause"]
    assert "fresh single-node Serve Job" in facts["serve_apply_para"]
    assert facts["debug_phrase"] == "the GPU"


def test_a_multi_node_contract_addresses_the_head_node_and_the_workers():
    facts = derived(config(WINDOW))
    assert facts["location_phrase"] == "the head node"
    assert facts["apply_phrase"] == "2 clean nodes"
    assert "service cluster" in facts["no_restart_clause"]
    assert "worker-0" in facts["exec_clause"] and "HARBOR_SERVE_RANK" in facts["exec_clause"]
    assert "all 2 nodes of a fresh" in facts["serve_apply_para"]
    assert facts["debug_phrase"] == "the full cluster"
    assert facts["serve_phrase"] == "2 nodes"


def test_an_ascend_contract_names_the_npu_toolchain():
    cfg = config(REPLAY)
    cfg["environment"]["gpu_types"] = ["ASCEND910B2"]
    facts = derived(cfg)
    assert facts["accelerator"] == "Ascend 910B2"
    assert "msprof" in facts["profiler_tools"] and "CANN" in facts["profiler_tools"]
    assert "AscendC" in facts["kernel_stack"]
    assert "Ascend 910B2 NPU" in facts["env_phrase"]


def test_an_nvidia_contract_names_the_cuda_toolchain():
    facts = derived(config(REPLAY))
    assert "Nsight Systems" in facts["profiler_tools"] and "nvidia-smi" in facts["profiler_tools"]
    assert facts["kernel_stack"] == "Triton / custom CUDA operators"


def test_an_unknown_accelerator_tag_has_no_display_name():
    cfg = config(REPLAY)
    cfg["environment"]["gpu_types"] = ["NVIDIA_B200"]
    with pytest.raises(KeyError):
        build_context(cfg)


def test_the_engine_launch_member_and_forbidden_paths_come_from_the_contract():
    cfg = config(REPLAY)
    scoring(cfg)["forbidden_paths"] = ["/mnt/rsibench/rsibench/gsm8k_eval.py"]
    facts = derived(cfg)
    assert facts["layer_launch_member"].endswith("/launch.sh")
    assert not facts["layer_launch_member"].startswith("/")
    assert facts["forbidden_extra"] == ", `/mnt/rsibench/rsibench/gsm8k_eval.py`"
    assert derived(config(REPLAY))["forbidden_extra"] == ""


def test_mount_names_index_the_declared_mount_paths():
    facts = derived(config(REPLAY))
    assert facts["mounts"]["rsibench"] == "/mnt/rsibench/rsibench"
    assert all(path.endswith(name) for name, path in facts["mounts"].items())


def test_the_context_lead_follows_the_declared_bound():
    cfg = config(REPLAY)
    assert derived(cfg)["context_lead"] == "exactly"
    cfg["metadata"]["contract"]["context_at_least"] = True
    assert derived(cfg)["context_lead"] == "at least"


# ---------------------------------------------------------------------------
# Media and speech blocks
# ---------------------------------------------------------------------------


def test_a_video_only_contract_publishes_its_case_count_and_codec():
    assert derived(config(VIDEO_ONLY))["video"] == {
        "video_only": True, "case_count": 4, "video_codec": "H.264",
    }


def test_an_audio_video_contract_publishes_its_audio_facts():
    video = derived(config(AUDIO_VIDEO))["video"]
    assert video == {"task_display": "T2VA", "audio_khz": 32, "video_codec": "H.264",
                     "audio_codec": "AAC", "audio_flow_shift": "3"}


def test_a_speech_contract_publishes_the_frozen_pcm_geometry():
    tts = derived(config(TTS))["tts"]
    assert (tts["sample_rate"], tts["sample_khz"], tts["bytes_per_sec"]) == (24000, 24, 48000)
    assert tts["max_pcm_bytes"] == 180 * 48000
    assert tts["baseline_wer_percent"] > 0 and tts["wall_time_sec"] > 0
    assert '"response_format": "pcm"' in tts["request_json"]


@pytest.mark.parametrize("codec, expected", [("h264", "H.264"), ("aac", "AAC"), ("vp9", "VP9")])
def test_codec_names_render_in_their_published_form(codec, expected):
    assert _codec(codec) == expected


@pytest.mark.parametrize("value, expected", [(3.0, "3"), (3.5, "3.5"), (0.0, "0"), (12, "12")])
def test_a_float_renders_without_a_trailing_zero(value, expected):
    assert _trim_float(value) == expected


# ---------------------------------------------------------------------------
# The published contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task", INFERENCE_TASKS, ids=lambda task: task.name)
def test_building_the_context_never_mutates_the_contract(task):
    cfg = config(task)
    before = copy.deepcopy(cfg)
    build_context(cfg)
    assert cfg == before


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.name)
def test_every_tracked_task_renders_its_model_and_accelerator(task):
    cfg = config(task)
    text = render_from_config(cfg)
    assert text and text.endswith("\n")
    assert cfg["metadata"]["display"]["model"] in text
    assert "NVIDIA H20" in text
