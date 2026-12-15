"""Run isolated training correctness Gate and Performance measurements, then join into a score.

Supported training kinds:
- ``sft``: ``train-curve/1`` (``train_curve_driver.py`` / ``sft_perf_driver.py``), with optional
  per-rank, per-step FP8 module coverage auditing when ``workload.precision == "fp8"``.
- ``rl``: ``rl-curve/4``, ``rl-curve/5`` (PPO), or ``rl-curve/6`` (PPO+KL)
  (``rl_curve_driver.py`` / ``rl_perf_driver.py``), with remote clean-driver preflight for large
  frozen rollout assets.

Environments supply ``create_evaluation_environment``; provider accounts, images, and cluster
requests come from runtime configuration. Uncalibrated drafts may run calibration recording only
and cannot produce formal scores.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, override

from harbor_envs.abstract_mlplat.mlplatform_base import MLPlatformEnvironment
from schemas.performance_baseline import training_baseline_seconds, validate_performance_baseline
from verify.delivery.patch_eval import (
    CONFIG_NAME,
    METADATA_NAME,
    archive_detached_log,
    assert_port_owned,
    exec_detail,
    failure_log_tail,
    load_json_artifact,
    resolve_runtime_adapter,
    run_detached,
    start_patched_service,
    submission_artifact,
    upload_trusted_bundle,
    verifier_script,
    verify_clean_baseline,
    wait_for_http_ready,
)
from verify.grading.grm_verifier import GrmGradedVerifier, VerifyOutcome
from verify.grading.network_preflight import run_network_preflight
from verify.grading.phase_budget import phase
from verify.grading.service_liveness import check_launches, run_with_service_watch
from verify.resources import payload_module
from verify.training.fp8_coverage import load_module_inventory
from verify.training.fp8_coverage_run import FP8CoverageRun, REMOTE_AUDIT
from verify.training.rl_gate import (
    NON_SCOREABLE_STATUSES,
    GateStatus,
    evaluate_curve,
    gate_failure_total,
)
from verify.training.sft.sft_performance_contract import validate_sft_performance_manifest

train_curve_protocol = payload_module("train_curve_protocol.py")
rl_curve_protocol = payload_module("rl_curve_protocol.py")
rl_ppo_curve_protocol = payload_module("rl_ppo_curve_protocol.py")
rl_ppo_kl_curve_protocol = payload_module("rl_ppo_kl_curve_protocol.py")

SFT_DRIVER_SCRIPTS = (
    "train_curve_protocol.py",
    "train_curve_driver.py",
    "rl_curve_protocol.py",
    "rl_curve_transport.py",
    "sft_train_driver.py",
    "sft_multimodal.py",
    "sft_perf_driver.py",
)

RL_DRIVER_SCRIPTS = (
    "rl_train_driver.py",
    "rl_curve_driver.py",
    "rl_curve_protocol.py",
    "rl_ppo_curve_protocol.py",
    "rl_ppo_kl_curve_protocol.py",
    "rl_ppo_curve_preflight.py",
    "rl_objective.py",
    "rl_curve_transport.py",
    "rl_perf_driver.py",
    "rl_performance_contract.py",
    "rl_validation.py",
    "rl_rewards.py",
    "rl_math_dapo.py",
    "trusted_source.py",
    "tinker_extensions.py",
)

DRIVER_SCRIPTS = tuple(dict.fromkeys((*SFT_DRIVER_SCRIPTS, *RL_DRIVER_SCRIPTS)))

# What the PPO preflight tool is run beside: the tool itself, the two branch protocols it builds a
# manifest for, the base protocol both read the contract through, and the two modules those reach
# for the workload and the frozen coverage checks. A pod gets this set and nothing else, so it is
# also the set anything reading the tool as an operator does has to stand it up from.
CURVE_PREFLIGHT_SCRIPTS = (
    "rl_ppo_curve_preflight.py",
    "rl_ppo_curve_protocol.py",
    "rl_ppo_kl_curve_protocol.py",
    "rl_curve_protocol.py",
    "rl_objective.py",
    "rl_performance_contract.py",
)

KIND_CONTRACTS = {
    "sft": (train_curve_protocol, "train_curve_driver.py", "sft_perf_driver.py"),
    "rl": (rl_curve_protocol, "rl_curve_driver.py", "rl_perf_driver.py"),
}


@dataclass(frozen=True)
class ExperimentConfig:
    """One isolated Gate or Performance experiment profile."""

    name: str
    driver: str
    nodes: int
    gpus_per_node: int
    readiness_timeout_sec: int
    driver_timeout_sec: int
    environment_request_env: str
    overrides: Mapping[str, object]


@dataclass(frozen=True)
class NetworkPreflightPlan:
    """A validated ``network_preflight`` block with one candidate environment per profile."""

    candidate_envs: Mapping[str, Mapping[str, object]]
    baseline_env: Mapping[str, object]
    required: tuple[str, ...]
    timeout_sec: float

    def candidate_for(self, profile: ExperimentConfig) -> Mapping[str, object]:
        """Return the environment the preflight compares for one experiment profile."""
        return self.candidate_envs[profile.name]


@dataclass(frozen=True)
class TrainVerifierConfig:
    """Task-level training verifier configuration (tests/verifier-config.json)."""

    python: str
    engine_repo: str
    patch_artifact: str
    service_label: str
    readiness_path: str
    readiness_accept_statuses: tuple[int, ...]
    readiness_timeout_sec: int
    driver_timeout_sec: int
    experiments: Mapping[str, ExperimentConfig]
    raw: Mapping[str, object]
    runtime_adapter: Path | None = None
    training_kind: str = "sft"
    curve_protocol: Any = train_curve_protocol
    fp8_modules: tuple[str, ...] = ()
    network_preflight: NetworkPreflightPlan | None = None


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _exec_failure(label: str, result: Any) -> RuntimeError:
    """Name a failed remote exec by label, then by the shared exec description.

    A silent command must still say which step failed: reporting a bare stream leaves an operator
    with ``RuntimeError: None`` when the shell writes nothing.
    """
    return RuntimeError(f"{label}: {exec_detail(result)}")


def profile_pods(environment: MLPlatformEnvironment, profile: ExperimentConfig) -> list[str | None]:
    """Return one pod per training node, proving the platform really reported that topology.

    A single-node profile addresses its only pod implicitly, as the provider exec path does.
    """
    pods: list[str | None] = (
        list(environment.role_pod_names()[: profile.nodes]) if profile.nodes > 1 else [None]
    )
    if len(pods) != profile.nodes or len(set(pods)) != profile.nodes:
        raise RuntimeError(
            f"Training profile {profile.name} topology mismatch: "
            f"expected={profile.nodes}, pods={pods}"
        )
    return pods


NETWORK_PREFLIGHT_KEYS = ("candidate_env", "baseline_env", "required", "timeout_sec")


def parse_network_preflight(
    raw: Mapping[str, object], experiments: Mapping[str, ExperimentConfig]
) -> NetworkPreflightPlan | None:
    """Validate the optional ``network_preflight`` block and bind its candidate environments.

    The block is absent for every published task, so the default stays "no preflight". When a
    contract declares one, every structural defect is raised while the verifier configuration
    loads, long before a training environment is built. The candidate environment defaults to the
    environment the profile really launches with, which is the task-level ``launch_env`` merged
    with the profile overrides, not the override layer alone.
    """
    block = raw.get("network_preflight")
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise TypeError("network_preflight must be a JSON object")
    unknown = sorted(set(block) - set(NETWORK_PREFLIGHT_KEYS))
    if unknown:
        # A typo such as "requires" would silently drop the requirement and pass vacuously.
        raise ValueError(f"network_preflight accepts only {list(NETWORK_PREFLIGHT_KEYS)}, got {unknown}")
    declared = block.get("candidate_env")
    baseline_env = block.get("baseline_env", {})
    if not isinstance(baseline_env, Mapping) or (declared is not None and not isinstance(declared, Mapping)):
        raise TypeError("network_preflight candidate_env/baseline_env must be JSON objects")
    required = block.get("required", [])
    if not isinstance(required, list) or not all(type(item) is str and item for item in required):
        raise TypeError("network_preflight.required must be a list of non-empty strings")
    timeout_sec = block.get("timeout_sec", 120)
    if type(timeout_sec) not in (int, float) or not math.isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError("network_preflight.timeout_sec must be a finite positive number")
    candidate_envs: dict[str, Mapping[str, object]] = {}
    for name, profile in experiments.items():
        candidate = declared if declared is not None else build_profile_payload(raw, profile).get("launch_env", {})
        if not isinstance(candidate, Mapping):
            raise TypeError(f"{name}.launch_env must be a JSON object to run the network preflight")
        candidate_envs[name] = dict(candidate)
    return NetworkPreflightPlan(
        candidate_envs=candidate_envs,
        baseline_env=dict(baseline_env),
        required=tuple(required),
        timeout_sec=float(timeout_sec),
    )


# The document every section this loader reads is named by: the `verifier.scoring` block a task
# declares in its task.yaml, which the compiler emits into tests/verifier-config.json verbatim and
# which is therefore the file an author edits to fix any of the refusals below. The performance
# baseline check this loader calls already refuses under the same name.
CONTRACT = "verifier.scoring"
# What this loader, and the curve protocol it hands the whole contract to, read off that document
# with no default. Nothing between an author and a held cluster reads these names first - the
# compiler emits the block verbatim - so a contract that omits one is a defect this loader is the
# only reader of, and reporting it as a bare key error names neither the document nor the block.
CONTRACT_KEYS = (
    "base_model_name", "dataset", "driver_timeout_sec", "engine_repo", "experiments", "gate",
    rl_curve_protocol.POLICY_BLOCK, "model_config_sha256", "model_path", "python", "readiness",
    "service_label", "workload",
)
# The readiness probe and the two branch profiles, whose names repeat across the document: a
# timeout is declared once for the probe and once more in each profile, and a contract that drops
# the `gate` profile reads exactly like one that drops the top-level `gate` block.
READINESS_KEYS = ("path", "accept_statuses", "timeout_sec")
PROFILE_NAMES = ("gate", "performance")
EXPERIMENT_KEYS = ("driver", "nodes", "gpus_per_node", "readiness_timeout_sec",
                   "driver_timeout_sec", "environment_request_env")
# The remaining blocks read key by key before a cluster is held, by checks that own the field sets
# this loader cannot name: the curve protocol reads both gate blocks against the admitted identity
# and schedule, and the baseline check and the FP8 route read the workload. Settled here are the
# two of them read before that protocol is even selected - the baseline check walks into the
# workload, and an RL contract is matched to a protocol by the version pinned in its gate policy -
# because a block declared as anything other than an object reaches an author from inside one of
# those reads as a message about Python list indices or a missing `get`, which names no part of the
# contract they are holding. The `gate` block is left to the protocol, which refuses it under the
# same path an author edits it at, for the sake of the pod-side driver that holds a per-branch copy
# of this contract with no loader in front of it.
OBJECT_SECTIONS = ("workload", rl_curve_protocol.POLICY_BLOCK)


def _declared(block: object, fields: Sequence[str], where: str) -> Mapping[str, object]:
    """Return one section of a compiled training contract once it declares what the loader reads.

    Every field absent from the section is named at once, rather than one refusal per read, since
    an author holding this has the compiled contract in front of them and nothing else: no cluster
    was held, no branch ran, and the loader is the only reader that got this far.

    A section that is not an object at all is refused here too. Indexing one reaches an author as a
    message about Python list indices, which says nothing about which section of their contract is
    shaped wrong.
    """
    if not isinstance(block, Mapping):
        raise TypeError(f"{where} must be a JSON object, got {type(block).__name__}")
    absent = [field for field in fields if field not in block]
    if absent:
        raise ValueError(f"{where} is missing the fields this verifier loads: {absent}")
    return block


def _select_protocol(training_kind: str, raw: Mapping[str, object]):
    protocol, curve_driver, perf_driver = KIND_CONTRACTS[training_kind]
    if training_kind == "rl":
        version = raw.get(rl_curve_protocol.POLICY_BLOCK, {}).get("version")
        if version == rl_ppo_curve_protocol.PROTOCOL:
            protocol = rl_ppo_curve_protocol
        elif version == rl_ppo_kl_curve_protocol.PROTOCOL:
            protocol = rl_ppo_kl_curve_protocol
    return protocol, curve_driver, perf_driver


def _load_train_config(tests_dir: Path, *, for_calibration: bool = False) -> TrainVerifierConfig:
    """Load and strictly validate a training task's verifier-config.json."""
    raw = load_json_artifact(tests_dir / CONFIG_NAME)
    training_kind = str(raw.get("training_kind", "rl"))
    if training_kind not in KIND_CONTRACTS:
        raise ValueError(f"training_kind must be one of {sorted(KIND_CONTRACTS)}, got {training_kind!r}")
    # Read the document, and every section it descends into, for shape before any of them is read
    # for a value: a contract that never declares a block is then refused by the block it owes
    # rather than by whichever read of it happened to come first. The baseline check below is one
    # of those reads - it walks into the performance profile to find an overridden workload, and
    # into the top-level workload for the step count that profile inherits.
    _declared(raw, CONTRACT_KEYS, CONTRACT)
    readiness = _declared(raw["readiness"], READINESS_KEYS, f"{CONTRACT}.readiness")
    profiles = _declared(raw["experiments"], PROFILE_NAMES, f"{CONTRACT}.experiments")
    for section in OBJECT_SECTIONS:
        # No field set of its own: what each owes is read by the protocol and by the drivers, which
        # quote the per-branch file they were started with rather than the document an author edits.
        _declared(raw[section], (), f"{CONTRACT}.{section}")
    if raw.get("evaluation_baseline") is not None:
        from verify.delivery.evaluation_baseline import validate_hashes

        validate_hashes(raw["evaluation_baseline"])
        if raw.get("runtime_adapter") is not None or not raw.get("layer_artifact"):
            raise ValueError("Evaluation baseline requires OCI without runtime adapter")
    validate_performance_baseline(raw)
    if not for_calibration:
        training_baseline_seconds(raw["performance_baseline"])
    protocol, expected_gate_driver, expected_perf_driver = _select_protocol(training_kind, raw)
    protocol.validate_config(raw, admitted=not for_calibration)
    if type(raw.get("ray_isolation", False)) is not bool:
        raise TypeError("ray_isolation must be a bool")
    if type(raw.get("parallel_experiments", True)) is not bool:
        raise TypeError("parallel_experiments must be a bool")
    statuses = readiness["accept_statuses"]
    if (
        not isinstance(statuses, list)
        or not statuses
        or any(type(status) is not int or not 100 <= status <= 599 for status in statuses)
    ):
        raise ValueError("readiness.accept_statuses must be a non-empty list of HTTP status codes")
    experiments: dict[str, ExperimentConfig] = {}
    for name, expected_driver in zip(
        PROFILE_NAMES, (expected_gate_driver, expected_perf_driver), strict=True
    ):
        value = _declared(profiles[name], EXPERIMENT_KEYS, f"{CONTRACT}.experiments.{name}")
        if value["driver"] != expected_driver:
            raise ValueError(f"{name} driver must be {expected_driver}, got {value['driver']!r}")
        overrides = value.get("overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError(f"{name}.overrides must be a JSON object")
        experiments[name] = ExperimentConfig(
            name=name,
            driver=expected_driver,
            nodes=_positive_int(value["nodes"], f"{name}.nodes"),
            gpus_per_node=_positive_int(value["gpus_per_node"], f"{name}.gpus_per_node"),
            readiness_timeout_sec=_positive_int(value["readiness_timeout_sec"], f"{name}.readiness_timeout_sec"),
            driver_timeout_sec=_positive_int(value["driver_timeout_sec"], f"{name}.driver_timeout_sec"),
            environment_request_env=str(value["environment_request_env"]),
            overrides=overrides,
        )
    fp8_modules = (
        load_module_inventory(tests_dir, raw)
        if training_kind == "sft" and raw["workload"].get("precision") == "fp8"
        else ()
    )
    config = TrainVerifierConfig(
        python=str(raw["python"]),
        engine_repo=str(raw["engine_repo"]),
        patch_artifact=submission_artifact(raw),
        service_label=str(raw["service_label"]),
        readiness_path=str(readiness["path"]),
        readiness_accept_statuses=tuple(statuses),
        readiness_timeout_sec=_positive_int(readiness["timeout_sec"], "readiness.timeout_sec"),
        driver_timeout_sec=_positive_int(raw["driver_timeout_sec"], "driver_timeout_sec"),
        experiments=experiments,
        raw=raw,
        runtime_adapter=resolve_runtime_adapter(tests_dir, raw.get("runtime_adapter")),
        training_kind=training_kind,
        curve_protocol=protocol,
        fp8_modules=fp8_modules,
        network_preflight=parse_network_preflight(raw, experiments),
    )
    if not config.engine_repo.startswith("/"):
        raise ValueError("engine_repo must be an absolute path")
    if not (config.python.startswith("/") or config.python == "python3"):
        raise ValueError("python must be an absolute path or 'python3'")
    if not config.patch_artifact or "/" in config.patch_artifact:
        raise ValueError("layer_artifact must be a bare filename")
    if "HARBOR_BACKEND_CONFIG_JSON" in experiments["gate"].overrides.get("launch_env", {}):
        raise ValueError("Gate overrides must not replace candidate HARBOR_BACKEND_CONFIG_JSON")
    if config.fp8_modules:
        for profile in experiments.values():
            if profile.nodes != 1:
                raise ValueError("FP8 coverage currently requires a single training node")
            if build_profile_payload(raw, profile).get("launch_env", {}).get("HARBOR_FP8_AUDIT_CONFIG") != f"{REMOTE_AUDIT}/config.json":
                raise ValueError("FP8 launch must declare the trusted observer config path")
    fingerprint = protocol.candidate_config_fingerprint
    if fingerprint(build_profile_payload(raw, experiments["gate"])) != fingerprint(build_profile_payload(raw, experiments["performance"])):
        raise ValueError("Gate and Performance critical configuration fingerprints must match")
    return config


def _build_rewards(
    summary: Mapping[str, object],
    gate_result: Mapping[str, object],
    baseline_steps_per_hour: float,
) -> dict[str, float | int | str]:
    """Convert timed wall-clock seconds into steps/hour, compare against baseline, and apply gate."""
    if (
        type(baseline_steps_per_hour) not in (int, float)
        or not math.isfinite(baseline_steps_per_hour)
        or baseline_steps_per_hour <= 0
    ):
        raise ValueError("baseline_steps_per_hour must be a finite positive number")
    measured = summary.get("timed_steps_sec")
    if type(measured) not in (int, float) or not math.isfinite(measured) or measured <= 0:
        raise ValueError(f"Invalid train summary timed_steps_sec: {measured!r}")
    measured_sec = float(measured)
    step_count = summary.get("timed_step_count")
    if type(step_count) is not int or step_count <= 0:
        raise ValueError("train summary timed_step_count must be a positive integer")
    measured_steps_per_hour = step_count * 3600 / measured_sec
    speedup = measured_steps_per_hour / baseline_steps_per_hour
    baseline_timed_steps_sec = step_count * 3600 / baseline_steps_per_hour
    if not all(
        math.isfinite(value) and value > 0
        for value in (measured_steps_per_hour, speedup, baseline_timed_steps_sec)
    ):
        raise ValueError("Measured steps/hour, speedup, and equivalent baseline seconds must be finite and positive")
    status = str(
        gate_result.get(
            "status", GateStatus.PASS if gate_result.get("passed") else GateStatus.FAIL
        )
    )
    if status in NON_SCOREABLE_STATUSES:
        raise RuntimeError(f"Gate status {status} cannot be scored and must be retried by the harness")
    gate_passed = int(status == GateStatus.PASS)
    failure_total = gate_failure_total(gate_result)
    return {
        "reward": speedup if gate_passed else 0.0,
        "deploy_success": 1,
        "gate_passed": gate_passed,
        "gate_status": status,
        "gate_failure_count": failure_total,
        "speedup": speedup,
        "timed_steps_sec": measured_sec,
        "timed_step_count": step_count,
        "steps_per_hour": measured_steps_per_hour,
        "baseline_steps_per_hour": baseline_steps_per_hour,
        "baseline_timed_steps_sec": baseline_timed_steps_sec,
    }


async def run_isolated_experiments(runner, *, parallel: bool = True) -> dict[str, object]:
    """Run Gate and Performance branches without letting one exception cancel the other."""
    names = ("gate", "performance")
    if parallel:
        values = await asyncio.gather(
            *(runner(name) for name in names), return_exceptions=True
        )
    else:
        values = []
        for name in names:
            (result,) = await asyncio.gather(runner(name), return_exceptions=True)
            values.append(result)
    return dict(zip(names, values, strict=True))


def build_profile_payload(
    raw: Mapping[str, object], profile: ExperimentConfig
) -> dict[str, object]:
    """Merge profile overrides into a single-experiment configuration mapping."""
    payload = dict(raw)
    for key, value in profile.overrides.items():
        if isinstance(value, Mapping) and isinstance(payload.get(key), Mapping):
            payload[key] = {**cast(Mapping[str, object], payload[key]), **value}
        else:
            payload[key] = value
    payload.update(
        {
            "evaluation_profile": profile.name,
            "serve_node_count": profile.nodes,
            "serve_gpus_per_node": profile.gpus_per_node,
        }
    )
    return payload


def validate_rl_performance_manifest(
    summary: Mapping[str, object],
    profile_config: Mapping[str, object],
    patch_sha256: str,
) -> list[str]:
    """Validate deterministic RL performance contract facts and per-step requirements."""
    manifest = summary.get("execution_manifest")
    if not isinstance(manifest, Mapping):
        return ["performance summary missing execution_manifest"]
    workload = profile_config.get("workload")
    if not isinstance(workload, Mapping):
        return ["profile config missing workload"]
    warmup = int(cast(Any, workload["warmup_steps"]))
    timed = int(cast(Any, workload["timed_steps"]))
    group_size = int(cast(Any, workload["group_size"]))
    groups_per_batch = int(cast(Any, workload["groups_per_batch"]))
    minibatch = int(cast(Any, workload["minibatch_size"]))
    epochs = int(cast(Any, workload["ppo_epochs"]))
    total_steps = warmup + timed
    expected_rollouts = total_steps * group_size * groups_per_batch
    dropped = int(cast(Any, manifest.get("dropped_rollout_count", 0)))
    expected_substeps = (
        total_steps
        * epochs
        * ((group_size * groups_per_batch + minibatch - 1) // minibatch)
    )
    if dropped:
        steps = [
            *cast(Sequence[Mapping[str, object]], summary.get("warmup_steps", [])),
            *cast(Sequence[Mapping[str, object]], summary.get("timed_steps", [])),
        ]
        if len(steps) != total_steps:
            return [f"performance summary recorded {len(steps)} steps, expected {total_steps}"]
        expected_substeps = sum(
            epochs * ((int(cast(Any, step["datum_count"])) + minibatch - 1) // minibatch)
            for step in steps
        )
    expected = {
        "patch_sha256": patch_sha256,
        "model_path": str(profile_config["model_path"]),
        "group_size": group_size,
        "groups_per_batch": groups_per_batch,
        "max_prompt_tokens": int(cast(Any, workload["max_prompt_tokens"])),
        "max_response_tokens": int(cast(Any, workload["max_response_tokens"])),
        "temperature": float(cast(Any, workload["temperature"])),
        "top_p": float(cast(Any, workload["top_p"])),
        "optimizer_update_count": expected_substeps,
        "successful_rollout_count": expected_rollouts,
        "dropped_rollout_count": dropped,
        "training_datum_count": expected_rollouts - dropped,
        "warmup_steps": warmup,
        "timed_steps": timed,
    }
    failures = [
        f"execution_manifest.{key}: measured={manifest.get(key)!r}, expected={value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    contract = payload_module("rl_performance_contract.py")
    return failures + contract.validate_requirements(summary, profile_config)


# Alias retained for callers expecting the original RL helper name.
validate_performance_manifest = validate_rl_performance_manifest


class TrainVerifier(GrmGradedVerifier):
    def _artifact(self, name: str) -> Path:
        """Return a top-level artifact collected by Harbor on the host."""
        path = self.trial_paths.artifacts_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation artifact: {path}")
        return path

    def _create_train_environment(self, profile: ExperimentConfig) -> MLPlatformEnvironment:
        return self.environment.create_evaluation_environment(
            task=self.task,
            trial_paths=self.trial_paths,
            logger=self.logger,
            profile=profile,
        )

    def _profile_config_path(
        self, config: TrainVerifierConfig, profile: ExperimentConfig
    ) -> Path:
        """Materialize a flat per-profile verifier-config JSON for controller and driver scripts."""
        payload = build_profile_payload(config.raw, profile)
        path = self.trial_paths.verifier_dir / f"{profile.name}-{CONFIG_NAME}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return path

    async def _prepare_profile_driver(
        self,
        profile: ExperimentConfig,
        profile_config_path: Path,
        training_kind: str = "sft",
    ) -> None:
        """Upload trusted driver sources and profile config while the Train job boots."""
        remote_dir = f"/logs/verifier/{profile.name}"
        self.logger.info("Preparing trusted %s driver alongside Train deployment", profile.name)
        prepared = await self.environment.exec(
            f"mkdir -p {shlex.quote(remote_dir)}", cwd="/tmp", timeout_sec=60
        )
        if prepared.return_code != 0:
            raise _exec_failure(f"Failed to create {remote_dir}", prepared)
        scripts = SFT_DRIVER_SCRIPTS if training_kind == "sft" else RL_DRIVER_SCRIPTS
        await upload_trusted_bundle(
            self.environment,
            [verifier_script(name) for name in scripts],
            profile_config_path.parent / "driver-sources" / profile.name,
            remote_dir,
        )
        await self.environment.upload_file(
            profile_config_path, f"{remote_dir}/{CONFIG_NAME}"
        )
        self.logger.info("Trusted %s driver preparation complete", profile.name)

    async def _run_profile_driver(
        self,
        profile: ExperimentConfig,
        endpoint: str,
        profile_config_path: Path,
        patch_sha256: str,
        python: str,
        *,
        training_kind: str = "sft",
        train_environment: MLPlatformEnvironment | None = None,
    ) -> Mapping[str, object]:
        """Run the trusted driver in an isolated directory after readiness and port ownership checks."""
        remote_dir = f"/logs/verifier/{profile.name}"
        tag = f"{training_kind}-{profile.name}-driver"
        extra = f" --patch-sha256 {shlex.quote(patch_sha256)}"
        rc = await run_detached(
            self.environment,
            command=(
                f"env OMP_NUM_THREADS=1 NO_PROXY='*' no_proxy='*' {shlex.quote(python)} "
                f"{remote_dir}/{profile.driver} {shlex.quote(endpoint)} "
                f"{remote_dir} {remote_dir}/{CONFIG_NAME}{extra}"
            ),
            tag=tag,
            logs_dir=remote_dir,
            timeout_sec=profile.driver_timeout_sec,
            dependencies=() if train_environment is None else (train_environment,),
        )
        if rc != 0:
            # Archive the whole log beside the branch's other receipts first: the quoted tail below
            # is bounded, and teardown deletes the pod that holds the rest of it.
            await archive_detached_log(
                self.environment, tag, remote_dir, self.trial_paths.verifier_dir / profile.name
            )
            raise RuntimeError(
                f"{profile.name} driver failed (rc={rc}): "
                f"{await failure_log_tail(self.environment, tag, remote_dir)}"
            )
        output_name = (
            "gate-signals.json"
            if profile.name == "gate"
            else "performance-summary.json"
        )
        destination = self.trial_paths.verifier_dir / profile.name / output_name
        destination.parent.mkdir(parents=True, exist_ok=True)
        async with phase(self.trial_paths.verifier_dir / "phases", f"{profile.name}-artifact", 600):
            await self.environment.download_file(f"{remote_dir}/{output_name}", destination)
        return load_json_artifact(destination)

    async def _download_train_logs(
        self, train_environment: MLPlatformEnvironment, profile_name: str = "train"
    ) -> None:
        """Archive Train rank-0 deployment logs without blocking cleanup teardown."""
        try:
            await train_environment.download_file(
                "/workspace/deploy/rank-0.log",
                self.trial_paths.verifier_dir / f"{profile_name}-rank-0.log",
            )
            await train_environment.download_file(
                "/workspace/deploy/oci-layer-rank-0.json",
                self.trial_paths.verifier_dir / f"{profile_name}-oci-layer-rank-0.json",
            )
            if load_json_artifact(self.task.paths.tests_dir / CONFIG_NAME).get("evaluation_baseline") is not None:
                await train_environment.download_file(
                    "/workspace/deploy/evaluation-baseline-rank-0.json",
                    self.trial_paths.verifier_dir / f"{profile_name}-evaluation-baseline.json",
                )
        except Exception as exc:  # noqa: BLE001 - teardown log collection must never block stop()
            self.logger.warning("Failed to download Train rank-0 logs: %s", exc)

    async def _run_experiment(
        self,
        profile: ExperimentConfig,
        config: TrainVerifierConfig,
        patch_path: Path,
        metadata_path: Path,
        patch_sha256: str,
    ) -> Mapping[str, object]:
        """Run one isolated Gate or Performance branch end to end."""
        environment = self._create_train_environment(profile)
        profile_config = self._profile_config_path(config, profile)
        audit = None
        if config.fp8_modules:
            payload = load_json_artifact(profile_config)
            audit = FP8CoverageRun(
                payload,
                profile,
                self.trial_paths.verifier_dir,
                patch_sha256,
                config.curve_protocol,
                config.fp8_modules,
            )
            profile_config.write_text(json.dumps(payload, indent=2) + "\n")
        try:
            async with asyncio.TaskGroup() as preparation:
                prepared = preparation.create_task(
                    self._prepare_profile_driver(profile, profile_config, config.training_kind)
                )
                async with phase(
                    self.trial_paths.verifier_dir / "phases",
                    f"{profile.name}-environment",
                ):
                    await environment.start(force_build=False)
                if audit is not None:
                    await audit.prepare(environment)

                network = config.network_preflight
                if network is not None:
                    async with phase(
                        self.trial_paths.verifier_dir / "phases",
                        f"{profile.name}-network-preflight",
                        network.timeout_sec,
                    ):
                        await run_network_preflight(
                            environment,
                            candidate_env=network.candidate_for(profile),
                            baseline_env=network.baseline_env,
                            required=network.required,
                            pods=profile_pods(environment, profile),
                            evidence_path=self.trial_paths.verifier_dir / f"{profile.name}-network-preflight.json",
                        )

                endpoint = await start_patched_service(
                    environment,
                    python=config.python,
                    patch_artifact=config.patch_artifact,
                    patch_path=patch_path,
                    metadata_path=metadata_path,
                    config_path=profile_config,
                    port=environment.service_port,
                    ray_isolation=cast(bool, config.raw.get("ray_isolation", False)),
                    **({"runtime_adapter": config.runtime_adapter} if config.runtime_adapter is not None else {}),
                    **(
                        {"evaluation_baseline_dir": self.task.paths.environment_dir}
                        if config.raw.get("evaluation_baseline") is not None
                        else {}
                    ),
                )

                async def evaluate_profile():
                    async with phase(
                        self.trial_paths.verifier_dir / "phases",
                        f"{profile.name}-readiness",
                        profile.readiness_timeout_sec,
                    ):
                        await wait_for_http_ready(
                            endpoint,
                            config.readiness_path,
                            profile.readiness_timeout_sec,
                            self.logger,
                            f"{config.service_label}/{profile.name}",
                            config.readiness_accept_statuses,
                        )
                    await assert_port_owned(
                        environment, self.logger, endpoint=endpoint, port=environment.service_port
                    )
                    await prepared
                    async with phase(
                        self.trial_paths.verifier_dir / "phases",
                        f"{profile.name}-driver",
                        profile.driver_timeout_sec,
                    ):
                        return await self._run_profile_driver(
                            profile,
                            endpoint,
                            profile_config,
                            patch_sha256,
                            config.python,
                            training_kind=config.training_kind,
                            train_environment=environment,
                        )

                result = await run_with_service_watch(
                    evaluate_profile,
                    lambda: self._raise_if_profile_launch_exited(environment, profile),
                    evidence_path=self.trial_paths.verifier_dir / f"{profile.name}-service-failure.json",
                )
                if audit is not None:
                    result = {**result, "fp8_coverage_failures": await audit.collect(environment)}
                return result
        except ExceptionGroup as errors:
            if len(errors.exceptions) == 1:
                raise errors.exceptions[0] from None
            raise
        finally:

            async def _teardown() -> None:
                async with phase(
                    self.trial_paths.verifier_dir / "phases",
                    f"{profile.name}-teardown",
                    180,
                    cleanup=True,
                ):
                    try:
                        async with asyncio.timeout(120):
                            await self._download_train_logs(environment, profile.name)
                    except TimeoutError:
                        logging.getLogger(__name__).warning(
                            "%s log collection exceeded cleanup budget", profile.name
                        )
                    try:
                        await environment.stop(delete=True)
                    except Exception as exc:  # noqa: BLE001
                        logging.getLogger(__name__).error(
                            "Failed to stop %s Train job: %s", profile.name, exc
                        )

            await asyncio.shield(_teardown())

    async def _raise_if_profile_launch_exited(
        self,
        environment: MLPlatformEnvironment,
        profile: ExperimentConfig,
    ) -> None:
        """Fail readiness quickly when any training rank launch has exited."""
        await check_launches(
            environment, profile_pods(environment, profile), label=f"train/{profile.name}"
        )

    async def _preflight_curve_assets(self, config: TrainVerifierConfig):
        """Validate Gate reference assets before starting the Gate training job."""
        protocol = config.curve_protocol
        protocol.validate_config(config.raw)
        directory = self.trial_paths.verifier_dir / "curve-assets"
        directory.mkdir(parents=True, exist_ok=True)
        if protocol in (rl_ppo_curve_protocol, rl_ppo_kl_curve_protocol):
            remote = "/logs/verifier/curve-preflight"
            created = await self.environment.exec(f"mkdir -p {remote}", cwd="/tmp", timeout_sec=30)
            if created.return_code != 0:
                raise _exec_failure(f"Failed to create {remote}", created)
            for name in CURVE_PREFLIGHT_SCRIPTS:
                await self.environment.upload_file(verifier_script(name), f"{remote}/{name}")
            config_path = directory / "config.json"
            config_path.write_text(json.dumps(config.raw))
            await self.environment.upload_file(config_path, f"{remote}/config.json")
            rc = await run_detached(
                self.environment,
                command=(
                    f"{shlex.quote(config.python)} {remote}/rl_ppo_curve_preflight.py "
                    f"{remote}/config.json {remote}/preflight.json"
                ),
                tag="curve-preflight",
                logs_dir=remote,
                timeout_sec=config.driver_timeout_sec,
            )
            if rc != 0:
                await archive_detached_log(
                    self.environment, "curve-preflight", remote, directory
                )
                raise RuntimeError(
                    f"PPO curve preflight failed (rc={rc}): "
                    f"{await failure_log_tail(self.environment, 'curve-preflight', remote)}"
                )
            destination = directory / "preflight.json"
            await self.environment.download_file(f"{remote}/preflight.json", destination)
            return protocol.load_preflight(config.raw, load_json_artifact(destination))
        paths = {}
        for kind, asset in config.raw[rl_curve_protocol.POLICY_BLOCK]["assets"].items():
            destination = directory / f"{kind}.json"
            await self.environment.download_file(asset["path"], destination)
            paths[kind] = destination
        return protocol.load_curve_assets(config.raw, paths)

    @override
    async def _verify_impl(self) -> VerifyOutcome:
        """Run isolated Gate and Performance branches, then join and produce VerifyOutcome."""
        config = _load_train_config(self.task.paths.tests_dir)
        protocol = config.curve_protocol
        patch_path = self._artifact(config.patch_artifact)
        metadata_path = self._artifact(METADATA_NAME)
        metadata = load_json_artifact(metadata_path)

        await verify_clean_baseline(self.environment, config.engine_repo, metadata)
        patch_sha256 = hashlib.sha256(patch_path.read_bytes()).hexdigest()
        curve_assets = None

        async def run_profile(name: str):
            nonlocal curve_assets
            if name == "gate":
                curve_assets = await self._preflight_curve_assets(config)
            return await self._run_experiment(
                config.experiments[name],
                config,
                patch_path,
                metadata_path,
                patch_sha256,
            )

        outputs = await run_isolated_experiments(
            run_profile, parallel=cast(bool, config.raw.get("parallel_experiments", True))
        )
        gate_output = outputs["gate"]
        performance_output = outputs["performance"]
        if isinstance(performance_output, Exception):
            self.logger.error("Performance branch infrastructure/execution failure: %s", performance_output)
            raise performance_output
        if isinstance(gate_output, Exception):
            self.logger.error("Gate branch infrastructure/execution failure (retryable): %s", gate_output)
            raise gate_output

        if curve_assets is None:
            raise RuntimeError("Gate reference assets were not loaded")
        frozen, reference = curve_assets
        gate_signals = dict(gate_output)
        if config.fp8_modules:
            gate_signals.pop("fp8_coverage_failures", None)
        gate_result = evaluate_curve(gate_signals, reference, frozen,
                                     config.raw[rl_curve_protocol.POLICY_BLOCK], protocol)
        performance_profile_config = load_json_artifact(
            self._profile_config_path(config, config.experiments["performance"])
        )
        if config.training_kind == "sft":
            manifest_failures = validate_sft_performance_manifest(
                performance_output, performance_profile_config, patch_sha256
            )
        else:
            manifest_failures = validate_rl_performance_manifest(
                performance_output, performance_profile_config, patch_sha256
            )
        if performance_output.get("timed_step_count") != performance_profile_config["workload"]["timed_steps"]:
            manifest_failures.append("summary.timed_step_count does not match performance workload")
        performance_manifest = performance_output.get("execution_manifest")
        performance_patch = (
            performance_manifest.get("patch_sha256")
            if isinstance(performance_manifest, Mapping)
            else None
        )
        expected_config_sha = protocol.candidate_config_fingerprint(performance_profile_config)
        if (
            gate_output.get("candidate_config_sha256") != expected_config_sha
            or not isinstance(performance_manifest, Mapping)
            or performance_manifest.get("candidate_config_sha256") != expected_config_sha
        ):
            manifest_failures.append("Curve Gate/Performance candidate config fingerprint mismatch")
        gate_patch = gate_output.get("patch_sha256")
        if gate_patch != performance_patch or gate_patch != patch_sha256:
            manifest_failures.append(
                "Gate and Performance did not use the same verified patch SHA256"
            )
        if config.fp8_modules:
            for name, output in (("gate", gate_output), ("performance", performance_output)):
                failures = output.get("fp8_coverage_failures")
                if not isinstance(failures, list):
                    manifest_failures.append(f"{name}: FP8 coverage result missing")
                else:
                    manifest_failures.extend(f"{name}: {failure}" for failure in failures)
        if manifest_failures:
            gate_result["passed"] = False
            gate_result["performance_contract_failures"] = manifest_failures
            # A performance-contract breach is a scored failure, but it cannot settle a
            # correctness verdict the gate never reached: rewriting INCONCLUSIVE or
            # INFRA_ERROR as FAIL here would publish a zero for an attempt the harness
            # still owes a retry. Keep such a verdict, and record the breach as evidence.
            if str(gate_result.get("status", GateStatus.FAIL)) not in NON_SCOREABLE_STATUSES:
                gate_result["status"] = str(GateStatus.FAIL)
        (self.trial_paths.verifier_dir / "gate-result.json").write_text(
            json.dumps(gate_result, indent=2, ensure_ascii=False) + "\n"
        )
        rewards = _build_rewards(
            performance_output,
            gate_result,
            cast(float, config.raw["performance_baseline"]["steps_per_hour"]),
        )
        return VerifyOutcome(rewards, patch_path, metadata_path)

