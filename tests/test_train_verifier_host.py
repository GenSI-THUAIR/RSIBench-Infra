"""Host-side regressions for the training verifier: contract admission, the cross-checks that
join the two isolated branches, the RL performance manifest that join validates, how a
performance-contract breach folds into the gate verdict, and which measurements scoring refuses.

The curve mathematics lives in `test_rl_gate.py` and the driver payloads in `test_training_payload.py`;
here `evaluate_curve` and the performance-manifest validators are stubbed so each host decision can be
driven directly. `validate_rl_performance_manifest` is then driven on its own against the published
workload, over the real per-step requirements `test_rl_performance_contract.py` covers in isolation.
"""
import ast
import asyncio
import hashlib
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from schemas.build import load_yaml
from verify.training import train_verifier
from verify.training.rl_gate import NON_SCOREABLE_STATUSES, GateStatus
from verify.training.train_verifier import (
    _build_rewards, _load_train_config, _select_protocol, build_profile_payload,
    validate_rl_performance_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/train-mimo-7b-sft-fp8"
RL_TASK = ROOT / "tasks/train-qwen3-4b-longctxgrpo"
BASELINE_STEPS_PER_HOUR = 1000.0
MEASURED_SEC = 180.0
WRONG_SHA = "0" * 64


def scoring_config(task=TASK):
    return load_yaml(task / "task.yaml")["verifier"]["scoring"]


def write_tests_dir(tmp_path, scoring, task=TASK):
    """Materialize the compiled artifacts `_load_train_config` reads from a task's tests directory."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "verifier-config.json").write_text(json.dumps(scoring))
    if "fp8_coverage" in scoring:
        name = scoring["fp8_coverage"]["modules_asset"]
        (tests_dir / name).write_bytes((task / "tests" / name).read_bytes())
    return tests_dir


def harness(tmp_path, monkeypatch, *, gate_result, manifest_failures=(), task=TASK):
    """Build a `_verify_impl` host fixture whose branch outputs the caller can still mutate."""
    config = _load_train_config(write_tests_dir(tmp_path, scoring_config(task), task))
    config.raw["performance_baseline"]["steps_per_hour"] = BASELINE_STEPS_PER_HOUR
    verifier_dir = tmp_path / "verifier"
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    patch = artifacts_dir / config.patch_artifact
    patch.write_bytes(b"candidate oci layer")
    (artifacts_dir / "patch-metadata.json").write_text("{}")
    patch_sha256 = hashlib.sha256(patch.read_bytes()).hexdigest()
    fingerprint = config.curve_protocol.candidate_config_fingerprint(
        build_profile_payload(config.raw, config.experiments["performance"])
    )
    timed_steps = config.raw["workload"]["timed_steps"]
    audited = {"fp8_coverage_failures": []} if config.fp8_modules else {}
    gate_output = {
        "patch_sha256": patch_sha256,
        "candidate_config_sha256": fingerprint,
        **audited,
    }
    performance_output = {
        "timed_step_count": timed_steps,
        "timed_steps_sec": MEASURED_SEC,
        **audited,
        "execution_manifest": {
            "patch_sha256": patch_sha256,
            "candidate_config_sha256": fingerprint,
        },
    }
    evaluated = []
    validated = []

    async def run_experiment(profile, *args):
        return gate_output if profile.name == "gate" else performance_output

    def profile_config_path(loaded, profile):
        path = verifier_dir / f"{profile.name}-verifier-config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(build_profile_payload(loaded.raw, profile)))
        return path

    def evaluate_curve(signals, reference, frozen, policy, protocol):
        evaluated.append((signals, reference, frozen, policy, protocol))
        return dict(gate_result)

    def validator(kind):
        def validate(*args):
            validated.append(kind)
            return list(manifest_failures)

        return validate

    monkeypatch.setattr(train_verifier, "_load_train_config", lambda tests_dir: config)
    monkeypatch.setattr(train_verifier, "verify_clean_baseline", AsyncMock())
    monkeypatch.setattr(train_verifier, "evaluate_curve", evaluate_curve)
    monkeypatch.setattr(train_verifier, "validate_sft_performance_manifest", validator("sft"))
    monkeypatch.setattr(train_verifier, "validate_rl_performance_manifest", validator("rl"))
    verifier = SimpleNamespace(
        task=SimpleNamespace(paths=SimpleNamespace(tests_dir=tmp_path / "tests")),
        trial_paths=SimpleNamespace(verifier_dir=verifier_dir, artifacts_dir=artifacts_dir),
        environment=object(),
        logger=logging.getLogger(__name__),
        _preflight_curve_assets=AsyncMock(return_value=("frozen-asset", "reference-asset")),
        _run_experiment=run_experiment,
        _profile_config_path=profile_config_path,
    )
    verifier._artifact = lambda name: train_verifier.TrainVerifier._artifact(verifier, name)
    return SimpleNamespace(
        verifier=verifier,
        config=config,
        verifier_dir=verifier_dir,
        artifacts_dir=artifacts_dir,
        patch_sha256=patch_sha256,
        fingerprint=fingerprint,
        timed_steps=timed_steps,
        gate_output=gate_output,
        performance_output=performance_output,
        evaluated=evaluated,
        validated=validated,
    )


def score(fixture):
    return asyncio.run(train_verifier.TrainVerifier._verify_impl(fixture.verifier))


def recorded_gate(fixture):
    return json.loads((fixture.verifier_dir / "gate-result.json").read_text())


def test_passing_branches_score_the_measured_rate(tmp_path, monkeypatch):
    fixture = harness(tmp_path, monkeypatch, gate_result={"status": "PASS", "passed": True})
    outcome = score(fixture)
    rate = fixture.timed_steps * 3600 / MEASURED_SEC
    assert outcome.rewards["steps_per_hour"] == rate
    assert outcome.rewards["reward"] == rate / BASELINE_STEPS_PER_HOUR
    assert outcome.rewards["gate_passed"] == 1
    assert outcome.rewards["gate_failure_count"] == 0
    assert outcome.patch_path == fixture.artifacts_dir / fixture.config.patch_artifact
    assert "performance_contract_failures" not in recorded_gate(fixture)
    assert fixture.validated == ["sft"]
    # The FP8 observer verdict is the verifier's own annotation, not a curve signal, so it is
    # stripped before the gate compares the measured curve, and the assets are forwarded in order.
    signals, reference, frozen, _, _ = fixture.evaluated[0]
    assert "fp8_coverage_failures" not in signals
    assert signals["patch_sha256"] == fixture.patch_sha256
    assert (frozen, reference) == ("frozen-asset", "reference-asset")


def test_rl_contract_is_joined_by_the_rl_manifest_validator(tmp_path, monkeypatch):
    """The training kind, not the host, decides which performance contract the join applies."""
    fixture = harness(
        tmp_path, monkeypatch, gate_result={"status": "PASS", "passed": True}, task=RL_TASK
    )
    assert fixture.config.training_kind == "rl"
    outcome = score(fixture)
    assert fixture.validated == ["rl"]
    assert outcome.rewards["timed_step_count"] == fixture.timed_steps
    assert outcome.rewards["reward"] > 0


RL_PATCH_SHA = "7" * 64


def rl_profile_config(tmp_path):
    """The performance profile configuration an RL manifest is validated against."""
    config = _load_train_config(write_tests_dir(tmp_path, scoring_config(RL_TASK), RL_TASK))
    return build_profile_payload(config.raw, config.experiments["performance"])


def rl_batch(workload):
    return workload["group_size"] * workload["groups_per_batch"]


def rl_manifest(profile_config, **measured):
    """The manifest a run that honored the published workload would publish."""
    workload = profile_config["workload"]
    steps = workload["warmup_steps"] + workload["timed_steps"]
    batch = rl_batch(workload)
    minibatches = -(-batch // workload["minibatch_size"])
    return {
        "patch_sha256": RL_PATCH_SHA,
        "model_path": str(profile_config["model_path"]),
        "group_size": workload["group_size"],
        "groups_per_batch": workload["groups_per_batch"],
        "max_prompt_tokens": workload["max_prompt_tokens"],
        "max_response_tokens": workload["max_response_tokens"],
        "temperature": float(workload["temperature"]),
        "top_p": float(workload["top_p"]),
        "optimizer_update_count": steps * workload["ppo_epochs"] * minibatches,
        "successful_rollout_count": steps * batch,
        "dropped_rollout_count": 0,
        "training_datum_count": steps * batch,
        "warmup_steps": workload["warmup_steps"],
        "timed_steps": workload["timed_steps"],
        **measured,
    }


def rl_summary(profile_config):
    """A summary whose timed steps also satisfy the published per-step requirements."""
    workload = profile_config["workload"]
    requirements = profile_config["performance_requirements"]
    batch = rl_batch(workload)
    pairs = [[512, requirements["min_sequence_tokens"] - 512]] + [[512, 512]] * (batch - 1)
    steps = [
        {
            "step": workload["warmup_steps"] + index,
            "elapsed_sec": requirements["max_step_seconds"] - 100,
            "rollout_count": batch,
            "datum_count": batch,
            "dropped_rollout_count": 0,
            "substep_count": batch // workload["minibatch_size"] * workload["ppo_epochs"],
            "response_token_count": sum(response for _, response in pairs),
            "length_observations": {"prompt_response_lengths": [list(pair) for pair in pairs]},
        }
        for index in range(workload["timed_steps"])
    ]
    return {
        "timed_steps_sec": sum(step["elapsed_sec"] for step in steps),
        "timed_steps": steps,
        "execution_manifest": rl_manifest(profile_config),
    }


def test_an_rl_manifest_that_honored_the_published_workload_owes_nothing(tmp_path):
    profile_config = rl_profile_config(tmp_path)
    summary = rl_summary(profile_config)
    manifest = summary["execution_manifest"]
    # Three timed steps of 64 groups of 8 rollouts, each updating over ceil(512 / 128) minibatches.
    assert (manifest["successful_rollout_count"], manifest["optimizer_update_count"]) == (1536, 12)
    assert validate_rl_performance_manifest(summary, profile_config, RL_PATCH_SHA) == []


def test_every_rl_contract_fact_is_named_when_the_manifest_disagrees(tmp_path):
    """Each expectation is derived from the contract, so each one is reported on its own."""
    profile_config = rl_profile_config(tmp_path)
    summary = rl_summary(profile_config)
    for key, value in summary["execution_manifest"].items():
        if key == "dropped_rollout_count":
            continue  # An input to the expectations rather than one of them; see the drop tests.
        wrong = "elsewhere" if isinstance(value, str) else value + 1
        failures = validate_rl_performance_manifest(
            {**summary, "execution_manifest": rl_manifest(profile_config, **{key: wrong})},
            profile_config,
            RL_PATCH_SHA,
        )
        assert failures == [f"execution_manifest.{key}: measured={wrong!r}, expected={value!r}"]


def test_an_unusable_rl_manifest_or_profile_is_refused_before_any_comparison(tmp_path):
    profile_config = rl_profile_config(tmp_path)
    summary = rl_summary(profile_config)
    manifest = summary["execution_manifest"]
    for broken in (
        {key: value for key, value in summary.items() if key != "execution_manifest"},
        {**summary, "execution_manifest": None},
        {**summary, "execution_manifest": [manifest]},
    ):
        assert validate_rl_performance_manifest(broken, profile_config, RL_PATCH_SHA) == [
            "performance summary missing execution_manifest"
        ]
    for broken in ({}, {"workload": None}, {"workload": [profile_config["workload"]]}):
        assert validate_rl_performance_manifest(summary, broken, RL_PATCH_SHA) == [
            "profile config missing workload"
        ]


def test_a_drop_the_manifest_never_took_off_its_datum_count_is_named(tmp_path):
    profile_config = rl_profile_config(tmp_path)
    summary = rl_summary(profile_config)
    datum_count = summary["execution_manifest"]["training_datum_count"]
    failures = validate_rl_performance_manifest(
        {**summary, "execution_manifest": rl_manifest(profile_config, dropped_rollout_count=1)},
        profile_config,
        RL_PATCH_SHA,
    )
    assert failures == [
        f"execution_manifest.training_datum_count: "
        f"measured={datum_count!r}, expected={datum_count - 1!r}"
    ]


def test_dropped_rollouts_are_measured_against_the_steps_the_run_recorded(tmp_path):
    """A drop lowers the updates the host expects, and is still refused per step by this contract."""
    profile_config = rl_profile_config(tmp_path)
    workload = profile_config["workload"]
    minibatch = workload["minibatch_size"]
    batch = rl_batch(workload)
    summary = rl_summary(profile_config)
    last = len(summary["timed_steps"]) - 1
    summary["timed_steps"][last]["datum_count"] = batch - minibatch
    updates = sum(
        -(-step["datum_count"] // minibatch) * workload["ppo_epochs"]
        for step in summary["timed_steps"]
    )
    undropped = summary["execution_manifest"]["optimizer_update_count"]
    assert updates < undropped
    dropped = rl_manifest(
        profile_config,
        dropped_rollout_count=minibatch,
        training_datum_count=summary["execution_manifest"]["training_datum_count"] - minibatch,
        optimizer_update_count=updates,
    )
    failures = validate_rl_performance_manifest(
        {**summary, "execution_manifest": dropped}, profile_config, RL_PATCH_SHA
    )
    # The recomputed update count is accepted, but the published task also requires every step to
    # keep its whole batch, so the drop itself stays a breach of the per-step requirements.
    assert failures == [
        f"timed_steps[{last}].datum_count: expected {batch}, got {batch - minibatch}"
    ]
    stale = {**dropped, "optimizer_update_count": undropped}
    assert (
        f"execution_manifest.optimizer_update_count: measured={undropped!r}, expected={updates!r}"
        in validate_rl_performance_manifest(
            {**summary, "execution_manifest": stale}, profile_config, RL_PATCH_SHA
        )
    )


def test_a_drop_without_complete_step_records_cannot_be_recomputed(tmp_path):
    profile_config = rl_profile_config(tmp_path)
    workload = profile_config["workload"]
    summary = rl_summary(profile_config)
    partial = {
        **summary,
        "timed_steps": summary["timed_steps"][1:],
        "execution_manifest": rl_manifest(profile_config, dropped_rollout_count=1),
    }
    assert validate_rl_performance_manifest(partial, profile_config, RL_PATCH_SHA) == [
        f"performance summary recorded {len(partial['timed_steps'])} steps, "
        f"expected {workload['warmup_steps'] + workload['timed_steps']}"
    ]


def test_the_published_step_requirements_are_appended_to_the_host_facts(tmp_path):
    """Both halves of the RL performance contract are reported, the deterministic facts first."""
    profile_config = rl_profile_config(tmp_path)
    group_size = profile_config["workload"]["group_size"]
    summary = {"execution_manifest": rl_manifest(profile_config, group_size=group_size - 1)}
    assert validate_rl_performance_manifest(summary, profile_config, RL_PATCH_SHA) == [
        f"execution_manifest.group_size: measured={group_size - 1!r}, expected={group_size!r}",
        "performance requirements: missing complete timed step records",
    ]


@pytest.mark.parametrize(
    "version,expected",
    [
        ("rl-curve/4", "rl_curve_protocol.py"),
        ("rl-curve/5", "rl_ppo_curve_protocol.py"),
        ("rl-curve/6", "rl_ppo_kl_curve_protocol.py"),
    ],
)
def test_declared_gate_version_selects_the_curve_protocol(version, expected):
    protocol, gate_driver, perf_driver = _select_protocol("rl", {"gate_policy": {"version": version}})
    assert Path(protocol.__file__).name == expected
    assert protocol.PROTOCOL == version
    assert (gate_driver, perf_driver) == ("rl_curve_driver.py", "rl_perf_driver.py")


@pytest.mark.parametrize("status", [GateStatus.INCONCLUSIVE, GateStatus.INFRA_ERROR])
def test_performance_breach_cannot_settle_a_retryable_verdict(tmp_path, monkeypatch, status):
    """A contract breach must not turn a verdict the gate never reached into a scored zero."""
    failures = ["execution_manifest.optimizer_update_count: measured=1, expected=116"]
    fixture = harness(
        tmp_path,
        monkeypatch,
        gate_result={"status": str(status), "passed": False},
        manifest_failures=failures,
    )
    with pytest.raises(RuntimeError, match="cannot be scored and must be retried"):
        score(fixture)
    result = recorded_gate(fixture)
    assert result["status"] == str(status)
    assert result["passed"] is False
    assert result["performance_contract_failures"] == failures


def test_performance_breach_fails_a_passing_gate(tmp_path, monkeypatch):
    failures = ["execution_manifest.batch_size: measured=8, expected=64", "second breach"]
    fixture = harness(
        tmp_path,
        monkeypatch,
        gate_result={"status": "PASS", "passed": True},
        manifest_failures=failures,
    )
    outcome = score(fixture)
    assert outcome.rewards["reward"] == 0.0
    assert outcome.rewards["gate_passed"] == 0
    assert outcome.rewards["gate_status"] == str(GateStatus.FAIL)
    assert outcome.rewards["gate_failure_count"] == len(failures)
    assert outcome.rewards["speedup"] > 0
    result = recorded_gate(fixture)
    assert result["status"] == str(GateStatus.FAIL)
    assert result["performance_contract_failures"] == failures


STATUS_OWNER = Path("verify/training/rl_gate.py")
STATUS_READERS = (Path("verify/training/train_verifier.py"), Path("scripts/analysis/audit_sol.py"))


def inlined_status_sets(source: Path) -> list[int]:
    """Lines where a module builds its own collection of the two retryable verdicts."""
    retryable = {str(status) for status in NON_SCOREABLE_STATUSES}
    lines = []
    for node in ast.walk(ast.parse(source.read_text())):
        if not isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            continue
        members = {
            element.attr if isinstance(element, ast.Attribute) else element.value
            for element in node.elts
            if isinstance(element, ast.Attribute)
            or (isinstance(element, ast.Constant) and isinstance(element.value, str))
        }
        if retryable <= members:
            lines.append(node.lineno)
    return lines


def test_the_retryable_verdicts_are_defined_once_for_every_reader():
    """Scoring, the contract fold, and the offline audit must not drift on what is retryable.

    Each of them refuses to publish a score for these verdicts, so a module that rebuilt the
    set locally could keep scoring one the others had started to retry.
    """
    assert NON_SCOREABLE_STATUSES == {GateStatus.INCONCLUSIVE, GateStatus.INFRA_ERROR}
    assert len(inlined_status_sets(ROOT / STATUS_OWNER)) == 1, STATUS_OWNER
    for reader in STATUS_READERS:
        assert "NON_SCOREABLE_STATUSES" in (ROOT / reader).read_text(), reader
    inlined = {}
    for source in sorted(ROOT.glob("verify/**/*.py")) + sorted(ROOT.glob("scripts/**/*.py")):
        relative = source.relative_to(ROOT)
        if relative != STATUS_OWNER and (lines := inlined_status_sets(source)):
            inlined[str(relative)] = lines
    assert not inlined, f"these modules rebuild the retryable verdict set: {inlined}"


@pytest.mark.parametrize(
    "case,expected",
    [
        ("timed_step_count", "summary.timed_step_count does not match performance workload"),
        ("gate_fingerprint", "Curve Gate/Performance candidate config fingerprint mismatch"),
        ("performance_fingerprint", "Curve Gate/Performance candidate config fingerprint mismatch"),
        ("missing_manifest", "Curve Gate/Performance candidate config fingerprint mismatch"),
        ("gate_patch", "Gate and Performance did not use the same verified patch SHA256"),
        ("performance_patch", "Gate and Performance did not use the same verified patch SHA256"),
        ("foreign_patch", "Gate and Performance did not use the same verified patch SHA256"),
    ],
)
def test_branch_cross_checks_name_each_mismatch(tmp_path, monkeypatch, case, expected):
    fixture = harness(tmp_path, monkeypatch, gate_result={"status": "PASS", "passed": True})
    manifest = fixture.performance_output["execution_manifest"]
    if case == "timed_step_count":
        fixture.performance_output["timed_step_count"] = fixture.timed_steps - 1
    elif case == "gate_fingerprint":
        fixture.gate_output["candidate_config_sha256"] = WRONG_SHA
    elif case == "performance_fingerprint":
        manifest["candidate_config_sha256"] = WRONG_SHA
    elif case == "missing_manifest":
        fixture.performance_output.pop("execution_manifest")
    elif case == "gate_patch":
        fixture.gate_output["patch_sha256"] = WRONG_SHA
    elif case == "performance_patch":
        manifest["patch_sha256"] = WRONG_SHA
    else:
        # Both branches agree, but on a layer the host never collected from the candidate.
        fixture.gate_output["patch_sha256"] = WRONG_SHA
        manifest["patch_sha256"] = WRONG_SHA
    outcome = score(fixture)
    result = recorded_gate(fixture)
    assert expected in result["performance_contract_failures"]
    assert result["status"] == str(GateStatus.FAIL)
    assert outcome.rewards["reward"] == 0.0
    assert outcome.rewards["gate_failure_count"] == len(result["performance_contract_failures"])


@pytest.mark.parametrize("failed", ["performance", "gate", "both"])
def test_branch_failures_are_raised_and_never_scored(tmp_path, monkeypatch, failed):
    """An unfinished branch ends the trial; the performance failure is reported first."""
    fixture = harness(tmp_path, monkeypatch, gate_result={"status": "PASS", "passed": True})
    finished = []

    async def run_experiment(profile, *args):
        if failed in (profile.name, "both"):
            raise RuntimeError(f"{profile.name} branch lost its training job")
        finished.append(profile.name)
        return fixture.gate_output if profile.name == "gate" else fixture.performance_output

    fixture.verifier._run_experiment = run_experiment
    expected = "performance" if failed in ("performance", "both") else "gate"
    with pytest.raises(RuntimeError, match=f"{expected} branch lost its training job"):
        score(fixture)
    assert not (fixture.verifier_dir / "gate-result.json").exists()
    assert finished == ([] if failed == "both" else [{"gate": "performance", "performance": "gate"}[failed]])


def test_unloaded_curve_assets_are_not_scored(tmp_path, monkeypatch):
    """A gate is never graded against an absent reference, so no score record is left behind."""
    fixture = harness(tmp_path, monkeypatch, gate_result={"status": "PASS", "passed": True})
    fixture.verifier._preflight_curve_assets = AsyncMock(return_value=None)
    with pytest.raises(RuntimeError, match="Gate reference assets were not loaded"):
        score(fixture)
    assert not fixture.evaluated
    assert not (fixture.verifier_dir / "gate-result.json").exists()


@pytest.mark.parametrize("artifact", ["submission", "patch-metadata.json"])
def test_missing_evaluation_artifact_is_named_by_the_path_it_was_looked_for_at(
    tmp_path, monkeypatch, artifact
):
    """Both artifacts the trial is graded from are read before either branch starts, and the one
    that is absent is named by its path: a trial with no submission has nothing to grade, and the
    operator reading the message has to know which of the two never arrived."""
    fixture = harness(tmp_path, monkeypatch, gate_result={"status": "PASS", "passed": True})
    name = fixture.config.patch_artifact if artifact == "submission" else artifact
    missing = fixture.artifacts_dir / name
    missing.unlink()
    with pytest.raises(FileNotFoundError, match=f"Missing evaluation artifact: {re.escape(str(missing))}"):
        score(fixture)


def test_scoring_refuses_unusable_measurements():
    summary = {"timed_steps_sec": MEASURED_SEC, "timed_step_count": 106}
    passed = {"status": str(GateStatus.PASS), "passed": True}
    for baseline in (0, -1.0, float("inf"), float("nan"), True, "1000", None):
        with pytest.raises(ValueError, match="baseline_steps_per_hour"):
            _build_rewards(summary, passed, baseline)
    for count in (0, -1, 106.0, True, None):
        with pytest.raises(ValueError, match="timed_step_count must be a positive integer"):
            _build_rewards({**summary, "timed_step_count": count}, passed, BASELINE_STEPS_PER_HOUR)
    # A denormal measurement divides into a rate no hardware produced.
    with pytest.raises(ValueError, match="finite and positive"):
        _build_rewards(
            {"timed_steps_sec": 5e-324, "timed_step_count": 1}, passed, BASELINE_STEPS_PER_HOUR
        )
    # A gate result that names no status is read through its own flag.
    assert _build_rewards(summary, {"passed": True}, BASELINE_STEPS_PER_HOUR)["gate_status"] == "PASS"
    assert _build_rewards(summary, {}, BASELINE_STEPS_PER_HOUR)["gate_status"] == "FAIL"


@pytest.mark.parametrize(
    "mutate,match",
    [
        (lambda s: s.update(training_kind="dpo"), "training_kind must be one of"),
        (lambda s: s.update(ray_isolation="yes"), "ray_isolation must be a bool"),
        (lambda s: s.update(parallel_experiments=1), "parallel_experiments must be a bool"),
        (lambda s: s["readiness"].update(accept_statuses=[]), "accept_statuses"),
        (lambda s: s["readiness"].update(accept_statuses=[99]), "accept_statuses"),
        (lambda s: s["readiness"].update(accept_statuses=[True]), "accept_statuses"),
        (lambda s: s["experiments"]["gate"].update(overrides=[]), "overrides must be a JSON object"),
        (lambda s: s.update(engine_repo="skyrl-workspace/SkyRL"), "engine_repo must be an absolute path"),
        (lambda s: s.update(python="python"), "python must be an absolute path"),
        (lambda s: s.update(layer_artifact="layers/submit_oci.tar.gz"), "bare filename"),
        (
            lambda s: s["experiments"]["gate"]["overrides"].setdefault("launch_env", {}).update(
                HARBOR_BACKEND_CONFIG_JSON="{}"
            ),
            "must not replace candidate HARBOR_BACKEND_CONFIG_JSON",
        ),
        (
            lambda s: [profile.update(nodes=2) for profile in s["experiments"].values()],
            "FP8 coverage currently requires a single training node",
        ),
        (
            lambda s: s["launch_env"].update(HARBOR_FP8_AUDIT_CONFIG="/tmp/observer.json"),
            "FP8 launch must declare the trusted observer config path",
        ),
    ],
)
def test_contract_defects_are_refused_before_any_branch_starts(tmp_path, mutate, match):
    scoring = scoring_config()
    mutate(scoring)
    with pytest.raises((ValueError, TypeError), match=match):
        _load_train_config(write_tests_dir(tmp_path, scoring))
