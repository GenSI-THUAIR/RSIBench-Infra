"""Host-side regressions for the training verifier: contract admission, the cross-checks that
join the two isolated branches, the RL performance manifest that join validates, how a
performance-contract breach folds into the gate verdict, and which measurements scoring refuses.

The curve mathematics lives in `test_rl_gate.py` and the driver payloads in `test_training_payload.py`;
here `evaluate_curve` and the performance-manifest validators are stubbed so each host decision can be
driven directly. `validate_rl_performance_manifest` is then driven on its own against the published
workload, over the real per-step requirements `test_rl_performance_contract.py` covers in isolation.

Every verdict the verifier reports on a compiled contract - the refusals it raises before a cluster
is held, which `docs/training.md` is owed no troubleshooting row for - is driven from here by a case
that names the sentence it reads, and the reading at the end of this file holds that set against the
`raise` statements of the module so a reworded, merged, or newly added one cannot pass unnoticed.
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
from tests.guide_tables import (
    Rejection, coverage, functions, named_cases, parsed, rejections, rejections_in,
    string_literals,
)
from verify.training import train_verifier
from verify.training.rl_gate import NON_SCOREABLE_STATUSES, GateStatus
from verify.training.train_verifier import (
    CONTRACT, CONTRACT_KEYS, EXPERIMENT_KEYS, OBJECT_SECTIONS, PROFILE_NAMES, READINESS_KEYS,
    _build_rewards, _load_train_config, _select_protocol, build_profile_payload,
    validate_rl_performance_manifest,
)

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/train-mimo-7b-sft-fp8"
RL_TASK = ROOT / "tasks/train-qwen3-4b-longctxgrpo"
BASELINE_STEPS_PER_HOUR = 1000.0
MEASURED_SEC = 180.0
WRONG_SHA = "0" * 64

VERIFIER = "verify/training/train_verifier.py"
# The exception a `raise` builds is how `test_training_guide.py` tells a failure of a run, which the
# troubleshooting table of `docs/training.md` owes a row, from a verdict on the compiled contract,
# which no operator can act on because step 3 reports it before anything is launched. The verdicts
# are owed a case here instead, which is what the completeness reading below measures.
A_CONTRACT_VERDICT = ("ValueError", "TypeError")
# The one block parsed against a `network_preflight` section no published contract declares, so its
# refusals are reached from a hand-built block in another file rather than from a mutated contract.
PREFLIGHT = "parse_network_preflight"
PREFLIGHT_TESTS = "tests/test_network_preflight.py"
POSITIVE_INT = "_positive_int"


def scoring_config(task=TASK):
    return load_yaml(task / "task.yaml")["verifier"]["scoring"]


def write_tests_dir(tmp_path, scoring, task=TASK):
    """Materialize the compiled artifacts `_load_train_config` reads from a task's tests directory."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "verifier-config.json").write_text(json.dumps(scoring))
    policy = scoring.get("fp8_coverage")
    # A contract mistyping that block names no asset to stage, and is refused before one is read.
    if isinstance(policy, dict):
        name = policy["modules_asset"]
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


# The stems the refusals of a published measurement lead with. A summary a trusted driver wrote is
# read back on the host once the branch that timed it has finished, so an unusable figure is a
# verdict on what was delivered rather than a failure of the run that delivered it.
UNUSABLE_BASELINE = "baseline_steps_per_hour must be a finite positive number"
UNUSABLE_TIMING = "Invalid train summary timed_steps_sec"
UNUSABLE_COUNT = "train summary timed_step_count must be a positive integer"
UNUSABLE_RATE = (
    "Measured steps/hour, speedup, and equivalent baseline seconds must be finite and positive"
)
# What every count a branch is sized by and every timeout it is given is held to. This refusal has
# no stem of its own: it leads with the contract path an author has to fix, which is what the case
# below drives it by, one declared path at a time.
A_POSITIVE_COUNT = " must be a positive integer"
# What a contract the loader cannot read a section out of is refused by. Neither of these has a
# stem of its own either: both lead with the path of the section an author has to fix, which is
# what the cases below drive them by, one declared section at a time.
AN_OMITTED_FIELD = " is missing the fields this verifier loads: "
A_MIS_SHAPED_SECTION = " must be a JSON object, got "
# How a contract that omits a block the loader reads used to end a trial, which is also what the
# reading in the other direction below holds every requirement in front of.
A_BARE_READ = (KeyError, AttributeError, IndexError)
# How a contract that declares a block as something other than an object used to end one. The named
# refusal raises a `TypeError` too, so a mistyped block is told apart by what its message is about
# rather than by its class: these are the phrases the interpreter writes, none of which can name a
# section of a contract.
ABOUT_PYTHON = ("list indices must be", "object has no attribute", "object is not subscriptable")
# Each section the loader descends into, by the path an author reads it off, against what it owes:
# the fields of the document itself, of the readiness probe, the two profiles the branches are run
# from, and the fields each of those profiles declares.
REQUIRED_FIELD_SETS = (
    ((), "CONTRACT_KEYS"),
    (("readiness",), "READINESS_KEYS"),
    (("experiments", "gate"), "EXPERIMENT_KEYS"),
)
REQUIRED_SECTIONS = (
    ((), CONTRACT_KEYS),
    (("readiness",), READINESS_KEYS),
    (("experiments",), PROFILE_NAMES),
    *((("experiments", name), EXPERIMENT_KEYS) for name in PROFILE_NAMES),
)


def test_scoring_refuses_unusable_measurements():
    summary = {"timed_steps_sec": MEASURED_SEC, "timed_step_count": 106}
    passed = {"status": str(GateStatus.PASS), "passed": True}
    for baseline in (0, -1.0, float("inf"), float("nan"), True, "1000", None):
        with pytest.raises(ValueError, match=UNUSABLE_BASELINE):
            _build_rewards(summary, passed, baseline)
    for count in (0, -1, 106.0, True, None):
        with pytest.raises(ValueError, match=UNUSABLE_COUNT):
            _build_rewards({**summary, "timed_step_count": count}, passed, BASELINE_STEPS_PER_HOUR)
    # A denormal measurement divides into a rate no hardware produced.
    with pytest.raises(ValueError, match=UNUSABLE_RATE):
        _build_rewards(
            {"timed_steps_sec": 5e-324, "timed_step_count": 1}, passed, BASELINE_STEPS_PER_HOUR
        )
    # A gate result that names no status is read through its own flag.
    assert _build_rewards(summary, {"passed": True}, BASELINE_STEPS_PER_HOUR)["gate_status"] == "PASS"
    assert _build_rewards(summary, {}, BASELINE_STEPS_PER_HOUR)["gate_status"] == "FAIL"


# One defect per row: the field or cross-check it breaks, the mutation that plants it in a published
# contract, and the sentence the refusal has to lead with. The name is the case id, so a row that
# stops reaching its refusal is reported by the defect it stands for rather than by its position,
# which is what lets the completeness reading below point at a named case for every verdict.
CONTRACT_DEFECTS = (
    ("training-kind", lambda s: s.update(training_kind="dpo"), "training_kind must be one of"),
    ("ray-isolation", lambda s: s.update(ray_isolation="yes"), "ray_isolation must be a bool"),
    ("parallel-experiments", lambda s: s.update(parallel_experiments=1),
     "parallel_experiments must be a bool"),
    ("readiness-statuses-empty", lambda s: s["readiness"].update(accept_statuses=[]),
     "accept_statuses"),
    ("readiness-statuses-out-of-range", lambda s: s["readiness"].update(accept_statuses=[99]),
     "accept_statuses"),
    ("readiness-statuses-bool", lambda s: s["readiness"].update(accept_statuses=[True]),
     "accept_statuses"),
    ("gate-overrides", lambda s: s["experiments"]["gate"].update(overrides=[]),
     "overrides must be a JSON object"),
    ("engine-repo", lambda s: s.update(engine_repo="skyrl-workspace/SkyRL"),
     "engine_repo must be an absolute path"),
    ("python", lambda s: s.update(python="python"), "python must be an absolute path"),
    ("layer-artifact", lambda s: s.update(layer_artifact="layers/submit_oci.tar.gz"),
     "bare filename"),
    ("gate-driver", lambda s: s["experiments"]["gate"].update(driver="sft_perf_driver.py"),
     "driver must be"),
    ("performance-driver",
     lambda s: s["experiments"]["performance"].update(driver="train_curve_driver.py"),
     "driver must be"),
    ("evaluation-baseline-adapter", lambda s: s.update(runtime_adapter="observer.py"),
     "Evaluation baseline requires OCI without runtime adapter"),
    (
        "branch-fingerprints",
        lambda s: s["experiments"]["gate"]["overrides"]["launch_env"].update(
            HARBOR_MODEL_PATH="/mnt/assets/another-checkpoint"
        ),
        "Gate and Performance critical configuration fingerprints must match",
    ),
    (
        "backend-config-replaced",
        lambda s: s["experiments"]["gate"]["overrides"].setdefault("launch_env", {}).update(
            HARBOR_BACKEND_CONFIG_JSON="{}"
        ),
        "must not replace candidate HARBOR_BACKEND_CONFIG_JSON",
    ),
    (
        "fp8-multi-node",
        lambda s: [profile.update(nodes=2) for profile in s["experiments"].values()],
        "FP8 coverage currently requires a single training node",
    ),
    (
        "fp8-observer-config",
        lambda s: s["launch_env"].update(HARBOR_FP8_AUDIT_CONFIG="/tmp/observer.json"),
        "FP8 launch must declare the trusted observer config path",
    ),
)

# Every sentence a case of this file drives a verdict by, read back against the module below.
DRIVEN_HERE = tuple(match for _, _, match in CONTRACT_DEFECTS) + (
    A_POSITIVE_COUNT, AN_OMITTED_FIELD, A_MIS_SHAPED_SECTION, UNUSABLE_BASELINE, UNUSABLE_TIMING,
    UNUSABLE_COUNT, UNUSABLE_RATE,
)


@pytest.mark.parametrize(
    "mutate,match",
    [(mutate, match) for _, mutate, match in CONTRACT_DEFECTS],
    ids=[name for name, _, _ in CONTRACT_DEFECTS],
)
def test_contract_defects_are_refused_before_any_branch_starts(tmp_path, mutate, match):
    """A contract defect is reported while it is still only a defect of the compiled contract.

    Each mutation starts from a published contract and breaks one thing about it, so what the case
    holds is that the loader still reaches that defect: a branch admitted with any of these in place
    would hold a cluster for a run whose verdict could not be compared with anything.
    """
    scoring = scoring_config()
    mutate(scoring)
    with pytest.raises((ValueError, TypeError), match=match):
        _load_train_config(write_tests_dir(tmp_path, scoring))


def positive_count_labels(branches):
    """Return the contract path every count held to a positive integer is refused under.

    The label is read off the call that builds it rather than listed here, so a count added beside
    these has to be driven too. A label the loop over the branches builds from the name it is
    visiting is expanded over the branches the contract declares, which is how each path reaches the
    case below in the spelling an author reads it in.
    """
    found = []
    for node in ast.walk(parsed(VERIFIER)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == POSITIVE_INT):
            continue
        label = node.args[1]
        if isinstance(label, ast.Constant):
            found.append(label.value)
            continue
        suffixes = string_literals(label)
        assert len(suffixes) == 1 and suffixes[0].startswith("."), (
            f"{VERIFIER}:{label.lineno} builds a {POSITIVE_INT} label this reading cannot resolve "
            f"to a contract path: {ast.unparse(label)}"
        )
        found.extend(f"{branch}{suffixes[0]}" for branch in branches)
    return tuple(dict.fromkeys(found))


def field_at(scoring, path):
    """Return the block and key one refused contract path names, as an author reads it off."""
    head, _, tail = path.partition(".")
    if not tail:
        return scoring, head
    block = scoring["experiments"].get(head, scoring.get(head))
    assert isinstance(block, dict), f"{path} names no block of the compiled contract"
    return block, tail


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, "8", None])
def test_every_count_a_branch_is_sized_by_names_the_contract_path_to_fix(tmp_path, bad):
    """Each count and timeout is refused by the path it sits at, not by the kind it failed.

    These are the figures a branch is sized and timed by, and they are read out of blocks whose
    names repeat: both branches declare the same counts, and a timeout is declared per branch as
    well as once for the readiness probe. A refusal naming only the kind would leave an author
    re-reading all of them, so the message leads with the path - and a float, a bool, or a decimal
    string is refused there rather than coerced into a size no contract asked for.
    """
    labels = positive_count_labels(tuple(scoring_config()["experiments"]))
    assert labels, f"{VERIFIER} hands {POSITIVE_INT} no label this reading could find"
    for path in labels:
        scoring = scoring_config()
        block, key = field_at(scoring, path)
        assert key in block, f"{path} names no field of the compiled contract"
        block[key] = bad
        with pytest.raises(ValueError, match=f"^{re.escape(path)}{A_POSITIVE_COUNT}$"):
            _load_train_config(write_tests_dir(tmp_path, scoring))


def section_path(parts: tuple[str, ...]) -> str:
    """Return the path an author reads one section of the compiled contract off."""
    return ".".join((CONTRACT, *parts))


def without(scoring, parts: tuple[str, ...], field: str):
    """Return a contract with one field dropped, as one that never declared it reads."""
    block = scoring
    for part in parts:
        block = block[part]
    block.pop(field)
    return scoring


@pytest.mark.parametrize(
    "parts,field",
    [(parts, field) for parts, fields in REQUIRED_SECTIONS for field in fields],
    ids=[f"{'.'.join(parts) or 'contract'}:{field}"
         for parts, fields in REQUIRED_SECTIONS for field in fields],
)
def test_a_contract_that_never_declares_a_field_is_refused_by_the_section_that_owes_it(
    tmp_path, parts, field
):
    """A block the loader reads and the contract never declares is named by section, not by key.

    Read as a bare key error instead - which is how every one of these arrived before the sections
    were read for shape - an author holds a trial that ended inside the verifier quoting one key
    name, and these names repeat across the document: `driver_timeout_sec` is declared beside the
    readiness probe and again in each branch profile, and a contract that drops the `gate` profile
    spells its key exactly like one that drops the top-level `gate` block.
    """
    scoring = without(scoring_config(), parts, field)
    expected = f"{section_path(parts)}{AN_OMITTED_FIELD}['{field}']"
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        _load_train_config(write_tests_dir(tmp_path, scoring))


def test_every_field_one_section_owes_is_named_at_once(tmp_path):
    """One refusal per section, listing all of it, because nothing is held between these reads.

    An author meeting this has the compiled contract in front of them and no run to inspect, so a
    contract owing a section two fields is worth one reading of that section rather than two loads.
    """
    scoring = without(without(scoring_config(), (), "python"), (), "workload")
    expected = f"{CONTRACT}{AN_OMITTED_FIELD}['python', 'workload']"
    with pytest.raises(ValueError, match=f"^{re.escape(expected)}$"):
        _load_train_config(write_tests_dir(tmp_path, scoring))


def mis_shaped(scoring, parts: tuple[str, ...]):
    """Return a contract declaring one of its sections as a list, as a mistyped block reads."""
    block = scoring
    for part in parts[:-1]:
        block = block[part]
    block[parts[-1]] = []
    return scoring


@pytest.mark.parametrize(
    "parts",
    [("readiness",), ("experiments",), ("experiments", "gate"),
     *((section,) for section in OBJECT_SECTIONS)],
    ids=["readiness", "experiments", "gate-profile", *OBJECT_SECTIONS],
)
def test_a_section_that_is_not_an_object_is_refused_by_the_section_it_names(tmp_path, parts):
    """A section declared as something other than a block is refused before it is indexed.

    Indexing one reaches an author as a message about Python list indices, or as a missing `get`
    on a list, which names no part of the contract at all - and the baseline check this loader
    calls descends into the performance profile, so the shape of a section has to be settled
    before anything reads a value out of it. The sections carrying no field set of their own are
    expanded off the module, so one added beside them is driven here without being listed twice.
    """
    scoring = mis_shaped(scoring_config(), parts)
    expected = f"{section_path(parts)}{A_MIS_SHAPED_SECTION}list"
    with pytest.raises(TypeError, match=f"^{re.escape(expected)}$"):
        _load_train_config(write_tests_dir(tmp_path, scoring))


@pytest.mark.parametrize("task", [TASK, RL_TASK], ids=["sft", "rl"])
def test_no_block_of_a_published_contract_is_mistyped_into_a_message_about_python(tmp_path, task):
    """Read over the whole document: no block either published contract declares may be mistyped
    into a refusal that talks about Python types.

    The case above holds the sections read for shape today; this holds the blocks themselves, which
    is what a contract gaining one has to pass. A block read key by key somewhere the loader cannot
    name - the curve protocol and the baseline check both read several - is invisible to that case,
    and a contract declaring it as a list ends a trial quoting a Python type instead of the section
    an author has to fix. A block no reader descends into either loads cleanly or is refused under
    a sentence of its own; either answers this.
    """
    published = scoring_config(task)
    mistyped = {}
    for name, block in sorted(published.items()):
        if not isinstance(block, dict):
            continue
        try:
            scoring = mis_shaped(scoring_config(task), (name,))
            _load_train_config(write_tests_dir(tmp_path, scoring, task))
        except A_BARE_READ as exc:
            mistyped[f"{CONTRACT}.{name}"] = f"{type(exc).__name__}: {exc}"
        except (ValueError, TypeError) as exc:
            if any(phrase in str(exc) for phrase in ABOUT_PYTHON):
                mistyped[f"{CONTRACT}.{name}"] = f"{type(exc).__name__}: {exc}"
    assert mistyped == {}, (
        f"{VERIFIER} ends a trial quoting a Python type for a contract that mistypes: {mistyped}; "
        f"read the block for shape, so the refusal names the section an author has to fix"
    )


def test_every_section_read_for_shape_alone_stands_in_front_of_a_read_that_needs_it(
    tmp_path, monkeypatch
):
    """Read in the other direction: none of those sections is read for a shape nothing relies on.

    A section whose readers have all moved on would be the one requirement of this loader that no
    other case could report stale - it owns no field set to be held against a read, and the shape
    refusal fires before the read that would have proved it. So each is lifted in turn and the
    mistyped contract is loaded anyway: on one published contract at least, it has to end in the
    Python-level message the shape read stands in front of. One is enough because a section can be
    read for a value on the route of one training kind and nowhere else - an RL contract is matched
    to its curve protocol by the version pinned in the gate policy, a read an SFT contract reaches
    no counterpart of.
    """
    assert OBJECT_SECTIONS, f"{VERIFIER} reads no section for shape alone, so this reading is empty"
    redundant = {}
    for section in OBJECT_SECTIONS:
        monkeypatch.setattr(
            train_verifier, "OBJECT_SECTIONS",
            tuple(name for name in OBJECT_SECTIONS if name != section),
        )
        refusals = {}
        for task in (TASK, RL_TASK):
            scoring = mis_shaped(scoring_config(task), (section,))
            try:
                _load_train_config(write_tests_dir(tmp_path, scoring, task))
            except (ValueError, TypeError, *A_BARE_READ) as refusal:
                refusals[task.name] = refusal
            else:
                refusals[task.name] = None
        if not any(
            isinstance(refusal, A_BARE_READ)
            or (refusal is not None and any(phrase in str(refusal) for phrase in ABOUT_PYTHON))
            for refusal in refusals.values()
        ):
            redundant[f"{CONTRACT}.{section}"] = {
                name: "loaded clean" if refusal is None else repr(refusal)
                for name, refusal in refusals.items()
            }
    assert redundant == {}, (
        f"{VERIFIER} reads a section for shape that every later read of it now names itself: "
        f"{redundant}; drop it from OBJECT_SECTIONS"
    )


@pytest.mark.parametrize("task", [TASK, RL_TASK], ids=["sft", "rl"])
def test_no_omission_from_a_published_contract_reaches_an_author_as_a_bare_read(tmp_path, task):
    """Read over the whole document: no field either published contract declares may be dropped
    into a bare read of it.

    The cases above hold the sections the loader requires today; this holds the sections themselves,
    which is what a contract gaining a block has to pass. A field the loader reads but no required
    set names is invisible to those cases - it is still declared by both published contracts, so
    every one of them loads - and reaches an author only as the key error it ends a trial with.
    Dropping an optional field loads cleanly or is refused under its own name; either answers this.
    """
    published = scoring_config(task)
    sections = {(): published, ("readiness",): published["readiness"],
                ("experiments",): published["experiments"],
                **{("experiments", name): profile
                   for name, profile in published["experiments"].items()}}
    bare = {}
    for parts, block in sections.items():
        for field in sorted(block):
            try:
                scoring = without(scoring_config(task), parts, field)
                _load_train_config(write_tests_dir(tmp_path, scoring, task))
            except (ValueError, TypeError):
                continue
            except A_BARE_READ as exc:
                bare[f"{section_path(parts)}.{field}"] = f"{type(exc).__name__}: {exc}"
    assert bare == {}, (
        f"{VERIFIER} ends a trial with a bare read for a contract that omits: {bare}; require the "
        f"field of the section that owes it, so the refusal names the block an author has to fix"
    )


@pytest.mark.parametrize(
    "parts,required", REQUIRED_FIELD_SETS,
    ids=[".".join(parts) or "contract" for parts, _ in REQUIRED_FIELD_SETS],
)
def test_every_field_a_section_is_required_to_declare_is_one_a_read_really_needs(
    tmp_path, monkeypatch, parts, required
):
    """Read in the other direction: each required field stands in front of a read that needs it.

    A field a set has outlived would be asked of every future contract for nothing, and no reading
    of the module could report it - the refusal fires before the read that would have proved it. So
    each requirement is lifted in turn and the contract that omits that field is loaded anyway: it
    has to end in the bare read the requirement stands in front of, or in a refusal from a module
    that is not this one. The second answer covers the two gate blocks, which the curve protocol
    names itself for the sake of the pod-side driver holding a per-branch copy of the contract with
    no loader in front of it. Requiring them here is still what names every block a document omits
    at once, where that protocol is reached one block at a time. The profile names are left out
    because the loop over the branches drives them itself, pairing each with the driver its route
    runs under `strict=True`.
    """
    declared = tuple(getattr(train_verifier, required))
    for field in declared:
        monkeypatch.setattr(
            train_verifier, required, tuple(name for name in declared if name != field)
        )
        scoring = without(scoring_config(), parts, field)
        with pytest.raises((*A_BARE_READ, ValueError, TypeError)) as refusal:
            _load_train_config(write_tests_dir(tmp_path, scoring))
        assert (isinstance(refusal.value, A_BARE_READ)
                or Path(str(refusal.traceback[-1].path)).name != Path(VERIFIER).name), (
            f"{section_path(parts)}.{field} is refused by {VERIFIER} itself under "
            f"{refusal.value!r} once the requirement is lifted, so requiring it stands in front "
            f"of nothing"
        )


@pytest.mark.parametrize("measured", ["180", None, 0, -1.0, float("nan"), float("inf"), True])
def test_a_summary_whose_timing_is_unusable_is_refused_by_the_value_it_published(measured):
    """The seconds a trusted driver published are quoted back by the refusal that rejects them.

    Every rate the host scores is divided out of this one value, so a summary carrying a string, a
    non-finite number, or no reading at all - which is the `None` this case covers - has to be
    refused rather than scored. The operator reading the message has to see which value arrived,
    because the fix is the summary that was written rather than anything the run did.
    """
    with pytest.raises(ValueError, match=f"{UNUSABLE_TIMING}: {re.escape(repr(measured))}$"):
        _build_rewards(
            {"timed_steps_sec": measured, "timed_step_count": 106},
            {"status": str(GateStatus.PASS), "passed": True},
            BASELINE_STEPS_PER_HOUR,
        )


def contract_verdicts() -> list[Rejection]:
    """Return the verdicts on a compiled contract this file is the only driver of.

    The refusals of the optional preflight block are read off that function and dropped by value;
    the guard below holds that each of them is named where it is driven, and that no other `raise`
    of the verifier spells one of them the same way and is dropped along with it.
    """
    preflight = rejections_in(functions(VERIFIER)[PREFLIGHT])
    return [rejection for rejection in rejections(VERIFIER)
            if rejection.exception in A_CONTRACT_VERDICT and rejection not in preflight]


def test_every_verdict_on_the_contract_is_driven_by_a_case_that_names_it():
    """No verdict the verifier reports on a contract may go undriven, and no case may go stale.

    Line coverage cannot hold this: a blanket assertion that something was refused runs every one of
    these lines while leaving the sentences free to be reworded, merged, or swapped for a different
    refusal entirely. Reading the sentences back against the `raise` statements is what closes that,
    in four directions - a verdict no case names, a case that no longer reaches a verdict, a case so
    short it covers two differently worded refusals at once, and a case holding a piece that other
    verdicts of the module build too, which names its own only because longer cases took theirs.
    """
    found = coverage(DRIVEN_HERE, contract_verdicts())
    assert not found.unnamed, (
        f"{VERIFIER} builds verdicts no case of this file names: "
        + "; ".join(" ".join(rejection.texts) for rejection in found.unnamed)
    )
    assert not found.shadowed(), (
        f"cases of this file that no longer reach a verdict of {VERIFIER}: {found.shadowed()}"
    )
    assert not found.conflated(), (
        f"cases of this file covering more than one spelling: {found.conflated()}"
    )
    assert not found.ambiguous(), (
        f"cases of this file named by a piece other verdicts of {VERIFIER} build too: "
        f"{found.ambiguous()}"
    )


def test_the_block_exempted_from_that_reading_is_named_where_it_is_driven():
    """The preflight refusals are left out of the reading above only because another file names them.

    No published contract declares a `network_preflight` section, so the cases that reach these
    refusals build one by hand instead of mutating a compiled contract. Dropping them here without
    reading that file would let the exemption outlive the cases it was granted for, and dropping
    them by value would quietly take a refusal spelled the same way elsewhere with them.
    """
    preflight = rejections_in(functions(VERIFIER)[PREFLIGHT])
    assert preflight, f"{VERIFIER} no longer builds {PREFLIGHT} as a function of its own"
    built = rejections(VERIFIER)
    for rejection in preflight:
        assert built.count(rejection) == 1, (
            f"{VERIFIER} spells {rejection.texts} outside {PREFLIGHT} too, so exempting the "
            f"preflight by value drops a verdict no case would be left driving"
        )
    quoted = [sentence for case in named_cases(PREFLIGHT_TESTS) for sentence in case.texts]
    assert quoted, f"{PREFLIGHT_TESTS} holds no refusal to a sentence this reading could find"
    found = coverage(quoted, preflight)
    assert not found.unnamed, (
        f"{PREFLIGHT_TESTS} matches on no sentence of: "
        + "; ".join(" ".join(rejection.texts) for rejection in found.unnamed)
    )
