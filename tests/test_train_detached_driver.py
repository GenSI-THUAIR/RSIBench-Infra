"""Host-side regressions for the detached training drivers, driven on both shipping routes.

`verify/training/train_verifier.py` never measures a curve itself: it uploads the trusted driver
sources beside a booting Train job, runs one driver detached, and reads back the one artifact that
job produced. Everything between those steps is a verdict an operator has to act on, so these
checks hold the parts `test_train_verifier_host.py` stubs out:

* `_prepare_profile_driver` uploads the script set its training kind declares, and names a staging
  directory it could not create - including when the remote shell failed without printing anything;
* `_run_profile_driver` publishes the detached command, reads back the artifact the profile owns,
  and turns a nonzero exit code into a message that names the profile, the code, and the log tail.
  The code has to survive its own diagnostics: a log tail that cannot be fetched, or a whole log
  that cannot be archived off the pod before teardown deletes it, may annotate the verdict but
  never replace it;
* `_preflight_curve_assets` takes the frozen Gate assets apart on both published routes - the SFT
  route (`train-curve/1`) downloads the three declared assets, and the PPO route (`rl-curve/5`)
  runs a remote preflight whose nonzero exit must also name itself.

The curve protocols are substituted with a recorder here so each host decision is observed on its
own; `test_train_curve_driver.py` and `test_rl_curve_driver.py` drive the real ones. The pod is
`tests/verifier_pod.py`, so an artifact a driver never published is absent the way the real
transport reports it.

Example: python -m pytest tests/test_train_detached_driver.py -q
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import tarfile
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.environments.base import ExecResult

from tests.verifier_pod import VerifierPod, raising
from verify.delivery.patch_eval import CONFIG_NAME
from verify.training import train_verifier
from verify.training.train_verifier import (
    RL_DRIVER_SCRIPTS,
    SFT_DRIVER_SCRIPTS,
    _load_train_config,
)

ROOT = Path(__file__).resolve().parents[1]
SFT_TASK = ROOT / "tasks/train-mimo-7b-sft-fp8"
RL_TASK = ROOT / "tasks/train-qwen3-4b-longctxgrpo"
PATCH_SHA = "b" * 64
ENDPOINT = "http://train-pod-0.cluster:8265"


class ProtocolRecorder:
    """Stands in for a curve protocol module, recording what the host handed it and in what order."""

    PROTOCOL = "recorded-curve/1"

    def __init__(self) -> None:
        self.validated: list[Mapping[str, object]] = []
        self.loaded: list[tuple[str, object, object]] = []

    def validate_config(self, config, *, admitted=True):
        self.validated.append(config)
        return ("identity", "schedule")

    def load_curve_assets(self, config, paths=None):
        self.loaded.append(("assets", config, paths))
        return ("frozen-asset", "reference-asset")

    def load_preflight(self, config, payload, *, contract=None):
        self.loaded.append(("preflight", config, payload))
        return ("frozen-asset", "reference-asset")


def load_config(task: Path):
    """Load a shipping training contract from the artifacts conftest compiled."""
    return _load_train_config(task / "tests")


def verifier(tmp_path: Path, environment: VerifierPod) -> SimpleNamespace:
    """Build the three attributes the detached-driver methods read off the verifier."""
    return SimpleNamespace(
        environment=environment,
        trial_paths=SimpleNamespace(verifier_dir=tmp_path / "verifier"),
        logger=logging.getLogger(__name__),
    )


def profile_config(tmp_path: Path, config) -> Path:
    """Write the per-profile config the host uploads beside the trusted driver sources."""
    path = tmp_path / "verifier" / "gate-verifier-config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(config.raw)))
    return path


def prepare(host, profile, path, training_kind):
    return asyncio.run(
        train_verifier.TrainVerifier._prepare_profile_driver(host, profile, path, training_kind)
    )


def run_driver(host, config, profile_name="gate", *, path=None):
    profile = config.experiments[profile_name]
    return asyncio.run(
        train_verifier.TrainVerifier._run_profile_driver(
            host,
            profile,
            ENDPOINT,
            path if path is not None else Path("/unused/verifier-config.json"),
            PATCH_SHA,
            config.python,
            training_kind=config.training_kind,
        )
    )


def preflight(host, config):
    return asyncio.run(train_verifier.TrainVerifier._preflight_curve_assets(host, config))


def detached(monkeypatch, rc: int) -> list[dict[str, object]]:
    """Replace the detached supervisor with a recorder returning *rc*; its wrapper is covered in
    `test_patch_eval.py`, so here only the request the host made and the code it read back matter."""
    requests: list[dict[str, object]] = []

    async def run_detached(environment, **kwargs):
        requests.append({"environment": environment, **kwargs})
        return rc

    monkeypatch.setattr(train_verifier, "run_detached", run_detached)
    return requests


# --- Trusted source preparation -------------------------------------------------------------


@pytest.mark.parametrize(
    "task, training_kind, scripts",
    [(SFT_TASK, "sft", SFT_DRIVER_SCRIPTS), (RL_TASK, "rl", RL_DRIVER_SCRIPTS)],
)
def test_the_script_set_a_training_kind_declares_is_what_reaches_the_pod(
    tmp_path, task, training_kind, scripts
):
    config = load_config(task)
    environment = VerifierPod()
    host = verifier(tmp_path, environment)
    path = profile_config(tmp_path, config)

    prepare(host, config.experiments["gate"], path, training_kind)

    remote = "/logs/verifier/gate"
    assert f"mkdir -p {remote}" in environment.commands("mkdir")[0].command
    bundle = tmp_path / "bundle.tar.gz"
    bundle.write_bytes(environment.uploads[f"{remote}/record-sources.tar.gz"])
    with tarfile.open(bundle) as archive:
        packed = set(archive.getnames())
    assert packed == {*scripts, "record-sources.sha256"}
    assert json.loads(environment.uploads[f"{remote}/{CONFIG_NAME}"].decode()) == dict(config.raw)


@pytest.mark.parametrize(
    "result, expected",
    [
        (ExecResult(return_code=1, stdout="", stderr="mkdir: read-only file system"), "read-only"),
        (ExecResult(return_code=32, stdout=None, stderr=None), "rc=32, no output"),
    ],
)
def test_a_staging_directory_that_could_not_be_created_is_named(tmp_path, result, expected):
    """A silent shell must still produce a verdict an operator can route, not `RuntimeError: None`."""
    config = load_config(SFT_TASK)
    environment = VerifierPod()
    environment.respond("mkdir -p", result)
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError) as error:
        prepare(host, config.experiments["gate"], profile_config(tmp_path, config), "sft")

    assert "Failed to create /logs/verifier/gate" in str(error.value)
    assert expected in str(error.value)
    assert environment.uploads == {}


# --- Driver execution and its exit code -----------------------------------------------------


@pytest.mark.parametrize(
    "profile_name, artifact",
    [("gate", "gate-signals.json"), ("performance", "performance-summary.json")],
)
def test_a_finished_driver_publishes_the_artifact_its_profile_owns(
    tmp_path, monkeypatch, profile_name, artifact
):
    config = load_config(SFT_TASK)
    requests = detached(monkeypatch, 0)
    environment = VerifierPod()
    remote = f"/logs/verifier/{profile_name}"
    environment.publish(f"{remote}/{artifact}", {"schema": artifact, "timed_step_count": 3})
    host = verifier(tmp_path, environment)

    result = run_driver(host, config, profile_name)

    assert result == {"schema": artifact, "timed_step_count": 3}
    assert json.loads((tmp_path / "verifier" / profile_name / artifact).read_text()) == dict(result)
    assert environment.downloads == [f"{remote}/{artifact}"]
    request = requests[0]
    assert request["tag"] == f"sft-{profile_name}-driver"
    assert request["logs_dir"] == remote
    assert request["timeout_sec"] == config.experiments[profile_name].driver_timeout_sec
    assert request["dependencies"] == ()
    command = request["command"]
    for fragment in (
        f"{remote}/{config.experiments[profile_name].driver}",
        ENDPOINT,
        f"{remote}/{CONFIG_NAME}",
        f"--patch-sha256 {PATCH_SHA}",
        config.python,
        "NO_PROXY='*'",
    ):
        assert fragment in command


def test_the_train_job_is_watched_as_a_dependency_while_the_driver_runs(tmp_path, monkeypatch):
    """A driver polling a dead Train job must end on that job, not on its own deadline."""
    config = load_config(SFT_TASK)
    requests = detached(monkeypatch, 0)
    environment = VerifierPod()
    environment.publish("/logs/verifier/gate/gate-signals.json", {})
    train_environment = object()

    asyncio.run(
        train_verifier.TrainVerifier._run_profile_driver(
            verifier(tmp_path, environment),
            config.experiments["gate"],
            ENDPOINT,
            Path("/unused/verifier-config.json"),
            PATCH_SHA,
            config.python,
            training_kind="sft",
            train_environment=train_environment,
        )
    )

    assert requests[0]["dependencies"] == (train_environment,)


def test_a_nonzero_driver_exit_names_the_profile_the_code_and_the_log(tmp_path, monkeypatch):
    config = load_config(SFT_TASK)
    detached(monkeypatch, 3)
    environment = VerifierPod()
    environment.respond(
        "tail -c", ExecResult(return_code=0, stdout="ValueError: curve identity mismatch\n")
    )
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError) as error:
        run_driver(host, config)

    assert str(error.value) == (
        "gate driver failed (rc=3): ValueError: curve identity mismatch"
    )
    assert environment.commands("tail -c")[0].command == (
        "tail -c 3000 /logs/verifier/gate/sft-gate-driver.log"
    )
    assert not (tmp_path / "verifier" / "gate" / "gate-signals.json").exists()


def test_a_nonzero_exit_survives_a_log_tail_that_cannot_be_fetched(tmp_path, monkeypatch):
    """Regression: the tail was awaited inside the message, so a failed fetch discarded the code
    and reported a transport error in its place - triage then blamed the verifier, not the run."""
    config = load_config(SFT_TASK)
    detached(monkeypatch, 3)
    environment = VerifierPod()
    environment.respond("tail -c", raising(TimeoutError("exec deadline")))
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError) as error:
        run_driver(host, config)

    assert "gate driver failed (rc=3)" in str(error.value)
    assert "<log tail unavailable: TimeoutError: exec deadline>" in str(error.value)


def test_a_failed_driver_leaves_its_whole_log_beside_the_branch_receipts(tmp_path, monkeypatch):
    """The quoted tail is bounded and teardown deletes the pod, so the rest is copied while it
    is still reachable - under the branch directory the profile's other receipts land in."""
    config = load_config(SFT_TASK)
    detached(monkeypatch, 3)
    whole = b"step 1\n" * 2000 + b"ValueError: curve identity mismatch\n"
    environment = VerifierPod()
    environment.publish("/logs/verifier/gate/sft-gate-driver.log", whole)
    environment.respond(
        "tail -c", ExecResult(return_code=0, stdout="ValueError: curve identity mismatch\n")
    )
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError, match=r"gate driver failed \(rc=3\)"):
        run_driver(host, config)

    assert (tmp_path / "verifier" / "gate" / "sft-gate-driver.log").read_bytes() == whole
    assert environment.downloads == ["/logs/verifier/gate/sft-gate-driver.log"]


def test_a_nonzero_exit_survives_a_log_that_cannot_be_archived(tmp_path, monkeypatch):
    """The archive is evidence, not a verdict: a pod that dropped the log keeps the exit code."""
    config = load_config(SFT_TASK)
    detached(monkeypatch, 4)
    environment = VerifierPod()
    environment.respond("tail -c", ExecResult(return_code=0, stdout="RuntimeError: dead rank\n"))
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError) as error:
        run_driver(host, config)

    assert str(error.value) == "gate driver failed (rc=4): RuntimeError: dead rank"
    assert not (tmp_path / "verifier" / "gate" / "sft-gate-driver.log").exists()


def test_a_driver_that_exited_without_logging_still_reports_its_code(tmp_path, monkeypatch):
    config = load_config(RL_TASK)
    detached(monkeypatch, 125)
    environment = VerifierPod()
    environment.respond("tail -c", ExecResult(return_code=1, stdout="", stderr=""))
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError, match=r"performance driver failed \(rc=125\): <no log output>"):
        run_driver(host, config, "performance")


def test_a_missing_driver_artifact_is_not_scored_as_an_empty_result(tmp_path, monkeypatch):
    """A clean exit that published nothing must fail the branch rather than return no signals."""
    config = load_config(SFT_TASK)
    detached(monkeypatch, 0)
    environment = VerifierPod()

    with pytest.raises(RuntimeError, match="No such file or directory"):
        run_driver(verifier(tmp_path, environment), config)

    assert environment.downloads == ["/logs/verifier/gate/gate-signals.json"]


# --- Gate asset preflight on both published routes ------------------------------------------


def test_the_sft_route_downloads_every_declared_gate_asset_before_loading_it(tmp_path, monkeypatch):
    config = load_config(SFT_TASK)
    recorder = ProtocolRecorder()
    environment = VerifierPod()
    assets = config.raw["gate_policy"]["assets"]
    for kind, asset in assets.items():
        environment.publish(asset["path"], {"kind": kind})
    host = verifier(tmp_path, environment)

    loaded = preflight(host, dataclasses.replace(config, curve_protocol=recorder))

    assert loaded == ("frozen-asset", "reference-asset")
    assert recorder.validated == [config.raw]
    kind, passed_config, paths = recorder.loaded[0]
    assert kind == "assets"
    assert passed_config is config.raw
    assert {name: path.name for name, path in paths.items()} == {
        name: f"{name}.json" for name in assets
    }
    assert environment.downloads == [asset["path"] for asset in assets.values()]
    for name in assets:
        assert json.loads(paths[name].read_text()) == {"kind": name}
        assert paths[name].parent == tmp_path / "verifier" / "curve-assets"


def test_the_ppo_route_runs_a_remote_preflight_over_the_trusted_sources(tmp_path, monkeypatch):
    config = load_config(RL_TASK)
    recorder = ProtocolRecorder()
    monkeypatch.setattr(train_verifier, "rl_ppo_curve_protocol", recorder)
    requests = detached(monkeypatch, 0)
    environment = VerifierPod()
    remote = "/logs/verifier/curve-preflight"
    environment.publish(f"{remote}/preflight.json", {"schema": "ppo-preflight/1"})
    host = verifier(tmp_path, environment)

    loaded = preflight(host, dataclasses.replace(config, curve_protocol=recorder))

    assert loaded == ("frozen-asset", "reference-asset")
    assert recorder.validated == [config.raw]
    assert recorder.loaded == [("preflight", config.raw, {"schema": "ppo-preflight/1"})]
    assert set(environment.uploads) == {
        f"{remote}/{name}"
        for name in (
            "rl_ppo_curve_preflight.py",
            "rl_ppo_curve_protocol.py",
            "rl_ppo_kl_curve_protocol.py",
            "rl_curve_protocol.py",
            "rl_objective.py",
            "rl_performance_contract.py",
            "config.json",
        )
    }
    assert json.loads(environment.uploads[f"{remote}/config.json"].decode()) == dict(config.raw)
    assert requests[0]["tag"] == "curve-preflight"
    assert requests[0]["logs_dir"] == remote
    assert requests[0]["timeout_sec"] == config.driver_timeout_sec
    assert f"{remote}/rl_ppo_curve_preflight.py" in requests[0]["command"]
    assert environment.downloads == [f"{remote}/preflight.json"]


def test_a_failed_remote_preflight_names_its_exit_code(tmp_path, monkeypatch):
    """Regression: this message carried only the log tail, so a preflight killed at its deadline
    (rc=125) read exactly like one whose assets disagreed."""
    config = load_config(RL_TASK)
    recorder = ProtocolRecorder()
    monkeypatch.setattr(train_verifier, "rl_ppo_curve_protocol", recorder)
    detached(monkeypatch, 125)
    environment = VerifierPod()
    environment.respond("tail -c", ExecResult(return_code=0, stdout="killed at deadline"))
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError) as error:
        preflight(host, dataclasses.replace(config, curve_protocol=recorder))

    assert str(error.value) == "PPO curve preflight failed (rc=125): killed at deadline"
    assert recorder.loaded == []


def test_a_failed_remote_preflight_survives_a_log_tail_that_cannot_be_fetched(tmp_path, monkeypatch):
    config = load_config(RL_TASK)
    recorder = ProtocolRecorder()
    monkeypatch.setattr(train_verifier, "rl_ppo_curve_protocol", recorder)
    detached(monkeypatch, 1)
    environment = VerifierPod()
    environment.respond("tail -c", raising(RuntimeError("pod already deleted")))
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError) as error:
        preflight(host, dataclasses.replace(config, curve_protocol=recorder))

    assert "PPO curve preflight failed (rc=1)" in str(error.value)
    assert "<log tail unavailable: RuntimeError: pod already deleted>" in str(error.value)


def test_a_failed_remote_preflight_leaves_its_whole_log_beside_the_curve_assets(
    tmp_path, monkeypatch
):
    """The preflight log lives on the same pod as a driver log and is lost the same way."""
    config = load_config(RL_TASK)
    recorder = ProtocolRecorder()
    monkeypatch.setattr(train_verifier, "rl_ppo_curve_protocol", recorder)
    detached(monkeypatch, 125)
    whole = b"loading reference curve\n" * 500 + b"killed at deadline\n"
    environment = VerifierPod()
    environment.publish("/logs/verifier/curve-preflight/curve-preflight.log", whole)
    environment.respond("tail -c", ExecResult(return_code=0, stdout="killed at deadline"))
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError, match=r"PPO curve preflight failed \(rc=125\)"):
        preflight(host, dataclasses.replace(config, curve_protocol=recorder))

    archived = tmp_path / "verifier" / "curve-assets" / "curve-preflight.log"
    assert archived.read_bytes() == whole
    assert environment.downloads == ["/logs/verifier/curve-preflight/curve-preflight.log"]


def test_a_preflight_directory_that_could_not_be_created_is_named(tmp_path, monkeypatch):
    """Regression: this raised whichever stream spoke, so a silent failure became
    `RuntimeError: None` and no uploaded source or exit code to explain it."""
    config = load_config(RL_TASK)
    recorder = ProtocolRecorder()
    monkeypatch.setattr(train_verifier, "rl_ppo_curve_protocol", recorder)
    environment = VerifierPod()
    environment.respond("mkdir -p", ExecResult(return_code=1, stdout=None, stderr=None))
    host = verifier(tmp_path, environment)

    with pytest.raises(RuntimeError) as error:
        preflight(host, dataclasses.replace(config, curve_protocol=recorder))

    assert str(error.value) == (
        "Failed to create /logs/verifier/curve-preflight: rc=1, no output"
    )
    assert environment.uploads == {}
