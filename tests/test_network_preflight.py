"""Checks for the distributed-network preflight and the training contract block that selects it.

The preflight is reached only through `verify/training/train_verifier.py`, so both halves are
covered here: the pure comparison and probe logic of `verify/grading/network_preflight.py`, and the
contract parsing that binds a candidate environment and a pod set to it. Every remote call is a
local double, so no platform, cluster, or interface of this host is touched.
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from schemas.build import load_yaml
from verify.grading.network_preflight import (
    NETWORK_VARIABLES, NetworkPreflightError, compare_network_env, probe_interfaces,
    run_network_preflight,
)
from verify.training.train_verifier import (
    ExperimentConfig, _load_train_config, parse_network_preflight, profile_pods,
)

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "tasks/train-mimo-7b-sft-fp8"


class FakeEnvironment:
    """Record every exec and answer from a declared set of present interfaces per pod."""

    def __init__(self, present, *, return_code=1, stderr=""):
        self.present = present
        self.return_code = return_code
        self.stderr = stderr
        self.calls = []

    async def exec(self, command, *, cwd, timeout_sec, pod_name):
        self.calls.append(SimpleNamespace(
            command=command, cwd=cwd, timeout_sec=timeout_sec, pod_name=pod_name
        ))
        interface = command.rsplit("/", 1)[-1].strip("'")
        if interface in self.present.get(pod_name, ()):
            return SimpleNamespace(return_code=0, stderr="")
        return SimpleNamespace(return_code=self.return_code, stderr=self.stderr)


def experiment(name="gate", *, nodes=1, overrides=None):
    return ExperimentConfig(
        name=name, driver=f"{name}_driver.py", nodes=nodes, gpus_per_node=8,
        readiness_timeout_sec=600, driver_timeout_sec=1200,
        environment_request_env="HARBOR_TRAIN_CREATE_REQUEST", overrides=overrides or {},
    )


def profiles(**overrides):
    """Return the two experiment profiles a training contract always declares."""
    return {name: experiment(name, **overrides) for name in ("gate", "performance")}


# --- Comparison of declared network settings ---------------------------------------------------


def test_absent_optional_variables_pass_and_are_reported():
    report = compare_network_env({})
    assert report["status"] == "PASS"
    assert report["schema"] == "network-preflight/1"
    assert report["missing_required"] == [] and report["mismatches"] == []
    assert sorted(report["optional_missing"]) == sorted(NETWORK_VARIABLES)


def test_missing_required_variable_fails_and_names_it():
    report = compare_network_env({"GLOO_SOCKET_IFNAME": "eth0"}, required=["NCCL_SOCKET_IFNAME"])
    assert report["status"] == "FAIL"
    assert report["missing_required"] == ["NCCL_SOCKET_IFNAME"]
    assert report["required"] == ["NCCL_SOCKET_IFNAME"]
    assert "NCCL_SOCKET_IFNAME" not in report["optional_missing"]


def test_empty_required_value_counts_as_missing():
    report = compare_network_env({"NCCL_SOCKET_IFNAME": ""}, required=["NCCL_SOCKET_IFNAME"])
    assert report["status"] == "FAIL" and report["missing_required"] == ["NCCL_SOCKET_IFNAME"]


def test_mismatch_against_baseline_fails_with_both_values():
    report = compare_network_env(
        {"NCCL_SOCKET_IFNAME": "eth1"}, {"NCCL_SOCKET_IFNAME": "eth0"}
    )
    assert report["status"] == "FAIL"
    assert report["mismatches"] == [
        {"variable": "NCCL_SOCKET_IFNAME", "candidate": "eth1", "baseline": "eth0"}
    ]
    assert report["variables"]["NCCL_SOCKET_IFNAME"] == {"candidate": "eth1", "baseline": "eth0"}


def test_variable_absent_from_the_candidate_is_not_a_mismatch():
    report = compare_network_env({}, {"NCCL_SOCKET_IFNAME": "eth0"})
    assert report["status"] == "PASS" and report["mismatches"] == []


def test_candidate_declared_interface_variable_joins_the_comparison():
    report = compare_network_env(
        {"UCX_SOCKET_IFNAME": "eth2"}, {"UCX_SOCKET_IFNAME": "eth3"}
    )
    assert report["status"] == "FAIL"
    assert [row["variable"] for row in report["mismatches"]] == ["UCX_SOCKET_IFNAME"]


# --- Interface probes --------------------------------------------------------------------------


def test_present_interface_is_probed_once_per_pod():
    environment = FakeEnvironment({"pod-0": ("eth0",), "pod-1": ("eth0",)})
    report = asyncio.run(probe_interfaces(environment, ["eth0"], ["pod-0", "pod-1"]))
    assert report["status"] == "PASS" and report["missing"] == []
    assert [call.pod_name for call in environment.calls] == ["pod-0", "pod-1"]
    assert environment.calls[0].command == "test -d /sys/class/net/eth0"
    assert environment.calls[0].timeout_sec == 30 and environment.calls[0].cwd == "/tmp"
    assert [row["present"] for row in report["checked"]] == [True, True]


def test_interface_absent_on_one_pod_fails_and_keeps_the_evidence():
    environment = FakeEnvironment({"pod-0": ("eth0",)}, return_code=2, stderr="x" * 600)
    report = asyncio.run(probe_interfaces(environment, ["eth0"], ["pod-0", "pod-1"]))
    assert report["status"] == "FAIL"
    assert [row["pod"] for row in report["missing"]] == ["pod-1"]
    assert report["missing"][0]["return_code"] == 2
    assert len(report["missing"][0]["stderr"]) == 500
    assert len(report["checked"]) == 2


def test_single_node_probe_addresses_the_implicit_pod():
    environment = FakeEnvironment({None: ("bond0",)})
    report = asyncio.run(probe_interfaces(environment, ["bond0"], [None]))
    assert report["status"] == "PASS"
    assert environment.calls[0].pod_name is None


@pytest.mark.parametrize("interface", ["eth0;reboot", "../../etc", "eth 0", "eth0$(id)", ""])
def test_unusable_interface_name_is_rejected_before_any_exec(interface):
    environment = FakeEnvironment({"pod-0": (interface,)})
    with pytest.raises(NetworkPreflightError, match="invalid interface name"):
        asyncio.run(probe_interfaces(environment, ["eth0", interface], ["pod-0"]))
    assert environment.calls == []


def test_declared_interface_without_a_pod_cannot_pass_vacuously():
    environment = FakeEnvironment({})
    with pytest.raises(NetworkPreflightError, match="no pod to probe"):
        asyncio.run(probe_interfaces(environment, ["eth0"], []))
    assert environment.calls == []


def test_no_interface_and_no_pod_is_an_empty_pass():
    report = asyncio.run(probe_interfaces(FakeEnvironment({}), [], []))
    assert report == {"checked": [], "missing": [], "status": "PASS"}


# --- End-to-end preflight ----------------------------------------------------------------------


def test_passing_preflight_writes_its_evidence(tmp_path):
    environment = FakeEnvironment({"pod-0": ("eth0", "eth1"), "pod-1": ("eth0", "eth1")})
    evidence = tmp_path / "receipts" / "gate-network-preflight.json"
    report = asyncio.run(run_network_preflight(
        environment,
        candidate_env={"NCCL_SOCKET_IFNAME": "eth0,eth1", "GLOO_SOCKET_IFNAME": "eth0"},
        baseline_env={"NCCL_SOCKET_IFNAME": "eth0,eth1"},
        required=["NCCL_SOCKET_IFNAME"],
        pods=["pod-0", "pod-1"],
        evidence_path=evidence,
    ))
    assert report["status"] == "PASS" and report["interfaces"]["status"] == "PASS"
    assert json.loads(evidence.read_text()) == report
    # Two interfaces, deduplicated across variables, probed on both pods.
    assert len(environment.calls) == 4
    assert sorted({call.command for call in environment.calls}) == [
        "test -d /sys/class/net/eth0", "test -d /sys/class/net/eth1"
    ]


def test_no_declared_interface_skips_the_probe(tmp_path):
    environment = FakeEnvironment({})
    report = asyncio.run(run_network_preflight(
        environment, candidate_env={"HCCL_IF_IP": "10.0.0.1"}, pods=["pod-0"],
        evidence_path=tmp_path / "receipt.json",
    ))
    assert report["status"] == "PASS"
    assert report["interfaces"] == {"checked": [], "missing": [], "status": "SKIPPED"}
    assert environment.calls == []


def test_required_variable_outside_the_known_set_is_probed_too():
    environment = FakeEnvironment({"pod-0": ("eth0",)})
    asyncio.run(run_network_preflight(
        environment, candidate_env={"UCX_SOCKET_IFNAME": "eth0"},
        required=["UCX_SOCKET_IFNAME"], pods=["pod-0"],
    ))
    assert [call.command for call in environment.calls] == ["test -d /sys/class/net/eth0"]


def test_configuration_failure_raises_before_reaching_the_cluster(tmp_path):
    environment = FakeEnvironment({})
    evidence = tmp_path / "receipt.json"
    with pytest.raises(NetworkPreflightError) as error:
        asyncio.run(run_network_preflight(
            environment, candidate_env={}, required=["NCCL_SOCKET_IFNAME"],
            pods=["pod-0"], evidence_path=evidence,
        ))
    assert json.loads(str(error.value))["missing_required"] == ["NCCL_SOCKET_IFNAME"]
    assert json.loads(evidence.read_text())["status"] == "FAIL"
    assert environment.calls == []


def test_absent_interface_fails_the_whole_report(tmp_path):
    environment = FakeEnvironment({"pod-0": ("eth0",)})
    evidence = tmp_path / "receipt.json"
    with pytest.raises(NetworkPreflightError) as error:
        asyncio.run(run_network_preflight(
            environment, candidate_env={"NCCL_SOCKET_IFNAME": "eth0"},
            pods=["pod-0", "pod-1"], evidence_path=evidence,
        ))
    raised = json.loads(str(error.value))
    recorded = json.loads(evidence.read_text())
    assert raised["status"] == "FAIL" and recorded == raised
    assert [row["pod"] for row in recorded["interfaces"]["missing"]] == ["pod-1"]


def test_preflight_without_an_evidence_path_writes_nothing(tmp_path):
    report = asyncio.run(run_network_preflight(
        FakeEnvironment({None: ("eth0",)}), candidate_env={"NCCL_SOCKET_IFNAME": "eth0"},
        pods=[None], evidence_path=None,
    ))
    assert report["status"] == "PASS" and list(tmp_path.iterdir()) == []


# --- Pod topology ------------------------------------------------------------------------------


def test_single_node_profile_does_not_ask_for_pod_names():
    def unreachable():
        raise AssertionError("a single-node profile must not query the role pod names")

    assert profile_pods(SimpleNamespace(role_pod_names=unreachable), experiment()) == [None]


def test_multi_node_profile_takes_one_pod_per_node():
    environment = SimpleNamespace(role_pod_names=lambda: ["pod-0", "pod-1", "pod-2"])
    assert profile_pods(environment, experiment(nodes=2)) == ["pod-0", "pod-1"]


@pytest.mark.parametrize("names", [[], ["pod-0"], ["pod-0", "pod-0"]])
def test_incomplete_pod_topology_is_an_error(names):
    environment = SimpleNamespace(role_pod_names=lambda: names)
    with pytest.raises(RuntimeError, match="topology mismatch"):
        profile_pods(environment, experiment(nodes=2))


# --- The contract block ------------------------------------------------------------------------


def test_published_contracts_declare_no_preflight():
    for task in ("train-mimo-7b-sft-fp8", "train-qwen3-4b-longctxgrpo"):
        scoring = load_yaml(ROOT / "tasks" / task / "task.yaml")["verifier"]["scoring"]
        assert "network_preflight" not in scoring
        assert parse_network_preflight(scoring, profiles()) is None


def test_candidate_environment_defaults_to_the_merged_launch_environment():
    raw = {
        "launch_env": {"NCCL_SOCKET_IFNAME": "eth0", "HARBOR_MODEL_PATH": "/mnt/assets/model"},
        "network_preflight": {"required": ["NCCL_SOCKET_IFNAME"]},
    }
    plan = parse_network_preflight(raw, profiles(overrides={
        "launch_env": {"GLOO_SOCKET_IFNAME": "eth1"},
    }))
    assert plan is not None
    candidate = plan.candidate_for(experiment())
    # The task-level variable survives the profile override layer, which only adds to it.
    assert candidate["NCCL_SOCKET_IFNAME"] == "eth0"
    assert candidate["GLOO_SOCKET_IFNAME"] == "eth1"
    assert plan.required == ("NCCL_SOCKET_IFNAME",)
    assert plan.timeout_sec == 120.0
    assert plan.baseline_env == {}


def test_profile_override_of_a_network_variable_wins():
    raw = {
        "launch_env": {"NCCL_SOCKET_IFNAME": "eth0"},
        "network_preflight": {},
    }
    plan = parse_network_preflight(raw, {
        "gate": experiment("gate", overrides={"launch_env": {"NCCL_SOCKET_IFNAME": "eth9"}}),
        "performance": experiment("performance"),
    })
    assert plan is not None
    assert plan.candidate_for(experiment("gate"))["NCCL_SOCKET_IFNAME"] == "eth9"
    assert plan.candidate_for(experiment("performance"))["NCCL_SOCKET_IFNAME"] == "eth0"


def test_declared_candidate_environment_replaces_the_launch_environment():
    raw = {
        "launch_env": {"NCCL_SOCKET_IFNAME": "eth0"},
        "network_preflight": {
            "candidate_env": {"NCCL_SOCKET_IFNAME": "bond0"},
            "baseline_env": {"NCCL_SOCKET_IFNAME": "bond0"},
            "timeout_sec": 45,
        },
    }
    plan = parse_network_preflight(raw, profiles())
    assert plan is not None
    assert plan.candidate_for(experiment()) == {"NCCL_SOCKET_IFNAME": "bond0"}
    assert plan.baseline_env == {"NCCL_SOCKET_IFNAME": "bond0"}
    assert plan.timeout_sec == 45.0


def test_plan_copies_the_contract_mappings():
    block = {"candidate_env": {"NCCL_SOCKET_IFNAME": "eth0"}, "baseline_env": {}}
    plan = parse_network_preflight({"network_preflight": block}, profiles())
    assert plan is not None
    block["candidate_env"]["NCCL_SOCKET_IFNAME"] = "eth9"
    assert plan.candidate_for(experiment())["NCCL_SOCKET_IFNAME"] == "eth0"


@pytest.mark.parametrize(("block", "error", "match"), [
    ("eth0", TypeError, "must be a JSON object"),
    ({"candidate_env": ["eth0"]}, TypeError, "candidate_env/baseline_env"),
    ({"baseline_env": ["eth0"]}, TypeError, "candidate_env/baseline_env"),
    ({"required": "NCCL_SOCKET_IFNAME"}, TypeError, "list of non-empty strings"),
    ({"required": [""]}, TypeError, "list of non-empty strings"),
    ({"required": [1]}, TypeError, "list of non-empty strings"),
    ({"requires": ["NCCL_SOCKET_IFNAME"]}, ValueError, "accepts only"),
    ({"timeout_sec": 0}, ValueError, "finite positive number"),
    ({"timeout_sec": -1}, ValueError, "finite positive number"),
    ({"timeout_sec": float("inf")}, ValueError, "finite positive number"),
    ({"timeout_sec": "120"}, ValueError, "finite positive number"),
])
def test_malformed_preflight_block_is_rejected(block, error, match):
    with pytest.raises(error, match=match):
        parse_network_preflight({"network_preflight": block}, profiles())


def test_non_object_launch_environment_is_rejected():
    raw = {"launch_env": ["NCCL_SOCKET_IFNAME=eth0"], "network_preflight": {}}
    with pytest.raises(TypeError, match="launch_env must be a JSON object"):
        parse_network_preflight(raw, profiles())


def test_a_malformed_block_fails_when_the_verifier_configuration_loads(tmp_path):
    scoring = load_yaml(TASK / "task.yaml")["verifier"]["scoring"]
    scoring["network_preflight"] = {"required": "NCCL_SOCKET_IFNAME"}
    (tmp_path / "verifier-config.json").write_text(json.dumps(scoring))
    name = scoring["fp8_coverage"]["modules_asset"]
    (tmp_path / name).write_bytes((TASK / "tests" / name).read_bytes())
    with pytest.raises(TypeError, match="network_preflight.required"):
        _load_train_config(tmp_path)


def test_a_valid_block_binds_both_profiles_at_load_time(tmp_path):
    scoring = load_yaml(TASK / "task.yaml")["verifier"]["scoring"]
    scoring["network_preflight"] = {"required": ["NCCL_SOCKET_IFNAME"], "timeout_sec": 90}
    scoring["launch_env"] = {**scoring["launch_env"], "NCCL_SOCKET_IFNAME": "eth0"}
    (tmp_path / "verifier-config.json").write_text(json.dumps(scoring))
    name = scoring["fp8_coverage"]["modules_asset"]
    (tmp_path / name).write_bytes((TASK / "tests" / name).read_bytes())
    plan = _load_train_config(tmp_path).network_preflight
    assert plan is not None and plan.timeout_sec == 90.0
    assert sorted(plan.candidate_envs) == ["gate", "performance"]
    for candidate in plan.candidate_envs.values():
        assert candidate["NCCL_SOCKET_IFNAME"] == "eth0"
        assert candidate["HARBOR_FP8_AUDIT_CONFIG"].endswith("/config.json")


def test_published_contract_still_loads_without_a_preflight(tmp_path):
    scoring = load_yaml(TASK / "task.yaml")["verifier"]["scoring"]
    (tmp_path / "verifier-config.json").write_text(json.dumps(scoring))
    name = scoring["fp8_coverage"]["modules_asset"]
    (tmp_path / name).write_bytes((TASK / "tests" / name).read_bytes())
    assert _load_train_config(tmp_path).network_preflight is None
