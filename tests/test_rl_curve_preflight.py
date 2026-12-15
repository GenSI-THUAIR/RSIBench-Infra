"""The PPO preflight tool a Gate run stands up on a pod, and the selection it shares with the
gate driver beside it.

`verify/training/rl/rl_ppo_curve_preflight.py` is the one trusted script of the RL route that runs
with nothing but a per-branch copy of the compiled contract: the host uploads it beside the modules
it imports, starts it as a detached command, and reads back the single manifest it writes. It is
also the one an operator runs by hand, which is the route these checks hold - the contract the host
hands it has already passed `validate_config` on the host, so a policy the tool itself has to refuse
is one somebody wrote or edited beside the tool rather than one a scored run produced.

Either way the refusal reaches a reader as the log tail of a command, under the
`PPO curve preflight failed (rc=` verdict of `docs/training.md`, so what it names is all there is:
the tool used to look the pinned version up in a dictionary of modules, which ends a contract that
declares no gate policy, or pins a version this tool builds no manifest for, as a bare key error
naming neither the document, nor the block the version came out of, nor the versions that would
have been answered. The selection is now the one `rl_curve_driver.py` reads through, with each
reader stating the protocols it acts on, and both halves of that are held here: the candidate set
in process, and the tool itself run as a command out of exactly the script set a job uploads
beside it, so a module the set does not carry is reported rather than discovered on a cluster.

The gate driver's own three-protocol selection is in `test_rl_curve_driver.py`, the blocks every
protocol reads a contract for are in `test_curve_contract_blocks.py`, and the host side of this
upload and command is in `test_train_detached_driver.py`.

Example: python -m pytest tests/test_rl_curve_preflight.py -q
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from verify.resources import payload_file, payload_module
from verify.training.train_verifier import CURVE_PREFLIGHT_SCRIPTS

base_protocol = payload_module("rl_curve_protocol.py")
ppo_protocol = payload_module("rl_ppo_curve_protocol.py")
kl_protocol = payload_module("rl_ppo_kl_curve_protocol.py")
driver_module = payload_module("rl_curve_driver.py")

TOOL = "rl_ppo_curve_preflight.py"
# The two branches the tool builds a manifest for, in the order it hands them over.
BRANCHES = (ppo_protocol, kl_protocol)
# The block the selection reads first, by the name the protocols spell it under, so this file
# cannot be left asserting a path a renamed block no longer has.
POLICY_BLOCK = base_protocol.POLICY_BLOCK
POLICY = f"{base_protocol.CONTRACT}.{POLICY_BLOCK}"
# What the interpreter writes when a missing key or a mis-typed block is read without a check in
# front of it, none of which can name a contract, and which is what the tool used to end with.
A_BARE_READ = ("KeyError", "list indices must be")


def pinned(version, **declared):
    """Return a contract pinning one curve protocol, declaring what selecting one reads.

    The selection reads the gate policy for every field a protocol reads off it, not for the one
    field it branches on, so a contract declaring no policy at all is refused by the block it owes
    rather than deeper in; a fixture here carries the other two for that reason alone.
    """
    return {POLICY_BLOCK: {"version": version, "identity": {}, "schedule": {}, **declared}}


def recorded(version):
    """Return a contract pinning one branch and declaring everything that branch reads before the
    verdict, stating a verdict that is not an admission.

    A run reaches that verdict only once a protocol has been selected and has read the policy for
    what a scored contract owes, so the branch naming itself in the refusal is the proof that the
    version was answered by the module it names rather than by the first candidate.
    """
    return pinned(version, admission={"status": "recorded", "calibration_id": "unadmitted"},
                  assets={}, reference="", semantic_families={})


def preflight(tmp_path: Path, config) -> subprocess.CompletedProcess:
    """Run the tool the way a Gate job starts it: the uploaded script set, flat, beside a contract.

    The set is the host's own, so a module it stopped carrying is reported here rather than on a
    cluster, and the interpreter resolves every flat import out of the script's own directory the
    way it does on a pod.
    """
    for name in CURVE_PREFLIGHT_SCRIPTS:
        shutil.copy(payload_file(name), tmp_path / name)
    (tmp_path / "config.json").write_text(json.dumps(config))
    return subprocess.run(
        [sys.executable, str(tmp_path / TOOL), str(tmp_path / "config.json"),
         str(tmp_path / "preflight.json")],
        cwd=tmp_path, capture_output=True, text=True,
    )


def refused(tmp_path: Path, config) -> str:
    """Return the diagnostics of a run that must have refused the contract without a manifest."""
    result = preflight(tmp_path, config)
    assert result.returncode != 0, f"the tool accepted {config}: {result.stdout}"
    assert not (tmp_path / "preflight.json").exists(), "a refused contract wrote a manifest"
    return result.stderr


# --- the candidate set each reader holds ---------------------------------------------------------


def test_each_reader_selects_out_of_the_protocols_it_acts_on():
    """The tool builds a manifest for the two PPO branches and the gate driver replays all three,
    so the published set is not the whole set for either one of them: the selection is shared and
    the candidates are stated by the reader, rather than every reader holding every protocol."""
    for module in BRANCHES:
        assert base_protocol.protocol_for(pinned(module.PROTOCOL), BRANCHES) is module
    for module in (base_protocol, ppo_protocol, kl_protocol):
        assert driver_module.protocol_for(pinned(module.PROTOCOL)) is module
    # The protocol the gate driver replays and this tool builds no manifest for is the case that
    # makes the difference between the two readers observable at all.
    assert base_protocol.PROTOCOL not in {module.PROTOCOL for module in BRANCHES}
    with pytest.raises(ValueError) as refusal:
        base_protocol.protocol_for(pinned(base_protocol.PROTOCOL), BRANCHES)
    assert str(refusal.value) == (
        f"{POLICY} pins an unknown RL curve protocol: {base_protocol.PROTOCOL!r}; "
        f"this reader acts on {ppo_protocol.PROTOCOL}, {kl_protocol.PROTOCOL}")


@pytest.mark.parametrize("version", ["rl-curve/7", "rl-curve/4.5", "train-curve/1", "", None, 5])
def test_an_unknown_version_is_refused_by_the_versions_the_reader_does_act_on(version):
    """A version outside the set names the ones inside it, because that is the whole of what an
    author can act on: the policy is the document they hold and the accepted versions are what it
    could have said. A value that is not a version at all is refused the same way rather than by
    whatever a lookup would have made of it."""
    with pytest.raises(ValueError, match="unknown RL curve protocol") as refusal:
        base_protocol.protocol_for(pinned(version), BRANCHES)
    assert repr(version) in str(refusal.value)
    assert f"acts on {ppo_protocol.PROTOCOL}, {kl_protocol.PROTOCOL}" in str(refusal.value)


# --- the tool as a job and an operator run it -----------------------------------------------------


@pytest.mark.parametrize("module", BRANCHES, ids=lambda module: module.PROTOCOL)
def test_the_uploaded_script_set_runs_the_branch_its_pinned_version_names(tmp_path, module):
    """End to end over the real script set: the tool selects the branch the policy pins and that
    branch reads the policy for what a scored contract owes, which is where an unadmitted verdict
    stops it. Nothing here needs the frozen assets - the point is that the command runs at all and
    stops inside the module the version names."""
    diagnostics = refused(tmp_path, recorded(module.PROTOCOL))

    assert f"{module.PROTOCOL.replace('rl-', '')} is not admitted" in diagnostics
    assert "ModuleNotFoundError" not in diagnostics, \
        f"{CURVE_PREFLIGHT_SCRIPTS} no longer carries everything the tool imports"


def test_a_version_this_tool_builds_no_manifest_for_is_refused_as_a_command_too(tmp_path):
    """The refusal an operator reads in a log tail, for the case the tool used to end on a bare key
    error: the gate protocol of the other RL route is a published version, and pinning it still
    names the two this tool builds for rather than the dictionary it was looked up in."""
    diagnostics = refused(tmp_path, pinned(base_protocol.PROTOCOL))

    assert f"{POLICY} pins an unknown RL curve protocol: {base_protocol.PROTOCOL!r}" in diagnostics
    assert f"this reader acts on {ppo_protocol.PROTOCOL}, {kl_protocol.PROTOCOL}" in diagnostics
    assert not any(phrase in diagnostics for phrase in A_BARE_READ)


def test_a_contract_declaring_no_gate_policy_is_refused_by_the_block_it_owes(tmp_path):
    """The first read of the per-branch file, before any protocol has been chosen to read the rest
    of it: a document with no policy in it is named for the block it is missing, under the path an
    author edits that block at."""
    diagnostics = refused(tmp_path, {"workload": {}})

    assert f"{base_protocol.CONTRACT} is missing the {POLICY_BLOCK} block" in diagnostics
    assert not any(phrase in diagnostics for phrase in A_BARE_READ)


def test_a_policy_missing_what_the_selection_reads_names_every_field_at_once(tmp_path):
    """An author holding the contract and a log tail gets every field the selection needs in one
    pass, rather than one key error per run of a tool that takes minutes to reach."""
    diagnostics = refused(tmp_path, {POLICY_BLOCK: {"version": ppo_protocol.PROTOCOL}})

    assert (f"{POLICY} is missing the fields this curve gate reads: "
            f"{sorted(set(base_protocol.POLICY_FIELDS) - {'version'})}") in diagnostics


def test_a_policy_declared_as_a_list_is_refused_as_a_block_rather_than_as_python_indices(tmp_path):
    """A hand-written contract whose policy is a list is a block an author mis-typed, not a Python
    indexing error: the tool says which block of which document, and says so before any asset of a
    run that is already holding a cluster is read."""
    diagnostics = refused(tmp_path, {POLICY_BLOCK: []})

    assert f"{POLICY} must be a JSON object, got list" in diagnostics
    assert not any(phrase in diagnostics for phrase in A_BARE_READ)
