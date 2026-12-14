"""The loader that turns a pinned trusted source asset into the callable a training contract names.

Arguments: none. Every case writes its own asset into a temporary directory, so nothing reads a
mounted volume, and each asset body is the few lines that case needs the loader to run or to refuse
to run. One case creates a fifo, which needs a POSIX filesystem, as the payload itself does.

Why this exists: `verify/training/rl/trusted_source.py` is the one place an RL verifier executes code
this repository does not ship, and it is reached from three unrelated blocks of a compiled contract -
a reward, a batch order, and an image transform. What it promises is held here: an asset is
identified by the bytes it hashes to and by nothing else, those same bytes are what runs, and no part
of an asset runs before its digest matches. Each refusal is driven by a case named for the contract
or asset defect it plants and read back against the module, so a reworded or newly added refusal
cannot ship undriven - the operator meeting one of these sentences is holding a compiled contract and
a read-only volume, with nothing in a traceback to say which of the three blocks sent them there.

Example:
  python3 -m pytest tests/test_trusted_source.py -q
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import os
from pathlib import Path
import re
import signal
import sys
import types

import pytest

from tests.guide_tables import calls_to, driven, named_cases, parsed, rejections, stated_name, stem
from verify.resources import PAYLOADS, payload_module

loader = payload_module("trusted_source.py")

MODULE = "verify/training/rl/trusted_source.py"
SUITE = "tests/test_trusted_source.py"
SCORER = (
    "def score(response, target):\n"
    "    hit = str(target['answer']) in response\n"
    "    return {'reward': 1.0 if hit else 0.0}\n"
)
RECORD = {"answer": 34}


def asset(tmp_path: Path, body: str = SCORER, name: str = "external_reward.py") -> Path:
    """Write one asset in the shape a read-only volume carries it into the job."""
    path = tmp_path / name
    path.write_text(body)
    return path


def block(pinned: Path, **overrides) -> dict:
    """The trusted source block of a contract, pinned to the asset as a compiled task pins one."""
    declared = {"path": str(pinned), "function": "score",
                "source_sha256": hashlib.sha256(pinned.read_bytes()).hexdigest()}
    return {**declared, **overrides}


@contextlib.contextmanager
def deadline(seconds: float = 10.0):
    """Turn a read that never returns into a failure, as a fifo with no writer blocks forever."""
    def expire(signum, frame):
        raise TimeoutError("the loader opened the asset instead of refusing it")

    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


# --- The asset the contract pinned -------------------------------------------------------------


def test_a_pinned_asset_hands_back_the_function_the_block_declares(tmp_path):
    function = loader.load_function(block(asset(tmp_path)))
    assert function.__name__ == "score"
    assert function("Answer: 34", RECORD) == {"reward": 1.0}


def test_the_function_comes_from_the_pinned_bytes_and_not_from_a_module_of_that_name(tmp_path, monkeypatch):
    """A job imports its payloads by flat module name, so a module named after the asset may already
    be loaded; the digest is a promise about bytes, and only executing those bytes keeps it."""
    decoy = types.ModuleType("external_reward")
    decoy.score = lambda response, target: {"reward": -1.0}
    monkeypatch.setitem(sys.modules, "external_reward", decoy)

    function = loader.load_function(block(asset(tmp_path)))

    assert function("Answer: 34", RECORD) == {"reward": 1.0}
    assert sys.modules["external_reward"] is decoy, "the asset is executed, never imported by name"


def test_the_bytes_that_are_executed_are_the_bytes_that_were_hashed():
    """Read off the module, because no case can plant an asset that changes between two reads of it:
    a loader that hands the path back to `importlib` for execution hashes one read and runs another,
    and on a volume remounted mid-run the digest would then be a promise about bytes nothing ran."""
    calls = [node for node in ast.walk(parsed(MODULE)) if isinstance(node, ast.Call)]
    hashed = [call.args[0] for call in calls if stated_name(call.func) == "sha256"]
    built = {name: [call.args[0] for call in calls
                    if isinstance(call.func, ast.Name) and call.func.id == name]
             for name in ("compile", "exec")}

    assert [stated_name(node) for node in hashed] == ["contents"], "one read is what gets hashed"
    assert [stated_name(node) for node in built["compile"]] == ["contents"], "and it is compiled"
    assert [stated_name(node.func) for node in built["exec"]
            if isinstance(node, ast.Call)] == ["compile"], "and the compilation is what runs"


def test_loading_an_asset_leaves_no_module_of_its_own_behind(tmp_path):
    loader.load_function(block(asset(tmp_path)))
    assert [name for name in sys.modules if name.startswith("trusted_source_")] == []


# --- The block the contract declares ------------------------------------------------------------


@pytest.mark.parametrize(
    "declared",
    [["path"], "path", 7, None],
    ids=["a_block_compiled_as_a_list", "a_block_compiled_as_a_string",
         "a_block_compiled_as_a_number", "a_block_the_contract_left_empty"],
)
def test_a_block_that_is_not_a_json_object_is_refused_as_one(declared):
    with pytest.raises(TypeError, match="trusted source block must be a JSON object"):
        loader.load_function(declared)


@pytest.mark.parametrize(
    "field",
    ["path", "source_sha256", "function"],
    ids=["a_block_with_no_path", "a_block_with_no_digest", "a_block_with_no_function"],
)
def test_a_block_that_omits_a_required_field_is_refused_by_the_field_it_omits(tmp_path, field):
    declared = block(asset(tmp_path))
    del declared[field]

    with pytest.raises(ValueError, match=re.escape(
            f"trusted source block declares no {field}")) as caught:
        loader.load_function(declared)

    assert str(sorted(declared)) in str(caught.value), "the refusal names what the block does declare"


# --- The asset the block points at --------------------------------------------------------------


def test_a_relative_path_is_refused_even_where_it_resolves(tmp_path, monkeypatch):
    # The working directory is the one the path resolves against, so this is the reading that a
    # verifier started elsewhere - which is every verifier - would have loaded nothing from.
    monkeypatch.chdir(tmp_path)
    path = asset(tmp_path)

    with pytest.raises(ValueError, match=re.escape(
            "trusted source must be an absolute path that is not a symlink: external_reward.py")):
        loader.load_function(block(path, path=path.name))


def test_a_symlink_standing_in_for_the_asset_is_refused_rather_than_followed(tmp_path):
    path = asset(tmp_path)
    link = tmp_path / "reward_link.py"
    link.symlink_to(path)
    # The link reads back as the pinned bytes, so the guard is the only thing telling the two apart.
    assert hashlib.sha256(link.read_bytes()).hexdigest() == block(path)["source_sha256"]

    with pytest.raises(ValueError, match=re.escape(
            f"trusted source must be an absolute path that is not a symlink: {link}")):
        loader.load_function(block(path, path=str(link)))


@pytest.mark.parametrize(
    "plant",
    ["nothing", "directory", "fifo"],
    ids=["a_path_nothing_is_mounted_at", "a_directory_mounted_where_the_asset_belongs",
         "a_fifo_mounted_where_the_asset_belongs"],
)
def test_an_asset_that_is_not_a_regular_file_is_refused_before_it_is_opened(tmp_path, plant):
    path = tmp_path / "external_reward.py"
    if plant == "directory":
        path.mkdir()
    elif plant == "fifo":
        os.mkfifo(path)
    # A well-formed digest, so the refusal cannot be the one that reads the digest itself.
    declared = {"path": str(path), "source_sha256": "0" * 64, "function": "score"}

    with deadline(), pytest.raises(ValueError, match=re.escape(
            f"trusted source is not an existing regular file: {path}")):
        loader.load_function(declared)


@pytest.mark.parametrize(
    "shape",
    ["upper-case", "one digit short", "one digit long", "not hex", "a number"],
    ids=["a_digest_recorded_in_upper_case", "a_digest_one_digit_short",
         "a_digest_one_digit_long", "a_digest_carrying_a_non_hex_letter",
         "a_digest_compiled_as_a_number"],
)
def test_a_digest_that_is_not_64_lowercase_hex_digits_is_refused_as_a_digest(tmp_path, shape):
    path = asset(tmp_path)
    pinned = block(path)["source_sha256"]
    # The upper-case row is the reading this refusal exists for: compared as text it is a mismatch,
    # and an operator sent to re-hash a correct asset learns nothing about the digit case.
    recorded = {"upper-case": pinned.upper(), "one digit short": pinned[:63],
                "one digit long": pinned + "0", "not hex": "g" + pinned[1:],
                "a number": int(pinned, 16)}[shape]

    with pytest.raises(ValueError,
                       match="trusted source source_sha256 must contain 64 lowercase hex digits"):
        loader.load_function(block(path, source_sha256=recorded))


def test_an_asset_whose_bytes_changed_is_refused_by_the_digest_it_hashes_to(tmp_path):
    path = asset(tmp_path)
    declared = block(path)
    path.write_text(SCORER.replace("1.0", "2.0"))
    rehashed = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match=re.escape(
            f"trusted source SHA256 mismatch: {path} hashes to {rehashed}")):
        loader.load_function(declared)


def test_an_asset_that_fails_its_digest_is_not_executed_first(tmp_path):
    marker = tmp_path / "executed"
    path = asset(tmp_path, f"open({str(marker)!r}, 'w').close()\n")

    with pytest.raises(ValueError, match="trusted source SHA256 mismatch"):
        loader.load_function(block(path, source_sha256="0" * 64))

    assert not marker.exists(), "the bytes decide whether any of the asset runs at all"


def test_an_asset_python_cannot_load_by_its_file_name_is_refused_as_a_load_failure(tmp_path):
    path = asset(tmp_path, name="external_reward")

    with pytest.raises(ImportError, match=re.escape(f"Unable to load trusted source: {path}")):
        loader.load_function(block(path))


# --- The function the block names ----------------------------------------------------------------


def test_an_asset_that_defines_no_such_function_is_refused_by_the_name_and_the_asset(tmp_path):
    path = asset(tmp_path)

    with pytest.raises(AttributeError, match=re.escape(
            f"trusted source defines no reward: {path}")) as caught:
        loader.load_function(block(path, function="reward"))

    assert "trusted_source_" not in str(caught.value), "the asset is named, not the module name"


def test_a_name_the_asset_binds_to_something_uncallable_is_refused(tmp_path):
    path = asset(tmp_path, SCORER + "threshold = 0.5\n")

    with pytest.raises(TypeError, match=re.escape(
            f"trusted source function is not callable: threshold of {path}")):
        loader.load_function(block(path, function="threshold"))


# --- What the refusals are worded for ------------------------------------------------------------


def test_the_loader_is_reached_from_exactly_the_three_contract_blocks_its_refusals_name():
    """Every refusal names the block, the asset, or the asset's own bytes rather than the call that
    reached it, which is only sound while the callers are blocks of a contract an operator can read.
    A fourth caller is a fourth thing those sentences would have to be true of."""
    reaching = {name: calls_to(f"verify/{PAYLOADS[name]}", "load_function")
                for name in sorted(PAYLOADS) if name.endswith(".py")}

    assert {name: len(lines) for name, lines in reaching.items() if lines} == {
        "rl_rewards.py": 1, "rl_train_driver.py": 2}


def test_every_refusal_of_the_trusted_source_loader_is_driven_by_a_named_case():
    """This loader runs the only code of a scored run that this repository does not ship, and the
    operator who meets one of its refusals is holding a compiled contract and a read-only volume,
    not a traceback. Each refusal is therefore driven here by a case named for the contract or asset
    defect it plants, read back against the module so a reworded or newly added refusal cannot ship
    undriven."""
    found = driven(rejections(MODULE), named_cases(SUITE))

    assert found.read, f"{MODULE} must build the refusals this suite drives"
    assert [stem(built) for built in found.undriven()] == []
    assert [stem(built) for built in found.positional()] == []
    assert found.unspecific() == {}
