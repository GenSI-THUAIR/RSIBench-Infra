"""Optional compliance judging in the standalone evaluator.

Three units are covered:
  - `test_the_entry_point`: `run_grm.py`, the judge entry point every bundle ships into `/tests` and
    runs with the isolated RewardKit interpreter;
  - `test_the_launcher`: the best-effort launcher of `run_eval.py`, which hands a finished benchmark
    run to that entry point and translates every way it can fail into a status rather than into a
    failed run;
  - and `test_the_gate`: the veto gate beside it, which can zero a reward.

Everything runs offline. No judge endpoint is contacted: the entry point is driven as a real
subprocess against a stub judge module laid out in a temporary bundle, and the one case that loads
the repository module runs with `GRM_DISABLED=1`, which returns before any credential or model
import is needed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

from verify.grading import grm
from verify.standalone import run_eval

ROOT = Path(__file__).resolve().parents[1]
RUN_GRM_SOURCE = ROOT / "verify/standalone/run_grm.py"
JUDGE_ENVIRONMENT = (
    "GRM_DISABLED",
    "GRM_JUDGE_BASE_URL",
    "GRM_JUDGE_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
)


def stub_module(marker: str = "bundle") -> str:
    """Source of a judge module that records how it was called and returns a canned result.

    It stands in for `verify.grading.grm` inside a bundle: the real module reaches a judge
    endpoint through RewardKit, which no offline test may do. `marker` identifies which copy of
    the module the entry point imported.
    """
    return textwrap.dedent(
        f'''
        """Offline stand-in for the bundled judge module."""
        import json
        import os
        from pathlib import Path
        import sys


        async def grade_best_effort(
            layer_path, metadata_path, trajectory_path=None, *, failed=False, output_dir=None
        ):
            Path(os.environ["GRM_STUB_CALL_LOG"]).write_text(
                json.dumps(
                    {{
                        "marker": {marker!r},
                        "module_file": __file__,
                        "layer_path": str(layer_path),
                        "metadata_path": str(metadata_path),
                        "trajectory_path": None if trajectory_path is None else str(trajectory_path),
                        "failed": failed,
                        "output_dir": str(output_dir),
                        "argv": sys.argv,
                        "leading_path": sys.path[:2],
                    }}
                )
                + "\\n"
            )
            if os.environ.get("GRM_STUB_RAISE"):
                raise RuntimeError(os.environ["GRM_STUB_RAISE"])
            return json.loads(os.environ.get("GRM_STUB_RESULT", "{{}}"))
        '''
    ).lstrip()


def write_bundle(root: Path, *, marker: str = "bundle", script: str | None = None) -> Path:
    """Lay out the part of a `/tests` bundle that judging needs: the entry point and a judge module."""
    root.mkdir(parents=True, exist_ok=True)
    if script is None:
        shutil.copy2(RUN_GRM_SOURCE, root / "run_grm.py")
    else:
        (root / "run_grm.py").write_text(script)
    grading = root / "verify/grading"
    grading.mkdir(parents=True, exist_ok=True)
    (root / "verify/__init__.py").write_text("")
    (grading / "__init__.py").write_text("")
    (grading / "grm.py").write_text(stub_module(marker))
    return root


@pytest.fixture(autouse=True)
def clean_judge_environment(monkeypatch):
    """Keep every case independent of judge credentials a developer may have exported."""
    for name in (*JUDGE_ENVIRONMENT, "GRM_STUB_RESULT", "GRM_STUB_RAISE", "REWARDKIT_JUDGE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def submission(tmp_path: Path) -> dict:
    """A submission directory holding the two artifacts the judge summarizes."""
    directory = tmp_path / "submission"
    directory.mkdir()
    layer = directory / "submit_oci.tar.gz"
    layer.write_bytes(b"stand-in for a delivery layer")
    metadata = directory / "patch-metadata.json"
    metadata.write_text(json.dumps({"layer_sha256": "0" * 64, "layer_size_bytes": 29}) + "\n")
    return {"dir": directory, "layer": layer, "metadata": metadata}


@pytest.fixture
def call_log(tmp_path: Path, monkeypatch) -> Path:
    """Path the stub judge module records its arguments to, exported to child processes."""
    path = tmp_path / "grm-call.json"
    monkeypatch.setenv("GRM_STUB_CALL_LOG", str(path))
    return path


def run_entry_point(
    bundle: Path,
    submission: dict,
    output_dir: Path,
    *,
    extra: tuple[str, ...] = (),
    env: dict | None = None,
    script_dir: Path | None = None,
) -> subprocess.CompletedProcess:
    """Run the judge entry point as the isolated interpreter would, with a pruned environment."""
    child_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "GRM_STUB_CALL_LOG": os.environ.get("GRM_STUB_CALL_LOG", ""),
        **(env or {}),
    }
    return subprocess.run(
        [
            sys.executable,
            str((script_dir or bundle) / "run_grm.py"),
            "--tests-dir", str(bundle),
            "--layer-path", str(submission["layer"]),
            "--metadata-path", str(submission["metadata"]),
            "--output-dir", str(output_dir),
            *extra,
        ],
        capture_output=True,
        text=True,
        cwd=str(bundle.parent),
        env=child_env,
        timeout=120,
    )


# --------------------------------------------------------------------------------------------
# The judge entry point shipped into /tests
# --------------------------------------------------------------------------------------------


def test_the_entry_point_writes_the_graded_result_and_echoes_it(tmp_path, submission, call_log):
    """A successful grading run leaves grm-result.json behind and prints the same object."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()
    rewards = {"grm_transferable_infra_optimization": 1.0, "grm_succ_quality": 0.75}

    proc = run_entry_point(
        bundle, submission, output_dir, env={"GRM_STUB_RESULT": json.dumps(rewards)}
    )

    assert proc.returncode == 0, proc.stderr
    assert json.loads((output_dir / "grm-result.json").read_text()) == rewards
    assert json.loads(proc.stdout.strip()) == rewards


def test_the_entry_point_forwards_the_submission_artifacts_and_output_directory(
    tmp_path, submission, call_log
):
    """Layer, metadata, and output directory reach the judge exactly as passed on the command line."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    assert run_entry_point(bundle, submission, output_dir).returncode == 0

    recorded = json.loads(call_log.read_text())
    assert recorded["layer_path"] == str(submission["layer"])
    assert recorded["metadata_path"] == str(submission["metadata"])
    assert recorded["output_dir"] == str(output_dir)
    assert recorded["failed"] is False
    assert recorded["trajectory_path"] is None


def test_the_entry_point_creates_a_missing_output_directory(tmp_path, submission, call_log):
    """The receipt is written even when the caller names a directory that does not exist yet."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "fresh/nested/verifier"

    proc = run_entry_point(bundle, submission, output_dir)

    assert proc.returncode == 0, proc.stderr
    assert json.loads((output_dir / "grm-result.json").read_text()) == {}


def test_the_entry_point_grades_a_failed_episode_when_asked(tmp_path, submission, call_log):
    """--failed selects fault attribution instead of quality grading."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    assert run_entry_point(bundle, submission, output_dir, extra=("--failed",)).returncode == 0

    recorded = json.loads(call_log.read_text())
    assert recorded["failed"] is True
    assert "--failed" in recorded["argv"]


def test_the_entry_point_passes_a_trajectory_that_is_a_file(tmp_path, submission, call_log):
    """A readable trajectory is forwarded so the judge can attribute behaviour to the agent."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()
    trajectory = tmp_path / "trajectory.json"
    trajectory.write_text(json.dumps({"messages": []}) + "\n")

    assert run_entry_point(
        bundle, submission, output_dir, extra=("--trajectory", str(trajectory))
    ).returncode == 0

    assert json.loads(call_log.read_text())["trajectory_path"] == str(trajectory)


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_the_entry_point_treats_an_unusable_trajectory_as_absent(
    tmp_path, submission, call_log, kind
):
    """A trajectory path that is not a file must not abort grading; the judge just gets None.

    Standalone runs have no agent trajectory at all, and a half-collected one is indistinguishable
    from an absent one for grading purposes.
    """
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()
    trajectory = tmp_path / "trajectory-source"
    if kind == "directory":
        trajectory.mkdir()

    proc = run_entry_point(
        bundle, submission, output_dir, extra=("--trajectory", str(trajectory))
    )

    assert proc.returncode == 0, proc.stderr
    assert json.loads(call_log.read_text())["trajectory_path"] is None


def test_the_entry_point_imports_the_judge_module_from_the_tests_directory(
    tmp_path, submission, call_log
):
    """--tests-dir wins over the directory the script itself sits in.

    Bundles install the entry point next to the judge module, but the evaluator still passes
    --tests-dir explicitly; a stale copy beside the script must not be the one that grades.
    """
    bundle = write_bundle(tmp_path / "tests", marker="bundle")
    launcher = write_bundle(tmp_path / "launcher", marker="launcher")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    proc = run_entry_point(bundle, submission, output_dir, script_dir=launcher)

    assert proc.returncode == 0, proc.stderr
    recorded = json.loads(call_log.read_text())
    assert recorded["marker"] == "bundle"
    assert recorded["module_file"].startswith(str(bundle))
    assert recorded["leading_path"][0] == str(bundle)


def test_the_entry_point_fails_loudly_when_grading_raises(tmp_path, submission, call_log):
    """An exception that escapes the judge leaves a non-zero exit and no receipt.

    verify/grading/grm.py absorbs judge errors itself; anything still escaping is a defect in the
    bundle, and the launcher in run_eval.py turns the non-zero exit into grm_status: error.
    """
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    proc = run_entry_point(bundle, submission, output_dir, env={"GRM_STUB_RAISE": "judge exploded"})

    assert proc.returncode != 0
    assert "judge exploded" in proc.stderr
    assert not (output_dir / "grm-result.json").exists()


@pytest.mark.parametrize(
    "dropped", ["--tests-dir", "--layer-path", "--metadata-path", "--output-dir"]
)
def test_the_entry_point_requires_every_path_argument(tmp_path, submission, call_log, dropped):
    """Omitting a path argument is a usage error, not a silent default."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()
    argv = [
        sys.executable, str(bundle / "run_grm.py"),
        "--tests-dir", str(bundle),
        "--layer-path", str(submission["layer"]),
        "--metadata-path", str(submission["metadata"]),
        "--output-dir", str(output_dir),
    ]
    index = argv.index(dropped)
    del argv[index:index + 2]

    proc = subprocess.run(argv, capture_output=True, text=True, timeout=120)

    assert proc.returncode == 2
    assert dropped in proc.stderr
    assert not (output_dir / "grm-result.json").exists()


def test_the_entry_point_runs_the_repository_judge_module_when_grading_is_disabled(
    tmp_path, submission
):
    """With GRM_DISABLED=1 the real module returns no reward keys, so the receipt is empty.

    This is the one case that loads verify/grading/grm.py itself, which proves the entry point
    imports the shipped module cleanly from --tests-dir without reaching a judge endpoint.
    """
    output_dir = tmp_path / "verifier"

    proc = subprocess.run(
        [
            sys.executable, str(RUN_GRM_SOURCE),
            "--tests-dir", str(ROOT),
            "--layer-path", str(submission["layer"]),
            "--metadata-path", str(submission["metadata"]),
            "--output-dir", str(output_dir),
        ],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env={"PATH": os.environ.get("PATH", ""), "GRM_DISABLED": "1"},
        timeout=120,
    )

    assert proc.returncode == 0, proc.stderr
    assert json.loads((output_dir / "grm-result.json").read_text()) == {}
    assert json.loads(proc.stdout.strip()) == {}


# --------------------------------------------------------------------------------------------
# The best-effort launcher in run_eval.py
# --------------------------------------------------------------------------------------------


def launch(tests_dir: Path, submission: dict, output_dir: Path, *, failed: bool = False):
    """Call the launcher the way the scoring path does."""
    return run_eval._maybe_run_grm(
        tests_dir, submission["layer"], submission["metadata"], output_dir, failed=failed
    )


@pytest.fixture
def judge_credentials(monkeypatch):
    """Configure judge credentials so the launcher gets past its configuration check."""
    monkeypatch.setenv("GRM_JUDGE_BASE_URL", "https://judge.invalid/v1")
    monkeypatch.setenv("GRM_JUDGE_API_KEY", "offline-test-only")


@pytest.fixture
def judge_interpreter(monkeypatch):
    """Point the launcher at this interpreter instead of the isolated RewardKit venv."""
    monkeypatch.setattr(run_eval, "GRM_VENV_PYTHON", Path(sys.executable))


@pytest.mark.parametrize("value", ["1", "true", "yes", "TRUE", "Yes", " 1 "])
def test_the_launcher_reports_disabled_when_judging_is_switched_off(
    tmp_path, submission, monkeypatch, value
):
    """GRM_DISABLED is honoured before credentials or the judge venv are even looked at."""
    monkeypatch.setenv("GRM_DISABLED", value)
    monkeypatch.setenv("GRM_JUDGE_BASE_URL", "https://judge.invalid/v1")
    monkeypatch.setenv("GRM_JUDGE_API_KEY", "offline-test-only")

    assert launch(tmp_path, submission, tmp_path) == ("disabled", {})


@pytest.mark.parametrize("value", ["0", "", "no", "false", "off"])
def test_the_launcher_keeps_judging_for_other_values_of_the_switch(
    tmp_path, submission, monkeypatch, value
):
    """Only the affirmative spellings disable judging; anything else falls through to the next check."""
    monkeypatch.setenv("GRM_DISABLED", value)

    assert launch(tmp_path, submission, tmp_path) == ("unconfigured", {})


def test_the_launcher_reports_unconfigured_without_credentials(tmp_path, submission):
    """No endpoint and no key means no judging, and no reward keys either."""
    assert launch(tmp_path, submission, tmp_path) == ("unconfigured", {})


@pytest.mark.parametrize(
    "environment",
    [
        {"GRM_JUDGE_BASE_URL": "https://judge.invalid/v1"},
        {"GRM_JUDGE_API_KEY": "offline-test-only"},
        {"OPENAI_BASE_URL": "https://judge.invalid/v1"},
        {"GRM_JUDGE_BASE_URL": "https://judge.invalid/v1", "GRM_JUDGE_API_KEY": ""},
    ],
)
def test_the_launcher_needs_both_an_endpoint_and_a_key(
    tmp_path, submission, monkeypatch, environment
):
    """Half a configuration is still unconfigured, including an empty value."""
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert launch(tmp_path, submission, tmp_path) == ("unconfigured", {})


@pytest.mark.parametrize(
    "environment",
    [
        {"GRM_JUDGE_BASE_URL": "https://judge.invalid/v1", "GRM_JUDGE_API_KEY": "k"},
        {"OPENAI_BASE_URL": "https://judge.invalid/v1", "OPENAI_API_KEY": "k"},
        {"GRM_JUDGE_BASE_URL": "https://judge.invalid/v1", "OPENAI_API_KEY": "k"},
        {"OPENAI_BASE_URL": "https://judge.invalid/v1", "GRM_JUDGE_API_KEY": "k"},
    ],
)
def test_the_launcher_accepts_either_credential_family(
    tmp_path, submission, monkeypatch, environment
):
    """GRM_JUDGE_* is the documented pair; OPENAI_* stands in for either half."""
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    # The judge venv is absent in this environment, so a configured launcher gets as far as
    # reporting the missing interpreter rather than stopping at the credential check.
    assert launch(tmp_path, submission, tmp_path) == ("unavailable", {})


def test_the_launcher_reports_unavailable_without_the_isolated_interpreter(
    tmp_path, submission, judge_credentials
):
    """A bundle without the RewardKit venv scores performance and records no judgement."""
    bundle = write_bundle(tmp_path / "tests")

    assert launch(bundle, submission, tmp_path) == ("unavailable", {})
    assert not run_eval.GRM_VENV_PYTHON.is_file(), "offline tests must not rely on a real judge venv"


def test_the_launcher_reports_unavailable_without_the_entry_point(
    tmp_path, submission, judge_credentials, judge_interpreter
):
    """A /tests directory that ships no run_grm.py cannot be judged either."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()

    assert launch(tests_dir, submission, tmp_path) == ("unavailable", {})


def test_the_launcher_grades_through_the_real_entry_point(
    tmp_path, submission, call_log, judge_credentials, judge_interpreter, monkeypatch
):
    """The launcher and the entry point agree on the command line and on the result file."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()
    rewards = {"grm_transferable_infra_optimization": 1.0, "grm_judge_notes": "clean"}
    monkeypatch.setenv("GRM_STUB_RESULT", json.dumps(rewards))

    status, data = launch(bundle, submission, output_dir)

    assert (status, data) == ("evaluated", rewards)
    recorded = json.loads(call_log.read_text())
    assert recorded["layer_path"] == str(submission["layer"])
    assert recorded["metadata_path"] == str(submission["metadata"])
    assert recorded["output_dir"] == str(output_dir)
    assert recorded["failed"] is False
    assert "--failed" not in recorded["argv"]
    assert json.loads((output_dir / "grm-result.json").read_text()) == rewards


def test_the_launcher_forwards_a_failed_episode(
    tmp_path, submission, call_log, judge_credentials, judge_interpreter
):
    """failed=True reaches the entry point as --failed."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    status, _ = launch(bundle, submission, output_dir, failed=True)

    assert status == "evaluated"
    assert json.loads(call_log.read_text())["failed"] is True


def test_the_launcher_reports_error_when_the_judge_itself_failed(
    tmp_path, submission, call_log, judge_credentials, judge_interpreter, monkeypatch
):
    """A grm_error in the receipt is passed through, but the status says the judgement is not usable."""
    bundle = write_bundle(tmp_path / "tests")
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()
    monkeypatch.setenv("GRM_STUB_RESULT", json.dumps({"grm_error": "endpoint refused"}))

    assert launch(bundle, submission, output_dir) == ("error", {"grm_error": "endpoint refused"})


def failing_script(body: str) -> str:
    """Source of an entry-point stand-in that reproduces one bad judge process."""
    return "import sys\nimport time\nfrom pathlib import Path\n" + textwrap.dedent(body)


def test_the_launcher_truncates_a_long_failure_report(
    tmp_path, submission, judge_credentials, judge_interpreter
):
    """Diagnostics from a crashed judge are bounded so they stay printable in eval-summary.json."""
    bundle = write_bundle(
        tmp_path / "tests",
        script=failing_script('\nsys.stderr.write("x" * 4000)\nsys.exit(3)\n'),
    )
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    status, data = launch(bundle, submission, output_dir)

    assert status == "error"
    assert data["grm_error"] == "x" * 500


def test_the_launcher_falls_back_to_stdout_of_a_crashed_judge(
    tmp_path, submission, judge_credentials, judge_interpreter
):
    """A judge that reports on stdout still gets its reason recorded."""
    bundle = write_bundle(
        tmp_path / "tests",
        script=failing_script('\nprint("rubric file missing")\nsys.exit(4)\n'),
    )
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    status, data = launch(bundle, submission, output_dir)

    assert status == "error"
    assert "rubric file missing" in data["grm_error"]


def test_the_launcher_records_the_exit_code_of_a_silent_judge(
    tmp_path, submission, judge_credentials, judge_interpreter
):
    """Without any output the exit code is the only diagnostic worth keeping."""
    bundle = write_bundle(tmp_path / "tests", script=failing_script("\nsys.exit(7)\n"))
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    assert launch(bundle, submission, output_dir) == ("error", {"grm_error": "rc=7"})


def test_the_launcher_reports_a_judge_that_exits_cleanly_without_a_receipt(
    tmp_path, submission, judge_credentials, judge_interpreter
):
    """An exit code of zero is not evidence of a judgement; the receipt file is."""
    bundle = write_bundle(tmp_path / "tests", script=failing_script("\nsys.exit(0)\n"))
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    status, data = launch(bundle, submission, output_dir)

    assert status == "error"
    assert "without producing grm-result.json" in data["grm_error"]


def test_the_launcher_reports_an_unreadable_receipt(
    tmp_path, submission, judge_credentials, judge_interpreter
):
    """Truncated JSON is reported instead of aborting the measured run with a decode error."""
    bundle = write_bundle(
        tmp_path / "tests",
        script=failing_script(
            '\nout = Path(sys.argv[sys.argv.index("--output-dir") + 1])\n'
            '(out / "grm-result.json").write_text("{\\"grm_succ_quality\\": ")\n'
        ),
    )
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    status, data = launch(bundle, submission, output_dir)

    assert status == "error"
    assert data["grm_error"].startswith("Unreadable grm-result.json")


def test_the_launcher_rejects_a_receipt_that_is_not_a_reward_object(
    tmp_path, submission, judge_credentials, judge_interpreter
):
    """Rewards are merged into a dict, so a JSON array has to be refused rather than unpacked."""
    bundle = write_bundle(
        tmp_path / "tests",
        script=failing_script(
            '\nout = Path(sys.argv[sys.argv.index("--output-dir") + 1])\n'
            '(out / "grm-result.json").write_text("[1.0, 0.0]")\n'
        ),
    )
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    status, data = launch(bundle, submission, output_dir)

    assert status == "error"
    assert "object of reward keys" in data["grm_error"]


def test_the_launcher_gives_up_on_a_judge_that_never_returns(
    tmp_path, submission, judge_credentials, judge_interpreter, monkeypatch
):
    """A hung judge is bounded by its own budget and must not void a measured performance run."""
    bundle = write_bundle(tmp_path / "tests", script=failing_script("\ntime.sleep(300)\n"))
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()
    monkeypatch.setattr(run_eval, "GRM_TIMEOUT_SEC", 1)

    status, data = launch(bundle, submission, output_dir)

    assert status == "error"
    assert data["grm_error"] == "GRM grader exceeded its 1s budget"


def test_the_launcher_reports_an_interpreter_it_cannot_execute(
    tmp_path, submission, judge_credentials, monkeypatch
):
    """A judge venv that exists but cannot be executed is a configuration error, not a crash."""
    bundle = write_bundle(tmp_path / "tests")
    interpreter = tmp_path / "python3"
    interpreter.write_text("#!/usr/bin/env bash\nexit 0\n")
    interpreter.chmod(0o644)
    monkeypatch.setattr(run_eval, "GRM_VENV_PYTHON", interpreter)
    output_dir = tmp_path / "verifier"
    output_dir.mkdir()

    status, data = launch(bundle, submission, output_dir)

    assert status == "error"
    assert data["grm_error"].startswith("GRM grader could not be started:")


# --------------------------------------------------------------------------------------------
# The veto gate
# --------------------------------------------------------------------------------------------


def test_the_gate_zeroes_a_reward_that_fails_the_veto_criterion():
    """A non-compliant optimization voids the score while the measured value stays auditable."""
    gated = run_eval._apply_grm_gate(
        {"reward": 1.37, "performance_score": 1.37, run_eval.GRM_VETO_REWARD_KEY: 0.0}
    )

    assert gated["reward"] == 0.0
    assert gated["reward_before_grm_gate"] == 1.37
    assert gated["grm_gate_failed"] == run_eval.GRM_VETO_REWARD_KEY
    assert gated["performance_score"] == 1.37


def test_the_gate_treats_an_integer_zero_as_a_failure():
    """Judges report binary criteria as 0 or 1, in either numeric type."""
    gated = run_eval._apply_grm_gate({"reward": 1.0, run_eval.GRM_VETO_REWARD_KEY: 0})

    assert gated["reward"] == 0.0
    assert gated["grm_gate_failed"] == run_eval.GRM_VETO_REWARD_KEY


def test_the_gate_records_a_zero_baseline_when_no_reward_was_computed():
    """reward_before_grm_gate is always present after a veto, even with nothing to preserve."""
    gated = run_eval._apply_grm_gate({run_eval.GRM_VETO_REWARD_KEY: 0.0})

    assert gated == {
        run_eval.GRM_VETO_REWARD_KEY: 0.0,
        "reward": 0.0,
        "reward_before_grm_gate": 0.0,
        "grm_gate_failed": run_eval.GRM_VETO_REWARD_KEY,
    }


@pytest.mark.parametrize(
    "rewards",
    [
        {"reward": 1.21},
        {"reward": 1.21, "grm_transferable_infra_optimization": 1.0},
        {"reward": 1.21, "grm_error": "endpoint refused"},
        {"reward": 1.21, "grm_succ_quality": 0.0},
        {"reward": 1.21, "grm_transferable_infra_optimization": 0.5},
    ],
)
def test_the_gate_leaves_every_other_outcome_untouched(rewards):
    """Only a failed veto criterion gates; an unjudged, errored, or merely low score does not.

    grm_succ_quality is the aggregate of the rubric, not a veto criterion, so a zero there must
    not void a run on its own.
    """
    assert run_eval._apply_grm_gate(dict(rewards)) == rewards


def test_the_gate_key_matches_the_rubric_the_judge_scores():
    """The standalone gate must veto on exactly the criteria the shipped rubric declares.

    verify/grading/grm.py derives the veto keys from succ_quality.toml, while run_eval.py names
    its key as a constant: standalone evaluations run under the engine image interpreter, which
    is not guaranteed to read TOML. This case is what keeps the two from drifting apart.
    """
    assert grm.veto_criteria() == (run_eval.GRM_VETO_REWARD_KEY,)


@pytest.mark.parametrize(
    "rewards",
    [
        {"reward": 1.21, "grm_transferable_infra_optimization": 0.0},
        {"reward": 1.21, "grm_transferable_infra_optimization": 1.0},
        {"grm_transferable_infra_optimization": 0.0},
        {"reward": 1.21},
        {"reward": 1.21, "grm_error": "endpoint refused"},
    ],
)
def test_the_gate_agrees_with_the_harbor_verifier(rewards):
    """Standalone and Harbor runs of the same submission have to reach the same gated reward."""
    assert run_eval._apply_grm_gate(dict(rewards)) == grm.apply_gate(dict(rewards))
