"""Unit tests for the Modal-path wiring of the GRM verifier funnel: step budgets and infrastructure receipts.

Six properties are covered:
  - the phase budget the funnel enforces equals the deadline Harbor itself derives for a step
    verifier, so `verifier/phases` records the real deadline instead of an optimistic copy; every
    Modal run is a step verifier, because schemas/run_config.py emits a single `optimize` step;
  - a step name absent from the task contract is named, instead of surfacing as a bare StopIteration;
  - a call without a Harbor trial configuration records an unbounded phase instead of inventing one;
  - a budget that resolves to zero is refused rather than silently entered;
  - an infrastructure failure leaves an infrastructure-error.json receipt, never writes reward.json
    and never reaches the judge, while a candidate controller exit stays a candidate failure;
  - verify/README.md names every field and status those two receipts carry.

Example: PYTHONPATH=. python -m unittest tests.test_grm_verifier_wiring
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harbor.models.task.config import StepConfig, VerifierConfig as TaskVerifierConfig  # noqa: E402
from harbor.models.trial.config import (  # noqa: E402
    TaskConfig,
    TrialConfig,
    VerifierConfig as TrialVerifierConfig,
)
from harbor.models.trial.paths import TrialPaths  # noqa: E402
from harbor.trial.multi_step import MultiStepTrial  # noqa: E402
from harbor.trial.trial import Trial  # noqa: E402

from verify.delivery.patch_eval import (  # noqa: E402
    ControllerExitError,
    ForeignPortOwner,
    PortProbeError,
    ServiceEndpointError,
    ServiceNotListening,
)
from verify.grading import grm  # noqa: E402
from verify.grading import phase_budget  # noqa: E402
from verify.grading.grm_verifier import GrmGradedVerifier, VerifyOutcome  # noqa: E402
from verify.grading.service_liveness import ServiceExitedError, ServiceProbeError  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
# The guide section this round's receipts are described in.
_GUIDE_HEADING = "## Verifier phases and infrastructure receipts"
# Written while a phase is open, so it is not one of the terminal statuses the guide lists.
_IN_FLIGHT_STATUS = "RUNNING"

# The step name schemas/run_config.py:step_files() emits for every compiled Modal task.
_STEP = "optimize"

# Each case is derived twice: once by Harbor's own step verifier code and once by the funnel.
_BUDGET_CASES = (
    {"label": "the step budget replaces the task default", "task_sec": 100.0, "step_sec": 50.0, "expect": 50.0},
    {"label": "the task default applies when the step declares none", "task_sec": 100.0, "step_sec": None,
     "expect": 100.0},
    {"label": "a trial override outranks the step budget", "task_sec": 100.0, "step_sec": 50.0, "override": 8.0,
     "expect": 8.0},
    {"label": "the max cap truncates the step budget", "task_sec": 100.0, "step_sec": 50.0, "cap": 30.0,
     "expect": 30.0},
    {"label": "the verifier multiplier scales the capped budget", "task_sec": 100.0, "step_sec": 50.0, "cap": 30.0,
     "multiplier": 4.0, "verifier_multiplier": 0.5, "expect": 15.0},
    {"label": "the trial multiplier applies when no verifier multiplier is set", "task_sec": 100.0, "step_sec": 50.0,
     "multiplier": 3.0, "expect": 150.0},
)

_INFRASTRUCTURE_ERRORS = (ServiceEndpointError, ServiceNotListening, PortProbeError, ForeignPortOwner,
                          ServiceExitedError, ServiceProbeError)


class _StubVerifier(GrmGradedVerifier):
    """Funnel subclass fed only trial_paths and a preset outcome or failure (bypasses the BaseVerifier deps)."""

    def __init__(self, trial_paths: TrialPaths, outcome: VerifyOutcome | BaseException) -> None:
        self.trial_paths = trial_paths
        self._outcome = outcome
        self.step_name = None

    async def _verify_impl(self) -> VerifyOutcome:
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome


def _step(step_sec: float | None):
    """One declared step; the installed model forbids a null timeout, which both guards still handle."""
    if step_sec is None:
        return SimpleNamespace(name=_STEP, verifier=SimpleNamespace(timeout_sec=None))
    return StepConfig(name=_STEP, verifier=TaskVerifierConfig(timeout_sec=step_sec))


def _task(task_sec: float, step) -> SimpleNamespace:
    return SimpleNamespace(config=SimpleNamespace(verifier=TaskVerifierConfig(timeout_sec=task_sec), steps=[step]))


def _trial(case: dict) -> TrialConfig:
    return TrialConfig(
        task=TaskConfig(path=Path("/fixture")),
        verifier=TrialVerifierConfig(override_timeout_sec=case.get("override"), max_timeout_sec=case.get("cap")),
        timeout_multiplier=case.get("multiplier", 1.0),
        verifier_timeout_multiplier=case.get("verifier_multiplier"),
    )


def _harbor_budget(task: SimpleNamespace, trial: TrialConfig, step) -> float:
    """Derive the deadline through Harbor's own step verifier code instead of a reimplementation."""
    holder = SimpleNamespace(task=task, config=trial)
    holder._resolve_timeout_sec = Trial._resolve_timeout_sec.__get__(holder)
    return MultiStepTrial._step_verifier_timeout_sec.__get__(holder)(step)


class _FunnelCase(unittest.IsolatedAsyncioTestCase):
    def _verifier(self, outcome: VerifyOutcome | BaseException, *, step_name: str | None = None,
                  task: SimpleNamespace | None = None) -> _StubVerifier:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        trial_paths = TrialPaths(trial_dir=Path(tmp.name))
        trial_paths.mkdir()
        verifier = _StubVerifier(trial_paths, outcome)
        verifier.step_name = step_name
        verifier.task = task
        return verifier

    @staticmethod
    def _phase_records(verifier: _StubVerifier) -> list[dict]:
        return [json.loads(path.read_text()) for path in (verifier.trial_paths.verifier_dir / "phases").glob("*.json")]

    @staticmethod
    def _scored_outcome() -> VerifyOutcome:
        return VerifyOutcome(rewards={"reward": 1.0}, patch_path=Path("/nonexistent/patch"),
                             metadata_path=Path("/nonexistent/meta"))


class StepBudgetTest(_FunnelCase):
    """The verifier deadline a Modal step run enforces, and the two ways it refuses to guess one."""

    async def test_budget_matches_harbor_step_verifier_derivation(self) -> None:
        for case in _BUDGET_CASES:
            with self.subTest(case["label"]):
                step = _step(case["step_sec"])
                task, trial = _task(case["task_sec"], step), _trial(case)
                self.assertEqual(_harbor_budget(task, trial, step), case["expect"],
                                 "Harbor changed its step verifier deadline; re-mirror GrmGradedVerifier.verify")
                verifier = self._verifier(self._scored_outcome(), step_name=_STEP, task=task)
                verifier.trial_paths.config_path.write_text(trial.model_dump_json())
                with patch.object(grm, "grade_best_effort", return_value={}):
                    await verifier.verify()
                records = self._phase_records(verifier)
                self.assertEqual([record["budget_sec"] for record in records], [case["expect"]])
                self.assertEqual(records[0]["status"], "COMPLETED")

    async def test_undeclared_step_is_named(self) -> None:
        """A step name the task contract does not declare must not surface as a bare StopIteration."""
        task = _task(100.0, _step(50.0))
        verifier = self._verifier(self._scored_outcome(), step_name="benchmark", task=task)
        verifier.trial_paths.config_path.write_text(_trial({}).model_dump_json())
        with patch.object(grm, "grade_best_effort", return_value={}) as judged:
            with self.assertRaisesRegex(ValueError, "not declared in the task contract: benchmark"):
                await verifier.verify()
        self.assertEqual(judged.call_count, 0)
        self.assertFalse((verifier.trial_paths.verifier_dir / "reward.json").exists())

    async def test_absent_trial_config_leaves_the_phase_unbounded(self) -> None:
        """A standalone call without a Harbor trial config records no deadline rather than inventing one."""
        verifier = self._verifier(self._scored_outcome())
        with patch.object(grm, "grade_best_effort", return_value={}):
            await verifier.verify()
        records = self._phase_records(verifier)
        self.assertIsNone(records[0]["budget_sec"])
        self.assertIsNone(records[0]["deadline_at_unix"])
        self.assertEqual(records[0]["status"], "COMPLETED")

    async def test_zero_budget_is_refused_before_scoring(self) -> None:
        """A multiplier of zero resolves to no time at all; the funnel must say so instead of entering the phase."""
        task = _task(100.0, _step(50.0))
        verifier = self._verifier(self._scored_outcome(), step_name=_STEP, task=task)
        verifier.trial_paths.config_path.write_text(_trial({"multiplier": 0.0}).model_dump_json())
        with patch.object(grm, "grade_best_effort", return_value={}) as judged:
            with self.assertRaisesRegex(ValueError, "positive and finite"):
                await verifier.verify()
        self.assertEqual(judged.call_count, 0)
        self.assertFalse((verifier.trial_paths.verifier_dir / "phases").exists())
        self.assertFalse((verifier.trial_paths.verifier_dir / "reward.json").exists())


class InfrastructureReceiptTest(_FunnelCase):
    """An infrastructure failure is reported as one, never as a zero score."""

    async def test_every_infrastructure_error_leaves_a_receipt_and_no_reward(self) -> None:
        for error in _INFRASTRUCTURE_ERRORS:
            with self.subTest(error.__name__):
                failure = error("serve endpoint never answered")
                verifier = self._verifier(failure)
                with patch.object(grm, "grade_best_effort", return_value={}) as judged:
                    with self.assertRaises(error) as caught:
                        await verifier.verify()
                # The original failure reaches Harbor, so the trial is not recorded as a scored attempt.
                self.assertIs(caught.exception, failure)
                self.assertEqual(judged.call_count, 0)
                root = verifier.trial_paths.verifier_dir
                receipt = json.loads((root / "infrastructure-error.json").read_text())
                self.assertEqual(receipt["schema"], "verifier-infrastructure-error/1")
                self.assertEqual(receipt["status"], "INFRA_ERROR")
                # The concrete subclass is kept: a foreign port owner and a dead service need different triage.
                self.assertEqual(receipt["error_type"], error.__name__)
                self.assertEqual(receipt["error"], "serve endpoint never answered")
                self.assertEqual(receipt["responsibility"], "undetermined")
                self.assertFalse(receipt["automatic_retry"])
                self.assertFalse((root / "reward.json").exists())
                records = self._phase_records(verifier)
                self.assertEqual([record["status"] for record in records], ["FAILED"])
                self.assertEqual(records[0]["error_type"], error.__name__)

    async def test_controller_exit_stays_a_candidate_failure(self) -> None:
        """A launch wrapper the candidate broke is scored by verify/inference/infer_verifier.py, not excused here."""
        failure = ControllerExitError("launch.sh exited with rc=1")
        verifier = self._verifier(failure)
        with patch.object(grm, "grade_best_effort", return_value={}):
            with self.assertRaises(ControllerExitError):
                await verifier.verify()
        root = verifier.trial_paths.verifier_dir
        self.assertFalse((root / "infrastructure-error.json").exists())
        self.assertFalse((root / "reward.json").exists())


class ReceiptDocumentationTest(_FunnelCase):
    """The guide is the only place a reviewer learns what these two receipts mean; keep it bound to the source."""

    @staticmethod
    def _section() -> str:
        guide = (_REPO / "verify" / "README.md").read_text()
        body = guide.split(_GUIDE_HEADING, 1)[1]
        return body.split("\n## ", 1)[0]

    @staticmethod
    def _status_literals(module) -> set[str]:
        """Every all-caps string constant the module writes into a record."""
        tree = ast.parse(Path(module.__file__).read_text())
        return {node.value for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)
                and node.value.replace("_", "").isalpha() and node.value.isupper()}

    async def test_the_guide_names_every_receipt_field_and_status(self) -> None:
        verifier = self._verifier(ServiceExitedError("serve exited"))
        with patch.object(grm, "grade_best_effort", return_value={}):
            with self.assertRaises(ServiceExitedError):
                await verifier.verify()
        receipt = json.loads((verifier.trial_paths.verifier_dir / "infrastructure-error.json").read_text())
        section = self._section()
        # A phase that ends on this failure carries the error fields too, so one record covers them all.
        phase_record = self._phase_records(verifier)[0]
        self.assertEqual(phase_record["status"], "FAILED")
        for receipt_name, fields in ((receipt["schema"], receipt), (phase_record["schema"], phase_record)):
            for field in fields:
                with self.subTest(receipt=receipt_name, field=field):
                    self.assertIn(f"`{field}`", section)
        self.assertIn(f"`{receipt['schema']}`", section)
        self.assertIn(f"`{receipt['status']}`", section)
        self.assertIn(f"`{phase_record['schema']}`", section)
        for status in self._status_literals(phase_budget) - {_IN_FLIGHT_STATUS}:
            with self.subTest(status):
                self.assertIn(f"`{status}`", section)
        self.assertNotIn(f"`{_IN_FLIGHT_STATUS}`", section)


if __name__ == "__main__":
    unittest.main()
