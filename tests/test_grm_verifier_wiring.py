"""Unit tests for the Modal-path wiring of the GRM verifier funnel: step budgets and infrastructure receipts.

Twelve properties are covered:
  - `test_budget_matches_harbor_step_verifier_derivation`: the phase budget the funnel enforces
    equals the deadline Harbor itself derives for a step verifier, so `verifier/phases` records the
    real deadline instead of an optimistic copy; every Modal run is a step verifier, because
    schemas/run_config.py emits a single `optimize` step;
  - `test_undeclared_step_is_named`: a step name absent from the task contract is named, instead of
    surfacing as a bare StopIteration;
  - `test_absent_trial_config_leaves_the_phase_unbounded`: a call without a Harbor trial
    configuration records an unbounded phase instead of inventing one;
  - `test_zero_budget_is_refused_before_scoring`: a budget that resolves to zero is refused rather
    than silently entered;
  - `InfrastructureReceiptTest`: an infrastructure failure leaves an infrastructure-error.json
    receipt, never writes reward.json and never reaches the judge, while a candidate controller exit
    stays a candidate failure;
  - `test_the_guide_names_every_receipt_field_and_status`: verify/README.md names every field and
    status those two receipts carry;
  - `test_the_field_tables_list_exactly_the_fields_these_receipts_carry`: its field tables list
    exactly those fields and nothing else, read against the union over every way the work a receipt
    describes can end and against the statements that write the record;
  - `test_the_field_tables_name_the_statuses_a_record_ends_on_and_not_one_it_only_opens_with`: the
    statuses a table lists are the ones a record ends on, never one it only opens with;
  - `test_the_status_a_phase_receipt_only_declares_is_the_one_it_carries_while_open`: the half of
    that reading a status falls in - first written against updated to - is the half the phases
    themselves put it in, so the statuses the prose and the tables are held to cannot drift from the
    records a trial leaves;
  - `test_every_phase_the_guide_names_is_one_some_route_really_opens`: every phase this guide names
    in a sentence is one some route really opens, and the trial-wide phase the funnel itself opens is
    named, so a renamed phase cannot leave the prose stale;
  - `test_every_artifact_the_guide_names_is_one_a_verifier_still_writes`: every record its sentences
    send an operator to is one the verification tree or the adapters it drives still write, so a
    renamed receipt cannot leave the prose naming a file no trial has;
  - and `test_the_phase_field_lists_literal_labels_a_receipt_can_carry`: the field holding that name
    lists literal labels a receipt can carry, recorded where the guide sends an operator looking,
    with the teardown shape the `cleanup` field describes.

Example: PYTHONPATH=. python -m unittest tests.test_grm_verifier_wiring
"""

from __future__ import annotations

import asyncio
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

from tests.guide_tables import Guide, artifact_names, opened_phases, phases, receipt  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
# The guide section this round's receipts are described in.
_GUIDE_HEADING = "## Verifier phases and infrastructure receipts"
_GUIDE = Guide("verify/README.md")
_GUIDE_SECTION = _GUIDE_HEADING.removeprefix("## ")
# The other section of this guide that names a phase, by the contract field budgeting it.
_PREFLIGHT_SECTION = "Optional network preflight"

# The funnel itself, which opens the one trial-wide phase every other phase of a run is nested in.
_FUNNEL = "verify/grading/grm_verifier.py"
# Every module of the verification tree. This guide covers the whole tree, so a phase it names in a
# sentence may be opened by either route's verifier or by the funnel both of them extend.
_ROUTE = tuple(sorted(str(path.relative_to(_REPO)) for path in (_REPO / "verify").rglob("*.py")))
# Every module that can put a name in a run's own tree: the verification tree above, and the
# platform adapters it drives, which create the job and trial directories a run's output is
# collected into. A name this guide gives is resolved against these and against nothing else,
# because a tool or a test fixture spelling the same name would otherwise answer for a file no
# verifier writes.
_WRITERS = _ROUTE + tuple(
    sorted(str(path.relative_to(_REPO)) for path in (_REPO / "harbor_envs").rglob("*.py")))
# Where the guide sends an operator for these records, as the call sites spell that directory.
_PHASE_DIRECTORY = "self.trial_paths.verifier_dir / 'phases'"

# The two receipts that section describes, each with the module whose statements write it.
_PHASE_RECEIPT = ("verify/grading/phase_budget.py", "verifier-phase/1")
_INFRA_RECEIPT = (_FUNNEL, "verifier-infrastructure-error/1")
# The label of the record read before its phase ended, which is the one shape that carries a status
# no finished receipt can: what an operator reads while the trial is still running.
_WHILE_OPEN = "still open"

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

    async def _every_phase_shape(self) -> dict[str, dict]:
        """Drive one phase per way a phase can end, and return the record each one left.

        The record is rewritten when the phase ends, so which keys it carries depends on how that
        happened: an unfinished phase carries the exception fields, a phase that asked for no
        budget carries no deadline, and a phase still open carries neither its timings nor a
        terminal status. The union over these is what the field table is held against.
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root, found = Path(tmp.name), {}

        def left(label: str) -> dict:
            """Return the record one phase left behind, read where that phase wrote it."""
            return json.loads(next((root / label).glob("*.json")).read_text())

        async with phase_budget.phase(root / "completed", "bounded", 30):
            found[_WHILE_OPEN] = left("completed")
        found["completed inside its budget"] = left("completed")
        async with phase_budget.phase(root / "unbounded", "unbounded"):
            pass
        found["unbounded"] = left("unbounded")
        async with phase_budget.phase(root / "cleanup", "serve-teardown", 30, cleanup=True):
            pass
        found["a cleanup phase"] = left("cleanup")
        with self.assertRaises(RuntimeError):
            async with phase_budget.phase(root / "failed", "driver", 30):
                raise RuntimeError("the trusted driver died")
        found["failed"] = left("failed")
        with self.assertRaises(TimeoutError):
            async with phase_budget.phase(root / "timed-out", "readiness", .02):
                await asyncio.sleep(10)
        found["timed out"] = left("timed-out")
        ready = asyncio.Event()

        async def watched() -> None:
            async with phase_budget.phase(root / "cancelled", "artifact", 30):
                ready.set()
                await asyncio.sleep(10)

        job = asyncio.create_task(watched())
        await ready.wait()
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await job
        found["cancelled"] = left("cancelled")
        return found

    async def _infrastructure_shape(self) -> dict:
        """Return the one receipt an infrastructure failure leaves; the funnel writes it once."""
        verifier = self._verifier(ServiceProbeError("no rank answered the probe"))
        with patch.object(grm, "grade_best_effort", return_value={}):
            with self.assertRaises(ServiceProbeError):
                await verifier.verify()
        return json.loads((verifier.trial_paths.verifier_dir / "infrastructure-error.json").read_text())

    async def _observed(self) -> dict[str, dict[str, dict]]:
        """Return the records of both receipts, by schema and by the path that produced each one."""
        return {_PHASE_RECEIPT[1]: await self._every_phase_shape(),
                _INFRA_RECEIPT[1]: {"an infrastructure failure": await self._infrastructure_shape()}}

    async def test_the_field_tables_list_exactly_the_fields_these_receipts_carry(self) -> None:
        """A field table is where a reviewer learns what a receipt holds, so it is read both ways: a
        field no row lists is undocumented, and a row listing a field nothing writes is stale.

        Neither direction can be measured against a single record, because the keys depend on how
        the work ended. The table is therefore held against the union over every path driven here,
        and that union is held against the statements that write the record: a field written on a
        path nobody drove reports as missing from the union instead of passing as documented, which
        is what keeps the enumeration honest as the receipt grows.
        """
        tables, records = _GUIDE.field_tables(_GUIDE_SECTION), await self._observed()
        for module, schema in (_PHASE_RECEIPT, _INFRA_RECEIPT):
            with self.subTest(schema):
                written = receipt(module, schema)
                observed = {field for record in records[schema].values() for field in record}
                self.assertEqual(observed, set(written.fields()),
                                 f"{module} writes a {schema} field no path driven here produces; "
                                 "drive that path or stop writing the field")
                self.assertEqual(set(tables[schema].fields()), set(written.fields()),
                                 f"{_GUIDE.path} must list exactly the {schema} fields {module} writes")

    async def test_the_field_tables_name_the_statuses_a_record_ends_on_and_not_one_it_only_opens_with(
            self) -> None:
        """A status list is read against the paths too, because a status a record only carries while
        it is open describes an unfinished trial: documenting it alongside the terminal ones would
        offer a verdict for a receipt that has not reached one. Which status that is comes from the
        writer rather than from a name held here, so a receipt written once - the infrastructure
        error, whose status is also its verdict - is read without an exception for it.
        """
        tables, records = _GUIDE.field_tables(_GUIDE_SECTION), await self._observed()
        section = self._section()
        for module, schema in (_PHASE_RECEIPT, _INFRA_RECEIPT):
            with self.subTest(schema):
                written = receipt(module, schema)
                ended = {record["status"] for path, record in records[schema].items()
                         if path != _WHILE_OPEN}
                self.assertEqual(set(tables[schema].stated["status"]), ended,
                                 f"{_GUIDE.path} must list exactly the {schema} statuses a finished "
                                 "receipt reports")
                for status in written.literals("status") - ended:
                    with self.subTest(status):
                        self.assertNotIn(f"`{status}`", section,
                                         f"{status} is only carried while a {schema} record is open")

    async def test_the_status_a_phase_receipt_only_declares_is_the_one_it_carries_while_open(
            self) -> None:
        """The split the cases above and below read a status by - what the record is first written
        with against what it is updated to - is held against the phases themselves, so it cannot
        drift from what a trial really leaves behind.

        Reading the writer is what lets those cases state the terminal statuses of a receipt without
        driving every path to each of them, and nothing else says the halves land where they claim:
        a module whose terminal statuses moved into the opening literal would describe a running
        phase as finished, and every assertion built on the halves would go on passing.
        """
        records, written = await self._every_phase_shape(), receipt(*_PHASE_RECEIPT)
        self.assertEqual(written.only_declared("status"), {records[_WHILE_OPEN]["status"]},
                         f"{_PHASE_RECEIPT[0]} must open a phase on the status it only declares")
        self.assertEqual(written.updated_to("status"),
                         {record["status"] for label, record in records.items()
                          if label != _WHILE_OPEN},
                         f"{_PHASE_RECEIPT[0]} must end a phase on a status it is updated to")

    async def test_the_guide_names_every_receipt_field_and_status(self) -> None:
        """The prose of the section is held to the receipts as well as its tables are: a reviewer
        who meets a status while reading it must find that status named, and the one a phase carries
        only while it is open must appear nowhere, because naming it beside the terminal ones would
        offer a verdict for a trial that has not reached one.

        Which status that is comes from the statements writing the record - the terminal ones are
        what it is updated to, the unfinished shape is what it is only first written with - rather
        than from a name held here or from every all-caps constant the module happens to carry, a
        reading that would demand the guide name an environment variable. That the record really is
        rewritten is asserted before the halves are used: were it written once, the terminal half
        would empty out and every assertion over it would pass without reading anything.
        """
        verifier = self._verifier(ServiceExitedError("serve exited"))
        with patch.object(grm, "grade_best_effort", return_value={}):
            with self.assertRaises(ServiceExitedError):
                await verifier.verify()
        infra_record = json.loads(
            (verifier.trial_paths.verifier_dir / "infrastructure-error.json").read_text())
        section = self._section()
        # A phase that ends on this failure carries the error fields too, so one record covers them all.
        phase_record = self._phase_records(verifier)[0]
        self.assertEqual(phase_record["status"], "FAILED")
        for receipt_name, fields in ((infra_record["schema"], infra_record),
                                     (phase_record["schema"], phase_record)):
            for field in fields:
                with self.subTest(receipt=receipt_name, field=field):
                    self.assertIn(f"`{field}`", section)
        self.assertIn(f"`{infra_record['schema']}`", section)
        self.assertIn(f"`{infra_record['status']}`", section)
        self.assertIn(f"`{phase_record['schema']}`", section)
        written = receipt(*_PHASE_RECEIPT)
        in_flight, terminal = written.only_declared("status"), written.updated_to("status")
        self.assertEqual(len(in_flight), 1,
                         f"{_PHASE_RECEIPT[0]} must state one status while a phase is open")
        self.assertTrue(terminal, f"{_PHASE_RECEIPT[0]} no longer rewrites the status of a phase")
        for status in terminal:
            with self.subTest(status=status):
                self.assertIn(f"`{status}`", section)
        for status in in_flight:
            with self.subTest(status=status):
                self.assertNotIn(f"`{status}`", section)


class PhaseNameDocumentationTest(unittest.TestCase):
    """The phase names this guide gives are what an operator matches a receipt against, and no table
    of this guide tabulates them, so they are held against the calls that open them instead."""

    def test_every_phase_the_guide_names_is_one_some_route_really_opens(self) -> None:
        """A sentence naming a phase is the only place this guide states that label, so renaming the
        phase leaves the sentence pointing at a receipt no trial has, with no row anywhere to go
        stale. The whole verification tree is read, because this guide covers the whole tree: the
        funnel opens the phase a run is wrapped in, each route's verifier opens its own.
        """
        opened = opened_phases(_ROUTE)
        self.assertTrue(opened, "no module of the verification tree opens a phase any more")
        named = _GUIDE.phase_names(_GUIDE_SECTION) | _GUIDE.phase_names(_PREFLIGHT_SECTION)
        self.assertFalse(sorted(named - set(opened)),
                         f"{_GUIDE.path} names a phase no module of the tree opens: "
                         f"{sorted(named - set(opened))}")
        # The phase every other one inherits its deadline from is the one this section exists to
        # explain, so the section has to name it - and by the label the funnel really opens, read
        # off that module rather than spelled out here.
        wrapping = {found.label for found in phases(_FUNNEL)}
        self.assertEqual(len(wrapping), 1,
                         f"{_FUNNEL} must open the one trial-wide phase a nested budget is bounded by")
        self.assertIn(wrapping.pop(), _GUIDE.phase_names(_GUIDE_SECTION),
                      f"{_GUIDE.path} must name the phase the whole run is wrapped in")

    def test_the_phase_field_lists_literal_labels_a_receipt_can_carry(self) -> None:
        """The field holding the name is documented by example, so each example has to be a value a
        receipt really carries: a family spelling such as `<profile>-driver` is how a guide
        tabulates the phases a branch opens, not something an operator can match a record against.
        The examples also have to cover the teardown shape, because the `cleanup` field below them
        is explained in terms of it, and each has to be recorded where the section sends an operator
        looking.
        """
        opened = opened_phases(_ROUTE)
        listed = _GUIDE.field_tables(_GUIDE_SECTION)[_PHASE_RECEIPT[1]].stated["phase"]
        self.assertGreater(len(listed), 1,
                           f"{_GUIDE.path} documents the phase name by example, so it must give more "
                           "than one")
        stale = [name for name in listed if name not in opened]
        self.assertFalse(stale, f"{_GUIDE.path} gives a phase name no module of the tree opens: {stale}")
        families = [name for name in listed if "<" in name]
        self.assertFalse(families,
                         f"{_GUIDE.path} gives a family spelling as a value a receipt carries: {families}")
        self.assertTrue(any(found.cleanup for name in listed for found in opened[name]),
                        f"{_GUIDE.path} explains `cleanup` with a teardown phase, so the names beside "
                        "it must include one")
        recorded = {found.directory for name in listed for found in opened[name]}
        self.assertEqual(recorded, {_PHASE_DIRECTORY},
                         f"{_GUIDE.path} sends an operator to the trial's own phase directory, so every "
                         f"name it gives must be recorded there: {sorted(recorded)}")


class ArtifactNameDocumentationTest(unittest.TestCase):
    """This guide is where an operator looks up what a verifier leaves behind, and it gives those
    names in sentences rather than in a table, so they are held against the names still written."""

    def test_every_artifact_the_guide_names_is_one_a_verifier_still_writes(self) -> None:
        """A sentence naming a receipt - the record a failed phase leaves, the log a clean benchmark
        tails, the directory a branch collects its evidence in - is the only place this guide states
        that name, so renaming the file in the code leaves the sentence sending an operator to a file
        no trial has, with no row anywhere to go stale. Each name is read against what the tree still
        spells, segment by segment, with the branch, the profile or the record's own id standing
        where the code interpolates it.
        """
        names = artifact_names(_WRITERS)
        read = _GUIDE.prose_artifacts()
        self.assertGreaterEqual(len(read), 13,
                                f"{_GUIDE.path} must keep naming the records a verifier leaves behind")
        for token in read:
            unwritten = names.unwritten(token)
            self.assertFalse(unwritten,
                             f"{_GUIDE.path} names {token!r} in a sentence, but no module of the tree "
                             f"writes {', '.join(unwritten)}; name the file a run really produces, or "
                             "drop the name rather than leaving one nothing writes")


if __name__ == "__main__":
    unittest.main()
