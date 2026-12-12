"""Offline checks that the training route guide stays bound to the route it documents.

A route guide rots in five ways: the run configuration it publishes stops compiling, the contract
facts it tabulates drift away from `task.yaml`, the messages it promises in its troubleshooting
table are reworded in the code, a failure moves between being raised and being recorded without the
guide following, and a new rejection reaches an operator with no row at all. Each is checked here
against the real compiler, the real contracts, and the real modules, so the guide cannot describe a
route the repository no longer has.

Six modules are held in the last direction as well. Four because this table covers them
completely: the offline compiler, whose every refusal is a verdict on the configuration a caller
wrote, the RL performance contract, whose every rejection has a row, and the two modules both
routes drive - the liveness check, and the delivery helpers that ship trusted code into a job,
start the patched service, and poll the detached drivers. The shared pair is read on the subset
this route reaches - the names its verifier imports, and whatever those call. A shared module read
whole would owe this guide rows for failures only the inference route can produce, and would credit
a row quoting the fixed part of a message with the longer message of a branch this route never
runs. The fifth is the host verifier itself, held on the kind of rejection a row can act on: every
failure of a run it reports has a row, while a verdict it passes on the contract it was handed is
step 3's to report and is owed none. The sixth is the multimodal SFT renderer, split the same way:
every record it refuses to train on has a row, because the fix is on the frozen dataset, while the
disagreements it finds between two descriptions of one sample are verdicts on the staged asset that
this table documents in part.
Each quote is also read against the texts of the whole module, so a row cut down to a piece every
branch builds is reported rather than credited with whichever rejection no longer row claimed.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import get_type_hints

import pytest
import yaml

from schemas.build import load_yaml
from schemas.run_config import prepare_run
from tests.delivery_rejections import (
    DELIVERY,
    NOT_A_RUN_FAILURE,
    assert_classified,
    route_run_failures,
)
from tests.guide_tables import (
    ROOT,
    Coverage,
    Guide,
    coverage,
    imported_names,
    raised_texts,
    reachable_rejections,
    rejections,
    returned_texts,
    unexplained,
)
from verify.grading import service_liveness
from verify.training.sft import sft_multimodal
from verify.training.train_verifier import _build_rewards, _exec_failure

GUIDE = Guide("docs/training.md")
VERIFIER = "verify/training/train_verifier.py"
# The host verifier's own factory for a failed remote command. Like the exception the delivery
# helpers select from remote evidence, it fails a run only while the class it builds is one.
EXEC_FAILURE = "_exec_failure"
# What the host verifier ends a trial over: an artifact the trial never collected, a topology the
# platform did not grant, a remote command that failed, a driver that exited nonzero, and a gate
# verdict the harness still owes a retry. Each leaves evidence beside the trial, so the table owes
# every one a row that says where to read it.
RUN_FAILURES = ("RuntimeError", "FileNotFoundError", EXEC_FAILURE)
# The rest, which the table is owed none of: a `ValueError` or a `TypeError` is a verdict on the
# compiled `tests/verifier-config.json` a task author wrote, or on a summary a trusted driver
# published into the trial, and the compiler reports it while loading that contract - before a
# cluster is held, which is the stage a row could send an operator to.
A_CONTRACT_VERDICT = ("ValueError", "TypeError")
RL_CONTRACT = "verify/training/rl/rl_performance_contract.py"
# The trusted renderer of the processor-rendered SFT branch, shipped into the job inside the same
# payload bundle as the driver that builds it.
MULTIMODAL = "verify/training/sft/sft_multimodal.py"
# The class that renderer defines for a record which cannot be supervised at all: it renders longer
# than `dataset.max_length`, or its last assistant turn adds no token to supervise. Whoever freezes
# a dataset catches the class to drop such a record, so a scored run meeting one means the frozen
# asset still holds a record the freezing step should have dropped - a fix on the dataset, which is
# what a row can say.
AN_UNTRAINABLE_RECORD = "UntrainableSample"
# The rest, which this table documents in part: a plain `ValueError` says two descriptions of one
# sample disagree - the pinned processor against the model directory, the frozen pixels against the
# tokens they expand into, a rebuilt request against the targets beside it - and is a verdict on the
# staged asset or on the trusted caller rather than on anything the run did.
A_SAMPLE_DISAGREEMENT = "ValueError"
# The compiler this route is selected by, and the shared entry point that selects it. Unlike the
# modules below it belongs to this route alone, so it is read whole rather than per entry point.
COMPILER = "schemas/training_run.py"
RUN_CONFIG = "schemas/run_config.py"
# The liveness check both routes drive. This guide owns the rows for the rejections this route's
# verifier can reach in it; docs/evaluation.md owns the rest. The delivery helpers, named by
# `DELIVERY`, are shared the same way, and their rejections are classified in one place for both
# guides because the split is a fact about the module rather than about either route.
LIVENESS = "verify/grading/service_liveness.py"
TASKS = ("train-mimo-7b-sft-fp8", "train-qwen3-4b-longctxgrpo")
YAML_FENCE = re.compile(r"^```yaml\n(.*?)^```", re.DOTALL | re.MULTILINE)
BACKTICKED = re.compile(r"`([^`]+)`")


def documented_run_config() -> dict:
    """Return the one run configuration the guide publishes, parsed from its YAML block."""
    fences = YAML_FENCE.findall(GUIDE.text())
    assert len(fences) == 1, "docs/training.md must publish exactly one run configuration"
    return yaml.safe_load(fences[0])


def documented_facts(scoring: dict) -> dict[str, str]:
    """Return the per-task requirements the guide tabulates, derived from one task contract."""
    experiments = scoring["experiments"]
    baseline = scoring["performance_baseline"]
    shared = {
        field: {profile[field] for profile in experiments.values()}
        for field in ("nodes", "gpus_per_node", "readiness_timeout_sec", "driver_timeout_sec")
    }
    uneven = sorted(field for field, values in shared.items() if len(values) != 1)
    assert not uneven, f"the guide states one value per task for each of: {uneven}"
    return {
        "Training kind": scoring["training_kind"],
        "Curve gate protocol": scoring["gate_policy"]["version"],
        "Nodes per experiment": str(shared["nodes"].pop()),
        "GPUs per node": str(shared["gpus_per_node"].pop()),
        "Gate driver": experiments["gate"]["driver"],
        "Performance driver": experiments["performance"]["driver"],
        "Readiness budget, seconds": str(shared["readiness_timeout_sec"].pop()),
        "Driver budget, seconds": str(shared["driver_timeout_sec"].pop()),
        # Printed at full precision: a rounded denominator in a guide is a different denominator.
        "Baseline denominator, step/hour": repr(baseline["steps_per_hour"]),
        "Timed steps behind the denominator": str(baseline["timed_step_count"]),
        "parallel_experiments": str(scoring.get("parallel_experiments", True)).lower(),
    }


def scoring_contract(task: str) -> dict:
    return load_yaml(ROOT / "tasks" / task / "task.yaml")["verifier"]["scoring"]


def test_requirements_table_matches_every_training_contract():
    """The guide publishes the topology, budgets, and denominator a caller plans a cluster around."""
    header, *body = GUIDE.tables("Task requirements")[0]
    assert [GUIDE.quoted(cell) for cell in header[1:]] == list(TASKS), \
        "the requirements table must have one column per training task, in a stable order"
    documented = {row[0].strip("`"): row[1:] for row in body}
    for column, task in enumerate(TASKS):
        expected = documented_facts(scoring_contract(task))
        assert set(documented) == set(expected), \
            "every requirements row must name a fact derived from the contracts"
        for label, value in expected.items():
            cell = documented[label][column]
            assert GUIDE.quoted(cell) == value, (
                f"docs/training.md: {task} {label} is documented as {GUIDE.quoted(cell)!r}, "
                f"but task.yaml declares {value!r}"
            )


def test_every_quoted_message_is_raised_by_the_module_the_guide_names():
    """A troubleshooting table is only useful while an operator can still find the message."""
    header, *body = GUIDE.tables("Troubleshooting")[0]
    assert header[:2] == ["Message", "Raised by"], \
        "the troubleshooting table must quote a message and name the module that raises it"
    assert len(body) >= 10, "the troubleshooting table must cover the named rejections of the route"
    for row in body:
        message, module = GUIDE.quoted(row[0]), GUIDE.quoted(row[1])
        source = ROOT / module
        assert source.is_file(), f"docs/training.md names an untracked module: {module}"
        assert message in source.read_text(), (
            f"docs/training.md quotes a message {module} no longer raises: {message!r}"
        )


def test_the_troubleshooting_table_only_claims_messages_that_really_abort_a_run():
    """A recorded breach in this table would send an operator looking for an exception that never
    comes: it leaves a scored result behind instead, so it belongs to the other table."""
    for message, module in GUIDE.failure_rows("Troubleshooting"):
        handed = returned_texts(module)
        assert not any(message in text for text in handed.recorded), (
            f"docs/training.md lists {message!r} as raised, but {module} records it as a "
            "contract failure; move the row to Performance contract failures"
        )
        assert not any(message in text for text in handed.unattributed), (
            f"docs/training.md lists {message!r} as raised, but {module} hands that text back in "
            "a shape tests/guide_tables.py cannot place; raise it, or hand it back from a function "
            "that promises a string so the row says how an operator reads it"
        )
        # A module may also hand a note back for a caller to interpolate into its own message,
        # which is how the absent log tail reaches an operator.
        assert any(message in text for text in [*raised_texts(module), *handed.note_texts()]), (
            f"docs/training.md quotes {message!r} as a message of {module}, but the module "
            "neither raises it nor returns it for a caller to raise"
        )


def test_every_recorded_failure_is_returned_by_the_module_the_guide_names():
    """The performance contracts report a breach by returning it, so an operator finds its text in
    `gate-result.json` rather than in a traceback. The table has to describe that, key for key."""
    header, *body = GUIDE.tables("Performance contract failures")[0]
    assert header[:2] == ["Failure", "Recorded by"], \
        "the table must quote a failure and name the module that records it"
    assert len(body) >= 10, \
        "the table must cover the breaches both performance contracts can record"
    verifier = (ROOT / VERIFIER).read_text()
    for message, module in GUIDE.failure_rows("Performance contract failures"):
        assert (ROOT / module).is_file(), f"docs/training.md names an untracked module: {module}"
        handed = returned_texts(module)
        assert not any(message in text for text in handed.unattributed), (
            f"docs/training.md quotes {message!r} as a failure {module} records, but the module "
            "hands that text back in a shape tests/guide_tables.py cannot place as a collected "
            "failure; collect it into the list of failures the contract returns"
        )
        assert any(message in text for text in handed.recorded), (
            f"docs/training.md quotes {message!r} as a failure {module} records, but the module "
            "no longer returns that text in a failure list"
        )
        assert not any(message in text for text in raised_texts(module)), (
            f"docs/training.md lists {message!r} as recorded, but {module} raises it; a raised "
            "message aborts the trial instead of being collected, so the row belongs to "
            "Troubleshooting"
        )
        # The list only exists because TrainVerifier folds these modules into it: one is imported
        # by name, the other is loaded out of the trusted payload bundle by file name.
        assert module == VERIFIER or Path(module).stem in verifier, (
            f"docs/training.md credits {module} with recording a performance contract failure, "
            f"but {VERIFIER} does not use it"
        )


def compiler_coverage() -> Coverage:
    """Return how the troubleshooting rows quoting the offline compiler divide its refusals.

    Read whole rather than per entry point, which the check below holds equal to the per-route
    reading: this module is not shared with the inference route, so every rejection it builds is
    one a caller of this route can produce. There is no second kind to leave out either, the way a
    delivery helper rejects the call a trusted caller built - the caller here is the operator, and
    each refusal names what in the configuration they wrote, or in the task path it selects, this
    route cannot grade, before any file of a snapshot exists.
    """
    return coverage([message for message, module in GUIDE.failure_rows("Troubleshooting")
                     if module == COMPILER], rejections(COMPILER))


def rl_coverage() -> Coverage:
    """Return how the troubleshooting rows quoting the RL contract divide its rejections.

    Read per `raise` rather than per literal, so a message assembled out of a fixed stem and a
    joiner is one rejection the stem covers - and a message built out of joiners alone, with no
    stem a row could quote, is one nothing covers.
    """
    return coverage([message for message, module in GUIDE.failure_rows("Troubleshooting")
                     if module == RL_CONTRACT], rejections(RL_CONTRACT))


def watched_service_exceptions() -> tuple[str, ...]:
    """Return the exceptions the shared liveness check raises about the service it is watching.

    They are the classes that module defines: each one is a failure of a run an operator triages
    from the trial, and every other rejection it builds is an invariant about the call it was
    handed, which no row of a route guide can act on. docs/evaluation.md holds that split itself -
    it names both sides and fails on a third kind - because both routes drive this check.
    """
    return tuple(name for name, kind in vars(service_liveness).items()
                 if isinstance(kind, type) and issubclass(kind, Exception)
                 and kind.__module__ == service_liveness.__name__)


def liveness_rows() -> list[str]:
    """Return the messages the troubleshooting table credits the shared liveness check with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == LIVENESS]


def liveness_coverage() -> Coverage:
    """Return how those rows divide the liveness rejections this route can reach.

    This route enters the check through the two names its verifier imports: the per-pod probe of
    every rank's launch state, and the watch it runs a driver under. The namespace probe that asks
    all ranks at once is the inference route's, and docs/evaluation.md documents its rejections -
    read per module instead, this table's `probe failed:` row would also be credited with the
    transport failure of a probe no training branch ever starts, so the row written for that probe
    could be deleted with nothing here to notice.
    """
    watched = watched_service_exceptions()
    assert watched, f"{LIVENESS} must keep an exception of its own for a watched service"
    entry_points = imported_names(VERIFIER, LIVENESS)
    assert entry_points, f"{VERIFIER} must drive {LIVENESS} for this guide to own any of its rows"
    return coverage(liveness_rows(),
                    [rejection for rejection in reachable_rejections(LIVENESS, entry_points)
                     if rejection.exception in watched])


def delivery_rows() -> list[str]:
    """Return the messages the troubleshooting table credits the shared delivery helpers with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == DELIVERY]


def delivery_coverage() -> Coverage:
    """Return how those rows divide the delivery rejections this route can reach.

    Scoped the same way as the liveness check, through the names this route's verifier imports: a
    training branch is launched, attested, and polled by these helpers, so every failure they
    report about it belongs here, while the helpers only the inference verifier calls stay in
    docs/evaluation.md. The classification of what counts as a failure of the run is shared, so a
    row cannot be credited with a rejection of the call a trusted caller built.
    """
    return coverage(delivery_rows(), route_run_failures(VERIFIER))


def verifier_rows() -> list[str]:
    """Return the messages the troubleshooting table credits this route's host verifier with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == VERIFIER]


def verifier_coverage() -> Coverage:
    """Return how those rows divide the failures of a run the host verifier reports.

    Scoped by the exception each `raise` builds rather than by an entry point, because this module
    is not shared with the inference route: what splits its rejections is not which caller reaches
    them but what each one is about. A failure of the run ends a trial that was already holding a
    cluster, and leaves an artifact or an exit code behind for a row to send an operator to; a
    verdict on the contract it was handed is reported while step 3 loads that contract, so the row
    an operator could act on is the compiler's, not this module's.
    """
    return coverage(verifier_rows(), [rejection for rejection in rejections(VERIFIER)
                                      if rejection.exception in RUN_FAILURES])


def verifier_attribution() -> Coverage:
    """Return the same rows read against every rejection the host verifier builds.

    The three readings below are measured over this instead of over the run failures alone: a row
    quoting the one contract verdict this table documents is credited with that verdict, rather
    than with nothing, so it is held to the same specificity as every other row instead of being
    reported as a second fix for a failure another row explains.
    """
    return coverage(verifier_rows(), rejections(VERIFIER))


def multimodal_rows() -> list[str]:
    """Return the messages the troubleshooting table credits the multimodal renderer with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == MULTIMODAL]


def multimodal_coverage() -> Coverage:
    """Return how those rows divide the records the renderer refuses to train on.

    Scoped by the exception each `raise` builds, like the host verifier and for the same reason:
    this module belongs to the SFT branches of this route alone, so what splits its rejections is
    not which caller reaches them but what each one is about. An entry point could not split it
    either - every function it exports is imported by a trusted module of this route, and both of
    these are built inside a renderer method rather than in one of those functions.
    """
    return coverage(multimodal_rows(), [rejection for rejection in rejections(MULTIMODAL)
                                        if rejection.exception == AN_UNTRAINABLE_RECORD])


def multimodal_attribution() -> Coverage:
    """Return the same rows read against every rejection the renderer builds.

    The three readings below are measured over this instead of over the untrainable records alone,
    for the reason the host verifier is: the rows quoting a disagreement this table documents in
    part are credited with that disagreement, rather than reported as a second fix for a record
    another row explains.
    """
    return coverage(multimodal_rows(), rejections(MULTIMODAL))


def completely_covered() -> dict[str, Coverage]:
    """Return the attribution of each module whose table coverage this guide holds completely."""
    return {COMPILER: compiler_coverage(), RL_CONTRACT: rl_coverage(),
            LIVENESS: liveness_coverage(), DELIVERY: delivery_coverage()}


def attributed() -> dict[str, Coverage]:
    """Return the attribution of every module whose troubleshooting rows this guide divides.

    The four modules the table covers completely, plus the two read by the exception each rejection
    builds - the host verifier and the multimodal renderer - whose rows are complete for one of
    those kinds and are read here against everything either module rejects.
    """
    return {**completely_covered(), VERIFIER: verifier_attribution(),
            MULTIMODAL: multimodal_attribution()}


def test_every_refusal_of_the_compiler_is_one_this_route_can_reach():
    """What makes the compiler readable whole: the run configuration reaches it through the one
    name the shared entry point imports, and that name reaches every refusal the module builds. A
    helper added beside them that nothing calls would be documented as a failure of a run no
    caller can produce, which is the mistake reading a shared module per route avoids."""
    entry_points = imported_names(RUN_CONFIG, COMPILER)
    assert entry_points, f"{RUN_CONFIG} must select {COMPILER} for this guide to own its rows"
    unreachable = [rejection.texts for rejection in rejections(COMPILER)
                   if rejection not in reachable_rejections(COMPILER, entry_points)]
    assert not unreachable, (
        f"{COMPILER} raises {unreachable} where {sorted(entry_points)} cannot reach it; a refusal "
        f"no caller of this route can meet belongs to whatever entry point {RUN_CONFIG} selects, "
        "or to no module of this route"
    )


def test_the_troubleshooting_table_names_every_refusal_of_the_compiler():
    """The other direction of the same binding, for the stage every scored run starts at: a
    configuration this route cannot grade is refused before a snapshot directory exists, so the row
    quoting the refusal is the whole fix, and a new one added beside them would reach the caller as
    a traceback with nothing in this guide to read it by."""
    found = compiler_coverage()
    assert found.named, f"docs/training.md must keep the refusals of {COMPILER} in its table"
    assert not found.unnamed, (
        f"{COMPILER} refuses a run configuration with "
        f"{[rejection.texts for rejection in found.unnamed]}, but no troubleshooting row of "
        "docs/training.md quotes it; document the refusal, or lead its message with a stem a row "
        "can quote"
    )


def test_the_troubleshooting_table_names_every_rejection_of_the_rl_contract():
    """The other direction of the same binding: a row cannot outlive its message, and a message
    cannot stay undocumented either. Held for this one module because its table coverage is
    complete - every rejection it can raise has a row - and a new rejection added beside them
    would otherwise reach an operator as a traceback the guide never mentions."""
    found = rl_coverage()
    assert found.named, f"docs/training.md must keep the rejections of {RL_CONTRACT} in its table"
    assert not found.unnamed, (
        f"{RL_CONTRACT} raises {[rejection.texts for rejection in found.unnamed]}, but no "
        "troubleshooting row of docs/training.md quotes it; document the rejection, lead its "
        "message with a stem a row can quote, or raise it from a module the guide covers in part"
    )


def test_the_troubleshooting_table_names_every_liveness_rejection_this_route_can_reach():
    """The same direction for the check both routes drive, scoped to what this route runs: every
    service failure a training branch can be abandoned over is infrastructure evidence an operator
    has to place, and a new one beside them would otherwise end a branch with nothing in this guide
    to read it by. The branches this route never calls are the inference route's, and
    docs/evaluation.md tabulates those."""
    found = liveness_coverage()
    assert found.named, f"docs/training.md must keep the rejections of {LIVENESS} in its table"
    assert not found.unnamed, (
        f"{LIVENESS} rejects a watched service with "
        f"{[rejection.texts for rejection in found.unnamed]} where this route can reach it, but no "
        "troubleshooting row of docs/training.md quotes it; document the rejection, or raise it "
        f"from a branch {VERIFIER} does not reach"
    )


def test_the_delivery_rejections_are_split_by_the_exception_each_one_builds():
    """The two checks below rest on this split, read where both route guides can apply it: the
    delivery helpers may not grow a rejection of a third kind without saying whether it fails the
    run they were driving, which this guide has to tabulate for the branches it reaches, or rejects
    a call built wrong and signals something they answer themselves, which an operator cannot act
    on."""
    assert_classified()


def test_the_troubleshooting_table_names_every_delivery_rejection_this_route_can_reach():
    """The same direction for the helpers that put a branch on a cluster: they create the staging
    directories, start the trusted controller on every pod, attest the branch's isolated Ray
    cluster, wait for readiness, prove the service port is this trial's, and poll the detached
    drivers - so each failure they report is a launch stage an operator has to place, and a new one
    beside them would abort a branch with nothing in this guide to read it by."""
    found = delivery_coverage()
    assert found.named, f"docs/training.md must keep the rejections of {DELIVERY} in its table"
    assert not found.unnamed, (
        f"{DELIVERY} fails a run with {[rejection.texts for rejection in found.unnamed]} where "
        "this route can reach it, but no troubleshooting row of docs/training.md quotes it; "
        f"document the rejection, or raise it from a helper {VERIFIER} does not reach"
    )


def test_the_troubleshooting_table_leaves_out_the_delivery_rejections_this_route_cannot_produce():
    """A row for a call invariant would send an operator to triage a branch over a defect in
    trusted code, and a row for a helper only the inference verifier calls promises a failure no
    training branch produces: either way the stage it names cannot be the one that failed."""
    documented = {rejection.texts for rejection in route_run_failures(VERIFIER)}
    for rejection in rejections(DELIVERY):
        if rejection.texts in documented or not any(rejection.texts):
            continue
        claimed = [message for message in delivery_rows() if rejection.quoted_by(message)]
        reason = ("rejects the call a trusted caller built, or signals something it answers itself"
                  if rejection.exception in NOT_A_RUN_FAILURE
                  else f"is raised by a helper {VERIFIER} never reaches")
        assert not claimed, (
            f"docs/training.md quotes {claimed} for {rejection.texts}, which {DELIVERY} {reason}; "
            "a training branch cannot be triaged from it, so the row belongs in the guide of the "
            "route that runs it, or in none"
        )


def test_the_verifier_rejections_are_split_by_the_exception_each_one_builds():
    """The check below rests on this split: the host verifier may not grow a rejection of a third
    kind without saying whether it ends a run, which this table owes a row, or passes a verdict on
    the contract it was handed, which step 3 reports before a cluster is held. The exec factory is
    held to the same reading - it is only a failure of the run while the class it builds is one."""
    named = {rejection.exception for rejection in rejections(VERIFIER)} - {None}
    assert named == {*RUN_FAILURES, *A_CONTRACT_VERDICT}, (
        f"{VERIFIER} raises {sorted(named)}; classify a new exception as a failure of a run, which "
        "the troubleshooting table of docs/training.md owes a row, or as a verdict on the contract "
        "it was handed, which the compiler reports while loading it"
    )
    built = get_type_hints(_exec_failure)["return"]
    assert isinstance(built, type) and issubclass(built, RuntimeError), (
        f"{VERIFIER} raises {EXEC_FAILURE} as a failure of a run, but it builds a {built!r}; keep "
        "it a RuntimeError"
    )


def test_the_troubleshooting_table_names_every_failure_of_a_run_the_verifier_reports():
    """The other direction for the module that runs the scored trial: each of these ends a trial
    that was already holding a cluster, and leaves a receipt behind - a missing artifact names the
    path it looked for, a driver's log is archived beside the trial, a gate verdict says the
    attempt is owed a retry - so a row is what tells an operator which stage failed and where the
    evidence is. A new one beside them would abort a paid run with nothing in this guide to read it
    by. Its verdicts on the contract it was handed are the compiler's rows, not these."""
    found = verifier_coverage()
    assert found.named, f"docs/training.md must keep the failures {VERIFIER} reports in its table"
    assert not found.unnamed, (
        f"{VERIFIER} ends a run with {[rejection.texts for rejection in found.unnamed]}, but no "
        "troubleshooting row of docs/training.md quotes it; document the failure, lead its message "
        "with a stem a row can quote, or raise it as a verdict on the contract instead"
    )


def test_the_multimodal_rejections_are_split_by_the_exception_each_one_builds():
    """The check below rests on this split: the renderer may not grow a rejection of a third kind
    without saying whether it is a record a freezing step has to drop, which this table owes a row,
    or a disagreement between two descriptions of one sample, which is a verdict on the staged
    asset. The dedicated class also has to stay a `ValueError` a caller can select on its own: that
    is what lets a freezing step drop the record without swallowing the disagreements, while a
    trusted caller guarding the renderer with `ValueError` keeps catching both."""
    named = {rejection.exception for rejection in rejections(MULTIMODAL)} - {None}
    assert named == {AN_UNTRAINABLE_RECORD, A_SAMPLE_DISAGREEMENT}, (
        f"{MULTIMODAL} raises {sorted(named)}; classify a new exception as a record no dataset "
        "should have frozen, which the troubleshooting table of docs/training.md owes a row, or as "
        "a disagreement between two descriptions of one sample, which is a verdict on the asset"
    )
    dropped = getattr(sft_multimodal, AN_UNTRAINABLE_RECORD)
    assert issubclass(dropped, ValueError) and dropped.__module__ == sft_multimodal.__name__, (
        f"{MULTIMODAL} must keep {AN_UNTRAINABLE_RECORD} as a ValueError of its own, so a caller "
        "freezing a dataset can catch it without catching every sample disagreement too"
    )


def test_the_troubleshooting_table_names_every_record_the_renderer_refuses_to_train_on():
    """The other direction for the branch that renders frozen pixels: nothing in this repository
    catches the class, so one of these records ends an `hf_processor` branch that is already
    holding a cluster, and the submission is not what has to change - the frozen dataset is. A row
    is what says so. A new one beside them would abort a paid run with nothing in this guide to
    read it by, and the disagreements the same module raises are the staged asset's, not these."""
    found = multimodal_coverage()
    assert found.named, f"docs/training.md must keep the untrainable records of {MULTIMODAL} in it"
    assert not found.unnamed, (
        f"{MULTIMODAL} refuses to train on a record with "
        f"{[rejection.texts for rejection in found.unnamed]}, but no troubleshooting row of "
        "docs/training.md quotes it; document the record, lead its message with a stem a row can "
        "quote, or raise it as a disagreement between two descriptions of one sample instead"
    )


def test_no_row_of_an_attributed_module_stands_for_a_second_rejection():
    """The same attribution read row by row. A row quotes the fixed part of a message, so a short
    quote also reaches the longer message of another rejection; coverage held by bare containment
    would then let one row answer for two failures, and deleting the more specific row would leave
    its rejection explained by a fix written for something else. A row may stand for several
    rejections only while they spell the message the same way."""
    for module, found in attributed().items():
        conflated = found.conflated()
        assert not conflated, (
            f"docs/training.md rows {sorted(conflated)} each cover rejections of {module} that "
            f"spell their message differently ({conflated}); quote a longer piece of each message "
            "so every rejection has the row whose fix explains it"
        )


def test_every_row_of_an_attributed_module_explains_a_rejection_of_its_own():
    """The other reading that attribution leaves: a row no rejection is credited to is one a more
    specific row already explains, so an operator meeting the failure reads two fixes and at least
    one of them is stale - unless the row is the one naming a note the module hands a caller to
    raise, which the notes being credited by the same specificity is what decides: a row quoting a
    piece of a note another row already stands for explains nothing of its own either. For the
    shared check it is also how a row promising only what this route cannot reach is caught."""
    for module, found in attributed().items():
        stale = unexplained(module, found)
        assert not stale, (
            f"docs/training.md rows {list(stale)} quote {module} but name neither a rejection nor "
            "a note that a more specific row does not already name; drop the row, or quote the "
            "message of the rejection it was meant to explain"
        )


def test_every_row_of_an_attributed_module_quotes_a_piece_only_its_rejection_builds():
    """The reading neither check above can make, because both rest on the attribution rather than
    on the quote: a row shortened to a piece every branch of the module builds - the rank label a
    liveness message leads with, the joiner before the pod - still keeps whichever rejection no
    longer row claimed, so it is neither conflated nor shadowed, and the piece is still raised by
    the module the row names. It explains none of them in particular, though: an operator reading
    one of the other messages finds that same piece in it and is sent to this fix. A quote has to
    be a stem of the message it stands for, which two branches raising one text share and no third
    rejection builds."""
    for module, found in attributed().items():
        ambiguous = found.ambiguous()
        assert not ambiguous, (
            f"docs/training.md rows {sorted(ambiguous)} quote pieces of {module} that rejections "
            f"they do not stand for build as well ({ambiguous}); quote the stem of the message "
            "each row explains, so a different failure cannot be read through this fix"
        )


def test_the_two_failure_tables_never_claim_the_same_text():
    """One text cannot both abort a trial and be collected into its score record."""
    raised = {message for message, _ in GUIDE.failure_rows("Troubleshooting")}
    recorded = {message for message, _ in GUIDE.failure_rows("Performance contract failures")}
    assert not raised & recorded, \
        f"docs/training.md tabulates the same text as raised and as recorded: {raised & recorded}"


def test_reward_key_table_names_every_published_reward_key():
    """A caller reads the guide to know what a scored training run publishes, key for key."""
    published = _build_rewards({"timed_steps_sec": 120.0, "timed_step_count": 4},
                               {"status": "PASS"}, 100.0)
    rows = GUIDE.tables("5. Read what the verifier recorded")[1]
    header, *body = rows
    assert header[0] == "Key", "the second table of the outputs section must name the reward keys"
    documented = {token for row in body for token in BACKTICKED.findall(row[0])}
    assert documented == set(published), \
        f"the reward key table disagrees with the score record: {documented ^ set(published)}"


@pytest.mark.parametrize("task", TASKS)
def test_documented_run_configuration_compiles_for_every_training_task(tmp_path, task):
    """The published configuration is the one a caller copies, so it must really compile."""
    config = documented_run_config()
    assert config["tasks"] == [{"path": f"tasks/{TASKS[0]}"}], \
        "the published configuration must select one training task by its repository path"
    config["tasks"] = [{"path": f"tasks/{task}"}]
    result = prepare_run(config, root=ROOT, directory=tmp_path / "compiled")
    assert "runtime" not in result
    assert result["verifier"]["import_path"] == "verify.training.train_verifier:TrainVerifier"
    compiled = load_yaml(Path(result["tasks"][0]["path"]) / "task.yaml")
    # The guide states which side each caller block lands on; a swap would hand the training job a
    # credential meant for the verifier environment, or hide a cluster request from the provider.
    settings = config["runtime"]["training"]
    assert compiled["environment"]["env"] == settings["task_env"]
    assert compiled["verifier"]["environment"]["env"] == settings["driver_env"]
    recorded = json.loads((tmp_path / "compiled" / "sources.json").read_text())
    assert recorded["provider"] == config["environment"]["import_path"]
    assert recorded["verifier_disabled"] is False
    assert recorded["injected_env_keys"] == {"task_env": sorted(settings["task_env"]),
                                             "driver_env": sorted(settings["driver_env"])}


def test_the_documented_provider_is_not_a_repository_module():
    """The guide asks the caller to supply the provider, so its example must not look importable."""
    module = documented_run_config()["environment"]["import_path"].split(":")[0]
    assert not (ROOT / f"{module.replace('.', '/')}.py").exists(), \
        "the example provider must stay a placeholder a caller has to replace"
