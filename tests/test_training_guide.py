"""Offline checks that the training route guide stays bound to the route it documents.

A route guide rots in six ways: the run configuration it publishes stops compiling, the contract
facts it tabulates drift away from `task.yaml`, the messages it promises in its troubleshooting
table are reworded in the code, a failure moves between being raised and being recorded without the
guide following, a new rejection reaches an operator with no row at all, and a phase of the run is
renamed, given another deadline, or moved inside another phase while the budget table keeps the old
label, the old number, or the deadline it used to inherit. Each is checked here
against the real compiler, the real contracts, and the real modules, so the guide cannot describe a
route the repository no longer has.

Nine modules are held in the last direction as well. Seven because this table covers them
completely: the offline compiler, whose every refusal is a verdict on the configuration a caller
wrote, the RL performance contract, whose every rejection has a row, the SFT gate driver, whose
every refusal ends the replay a gate is scored from, the trusted SFT driver, which every command of
an SFT run reads the frozen dataset and recomputes each step through, and the three modules both
routes drive - the liveness check, the delivery helpers that ship trusted code into a job, start
the patched service, and poll the detached drivers, and the baseline schema a contract's
`performance_baseline` block is validated through. Those three are read on the subset
this route reaches - the names its verifier imports, and whatever those call. A shared module read
whole would owe this guide rows for failures only the inference route can produce, and would credit
a row quoting the fixed part of a message with the longer message of a branch this route never
runs. The gate driver is read whole instead, through the command a Train job starts it as and the
table it selects an objective out of, because the route that runs it is the only one that can. The
trusted driver is read whole through who imports it, because its refusals are raised inside the two
classes it defines and no walk over module-level functions can see into either.
The eighth is the host verifier itself, held on the kind of rejection a row can act on: every
failure of a run it reports has a row, while a verdict it passes on the contract it was handed is
step 3's to report and is owed none. The ninth is the multimodal SFT renderer, split the same way:
every record it refuses to train on has a row, because the fix is on the frozen dataset, while the
disagreements it finds between two descriptions of one sample are verdicts on the staged asset that
this table documents in part.
Each quote is also read against the texts of the whole module, so a row cut down to a piece every
branch builds is reported rather than credited with whichever rejection no longer row claimed.
What a row writes in its fix is held the same way, because the piece it quotes goes on matching
whatever the rest of the text becomes: a row spelling the whole failure out there is held to the
shape the statement builds, and one marking a piece of some other text to the module still writing
that piece. Where a fix names the file to open instead, that name is held against what this route
still writes - the verification tree together with the platform adapters that create a job's
directories - so a driver log or a trial directory renamed in the code is reported rather than left
documented, and nobody is sent to a file nothing produces.
A fix names keys as well as files - the runtime section a contract was refused over, the budget a
branch ran out of, the kind of replay a step went non-finite in - and a bare word like that is the
last quote of the sentence nothing else here holds. Each is read against the module its own row
credits, which answers for most of them, and the rest are registered against the module that owns
the key: a refusal is often about a key some other module of the route reads, and the row is right
to go on crediting the module whose traceback an operator will meet. That register is read in both
directions too, so a key that has come home to its own row is reported rather than left exempt.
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
    Case,
    Guide,
    artifact_names,
    budget_figures,
    calls_to,
    command_entry_points,
    commands_run,
    coverage,
    dispatched_names,
    driven,
    hook_entry_points,
    imported_names,
    named_cases,
    nesting,
    parsed,
    phases,
    raised_texts,
    reachable_rejections,
    rejections,
    returned_texts,
    shapes,
    string_literals,
    unexplained,
    word_spellings,
)
from verify.grading import service_liveness
from verify.training.sft import sft_multimodal
from verify.training.train_verifier import _build_rewards, _exec_failure

GUIDE = Guide("docs/training.md")
# The section documenting what a scored run opens, phase by phase, and the budget each one is given.
LAUNCH = "4. Launch the scored run"
VERIFIER = "verify/training/train_verifier.py"
# The base class that verifier extends, which opens the one trial-wide phase every phase of a branch
# is nested in: a nested budget can only shorten the deadline it inherits from there.
GRADED_VERIFIER = "verify/grading/grm_verifier.py"
# How that base class is entered and the name it enters this verifier through, which is where a
# branch itself begins. Reading the nesting from here is what places every later phase under the
# trial-wide one without a test having to state that chain.
BASE_ENTRY = "verify"
ENTRY = "_verify_impl"
# The inference route's own verifier. It opens phases of its own under its own guide, and a branch
# of this route never enters it, so a phase it opens cannot enclose one of these.
OTHER_ROUTE = "verify/inference/infer_verifier.py"
# Every module of the verification tree. A phase opened under a label its caller passes is owed a
# row by that call, and the verifier is only reachable from here, so this is where such a call
# would have to be made from.
ROUTE = tuple(sorted(str(path.relative_to(ROOT)) for path in (ROOT / "verify").rglob("*.py")))
# Every module that can put a name in a run's own tree: the verification tree above, and the
# platform adapters it drives, which create the job and trial directories a run's output is
# collected into. An artifact a row quotes is resolved against these and against nothing else,
# because a tool or a test fixture spelling the same name would otherwise answer for a file this
# route never writes.
WRITERS = ROUTE + tuple(
    sorted(str(path.relative_to(ROOT)) for path in (ROOT / "harbor_envs").rglob("*.py")))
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
# The trusted gate driver of the SFT route, shipped into the Train job and started as a command.
# It produces the measurement the gate is scored from, so a refusal of its own ends the replay.
CURVE_DRIVER = "verify/training/train_curve_driver.py"
# The table that driver selects the objective it recomputes out of, by training kind. It is the
# second way into the module: a call-graph walk cannot see a helper a table hands back.
TRUSTED_LOSS = "TRUSTED_LOSS"
# The one kind of thing that driver rejects: a `ValueError` says the replay it was measuring cannot
# be scored, whether because the admitted asset is not the one the configuration asks for or
# because the forward output it was handed is unusable. Both abort a run that is already holding a
# cluster, so the table owes a row for each.
A_REPLAY_FAILURE = "ValueError"
# The gate driver of the other published task, which carries its own copy of the importance-
# sampling objective, and the name both copies live under.
RL_DRIVER = "verify/training/rl/rl_curve_driver.py"
IS_OBJECTIVE = "trusted_is_loss"
# The trusted side of every SFT run: it reads the frozen dataset, renders and masks each record
# itself, and recomputes every loss and learning rate instead of reading what the engine reports.
SFT_DRIVER = "verify/training/sft/sft_train_driver.py"
# The flat name the payload bundle ships it under. Everything that drives an SFT run imports it by
# that name, because the bundle is unpacked beside the command a job starts rather than as the
# package this repository holds it in, so it is also the name a reading of its callers has to use.
SFT_DRIVER_PAYLOAD = "sft_train_driver.py"
# What this route enters it from, which is what makes it readable whole: the performance driver a
# Train job starts, the gate driver that records a replay, and the calibration recorder that froze
# the replay window. The host performance contract recomputes the schedule through the same module,
# loaded out of the payload rather than imported, and `test_sft_perf_driver.py` holds that side.
SFT_DRIVER_READERS = ("verify/training/sft/sft_perf_driver.py", CURVE_DRIVER,
                      "scripts/calibration/train_record_curve.py")
# The two of those a job starts as a command, where a refusal ends a replay already holding GPUs.
SFT_DRIVER_COMMANDS = ("verify/training/sft/sft_perf_driver.py", CURVE_DRIVER)
# What it rejects, which this table owes a row for either way: a `ValueError` says a value is
# outside the contract the branch was compiled from and a `TypeError` says it arrived in the wrong
# shape, so the class names the shape of the defect rather than who has to act on it. Both end the
# same replay and land in the same driver log, which is the receipt a row sends an operator to.
A_DEFECTIVE_SFT_RUN = ("ValueError", "TypeError")
# The compiler this route is selected by, and the shared entry point that selects it. Unlike the
# modules below it belongs to this route alone, so it is read whole rather than per entry point.
COMPILER = "schemas/training_run.py"
RUN_CONFIG = "schemas/run_config.py"
# The only writers outside the route whose output a sentence of this guide names. They record what a
# run was built from beside the compiled task, which the sections describe as part of the work tree a
# branch runs out of, so prose naming that record is answered for by these two as well; no failure
# row is, because a fix sends an operator to what the run itself left behind.
RECORDERS = (COMPILER, RUN_CONFIG)
# The liveness check both routes drive. This guide owns the rows for the rejections this route's
# verifier can reach in it; docs/evaluation.md owns the rest. The delivery helpers, named by
# `DELIVERY`, are shared the same way, and their rejections are classified in one place for both
# guides because the split is a fact about the module rather than about either route.
LIVENESS = "verify/grading/service_liveness.py"
# The schema both routes validate a contract's `performance_baseline` block through: the compiler
# reads it while compiling `task.yaml`, and this route's verifier reads it again while loading the
# compiled contract of a trial. Scoped like the two above, through the names that verifier imports.
BASELINE = "schemas/performance_baseline.py"
# The one kind of thing it rejects: a `ValueError` says the block a task author wrote cannot be
# scored against - a denominator nobody measured, a unit or a direction this route does not
# publish, the metric key of the other route. Every one of them is a fix on `task.yaml`, which is
# what a row can say, so the table owes each a row even though the compiler reports it first.
AN_UNSCORABLE_BASELINE = "ValueError"
# Where the failures of the two modules this table documents completely are driven from. A row of
# the table states the fix for a failure, and the readings below hold its quote to the statement
# that still builds that message; neither says the failure is still reached. A case named after it
# is what says so, and the name is the point: a failure driven only from a table row pytest numbers
# by position can be cited by nobody - not by a row, not by a reviewer, not by whoever reworks the
# module next - so the binding holds the name as well as the sentence. The host verifier is driven
# from three files, because the delivery of a detached driver and the liveness preflight are
# exercised where each of them lives rather than beside the verdicts on a contract.
DRIVEN_BY = {
    COMPILER: ("tests/test_training_run.py",),
    VERIFIER: ("tests/test_train_verifier_host.py", "tests/test_train_detached_driver.py",
               "tests/test_network_preflight.py"),
}
# The protocol a pinned curve replay is scored under, which declares the kinds a replay can be, and
# the audit that reads an FP8 task's coverage block. Neither has a row of its own in this table;
# each is named below as the module that owns a key some other row explains a failure by.
CURVE_PROTOCOL = "verify/training/train_curve_protocol.py"
FP8_COVERAGE = "verify/training/fp8_coverage.py"
# The keys a fix names that the module in its own row does not spell, each registered against the
# module that does, with the reason the row credits another. A row names the module whose refusal
# an operator will read, and a refusal is often about a key some other module of the route owns:
# the offline compiler rejects a section of the inference run configuration by name without reading
# it, and the delivery helpers both routes share poll against budgets this route's verifier opened
# and topologies it attests. Crediting the refusing module is right - it is where the traceback
# comes from - so the owner is registered here rather than moved into the row, and the register is
# held in both directions: an entry whose key the row's own module has started spelling, or whose
# owner has stopped spelling it, is reported instead of being left standing.
KEY_OWNERS = {
    "resources": (RUN_CONFIG, "an inference runtime section, refused here without being read"),
    "baseline_policy": (RUN_CONFIG, "an inference runtime section, refused the same way"),
    "evaluation_mode": (RUN_CONFIG, "an inference runtime section, refused the same way"),
    "launch_env": (VERIFIER, "the launch variables task.yaml owns and this verifier hands on"),
    "gpus_per_node": (VERIFIER, "the branch topology this verifier attests before a helper polls"),
    "readiness_timeout_sec": (VERIFIER, "the phase budget this verifier opens around the polling"),
    "driver_timeout_sec": (VERIFIER, "the phase budget this verifier gives a detached driver"),
    "steps_per_hour": (VERIFIER, "the rate this verifier publishes out of the total being checked"),
    "fp8_coverage": (FP8_COVERAGE, "the contract block the coverage audit itself reads"),
    "hf_processor": (SFT_DRIVER, "the renderer the trusted driver selects this helper to be"),
    "sft": (CURVE_PROTOCOL, "a replay kind the pinned curve protocol declares"),
    "opd": (CURVE_PROTOCOL, "a replay kind the pinned curve protocol declares"),
}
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


def curve_driver_entry_points() -> set[str]:
    """Return the names a replayed gate reaches the SFT gate driver through.

    A Train job starts it as a command rather than importing it, so its own `__main__` guard names
    the one entry point, and the objectives it recomputes are selected out of `TRUSTED_LOSS` by
    training kind instead of being called by name - a call-graph walk cannot see those, and a
    reading that missed them would report the rows documenting their refusals as stale.
    """
    return command_entry_points(CURVE_DRIVER) | dispatched_names(CURVE_DRIVER, TRUSTED_LOSS)


def curve_driver_rows() -> list[str]:
    """Return the messages the troubleshooting table credits the SFT gate driver with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == CURVE_DRIVER]


def curve_driver_coverage() -> Coverage:
    """Return how those rows divide the refusals of the driver that produces the gate measurement.

    Read whole, like the compiler and for the same reason: this module belongs to the SFT branches
    of this route alone, so every refusal it builds is one a replay of this route can produce, and
    the check below holds that equal to the per-entry-point reading. There is no second kind to
    leave out either - it rejects nothing about the call a trusted caller made, because the caller
    is its own `main`, and each refusal names what in the admitted asset or in the engine's forward
    output stops the replay it was measuring from being scored.
    """
    return coverage(curve_driver_rows(), rejections(CURVE_DRIVER))


def sft_driver_readers() -> set[str]:
    """Return the modules of this repository that import the trusted SFT driver to drive a run.

    By the flat payload name, which is the only name a shipped module can be imported under. Tests
    are left out because they import it to exercise it rather than to drive a branch, and so is a
    module that loads it out of the payload at runtime - that is a string rather than an import,
    and this reading identifies a reader by what it imports absolutely.
    """
    return {str(path.relative_to(ROOT))
            for folder in ("verify", "scripts") for path in sorted((ROOT / folder).rglob("*.py"))
            if imported_names(str(path.relative_to(ROOT)), SFT_DRIVER_PAYLOAD)}


def sft_driver_rows() -> list[str]:
    """Return the messages the troubleshooting table credits the trusted SFT driver with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == SFT_DRIVER]


def sft_driver_coverage() -> Coverage:
    """Return how those rows divide the refusals of the module every SFT run is validated by.

    Read whole, like the gate driver and the compiler: nothing outside this route's SFT work enters
    it, which the check below holds, so every refusal it builds is one an SFT branch can produce.
    The reading rests on who enters it rather than on what an entry point calls, because most of
    these refusals are raised inside the two classes it defines - the renderer and the driver - and
    a call-graph walk over module-level functions cannot see into either. There is no second kind
    to leave out: a refusal naming a trusted caller's own mistake still ends a replay that is
    holding the cluster, and the driver log is where every one of them is read.
    """
    return coverage(sft_driver_rows(), rejections(SFT_DRIVER))


def objective_rejections(module: str) -> set[tuple[str, ...]]:
    """Return how one module's copy of the importance-sampling objective spells its refusals."""
    return {rejection.texts for rejection in reachable_rejections(module, [IS_OBJECTIVE])}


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


def baseline_rows() -> list[str]:
    """Return the messages the troubleshooting table credits the shared baseline schema with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == BASELINE]


def baseline_coverage() -> Coverage:
    """Return how those rows divide the baseline rejections this route can reach.

    Scoped like the liveness check and the delivery helpers, through the names this route's verifier
    imports: the inference route validates a baseline of its own through the same schema, so a
    branch only its compiler reaches would be documented here as a verdict a training contract can
    produce. Both entry points are imported, and between them they reach every rejection the module
    builds, so this route's reading is the whole module today - a helper added for the inference
    side alone would narrow it, which is what reading a shared module per route is for.
    """
    entry_points = imported_names(VERIFIER, BASELINE)
    assert entry_points, f"{VERIFIER} must drive {BASELINE} for this guide to own any of its rows"
    return coverage(baseline_rows(), reachable_rejections(BASELINE, entry_points))


def verifier_rows() -> list[str]:
    """Return the messages the troubleshooting table credits this route's host verifier with."""
    return [message for message, module in GUIDE.failure_rows("Troubleshooting")
            if module == VERIFIER]


def verifier_class() -> str:
    """Return the class every training contract names as the verifier a trial is scored by.

    Read off the contracts rather than spelled here, because that declaration is what the harness
    imports and runs: a class renamed in the code without the contracts following is a route that
    no longer exists, and a reading resting on the old name would go on owning rows for it.
    """
    declared = {scoring_contract(task)["verifier"] for task in TASKS}
    assert len(declared) == 1, (
        f"the training tasks name more than one verifier, so this guide cannot own the rows of one: "
        f"{sorted(declared)}"
    )
    module, _, holder = declared.pop().partition(":")
    assert f"{module.replace('.', '/')}.py" == VERIFIER, (
        f"the training tasks are scored by {module}, which is not the module this guide documents "
        f"as the host verifier ({VERIFIER})"
    )
    return holder


def verifier_entry_points() -> set[str]:
    """Return the methods of that class a scored trial enters the host verifier through.

    The harness never calls one by name: it holds an instance of the class the contracts name and
    awaits the base class's own entry point, which dispatches to the hooks that base declares. Read
    out of that declaration, so a renamed hook is reported rather than leaving this guide owning
    rows for failures nothing can reach any more, and so a step the base runs on itself is not
    offered as a hook a method of this class could be entered at.
    """
    return hook_entry_points(GRADED_VERIFIER, VERIFIER, verifier_class())


def verifier_coverage() -> Coverage:
    """Return how those rows divide the failures of a run the host verifier reports.

    Scoped by the exception each `raise` builds rather than by an entry point, because this module
    is not shared with the inference route: what splits its rejections is not which caller reaches
    them but what each one is about. A failure of the run ends a trial that was already holding a
    cluster, and leaves an artifact or an exit code behind for a row to send an operator to; a
    verdict on the contract it was handed is reported while step 3 loads that contract, so the row
    an operator could act on is the compiler's, not this module's. Read whole for the other
    direction, like the compiler, and the check below holds that equal to what a trial reaches
    from the hook the harness enters the class at.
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
            CURVE_DRIVER: curve_driver_coverage(), SFT_DRIVER: sft_driver_coverage(),
            LIVENESS: liveness_coverage(), DELIVERY: delivery_coverage(),
            BASELINE: baseline_coverage()}


def attributed() -> dict[str, Coverage]:
    """Return the attribution of every module whose troubleshooting rows this guide divides.

    The seven modules the table covers completely, plus the two read by the exception each
    rejection builds - the host verifier and the multimodal renderer - whose rows are complete for
    one of those kinds and are read here against everything either module rejects.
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


def test_every_refusal_of_the_gate_driver_is_one_a_replayed_gate_can_reach():
    """What makes the gate driver readable whole: a Train job starts it as the command its own
    guard names, and that entry point reaches every function it defines - the two objectives
    through the table they are selected out of by training kind, which no call-graph walk can see.
    A helper added beside them that nothing starts or selects would be documented as a failure of a
    replay no gate can produce, which is the mistake reading a module per route avoids."""
    entry_points = curve_driver_entry_points()
    assert entry_points, (
        f"{CURVE_DRIVER} must stay reachable as the command a Train job starts and the objectives "
        f"{TRUSTED_LOSS} selects, which is what this guide owns its rows through"
    )
    unreachable = [rejection.texts for rejection in rejections(CURVE_DRIVER)
                   if rejection not in reachable_rejections(CURVE_DRIVER, entry_points)]
    assert not unreachable, (
        f"{CURVE_DRIVER} raises {unreachable} where {sorted(entry_points)} cannot reach it; a "
        "refusal no replay can meet belongs to whatever starts it, or to no module of this route"
    )


def test_the_gate_driver_rejects_nothing_but_the_replay_it_measures():
    """The check below rests on this: every refusal this driver builds ends the replay a gate is
    scored from, so the table owes a row for each one. It raises a single class to say so, and a
    second class beside it would be a kind this reading has not placed - a verdict on the admitted
    asset, say, which the recording step reports before any cluster is held."""
    named = {rejection.exception for rejection in rejections(CURVE_DRIVER)} - {None}
    assert named == {A_REPLAY_FAILURE}, (
        f"{CURVE_DRIVER} raises {sorted(named)}; a driver running inside the job reports a failure "
        "of the replay it was measuring, which the troubleshooting table of docs/training.md owes "
        "a row, so classify a new exception as something else before raising it here"
    )


def test_the_troubleshooting_table_names_every_refusal_of_the_gate_driver():
    """The other direction for the module that produces the measurement a gate is scored from:
    each of these aborts a replay that is already holding the cluster, and the only receipt is the
    driver log archived beside the trial, so a row is what tells an operator whether the admitted
    asset or the engine's forward output is what has to change. A new one beside them would end a
    paid run with nothing in this guide to read it by."""
    found = curve_driver_coverage()
    assert found.named, f"docs/training.md must keep the refusals of {CURVE_DRIVER} in its table"
    assert not found.unnamed, (
        f"{CURVE_DRIVER} refuses to score a replay with "
        f"{[rejection.texts for rejection in found.unnamed]}, but no troubleshooting row of "
        "docs/training.md quotes it; document the refusal, or lead its message with a stem a row "
        "can quote"
    )


def test_both_gate_drivers_spell_the_shared_objective_refusals_the_same_way():
    """The guide states that the gate driver rows read for either published task, which holds only
    while the two copies of the importance-sampling objective refuse in the same words: the other
    driver carries its own copy for the RL protocols, and a reworded one would reach an operator of
    that task as a traceback no row quotes, while every reading above stayed green because the rows
    still name this module. Equality is what binds them - the RL copy may not drop a refusal this
    one makes either, or the row left behind would promise a check that branch no longer runs."""
    mirrored = objective_rejections(RL_DRIVER)
    assert mirrored, f"{RL_DRIVER} must keep its copy of {IS_OBJECTIVE} for these rows to read for it"
    assert mirrored == objective_rejections(CURVE_DRIVER), (
        f"{RL_DRIVER} and {CURVE_DRIVER} spell the refusals of {IS_OBJECTIVE} differently "
        f"({mirrored ^ objective_rejections(CURVE_DRIVER)}); keep both copies refusing in one "
        "wording, or give the other driver rows of its own in docs/training.md"
    )


def test_the_trusted_sft_driver_is_entered_only_from_the_route_that_runs_it():
    """What makes the trusted SFT driver readable whole, stated as who imports it: the performance
    driver a Train job starts, the gate driver that records a replay, and the calibration recorder
    that froze the window - all of them this route's SFT work, so every refusal the module builds
    is one an SFT branch can produce. The reading cannot rest on what an entry point calls, because
    most of these refusals live inside the two classes it defines and a call-graph walk over
    module-level functions sees into neither, so a reader added outside this route has to be placed
    by hand before the rows below can still claim the module whole. Both commands are also held to
    having an entry point at all, since that is how a job reaches the module without importing
    it."""
    assert sft_driver_readers() == set(SFT_DRIVER_READERS), (
        f"{SFT_DRIVER} is imported by {sorted(sft_driver_readers())}, not by "
        f"{sorted(SFT_DRIVER_READERS)}; a new reader outside this route's SFT work means the "
        "troubleshooting rows of docs/training.md no longer cover the module for whoever runs it, "
        "so scope the reading or give the other route rows of its own"
    )
    unstarted = [command for command in SFT_DRIVER_COMMANDS
                 if not command_entry_points(command)]
    assert not unstarted, (
        f"{unstarted} must stay startable as commands for {SFT_DRIVER} to be reached inside a job "
        "the way these rows describe"
    )


def test_the_trusted_sft_driver_rejects_nothing_an_operator_cannot_read_in_the_driver_log():
    """The check below rests on this: every refusal this module builds ends an SFT replay and is
    read in the driver log archived beside the trial, so the table owes a row for each one. It
    raises two classes to say so and they are one kind of thing here - the class says whether a
    value is outside the contract or arrived in the wrong shape, not who has to act on it - so a
    third class beside them would be a kind this reading has not placed, such as the untrainable
    record its multimodal renderer defines a class for because the fix is on the frozen dataset."""
    named = {rejection.exception for rejection in rejections(SFT_DRIVER)} - {None}
    assert named == set(A_DEFECTIVE_SFT_RUN), (
        f"{SFT_DRIVER} raises {sorted(named)}; the trusted side of a run refuses a replay that "
        "cannot be scored, which the troubleshooting table of docs/training.md owes a row, so "
        "classify a new exception as something else before raising it here"
    )


def test_the_troubleshooting_table_names_every_refusal_of_the_trusted_sft_driver():
    """The other direction for the module every SFT run is validated by: it refuses before the
    first step whenever a staged asset is not the one the configuration pins, and during the run
    whenever a rendered record or the engine's own forward output cannot be scored. Either way the
    branch ends while it holds the cluster and the only receipt is the driver log, so the row is
    what tells an operator whether the dataset, the model directory, the contract, or the engine is
    what has to change. A new refusal beside them would end a paid run with nothing to read it
    by."""
    found = sft_driver_coverage()
    assert found.named, f"docs/training.md must keep the refusals of {SFT_DRIVER} in its table"
    assert not found.unnamed, (
        f"{SFT_DRIVER} refuses to score an SFT run with "
        f"{[rejection.texts for rejection in found.unnamed]}, but no troubleshooting row of "
        "docs/training.md quotes it; document the refusal, or lead its message with a stem a row "
        "can quote"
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


def test_the_baseline_schema_rejects_nothing_but_the_block_a_task_author_wrote():
    """The check below rests on this: every rejection this schema builds is a verdict on the
    `performance_baseline` block of a contract, so the fix is on `task.yaml` in every case and the
    table owes a row for each. A second class beside it would be a kind this reading has not placed
    - a trusted caller handing the validation something that is not a scoring block, say, which is a
    defect of this repository rather than of the contract, and which no row can help with."""
    named = {rejection.exception for rejection in rejections(BASELINE)} - {None}
    assert named == {AN_UNSCORABLE_BASELINE}, (
        f"{BASELINE} raises {sorted(named)}; a verdict on the baseline a task author declared is "
        "one the troubleshooting table of docs/training.md owes a row, so classify a new exception "
        "as something else before raising it here"
    )


def test_the_troubleshooting_table_names_every_baseline_rejection_this_route_can_reach():
    """The other direction for the block every scored run is measured against: a baseline that
    cannot be scored against is refused while the task compiles and again while the trial's contract
    is loaded, so the row quoting the refusal is the whole fix in either place - and it is the only
    place an author learns that a draft may not look measured, or that a rate and the seconds
    recorded beside it have to agree. A new one beside them would reach an author as a traceback
    this guide never mentions. The branches only the inference compiler reaches are
    docs/evaluation.md's to tabulate."""
    found = baseline_coverage()
    assert found.named, f"docs/training.md must keep the rejections of {BASELINE} in its table"
    assert not found.unnamed, (
        f"{BASELINE} refuses a declared baseline with "
        f"{[rejection.texts for rejection in found.unnamed]} where this route can reach it, but no "
        "troubleshooting row of docs/training.md quotes it; document the rejection, lead its "
        f"message with a stem a row can quote, or raise it where {VERIFIER} cannot reach it"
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


def test_every_failure_of_the_host_verifier_is_one_a_scored_trial_can_reach():
    """What makes the host verifier readable whole: a trial enters the class its contracts name at
    the hook the base class awaits, and that hook reaches every failure the module builds - the
    methods of the class through `self`, the loaders and validators they call by name. A helper or
    a method added beside them that nothing reaches would be documented as a failure of a run no
    trial can produce, which is the mistake reading a module per entry point avoids, and until now
    this module was the one place this guide owned rows for without holding that."""
    entry_points = verifier_entry_points()
    assert entry_points, (
        f"{GRADED_VERIFIER} must enter {verifier_class()} at a hook it calls on `self` for this "
        f"guide to own the rows of {VERIFIER}"
    )
    assert f"{verifier_class()}.{ENTRY}" in entry_points, (
        f"{GRADED_VERIFIER} no longer enters {VERIFIER} at {ENTRY}, which the phase readings of "
        "this guide walk the nesting of a branch from"
    )
    unreachable = [rejection.texts for rejection in rejections(VERIFIER)
                   if rejection not in reachable_rejections(VERIFIER, entry_points)]
    assert not unreachable, (
        f"{VERIFIER} raises {unreachable} where {sorted(entry_points)} cannot reach it; a failure "
        f"no trial can meet belongs to whatever the harness enters this class at, or to no module "
        "of this route"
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


def row_attribution(module: str) -> Coverage:
    """Return how the rows of this table divide the failures of one module they document whole."""
    return verifier_coverage() if module == VERIFIER else compiler_coverage()


def driving_cases(module: str) -> tuple[Case, ...]:
    """Return every case that holds a refusal of one module to a sentence, by its pytest id."""
    return tuple(case for tests in DRIVEN_BY[module] for case in named_cases(tests))


@pytest.mark.parametrize("module", tuple(DRIVEN_BY), ids=[Path(name).stem for name in DRIVEN_BY])
def test_every_failure_this_table_documents_is_driven_by_a_case_that_names_it(module):
    """The third direction of the binding: a row an operator is sent to has to be reachable.

    The two readings above hold each row to a statement that still builds its message and each
    statement to a row, which leaves a failure free to stop being raised at all - a guard tightened
    upstream, a branch that returns early now, a mutation the loader rejects a step sooner - while
    the table goes on promising a sentence nothing reaches. A case that drives the failure closes
    that, and this holds the case to the name as well: a row pytest numbers by position cannot be
    cited in a review of the module, so a failure driven only from one is reported here as driven
    by nothing nameable. The last reading guards the sentence the case holds - one short enough to
    sit inside two of these failures keeps passing while the one it was written for is reworded
    into the other, so it names neither.
    """
    attributed_rows = row_attribution(module)
    found = driven(attributed_rows.read, driving_cases(module))
    assert found.read, f"{module} builds no failure for the cases in {DRIVEN_BY[module]} to drive"
    undriven = [attributed_rows.documenting(built) for built in found.undriven()]
    assert not undriven, (
        f"docs/training.md sends an operator to {undriven}, but no case in {DRIVEN_BY[module]} "
        f"reaches that failure of {module}; drive it from a case named after it, or drop the row "
        "together with the failure"
    )
    positional = [attributed_rows.documenting(built) for built in found.positional()]
    assert not positional, (
        f"docs/training.md sends an operator to {positional}, which is driven only from a table "
        f"row pytest numbers by position, so no review of {module} can cite the case; declare "
        "`ids=` naming the defect each row plants"
    )
    assert not found.unspecific(), (
        f"cases in {DRIVEN_BY[module]} holding a sentence that names more than one failure of "
        f"{module}: {found.unspecific()}"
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


def test_every_spelled_out_message_keeps_the_shape_the_module_builds():
    """A row quotes only as much of a failure as will stay stable and then spells the whole thing
    out in the fix beside it, which is the form an operator matches a line of `gate-result.json` or
    of a traceback against. The quote in the first column goes on matching while the rest of the
    text is reworded around it, so the spelling is held to the statement that builds it: the fixed
    text has to still be the module's, and a placeholder is read only where the module interpolates
    a value. Being more concrete there is fine - a message rendering a module constant is more use
    to an operator spelled out - but differing from the text itself leaves a failure nobody can
    find the key or the line of."""
    spelled = [*GUIDE.spelled_messages("Troubleshooting"),
               *GUIDE.spelled_messages("Performance contract failures")]
    assert len(spelled) >= 16, \
        "docs/training.md must keep spelling out the failures whose rows quote only a piece"
    for message, module, token in spelled:
        built = [shape for shape in shapes(module)
                 if shape.spells(token) and any(message in piece for piece in shape.fixed())]
        assert built, (
            f"docs/training.md spells the {message!r} row's text as {token!r}, but {module} builds "
            f"no text of that shape; spell it the way the statement does, or quote a piece of it "
            "rather than the whole"
        )


def test_every_marked_piece_of_a_text_is_still_written_by_the_module_named():
    """Some rows explain a failure by a piece of another text instead - the one line a probe is
    expected to leave on stdout - because that piece is what an operator greps a job directory for.
    The sentence marks it as a piece rather than tabulating it, so nothing of this guide goes red
    when the module stops writing it, and the operator is left looking for a marker the code no
    longer emits."""
    marked = [*GUIDE.marked_pieces("Troubleshooting"),
              *GUIDE.marked_pieces("Performance contract failures")]
    assert len(marked) >= 2, \
        "docs/training.md must keep naming the markers an operator greps a job directory for"
    for message, module, piece in marked:
        assert any(piece in text for text in string_literals(parsed(module))), (
            f"docs/training.md sends an operator reading {message!r} looking for {piece!r}, "
            f"but {module} no longer writes it"
        )


def test_every_artifact_a_fix_names_is_one_this_route_still_writes():
    """A branch of this route leaves its evidence in several places - a driver log under the job's
    own log directory, a preflight log beside the trial, the frozen dataset the job mounts - and a
    fix ends by naming the one to open. That name is the part an operator has to be able to find,
    so each is read against what the route still spells, segment by segment, with the branch, the
    kind or the profile standing where the code interpolates it; a log a driver tags and a delivery
    helper gives its extension to is read as the two halves its name really has."""
    names = artifact_names(WRITERS)
    read = [*GUIDE.named_artifacts("Troubleshooting"),
            *GUIDE.named_artifacts("Performance contract failures")]
    assert len(read) >= 12, \
        "docs/training.md must keep naming the artifacts an operator triages a failed trial from"
    for message, _, token in read:
        unwritten = names.unwritten(token)
        assert not unwritten, (
            f"docs/training.md sends an operator reading {message!r} to {token!r}, but no module "
            f"of this route writes {', '.join(unwritten)}; name the file the run really produces, "
            "or drop the name rather than leaving one nothing writes"
        )


def test_every_artifact_the_sections_name_is_one_this_route_still_writes():
    """The fixes are not the only place this guide names a file: its sections say where a branch
    leaves its receipts, what the gate verdict is recorded in, and which layer a candidate's work
    arrives as - and such a sentence rots with nothing to show for it, since no row states the name
    and a rename just leaves prose pointing at a file no run has. Every name these sentences place
    in a run's tree is therefore held to what still writes it, the route for what a branch produces
    and the compiler for what it records beside the task the branch was built from."""
    names = artifact_names(WRITERS + RECORDERS)
    read = GUIDE.prose_artifacts()
    assert len(read) >= 6, \
        "docs/training.md must keep naming the artifacts its sections send an operator to"
    for token in read:
        unwritten = names.unwritten(token)
        assert not unwritten, (
            f"docs/training.md names {token!r} in a sentence, but nothing of this route writes "
            f"{', '.join(unwritten)}; name the file the run really produces, or drop the name "
            "rather than leaving one nothing writes"
        )


def test_every_key_a_fix_names_is_one_a_module_of_this_route_still_spells():
    """Before a fix names a file it names a key: the section a contract was refused over, the
    budget a branch ran out of, the kind of replay a step went non-finite in. That word is the last
    quote of the sentence nothing else here holds - it carries no path, no case and no extension to
    tell it apart - so a renamed key leaves the row explaining a failure by a setting the route no
    longer has, with every other reading of this guide still green. Each is read against the module
    the row credits, and, where the refusing module is not the one that owns the key, against the
    owner registered for it; a word naming a program rather than a key is held by the reading below,
    which states what such a word is instead of registering it as a key owned somewhere else."""
    read = [*GUIDE.named_keys("Troubleshooting"),
            *GUIDE.named_keys("Performance contract failures")]
    assert len(read) >= 60, \
        "docs/training.md must keep naming the keys an operator reads a failed branch by"
    for message, module, token in read:
        if word_spellings(module).spells(token) or token in commands_run(module):
            continue
        owner, reason = KEY_OWNERS.get(token, (None, None))
        assert owner is not None, (
            f"docs/training.md explains {message!r} with {token!r}, but {module} neither spells it "
            f"nor runs a program by that name; name the key that module really reads, or register "
            "the module that owns the key rather than leaving a fix pointing at a setting nothing has"
        )
        assert word_spellings(owner).spells(token), (
            f"docs/training.md explains {message!r} with {token!r}, registered as {owner}'s - "
            f"{reason} - but that module no longer spells it either"
        )


def test_every_registered_key_owner_is_still_the_module_a_fix_has_to_be_read_against():
    """The register above is read in both directions, like every table held here. An entry whose
    key the module of its own row has started spelling answers nothing any more and should come out
    - the row explains itself - and an entry pointing at a module of neither this route nor the
    schemas it compiles a branch from would let a tool or a fixture spelling the same word stand in
    for the code an operator was sent to."""
    read = [*GUIDE.named_keys("Troubleshooting"),
            *GUIDE.named_keys("Performance contract failures")]
    for token, (owner, reason) in sorted(KEY_OWNERS.items()):
        assert owner in ROUTE or owner in RECORDERS, (
            f"{token!r} is registered as {owner}'s - {reason} - but that is not a module of this "
            "route or of the schemas a branch is compiled from"
        )
        quoting = [(message, module) for message, module, found in read if found == token]
        assert quoting, \
            f"no fix of docs/training.md names {token!r} any more; drop its entry from KEY_OWNERS"
        unanswered = [message for message, module in quoting
                      if not word_spellings(module).spells(token)]
        assert unanswered, (
            f"every row naming {token!r} now credits a module that spells it, so the key has come "
            f"home from {owner}; drop its entry from KEY_OWNERS"
        )


def test_every_program_a_fix_names_is_one_the_module_it_credits_really_runs():
    """Not every bare word of a fix is a key. One row explains a bundle that would not extract by
    whichever stream `tar` or `sha256sum` wrote, because what failed is a command a pod ran rather
    than anything the contract set, and holding such a word to the words some module spells would
    credit a sentence of that module's own; registering it as a key owned elsewhere would say it is a
    key, which it is not. Each is therefore held to the lines the credited module really executes, so
    that the row goes on naming the command whose output the operator is about to read."""
    read = [*GUIDE.named_keys("Troubleshooting"),
            *GUIDE.named_keys("Performance contract failures")]
    named = [(message, module, token) for message, module, token in read
             if not word_spellings(module).spells(token) and token not in KEY_OWNERS]
    assert len(named) >= 2, (
        "docs/training.md must keep explaining a failed trusted-bundle check by the programs whose "
        "stream the operator is sent to; nothing else here holds a word naming a command"
    )
    for message, module, token in named:
        assert token in commands_run(module), (
            f"docs/training.md explains {message!r} with {token!r}, but {module} runs no program by "
            f"that name; name a command the module really runs, name the key it really reads, or "
            "register the module that owns the key"
        )


def test_the_phase_table_names_every_phase_a_branch_opens_with_the_budget_it_is_given():
    """The budget table is what an operator reads when a deadline cut a branch short, so it has to
    be the phases the verifier really opens: a label the code no longer writes sends that operator
    looking for a receipt the trial has none of, a phase with no row leaves a timeout with no budget
    to read, and a row keeping the old number says the run had time it did not have."""
    opened = phases(VERIFIER)
    budgets = {phase.label: phase.budget for phase in opened}
    assert len(budgets) == len(opened), \
        f"{VERIFIER} opens one phase label twice, so a single row cannot state its budget"
    documented = GUIDE.phase_rows(LAUNCH)
    assert set(documented) == set(budgets), (
        "the phase table disagrees with the phases a branch opens: "
        f"{sorted(set(documented) ^ set(budgets))}")
    drifted = {label: (sorted(map(str, documented[label])), sorted(map(str, budget)))
               for label, budget in budgets.items() if documented[label] != budget}
    assert not drifted, \
        f"the phase table states a budget no call site passes (stated, passed): {drifted}"
    # The section also states where these receipts land, which every phase of a branch has to obey
    # for the operator reading the table to find the record it describes.
    assert {phase.directory for phase in opened} == {"self.trial_paths.verifier_dir / 'phases'"}, \
        "every phase of a branch must be recorded under the trial's own verifier phase directory"
    # A row stating no budget of its own leaves the phase bounded by the one the base verifier opens
    # around the whole trial, so the name the section gives that phase has to be the one it opens.
    assert any(not budget for budget in documented.values()), \
        "a phase table whose every row states a budget would document no inherited deadline"
    enclosing = {phase.label for phase in phases(GRADED_VERIFIER)}
    assert len(enclosing) == 1, \
        f"{GRADED_VERIFIER} must open the one trial-wide phase a nested budget is bounded by"
    assert f"the enclosing {enclosing.pop()} phase" in GUIDE.section(LAUNCH), \
        "the row that states no budget must name the phase whose deadline it inherits"


def test_the_phase_table_states_which_phase_each_one_is_nested_in():
    """What a phase really has is its own budget cut down by every deadline above it, so an operator
    reading 600 seconds off a row is reading a ceiling and not what that phase got. Each row
    therefore states the phase it sits in, held against the chain a branch really opens: a call
    moved out of one phase into another leaves a row describing a deadline that no longer bounds it.
    """
    # Only this module and the base class it extends open phases of the tree; the third is the other
    # route's own verifier, held by its own guide and not reached from here. A fourth would make the
    # walk below able to pass through a phase opened where it cannot see it.
    openers = {module for module in ROUTE if calls_to(module, "phase")}
    assert openers == {VERIFIER, GRADED_VERIFIER, OTHER_ROUTE}, (
        "a module of the verification tree now opens a phase of its own, so the nesting this "
        f"section states may pass through it unread: {sorted(openers - {VERIFIER, GRADED_VERIFIER})}")
    assert not imported_names(VERIFIER, OTHER_ROUTE), \
        f"{VERIFIER} now enters {OTHER_ROUTE}, whose phases would enclose phases of this route"
    # The trial-wide phase is opened by the base class around its call into this verifier, so the
    # chain every phase of a branch hangs from is read off that call rather than spelled out.
    handed = nesting(GRADED_VERIFIER, BASE_ENTRY).handed[ENTRY]
    assert len(handed) == 1, \
        f"{GRADED_VERIFIER} enters {ENTRY} under more than one chain of phases: {sorted(handed)}"
    found = nesting(VERIFIER, ENTRY, next(iter(handed)))
    unreached = {phase.label for phase in phases(VERIFIER) if phase.label} - set(found.enclosing)
    assert not unreached, (
        "a phase of a branch is not reachable from where the route is entered, so no row can state "
        f"what bounds it: {sorted(unreached)}")
    assert GUIDE.phase_nesting(LAUNCH) == found.parents(), (
        "the phase table states a nesting a branch does not open (stated, opened): "
        f"{GUIDE.phase_nesting(LAUNCH)}, {found.parents()}")
    # A phase nested in nothing is a cleanup phase - that is the one way a phase of a branch gets a
    # budget nothing above it can spend - so a row naming no enclosing phase has to say so, or an
    # operator reads the empty statement as an omission rather than as a fresh budget.
    table = next(rows for rows in GUIDE.tables(LAUNCH) if rows[0][0] == "Phase")
    rooted = [row for row in table[1:] if found.parent(GUIDE.quoted(row[0])) is None]
    assert rooted, "a table whose every phase inherits a deadline would document no cleanup phase"
    unstated = [row[0] for row in rooted if "cleanup phase" not in " ".join(row[1:])]
    assert not unstated, \
        f"a row naming no enclosing phase must state that it is a cleanup phase: {unstated}"


def test_the_phase_table_states_the_figures_each_budget_is_arrived_at():
    """Where a row explains its budget, it repeats the number beside the token the call passes - the
    600 seconds an artifact download has are stated twice, once as the budget and once as the
    ceiling a shorter driver deadline cuts down. The second column is held to the call site already,
    so an explanation repeating a number the code no longer passes is exactly what would go stale
    unread: an operator would read one figure in the budget column and another in the sentence
    beside it."""
    arrived = budget_figures(VERIFIER)
    stated = GUIDE.phase_figures(LAUNCH)
    # The labels themselves are held by the reading above; comparing the sets here keeps a missing
    # row from being read as a row that states no figure.
    assert set(stated) == set(arrived), (
        "the phase table disagrees with the phases a branch opens: "
        f"{sorted(set(stated) ^ set(arrived))}")
    drifted = {label: (sorted(figures), sorted(arrived[label]))
               for label, figures in stated.items() if figures != arrived[label]}
    assert not drifted, (
        "the phase table explains a budget with a figure a branch does not arrive at it with "
        f"(stated, arrived at): {drifted}")
    # A reading that found no figure at all would pass against any table, and the rows that state
    # one are the two phases a branch bounds itself rather than inheriting a deadline.
    assert sum(len(figures) for figures in stated.values()) >= 2, \
        "a phase table stating no figure at all would hold this reading to nothing"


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
