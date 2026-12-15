"""Offline checks that the inference route's failure tables stay bound to the code behind them.

An operator reads these tables instead of the sources, so the way they rot is specific: a message
is reworded or its branch is deleted and the quote survives, a row credits a module the route never
runs, a message raised inside the Serve or the Benchmark job is tabulated as if the host raised
it - which would send someone looking for a traceback the host never produces - or a rejection
reaches an operator with no row at all. Each row is therefore held against the real module: the
text has to still be built by a `raise` of that module (or be returned by it for a caller to
raise), the host table may only name modules the host verifier runs, and the job table may only
name modules the trusted payload bundle ships. Two modules are held in the other direction too,
because their table coverage is complete: the liveness check both routes drive, whose every
rejection about a watched service has a row and whose rejections about its own call have none, and
the delivery helpers the host verifier runs, where coverage is only owed for the helpers this route
reaches - the same module serves the training route, which documents the rest in its own guide.

Both of those modules are read by specificity, because a row quotes only the fixed part of a
message: `probe failed:` is a piece of `Ray status probe failed:`, which a different branch raises
about a different probe. Each rejection is therefore credited to the row that names it most
specifically, and the result is held three ways - no row may be left standing for two rejections
that spell their message differently, no row may be left standing for none, and no row may quote a
piece that rejections it does not stand for build as well, which would leave it holding its own by
elimination and reachable from every other message of the module.

Those two are held to still being reachable as well, because none of the readings above says that
anything still arrives at a sentence the table promises: every failure of theirs has to be driven by
a case of this suite named after it, so a guard tightened upstream or a probe answered a step
sooner is reported by the row an operator would have been sent to.

What a row quotes in its first column is a piece, so what it writes in its fix is held too: a row
spelling the whole message out there is held to the shape the statement builds, and one marking a
piece of some other text - the prefix a rank's tail arrives under - to the module still writing that
piece. Both are where a reworded message rots unseen, since the piece in the first column goes on
matching whatever the rest of it becomes.

A fix also says which file to open, so every artifact a row quotes is held against the names this
route still writes: the modules of the verification tree, together with the platform adapters that
create the directories a job's output is collected into. A name the run fills in - the rank, the
driver's tag - is matched piece by piece around what the code interpolates, so a renamed receipt is
reported rather than left documented, and an operator is never sent to a file nothing produces.

A fix names keys as well as files - the contract setting a run was refused over, the field of the
receipt carrying the verdict - and a bare word like that is held to the module the row already
credits. Every fix of this route explains a message by keys the module raising it reads, so no
register of owners is needed here: a word some other module would have to answer for means the row
credits the wrong code, and the reading is the same one the training guide applies to its own.

One row is held against more than its own text. The note a silent process leaves cannot be
explained by the log it did not write, so its row names what that process was handed instead: the
receipts it sends an operator to are bound to the modules that write them, and the two processes it
says printed nothing are bound to what this route actually starts them from.

The guide's phase table is held the same two ways, against the `phase(...)` calls a scored run
opens: a label the code no longer writes sends an operator looking for a receipt the trial has none
of, a phase with no row leaves a timeout with no budget to read, and a row stating another budget
names a deadline nothing enforces. One phase of the verifier is opened under whatever label its
caller passes, which no reading of that module can name, so the whole verification tree is read for
a call that would owe this table a row for the family such a call names. Each row also states the
phase its own phase is nested in, held against the chain the route really opens from where the base
class enters it: a budget bounded by a deadline a row no longer names reads as time the phase had.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re

import pytest

from tests.delivery_rejections import (
    DELIVERY,
    NOT_A_RUN_FAILURE,
    assert_classified,
    route_run_failures,
)
from tests.guide_tables import (
    BACKTICKED,
    ROOT,
    Case,
    Coverage,
    Guide,
    artifact_names,
    budget_figures,
    calls_to,
    coverage,
    driven,
    imported_names,
    named_cases,
    nesting,
    parsed,
    phases,
    raised_texts,
    rejections,
    returned_texts,
    shapes,
    stated_budget,
    stated_name,
    string_literals,
    unexplained,
    word_spellings,
)
from verify.delivery import serve_controller
from verify.inference import infer_verifier
from verify.resources import PAYLOADS

GUIDE = Guide("docs/evaluation.md")
VERIFIER = "verify/inference/infer_verifier.py"
HOST = "Troubleshooting"
JOB = "Inside the Serve or Benchmark job"
# The section documenting what a scored run opens, phase by phase, and the budget each one is given.
PHASES = "Phases of a scored run"
# The base class the inference verifier extends, which opens the one trial-wide phase every phase of
# a scored run is nested in: a nested budget can only shorten the deadline it inherits from there.
GRADED_VERIFIER = "verify/grading/grm_verifier.py"
# How that base class is entered and the name it enters this verifier through, which is where the
# route itself begins. Reading the nesting from here is what places every later phase under the
# trial-wide one without a test having to state that chain.
BASE_ENTRY = "verify"
ENTRY = "_verify_impl"
# The training route's own verifier. It opens phases of its own under its own guide, and this route
# never enters it, so a phase it opens cannot enclose one of these.
OTHER_ROUTE = "verify/training/train_verifier.py"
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
# The two host messages that quote a job-side failure, so the job table has a way to the operator.
CARRIERS = ("Patched Serve job failed to start controller:", "Clean Benchmark job failed (rc=")
LIVENESS = "verify/grading/service_liveness.py"
# The exceptions the liveness check raises about the service it was asked to watch. Both are
# recorded as `service-failure/1` evidence beside the trial and reach an operator as its text.
WATCHED_SERVICE = ("ServiceExitedError", "ServiceProbeError")
# What the same module rejects about the call it was handed: a topology its caller built wrong, and
# a grace window that is not a window. Neither describes a run, so neither belongs in the table.
CALLER_INVARIANTS = ("Invalid service topology: ", "probe_failure_grace_sec must be positive")
CONTROLLER = "verify/delivery/serve_controller.py"
# The note a process that wrote nothing leaves behind, the script a rank is started from - the
# submission's own, so any output it had would have been the engine's - and the tag of the one
# detached driver this route dispatches with a compiled contract.
EMPTY_LOG = "<no log output>"
LAUNCH_SCRIPT = "launch.sh"
BENCHMARK_TAG = "clean-benchmark"
# The receipts that row sends an operator to, each registered against the module that writes it:
# the record of the layer one rank applied, and the compiled contract a driver is dispatched with.
# A run whose log carried nothing is read through these, so a name no module produces would send
# an operator looking for a file that is never written. Which call writes a name is not decidable
# from a text scan, so the registration pins the producer and the check below holds that producer
# to still spelling the name - a receipt that moves modules has to be re-registered here.
SILENT_PROCESS_RECEIPTS = {
    "oci-layer-rank-<n>.json": CONTROLLER,
    infer_verifier.CONFIG_NAME: VERIFIER,
}
# How a receipt name is told apart from a field, a flag, or a message in the same cell, and how a
# per-rank name is matched against the f-string a module spells it with.
RECEIPT = re.compile(r"^[\w.-]+(?:<n>[\w.-]*)?\.(?:json|log|tar\.gz)$")
RANK = re.compile(re.escape("<n>"))
# Where each completely covered module's failures are driven from. Only these two are read in that
# direction, because only their coverage is complete: a row of a module this guide documents in part
# may well be driven from a case of the training route's suites, and holding it here would report a
# gap that guide already owns. The delivery helpers are listed across every suite that drives one of
# the rejections this route can reach, since the helpers are entered from the host verifier, from the
# Ray isolation boundary, and from the detached driver alike.
DRIVEN_BY = {
    LIVENESS: ("tests/test_service_liveness_diagnostics.py",),
    DELIVERY: ("tests/test_patch_eval.py", "tests/test_ray_isolation_boundaries.py",
               "tests/test_ray_isolation_contract.py", "tests/test_serve_port_probe.py",
               "tests/test_infer_failure_diagnostics.py", "tests/test_train_detached_driver.py"),
}


def verifier_imports() -> set[str]:
    """Return the modules the host verifier imports absolutely, as repository paths."""
    tree = ast.parse((ROOT / VERIFIER).read_text())
    return {f"{node.module.replace('.', '/')}.py" for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module and not node.level}


def prose_quotes(title: str) -> set[str]:
    """Return every backticked token of one section outside its tables."""
    return {token for line in GUIDE.section(title).splitlines() if not line.startswith("|")
            for token in BACKTICKED.findall(line)}


def test_every_quoted_host_message_is_raised_by_the_module_the_guide_names():
    """A quoted message is only useful while an operator can still find it in the module named."""
    header, *body = GUIDE.tables(HOST)[0]
    assert header[:2] == ["Message", "Raised by"], \
        "the troubleshooting table must quote a message and name the module that raises it"
    assert len(body) >= 48, \
        "the troubleshooting table must cover the named host rejections of every run stage"
    for message, module in GUIDE.failure_rows(HOST):
        assert (ROOT / module).is_file(), f"docs/evaluation.md names an untracked module: {module}"
        handed = returned_texts(module)
        assert not any(message in text for text in handed.recorded), (
            f"docs/evaluation.md lists {message!r} as raised, but {module} collects it into a "
            "failure list; the inference route scores no such list, so the row would be unreachable"
        )
        assert not any(message in text for text in handed.unattributed), (
            f"docs/evaluation.md lists {message!r} as raised, but {module} hands that text back in "
            "a shape tests/guide_tables.py cannot place; raise it, or hand it back from a function "
            "that promises a string so the row says how an operator reads it"
        )
        # A module may hand a note back for a caller to interpolate into its own raised message,
        # which is how an absent log tail and a silent command reach an operator.
        assert any(message in text for text in [*raised_texts(module), *handed.note_texts()]), (
            f"docs/evaluation.md quotes {message!r} as a message of {module}, but the module "
            "neither raises it nor returns it for a caller to raise"
        )


def liveness_rows() -> list[str]:
    """Return the messages the host table credits the shared liveness check with raising."""
    return [message for message, module in GUIDE.failure_rows(HOST) if module == LIVENESS]


def test_the_liveness_rejections_are_split_by_the_exception_each_one_builds():
    """The two checks below rest on this split, so the module may not grow a third kind of
    rejection without saying which side it falls on: an operator-facing failure of the service
    being watched, or an invariant about the call this module was handed."""
    named = {rejection.exception for rejection in rejections(LIVENESS)} - {None}
    assert named == {*WATCHED_SERVICE, "ValueError"}, (
        f"{LIVENESS} raises {sorted(named)}; classify a new exception as a failure of the watched "
        "service, which docs/evaluation.md has to tabulate, or as an invariant of its own call"
    )
    invariants = {rejection.texts for rejection in rejections(LIVENESS)
                  if rejection.exception == "ValueError"}
    assert invariants == {(text,) for text in CALLER_INVARIANTS}, (
        f"{LIVENESS} rejects its own call with {sorted(invariants)}; a new one is only a caller "
        "invariant while no operator can act on it, so state it here or raise it as a failure"
    )


def liveness_coverage() -> Coverage:
    """Return how the host table's rows divide the liveness rejections about a watched service."""
    return coverage(liveness_rows(), [rejection for rejection in rejections(LIVENESS)
                                      if rejection.exception in WATCHED_SERVICE])


def test_the_host_table_names_every_liveness_rejection_about_a_watched_service():
    """The other direction of the binding, held for the one check both routes drive: a row cannot
    outlive its message, and a message cannot stay undocumented either. Every rejection this check
    reports about a service is infrastructure evidence an operator has to place, and a new one
    beside them would otherwise reach a job directory with nothing in the guide to read it by."""
    assert liveness_rows(), \
        f"docs/evaluation.md must keep the rejections of {LIVENESS} in its table"
    unnamed = liveness_coverage().unnamed
    assert not unnamed, (
        f"{LIVENESS} rejects a watched service with {[rejection.texts for rejection in unnamed]}, "
        "but no troubleshooting row of docs/evaluation.md quotes it; document the rejection, or "
        "raise it from a module the guide covers only in part"
    )


def test_the_host_table_leaves_out_what_the_liveness_check_rejects_about_its_own_call():
    """A row for a caller invariant would send an operator to triage a trial over a defect in the
    verifier's own code, and no artifact of that trial would explain it."""
    quoted = liveness_rows()
    for rejection in rejections(LIVENESS):
        if rejection.exception in WATCHED_SERVICE or not rejection.texts:
            continue
        claimed = [message for message in quoted if rejection.quoted_by(message)]
        assert not claimed, (
            f"docs/evaluation.md quotes {claimed} for {rejection.texts}, which {LIVENESS} raises "
            "against its caller rather than about a watched service; a trial cannot be triaged "
            "from it, so the row belongs in a directory guide instead"
        )


def delivery_rows() -> list[str]:
    """Return the messages the host table credits the delivery helpers with raising."""
    return [message for message, module in GUIDE.failure_rows(HOST) if module == DELIVERY]


def test_the_delivery_rejections_are_split_by_the_exception_each_one_builds():
    """The two checks below rest on this split, so it is read where both route guides can apply it:
    the delivery helpers may not grow a rejection of a third kind without saying whether it fails
    the run they were driving, which this guide has to tabulate, or rejects a call built wrong and
    signals something they answer themselves, which an operator cannot act on."""
    assert_classified()


def delivery_coverage() -> Coverage:
    """Return how the host table's rows divide the delivery rejections this route can reach."""
    return coverage(delivery_rows(), route_run_failures(VERIFIER))


def test_the_host_table_names_every_delivery_rejection_the_verifier_can_reach():
    """The other direction of the binding for the delivery helpers, scoped to the helpers the host
    verifier imports and whatever those call: every failure of the run they can report on this
    route is a stage an operator has to place, and a new one beside them would otherwise abort a
    trial with nothing in the guide to read it by. The helpers this route never calls are the
    training route's, and docs/training.md tabulates those."""
    assert delivery_rows(), \
        f"docs/evaluation.md must keep the rejections of {DELIVERY} in its table"
    unnamed = delivery_coverage().unnamed
    assert not unnamed, (
        f"{DELIVERY} rejects a run with {[rejection.texts for rejection in unnamed]}, but no "
        "troubleshooting row of docs/evaluation.md quotes it; document the rejection, or raise it "
        "from a helper the host verifier does not reach"
    )


def completely_covered() -> dict[str, Coverage]:
    """Return the attribution of each module whose table coverage this guide holds completely."""
    return {LIVENESS: liveness_coverage(), DELIVERY: delivery_coverage()}


def test_no_row_of_a_completely_covered_module_stands_for_a_second_rejection():
    """A row quotes the fixed part of a message, so a short quote reaches a longer message another
    branch builds: `probe failed:` is a piece of `Ray status probe failed:`. Coverage held by bare
    containment would let that row answer for both, and deleting the Ray row would leave its
    transport failure documented by a fix about a per-pod probe that was never run. A row is
    therefore allowed to stand for several rejections only while they spell the message the same
    way, which is one failure raised from two branches."""
    for module, found in completely_covered().items():
        conflated = found.conflated()
        assert not conflated, (
            f"docs/evaluation.md rows {sorted(conflated)} each cover rejections of {module} that "
            f"spell their message differently ({conflated}); quote a longer piece of each message "
            "so every rejection has the row whose fix explains it"
        )


def test_every_row_of_a_completely_covered_module_explains_a_rejection_of_its_own():
    """The same attribution read the other way. A row that no rejection is credited to is one a
    more specific row already explains, so an operator meeting the failure reads two fixes and at
    least one of them is stale - unless the row is the one naming a note the module hands a caller
    to raise, which is how an absent log tail is tabulated. The notes are credited by the same
    specificity, so a row quoting a piece of one another row already stands for, or a quote cut
    down from a message until it landed inside a note, is still reported."""
    for module, found in completely_covered().items():
        stale = unexplained(module, found)
        assert not stale, (
            f"docs/evaluation.md rows {list(stale)} quote {module} but name neither a rejection "
            "nor a note that a more specific row does not already name; drop the row, or quote "
            "the message of the rejection it was meant to explain"
        )


def test_every_row_of_a_completely_covered_module_quotes_a_piece_only_its_rejection_builds():
    """What the two readings above cannot see, because both rest on the attribution rather than on
    the quote: a row cut down to a piece every branch of the module builds - the rank label, the
    joiner before the pod - keeps the rejection no longer row claimed, so it is neither conflated
    nor shadowed, and the text is still raised by the module the row names. It explains nothing
    though: an operator holding one of the other messages finds that same piece in it and is sent
    to this fix. A quote has to be a stem of the message it stands for, which two branches raising
    one text share and no third rejection builds."""
    for module, found in completely_covered().items():
        ambiguous = found.ambiguous()
        assert not ambiguous, (
            f"docs/evaluation.md rows {sorted(ambiguous)} quote pieces of {module} that rejections "
            f"they do not stand for build as well ({ambiguous}); quote the stem of the message "
            "each row explains, so a different failure cannot be read through this fix"
        )


def driving_cases(module: str) -> tuple[Case, ...]:
    """Return every case that holds a refusal of one module to a sentence, by its pytest id."""
    return tuple(case for tests in DRIVEN_BY[module] for case in named_cases(tests))


@pytest.mark.parametrize("module", tuple(DRIVEN_BY), ids=[Path(name).stem for name in DRIVEN_BY])
def test_every_failure_this_guide_documents_whole_is_driven_by_a_case_that_names_it(module):
    """The third direction of the binding, for the two modules this guide covers completely.

    The readings above hold each row to a statement that still builds its message and each statement
    to a row, which leaves a failure free to stop being raised at all - a guard tightened upstream,
    a probe answered a step sooner, a branch that returns early now - while the table goes on
    promising a sentence nothing arrives at. A case that drives the failure closes that, and this
    holds the case to its name as well: a case pytest numbers by position cannot be cited by a
    reviewer or by whoever reworks the module next, so a failure driven only from one is reported
    here as driven by nothing nameable. The last reading guards the sentence itself - one short
    enough to sit inside two of these failures keeps passing while the one it was written for is
    reworded into the other, so it names neither.
    """
    attributed_rows = completely_covered()[module]
    found = driven(attributed_rows.read, driving_cases(module))
    assert found.read, f"{module} builds no failure for the cases in {DRIVEN_BY[module]} to drive"
    undriven = [attributed_rows.documenting(built) for built in found.undriven()]
    assert not undriven, (
        f"docs/evaluation.md sends an operator to {undriven}, but no case in {DRIVEN_BY[module]} "
        f"reaches that failure of {module}; drive it from a case named after it, or drop the row "
        "together with the failure"
    )
    positional = [attributed_rows.documenting(built) for built in found.positional()]
    assert not positional, (
        f"docs/evaluation.md sends an operator to {positional}, which is driven only from a table "
        f"row pytest numbers by position, so no review of {module} can cite the case; declare "
        "`ids=` naming the defect each row plants"
    )
    assert not found.unspecific(), (
        f"cases in {DRIVEN_BY[module]} holding a sentence that names more than one failure of "
        f"{module}: {found.unspecific()}"
    )


def test_the_host_table_leaves_out_the_delivery_rejections_this_route_cannot_produce():
    """A row for a call invariant would send an operator to triage a trial over a defect in trusted
    code, and a row for a helper only the training route calls promises a failure this route never
    produces: either way the stage it names cannot be the one that failed."""
    documented = {rejection.texts for rejection in route_run_failures(VERIFIER)}
    for rejection in rejections(DELIVERY):
        if rejection.texts in documented or not any(rejection.texts):
            continue
        claimed = [message for message in delivery_rows() if rejection.quoted_by(message)]
        reason = ("rejects the call a trusted caller built, or signals something it answers itself"
                  if rejection.exception in NOT_A_RUN_FAILURE
                  else f"is raised by a helper {VERIFIER} never reaches")
        assert not claimed, (
            f"docs/evaluation.md quotes {claimed} for {rejection.texts}, which {DELIVERY} "
            f"{reason}; a trial of this route cannot be triaged from it, so the row belongs in "
            "the guide of the route that runs it, or in none"
        )


def fix_cell(title: str, message: str) -> str:
    """Return the fix column of the one row of a table that quotes *message*."""
    _, *body = GUIDE.tables(title)[0]
    found = [row[2] for row in body if GUIDE.quoted(row[0]) == message]
    assert len(found) == 1, \
        f"docs/evaluation.md must keep exactly one '{title}' row quoting {message!r}"
    return found[0]


def writes(module: str, name: str) -> bool:
    """Say whether one module still spells one receipt name, per rank or whole."""
    pattern = RANK.sub(lambda _: r"(?:\{[^{}]+\}|\d+)", re.escape(name))
    return re.search(pattern, (ROOT / module).read_text()) is not None


def dispatched_names(tag: str) -> set[str]:
    """Return the names the host verifier interpolates into the command of one detached run."""
    found: set[str] = set()
    for node in ast.walk(parsed(VERIFIER)):
        if not isinstance(node, ast.Call):
            continue
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        named = keywords.get("tag")
        command = keywords.get("command")
        if command is None or not isinstance(named, ast.Constant) or named.value != tag:
            continue
        found |= {stated_name(child.value) or "" for child in ast.walk(command)
                  if isinstance(child, ast.FormattedValue)}
    return found


def test_the_empty_log_row_sends_an_operator_to_receipts_this_route_writes():
    """The fix for a log that carried nothing cannot be read in that log, so the row names the
    files the run wrote elsewhere - and a row naming a file no module produces is worse than no
    row, because an operator cannot tell an absent receipt from one they failed to find. Each name
    is therefore registered against the module that writes it, and a new one has to be registered
    here rather than quoted into the row untested."""
    quoted = {token for token in BACKTICKED.findall(fix_cell(HOST, EMPTY_LOG))
              if RECEIPT.match(token)}
    assert quoted == set(SILENT_PROCESS_RECEIPTS), (
        f"docs/evaluation.md sends an operator reading {EMPTY_LOG!r} to {sorted(quoted)}; register "
        "each receipt here with the module that writes it, so no row can name an absent file"
    )
    for name, module in SILENT_PROCESS_RECEIPTS.items():
        assert writes(module, name), (
            f"docs/evaluation.md tells an operator to read {name} when a log carried nothing, "
            f"but {module} no longer writes it"
        )


def test_the_empty_log_row_names_what_this_route_starts_each_silent_process_from():
    """The same row says which process printed nothing, and both halves are held here. A rank is
    started from the submission's own launch script, so that script is what an operator reads to
    see what died before its first write. The trusted benchmark driver is dispatched with the
    compiled contract instead, which is why the row sends an operator to the contract rather than
    into the bundle: a route that handed either process something else would leave the row naming
    the wrong input, with nothing in the empty log to contradict it."""
    cell = fix_cell(HOST, EMPTY_LOG)
    runner = serve_controller.ServiceRunner(0, "/workspace/engine")
    assert str(runner.launch_script) == f"/workspace/engine/{LAUNCH_SCRIPT}", (
        f"{CONTROLLER} starts a rank from {runner.launch_script}, which docs/evaluation.md calls "
        f"the submission's own {LAUNCH_SCRIPT}"
    )
    assert LAUNCH_SCRIPT in BACKTICKED.findall(cell), (
        f"docs/evaluation.md must keep naming {LAUNCH_SCRIPT} as what a silent rank was running, "
        f"because {CONTROLLER} starts the rank from nothing else"
    )
    assert "CONFIG_NAME" in dispatched_names(BENCHMARK_TAG), (
        f"{VERIFIER} dispatches the {BENCHMARK_TAG} driver without "
        f"{infer_verifier.CONFIG_NAME}; docs/evaluation.md would send an operator to a contract "
        "that driver was never handed"
    )


def test_the_host_table_only_names_modules_the_host_verifier_runs():
    """A row crediting a module the route never loads describes a failure that cannot happen."""
    imported = verifier_imports()
    for message, module in GUIDE.failure_rows(HOST):
        assert module == VERIFIER or module in imported, (
            f"docs/evaluation.md credits {module} with raising {message!r} on the host, "
            f"but {VERIFIER} does not import it"
        )


def test_every_quoted_job_message_is_raised_by_a_module_the_bundle_ships():
    """The job table documents trusted code that runs remotely, so the bundle has to ship it."""
    header, *body = GUIDE.tables(JOB)[0]
    assert header[:2] == ["Message", "Raised by"], \
        "the job table must quote a message and name the module that raises it"
    assert len(body) >= 18, \
        "the job table must cover the named rejections of the controller and the benchmark driver"
    for message, module in GUIDE.failure_rows(JOB):
        name = module.rpartition("/")[2]
        assert PAYLOADS.get(name) == module.removeprefix("verify/"), (
            f"docs/evaluation.md credits {module} with a failure inside the job, but "
            "verify/resources.py does not ship it in the trusted payload bundle"
        )
        assert any(message in text for text in raised_texts(module)), (
            f"docs/evaluation.md quotes {message!r} as a message of {module}, "
            "but the module no longer raises it"
        )


def test_the_job_table_names_the_host_messages_that_carry_it():
    """A job-side message reaches an operator only inside a host message, so the section says which
    one; a reworded carrier would otherwise leave the table with no way back to the host table."""
    quotes = prose_quotes(JOB)
    raised = {message for message, _ in GUIDE.failure_rows(HOST)}
    for carrier in CARRIERS:
        assert carrier in quotes, \
            f"the job section must name the host message that quotes a job failure: {carrier!r}"
        assert carrier in raised, \
            f"docs/evaluation.md names {carrier!r} as a carrier but does not tabulate it as raised"


def test_neither_table_quotes_the_same_message_twice():
    """One message with two rows is two fixes for one failure, and one of them is stale."""
    for title in (HOST, JOB):
        messages = [message for message, _ in GUIDE.failure_rows(title)]
        repeated = {message for message in messages if messages.count(message) > 1}
        assert not repeated, f"docs/evaluation.md: '{title}' quotes a message twice: {repeated}"


def test_the_two_tables_never_claim_the_same_text():
    """One text cannot be raised on the host and inside the job it is quoted into."""
    host = {message for message, _ in GUIDE.failure_rows(HOST)}
    job = {message for message, _ in GUIDE.failure_rows(JOB)}
    assert not host & job, \
        f"docs/evaluation.md tabulates the same text on both sides: {host & job}"


def test_every_spelled_out_message_keeps_the_shape_the_module_builds():
    """A row quotes only as much of a message as will stay stable and then spells the whole thing
    out in the fix beside it, which is the form an operator matches a log line against. The quote in
    the first column goes on matching while the rest of the message is reworded around it, so the
    spelling is held to the statement that builds it: the fixed text has to still be the module's,
    and a placeholder is read only where the module interpolates a value. Being more concrete there
    is fine - a message rendering a module constant is more use to an operator spelled out - but
    differing from the text itself leaves an operator grepping for a line nothing writes."""
    spelled = [*GUIDE.spelled_messages(HOST), *GUIDE.spelled_messages(JOB)]
    assert len(spelled) >= 8, \
        "docs/evaluation.md must keep spelling out the messages whose rows quote only a piece"
    for message, module, token in spelled:
        built = [shape for shape in shapes(module)
                 if shape.spells(token) and any(message in piece for piece in shape.fixed())]
        assert built, (
            f"docs/evaluation.md spells the {message!r} row's message as {token!r}, but {module} "
            f"builds no text of that shape; spell it the way the statement does, or quote a piece "
            "of the message rather than the whole of it"
        )


def test_every_marked_piece_of_a_text_is_still_written_by_the_module_named():
    """Some rows explain a failure by a piece of another text instead - the prefix a rank's tail
    arrives under, the one line a probe is expected to leave on stdout - because that piece is what
    an operator greps a job directory for. The sentence marks it as a piece rather than tabulating
    it, so nothing of this guide goes red when the module stops writing it, and the operator is left
    looking for a marker the code no longer emits."""
    marked = [*GUIDE.marked_pieces(HOST), *GUIDE.marked_pieces(JOB)]
    assert len(marked) >= 5, \
        "docs/evaluation.md must keep naming the markers an operator greps a job directory for"
    for message, module, piece in marked:
        assert any(piece in text for text in string_literals(parsed(module))), (
            f"docs/evaluation.md sends an operator reading {message!r} looking for {piece!r}, "
            f"but {module} no longer writes it"
        )


def test_every_artifact_a_fix_names_is_one_this_route_still_writes():
    """Most fixes end by naming the file to open, and that name is the part an operator has to be
    able to find: a receipt renamed in the code leaves the row sending someone to a file that is
    never written, which reads exactly like an artifact the run failed to produce. Each name is
    therefore read against what the route still spells, segment by segment, with the rank or the
    tag standing where the code interpolates it - and a file a driver tags and a helper gives its
    extension to is read as the two halves its name really has."""
    names = artifact_names(WRITERS)
    read = [*GUIDE.named_artifacts(HOST), *GUIDE.named_artifacts(JOB)]
    assert len(read) >= 20, \
        "docs/evaluation.md must keep naming the artifacts an operator triages a failed trial from"
    for message, _, token in read:
        unwritten = names.unwritten(token)
        assert not unwritten, (
            f"docs/evaluation.md sends an operator reading {message!r} to {token!r}, but no module "
            f"of this route writes {', '.join(unwritten)}; name the file the run really produces, "
            "or drop the name rather than leaving one nothing writes"
        )


def test_every_artifact_the_sections_name_is_one_this_route_still_writes():
    """The fixes are not the only place this guide sends an operator to a file: its sections say
    where the score record lands, which log an engine's own output goes to, and where a submission is
    read from, and a sentence like that goes stale with nothing to show for it - no row states the
    name, so a rename leaves prose pointing at a file no run has. Every name these sentences place
    in a run's tree is therefore held to what the route still spells, exactly as a fix is."""
    names = artifact_names(WRITERS)
    read = GUIDE.prose_artifacts()
    assert len(read) >= 6, \
        "docs/evaluation.md must keep naming the artifacts its sections send an operator to"
    for token in read:
        unwritten = names.unwritten(token)
        assert not unwritten, (
            f"docs/evaluation.md names {token!r} in a sentence, but no module of this route writes "
            f"{', '.join(unwritten)}; name the file the run really produces, or drop the name "
            "rather than leaving one nothing writes"
        )


def test_every_key_a_fix_names_is_one_the_module_beside_it_still_spells():
    """Before a fix names a file it names a key: the contract setting a run was refused over, the
    field of the receipt carrying the verdict, the count an operator compares against a deadline.
    That word is the last quote of the sentence nothing else here holds - it has no path, no case
    and no extension to tell it apart - so a renamed key leaves the row explaining a failure by a
    setting that no longer exists. Every one is read against the module the row already credits,
    which for this guide is where each of them lives: a fix of this route explains a message by the
    keys the module raising it reads, so a word that needs some other module to answer for it is a
    sign the row is crediting the wrong code rather than something to register."""
    read = [*GUIDE.named_keys(HOST), *GUIDE.named_keys(JOB)]
    assert len(read) >= 12, \
        "docs/evaluation.md must keep naming the keys an operator reads a failed trial by"
    for message, module, token in read:
        assert word_spellings(module).spells(token), (
            f"docs/evaluation.md explains {message!r} with {token!r}, but {module} no longer "
            f"spells it; name the key that module really reads, or credit the module that owns "
            "the key rather than leaving a fix pointing at a setting nothing has"
        )


def test_the_phase_table_names_every_phase_a_scored_run_opens_with_the_budget_it_is_given():
    """An operator holding a `TIMED_OUT` receipt reads this table instead of the sources, so its
    labels have to be the ones the verifier really opens: a label the code no longer writes sends
    that operator looking for a receipt the trial has none of, a phase with no row leaves a timeout
    with no budget to read, and a row stating another budget names a deadline nothing enforces."""
    opened = phases(VERIFIER)
    named = [found for found in opened if found.label is not None]
    budgets = {found.label: found.budget for found in named}
    assert len(budgets) == len(named), \
        f"{VERIFIER} opens one phase label twice, so a single row cannot state its budget"
    documented = GUIDE.phase_rows(PHASES)
    assert set(documented) == set(budgets), (
        "the phase table disagrees with the phases a scored run opens: "
        f"undocumented={sorted(set(budgets) - set(documented))}, "
        f"stale={sorted(set(documented) - set(budgets))}")
    drifted = {label: (stated, budgets[label]) for label, stated in documented.items()
               if stated != budgets[label]}
    assert not drifted, \
        f"the phase table states a budget no call site passes (stated, passed): {drifted}"
    # The section sends an operator to the trial's own phase directory, which every one of these
    # receipts has to land in for them to be there.
    assert {found.directory for found in named} == {"self.trial_paths.verifier_dir / 'phases'"}, \
        "every phase of a scored run must be recorded under the trial's own verifier phase directory"
    # A row stating no budget of its own leaves the phase bounded by the one the graded verifier
    # opens around the whole trial, so every such row has to name that phase - and by the name it
    # is really opened under, read off the base class rather than spelled out here.
    assert not all(documented.values()), \
        "a phase table whose every row states a budget would document no inherited deadline"
    enclosing = {found.label for found in phases(GRADED_VERIFIER)}
    assert len(enclosing) == 1, \
        f"{GRADED_VERIFIER} must open the one trial-wide phase a nested budget is bounded by"
    inherited = f"the enclosing {enclosing.pop()} phase"
    table = next(rows for rows in GUIDE.tables(PHASES) if rows[0][0] == "Phase")
    unnamed = [row[0] for row in table[1:] if not stated_budget(row[1]) and inherited not in row[1]]
    assert not unnamed, \
        f"a row that states no budget must name the phase whose deadline it inherits: {unnamed}"
    # A phase opened under a label its caller passes carries whatever that caller named it, which
    # this reading cannot tabulate. The table owes it a row the moment some module of the route
    # opens one, so asserting that none does is what keeps that omission from passing quietly.
    handed_in = {found.opener for found in opened if found.label is None}
    reached = {(module, opener, line) for opener in handed_in
               for module in ROUTE for line in calls_to(module, opener)}
    assert not reached, (
        "a phase is now opened under a label its caller names, so the section must document the "
        f"family those calls name: {sorted(reached)}")


def test_the_phase_table_states_which_phase_each_one_is_nested_in():
    """What a phase really has is its own budget cut down by every deadline above it, so an operator
    reading 600 seconds off a row is reading a ceiling and not what that phase got. Each row
    therefore states the phase it sits in, held against the chain the route really opens: a call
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
    # chain every phase of a scored run hangs from is read off that call rather than spelled out.
    handed = nesting(GRADED_VERIFIER, BASE_ENTRY).handed[ENTRY]
    assert len(handed) == 1, \
        f"{GRADED_VERIFIER} enters {ENTRY} under more than one chain of phases: {sorted(handed)}"
    found = nesting(VERIFIER, ENTRY, next(iter(handed)))
    assert set(found.enclosing) == {phase.label for phase in phases(VERIFIER) if phase.label}, (
        "a phase of a scored run is not reachable from where the route is entered, so no row can "
        f"state what bounds it: {sorted({phase.label for phase in phases(VERIFIER) if phase.label} - set(found.enclosing))}")
    assert GUIDE.phase_nesting(PHASES) == found.parents(), (
        "the phase table states a nesting the route does not open (stated, opened): "
        f"{GUIDE.phase_nesting(PHASES)}, {found.parents()}")
    # A phase nested in nothing is a cleanup phase - that is the one way a phase of a scored run
    # gets a budget nothing above it can spend - so a row naming no enclosing phase has to say so,
    # or an operator reads the empty statement as an omission rather than as a fresh budget.
    table = next(rows for rows in GUIDE.tables(PHASES) if rows[0][0] == "Phase")
    rooted = [row for row in table[1:] if found.parent(GUIDE.quoted(row[0])) is None]
    assert rooted, "a table whose every phase inherits a deadline would document no cleanup phase"
    unstated = [row[0] for row in rooted if "cleanup phase" not in " ".join(row[1:])]
    assert not unstated, \
        f"a row naming no enclosing phase must state that it is a cleanup phase: {unstated}"


def test_the_phase_table_states_the_figures_each_budget_is_arrived_at():
    """Two of these budgets are not a number the row can simply quote: one is sized from the
    workload the contract declares and the other from what the platform estimates a transfer at, so
    the row states the floor, the multiplier, and the ceiling that bound them. Those are the figures
    an operator compares against the budget a receipt reports, and nothing else states them - the
    second column names only the local the call passes - so a floor raised in the code leaves the
    row explaining a number no run is bounded by, and a figure dropped from the row leaves one an
    operator cannot find."""
    arrived = budget_figures(VERIFIER)
    stated = GUIDE.phase_figures(PHASES)
    # The labels themselves are held by the reading above; comparing the sets here keeps a missing
    # row from being read as a row that states no figure.
    assert set(stated) == set(arrived), (
        "the phase table disagrees with the phases a scored run opens: "
        f"undocumented={sorted(set(arrived) - set(stated))}, "
        f"stale={sorted(set(stated) - set(arrived))}")
    drifted = {label: (figures, arrived[label]) for label, figures in stated.items()
               if figures != arrived[label]}
    assert not drifted, (
        "the phase table explains a budget with a figure the route does not arrive at it with "
        f"(stated, arrived at): {drifted}")
    # A reading that found no figure at all would pass against any table, and these two budgets are
    # the reason the column exists: both are computed, and neither is a number any row could quote.
    computed = {label for label, figures in arrived.items() if len(figures) > 1}
    assert len(computed) >= 2, (
        "a scored run no longer derives a phase budget from more than one figure, so this reading "
        f"holds the column that explains such a derivation to nothing: {sorted(computed)}")
