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
specifically, and the result is held both ways - no row may be left standing for two rejections
that spell their message differently, and no row may be left standing for none.

One row is held against more than its own text. The note a silent process leaves cannot be
explained by the log it did not write, so its row names what that process was handed instead: the
receipts it sends an operator to are bound to the modules that write them, and the two processes it
says printed nothing are bound to what this route actually starts them from.
"""
from __future__ import annotations

import ast
import builtins
import re

from tests.guide_tables import (
    BACKTICKED,
    ROOT,
    Coverage,
    Guide,
    Rejection,
    coverage,
    parsed,
    raised_texts,
    reached,
    rejections,
    rejections_in,
    returned_texts,
    stated_name,
    unexplained,
)
from verify.delivery import patch_eval, serve_controller
from verify.inference import infer_verifier
from verify.resources import PAYLOADS

GUIDE = Guide("docs/evaluation.md")
VERIFIER = "verify/inference/infer_verifier.py"
HOST = "Troubleshooting"
JOB = "Inside the Serve or Benchmark job"
# The two host messages that quote a job-side failure, so the job table has a way to the operator.
CARRIERS = ("Patched Serve job failed to start controller:", "Clean Benchmark job failed (rc=")
LIVENESS = "verify/grading/service_liveness.py"
# The exceptions the liveness check raises about the service it was asked to watch. Both are
# recorded as `service-failure/1` evidence beside the trial and reach an operator as its text.
WATCHED_SERVICE = ("ServiceExitedError", "ServiceProbeError")
# What the same module rejects about the call it was handed: a topology its caller built wrong, and
# a grace window that is not a window. Neither describes a run, so neither belongs in the table.
CALLER_INVARIANTS = ("Invalid service topology: ", "probe_failure_grace_sec must be positive")
DELIVERY = "verify/delivery/patch_eval.py"
# The local name the delivery helpers raise after selecting an exception class from remote evidence.
SELECTED = "error_type"
# What the delivery helpers reject about the run they were driving: a remote command, the platform,
# or the compiled contract the run was dispatched with. Each one aborts the trial on the host and
# reaches an operator as its own failure, so the table owes every one of them a row.
RUN_FAILURES = ("RuntimeError", SELECTED)
# The rest, which no row may claim. A `ValueError` or a `TypeError` rejects the call a trusted
# caller built, and no artifact of the trial explains it. A `TimeoutError` or a `TransientError` is
# a signal this module answers itself: the shared Ray deadline is converted into the attestation
# timeout the table does quote, and a transient port probe is retried until `retry_async` reports
# its own exhaustion instead.
NOT_A_RUN_FAILURE = ("ValueError", "TypeError", "TimeoutError", "TransientError")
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
        assert any(message in text for text in [*raised_texts(module), *handed.notes]), (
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


def delivery_entry_points() -> set[str]:
    """Return the names the host verifier imports from the delivery helpers."""
    imported = DELIVERY.removesuffix(".py").replace("/", ".")
    tree = ast.parse((ROOT / VERIFIER).read_text())
    return {alias.name for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == imported
            for alias in node.names}


def delivery_rows() -> list[str]:
    """Return the messages the host table credits the delivery helpers with raising."""
    return [message for message, module in GUIDE.failure_rows(HOST) if module == DELIVERY]


def host_delivery_rejections() -> list[Rejection]:
    """Return the rejections of the delivery helpers this route can actually reach."""
    return [rejection for node in reached(DELIVERY, delivery_entry_points()).values()
            for rejection in rejections_in(node)]


def selected_exceptions() -> set[type]:
    """Return the exception classes the delivery helpers bind to `error_type` before raising it."""
    found: set[type] = set()
    for node in ast.walk(parsed(DELIVERY)):
        if not isinstance(node, ast.Assign) or not any(
                isinstance(target, ast.Name) and target.id == SELECTED for target in node.targets):
            continue
        for child in ast.walk(node.value):
            name = stated_name(child) or ""
            candidate = getattr(patch_eval, name, None) or getattr(builtins, name, None)
            if isinstance(candidate, type) and issubclass(candidate, BaseException):
                found.add(candidate)
    return found


def test_the_delivery_rejections_are_split_by_the_exception_each_one_builds():
    """The two checks below rest on this split, so the delivery helpers may not grow a rejection of
    a fourth kind without saying which side it falls on: a failure of the run they were driving,
    which this guide has to tabulate, or a call built wrong and a signal they answer themselves,
    which an operator cannot act on. The selected exception is held to the same reading: it is only
    a failure of the run while every class it can carry is one."""
    named = {rejection.exception for rejection in rejections(DELIVERY)} - {None}
    assert named == {*RUN_FAILURES, *NOT_A_RUN_FAILURE}, (
        f"{DELIVERY} raises {sorted(named)}; classify a new exception as a failure of the run, "
        "which docs/evaluation.md has to tabulate, or as a call invariant and a signal of its own"
    )
    selected = selected_exceptions()
    assert selected and all(issubclass(kind, RuntimeError) for kind in selected), (
        f"{DELIVERY} raises {SELECTED} as a failure of the run, but the classes it can hold are "
        f"{sorted(kind.__name__ for kind in selected)}; keep every one of them a RuntimeError"
    )


def delivery_coverage() -> Coverage:
    """Return how the host table's rows divide the delivery rejections this route can reach."""
    return coverage(delivery_rows(), [rejection for rejection in host_delivery_rejections()
                                      if rejection.exception in RUN_FAILURES])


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
    least one of them is stale - unless the row quotes a note the module hands a caller to raise,
    which is how an absent log tail is tabulated."""
    for module, found in completely_covered().items():
        stale = unexplained(module, found)
        assert not stale, (
            f"docs/evaluation.md rows {list(stale)} quote {module} but name no rejection a more "
            "specific row does not already name; drop the row, or quote the message of the "
            "rejection it was meant to explain"
        )


def test_the_host_table_leaves_out_the_delivery_rejections_this_route_cannot_produce():
    """A row for a call invariant would send an operator to triage a trial over a defect in trusted
    code, and a row for a helper only the training route calls promises a failure this route never
    produces: either way the stage it names cannot be the one that failed."""
    documented = {rejection.texts for rejection in host_delivery_rejections()
                  if rejection.exception in RUN_FAILURES}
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
