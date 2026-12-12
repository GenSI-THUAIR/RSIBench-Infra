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
"""
from __future__ import annotations

import ast
import builtins

from tests.guide_tables import (
    BACKTICKED,
    ROOT,
    Guide,
    Rejection,
    parsed,
    raised_texts,
    reached,
    rejections,
    rejections_in,
    returned_texts,
    stated_name,
)
from verify.delivery import patch_eval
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


def test_the_host_table_names_every_liveness_rejection_about_a_watched_service():
    """The other direction of the binding, held for the one check both routes drive: a row cannot
    outlive its message, and a message cannot stay undocumented either. Every rejection this check
    reports about a service is infrastructure evidence an operator has to place, and a new one
    beside them would otherwise reach a job directory with nothing in the guide to read it by."""
    quoted = liveness_rows()
    assert quoted, f"docs/evaluation.md must keep the rejections of {LIVENESS} in its table"
    for rejection in rejections(LIVENESS):
        if rejection.exception not in WATCHED_SERVICE:
            continue
        assert any(rejection.quoted_by(message) for message in quoted), (
            f"{LIVENESS} rejects a watched service with {rejection.texts}, but no troubleshooting "
            "row of docs/evaluation.md quotes it; document the rejection, or raise it from a "
            "module the guide covers only in part"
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


def test_the_host_table_names_every_delivery_rejection_the_verifier_can_reach():
    """The other direction of the binding for the delivery helpers, scoped to the helpers the host
    verifier imports and whatever those call: every failure of the run they can report on this
    route is a stage an operator has to place, and a new one beside them would otherwise abort a
    trial with nothing in the guide to read it by. The helpers this route never calls are the
    training route's, and docs/training.md tabulates those."""
    quoted = delivery_rows()
    assert quoted, f"docs/evaluation.md must keep the rejections of {DELIVERY} in its table"
    for rejection in host_delivery_rejections():
        if rejection.exception not in RUN_FAILURES:
            continue
        assert any(rejection.quoted_by(message) for message in quoted), (
            f"{DELIVERY} rejects a run with {rejection.texts}, but no troubleshooting row of "
            "docs/evaluation.md quotes it; document the rejection, or raise it from a helper the "
            "host verifier does not reach"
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
