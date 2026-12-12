"""Classify the rejections of the delivery helpers both route guides tabulate.

`verify/delivery/patch_eval.py` ships the trusted controller into a job, starts the patched service,
attests its Ray cluster, and polls the detached drivers - for the inference route and for the
training route alike. Each guide therefore owes troubleshooting rows for the failures of the run its
own verifier can reach in it, and for nothing else.

Which rejections those are is one question about the module rather than two questions about the
guides, so the reading lives here and both guides apply it. The exception a `raise` builds says
which side a rejection falls on: a failure of the run the helpers were driving, which an operator
triages from the trial and a guide has to tabulate, or a call a trusted caller built wrong and a
signal the module answers itself, which no row of a guide can act on. Keeping the split in one
place also means a new exception is classified once, for both routes, instead of reaching an
operator through whichever guide was updated.
"""
from __future__ import annotations

import ast
import builtins

from tests.guide_tables import (
    Rejection,
    imported_names,
    parsed,
    reachable_rejections,
    rejections,
    stated_name,
)
from verify.delivery import patch_eval

DELIVERY = "verify/delivery/patch_eval.py"
# The local name the delivery helpers raise after selecting an exception class from remote evidence.
SELECTED = "error_type"
# What the delivery helpers reject about the run they were driving: a remote command, the platform,
# or the compiled contract the run was dispatched with. Each one aborts the trial on the host and
# reaches an operator as its own failure, so a guide owes every one its route reaches a row.
RUN_FAILURES = ("RuntimeError", SELECTED)
# The rest, which no row may claim. A `ValueError` or a `TypeError` rejects the call a trusted
# caller built, and no artifact of the trial explains it. A `TimeoutError` or a `TransientError` is
# a signal this module answers itself: the shared Ray deadline is converted into the attestation
# timeout the tables do quote, and a transient port probe is retried until `retry_async` reports
# its own exhaustion instead.
NOT_A_RUN_FAILURE = ("ValueError", "TypeError", "TimeoutError", "TransientError")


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


def assert_classified() -> None:
    """Hold the module to the split every coverage reading below it rests on.

    The delivery helpers may not grow a rejection of a third kind without saying which side it
    falls on: a failure of the run they were driving, which the guide of each route that reaches it
    has to tabulate, or a call built wrong and a signal they answer themselves, which an operator
    cannot act on. The selected exception is held to the same reading - it is only a failure of the
    run while every class it can carry is one.
    """
    named = {rejection.exception for rejection in rejections(DELIVERY)} - {None}
    assert named == {*RUN_FAILURES, *NOT_A_RUN_FAILURE}, (
        f"{DELIVERY} raises {sorted(named)}; classify a new exception as a failure of the run, "
        "which the guide of every route that reaches it has to tabulate, or as a call invariant "
        "and a signal of its own"
    )
    selected = selected_exceptions()
    assert selected and all(issubclass(kind, RuntimeError) for kind in selected), (
        f"{DELIVERY} raises {SELECTED} as a failure of the run, but the classes it can hold are "
        f"{sorted(kind.__name__ for kind in selected)}; keep every one of them a RuntimeError"
    )


def route_rejections(verifier: str) -> list[Rejection]:
    """Return the rejections of the delivery helpers one route's verifier can reach.

    A route enters the helpers through the names its verifier imports, and reaches whatever those
    call: read per module instead, a guide would owe rows for failures its route cannot produce,
    and a row quoting the fixed part of a message would be credited with the longer message of a
    branch only the other route runs.
    """
    entry_points = imported_names(verifier, DELIVERY)
    assert entry_points, f"{verifier} must drive {DELIVERY} for its guide to own any of its rows"
    return reachable_rejections(DELIVERY, entry_points)


def route_run_failures(verifier: str) -> list[Rejection]:
    """Return the ones that fail the run itself, which that route's guide owes a row for."""
    return [rejection for rejection in route_rejections(verifier)
            if rejection.exception in RUN_FAILURES]
