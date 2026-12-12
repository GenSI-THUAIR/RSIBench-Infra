"""Offline checks that the inference route's failure tables stay bound to the code behind them.

An operator reads these tables instead of the sources, so the way they rot is specific: a message
is reworded or its branch is deleted and the quote survives, a row credits a module the route never
runs, or a message raised inside the Serve or the Benchmark job is tabulated as if the host raised
it - which would send someone looking for a traceback the host never produces. Each row is
therefore held against the real module: the text has to still be built by a `raise` of that module
(or be returned by it for a caller to raise), the host table may only name modules the host
verifier runs, and the job table may only name modules the trusted payload bundle ships.
"""
from __future__ import annotations

import ast

from tests.guide_tables import BACKTICKED, ROOT, Guide, raised_texts, returned_texts
from verify.resources import PAYLOADS

GUIDE = Guide("docs/evaluation.md")
VERIFIER = "verify/inference/infer_verifier.py"
HOST = "Troubleshooting"
JOB = "Inside the Serve or Benchmark job"
# The two host messages that quote a job-side failure, so the job table has a way to the operator.
CARRIERS = ("Patched Serve job failed to start controller:", "Clean Benchmark job failed (rc=")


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
    assert len(body) >= 24, \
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
