"""Offline checks that the classifier both route guides are bound through places a text correctly.

Each guide holds its failure tables against the modules behind them, and the whole binding rests on
one judgement: whether a module raises a text, collects it into a scored failure list, or hands it
back as a note for a caller to raise. A classifier that quietly treats an unfamiliar shape as a note
would let a row pass for a text no operator can ever read - the defect those tables exist to catch -
so every shape a module can hand a text back in is held against the bucket it belongs to here, on
synthetic modules and on the real ones the guides name.
"""
from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pytest

from tests.guide_tables import raised_texts, returned_texts

FLOOR = "step count below the floor"
NOTE = "no output"

# Every way a module can collect a breach for a caller to score instead of raising it.
COLLECTED_SHAPES = {
    "appended": """
        def check(failures):
            failures.append("step count below the floor")
    """,
    "extended": """
        def check(failures):
            failures.extend(["step count below the floor"])
    """,
    "added with an augmented assignment": """
        def check(rows):
            failures = []
            failures += ["step count below the floor"]
            return failures
    """,
    "returned inside a list": """
        def check(rows):
            return ["step count below the floor"] if not rows else []
    """,
    "promised as a list, bound to a local first": """
        def check(rows) -> list[str]:
            failures = []
            message = "step count below the floor"
            if not rows:
                failures.append(message)
            return failures
    """,
    "promised as a list beside a measurement": """
        def check(rows) -> tuple[list[str], int | None]:
            message = "step count below the floor"
            return ([message] if not rows else []), len(rows)
    """,
    "yielded by a promised iterator": """
        import collections.abc

        def check(rows) -> collections.abc.Iterator[str]:
            if not rows:
                yield "step count below the floor"
    """,
    "delegated by a promised generator": """
        from collections.abc import Generator

        def check(rows) -> Generator[str, None, None]:
            yield from ["step count below the floor"]
    """,
}

# A note reaches an operator inside a caller's raised message, so its function promises a string.
NOTE_SHAPES = {
    "promised string": """
        def detail(result) -> str:
            return "no output"
    """,
    "promised string or nothing": """
        def detail(result) -> str | None:
            return "no output"
    """,
    "promised optional string": """
        from typing import Optional

        def detail(result) -> Optional[str]:
            return "no output"
    """,
}

# Shapes no rule claims: a guide row quoting one of these texts is reported, not accepted.
UNPLACED_SHAPES = {
    "a returned payload": ("""
        def summarize(rows) -> dict[str, object]:
            return {"gate_passed": False, "measurement": "complete"}
    """, {"gate_passed", "measurement", "complete"}),
    "a mapping of measurements": ("""
        def counts(rows) -> dict[str, int]:
            return {"timed_steps": len(rows)}
    """, {"timed_steps"}),
    "a return that promises nothing": ("""
        def detail(result):
            return "rc=1, no output"
    """, {"rc=1, no output"}),
}


def written(tmp_path: Path, source: str) -> str:
    """Write one synthetic module and return the absolute path the classifier reads it by."""
    module = tmp_path / "subject.py"
    module.write_text(dedent(source).lstrip())
    return str(module)


@pytest.mark.parametrize("shape", sorted(COLLECTED_SHAPES))
def test_every_shape_that_collects_a_breach_is_read_as_recorded(tmp_path, shape):
    """A collected breach reaches an operator through a score record, however the code collects it."""
    handed = returned_texts(written(tmp_path, COLLECTED_SHAPES[shape]))
    assert handed.recorded == (FLOOR,), f"a failure {shape} must be read as a collected one"
    assert handed.notes == () and handed.unattributed == ()


@pytest.mark.parametrize("shape", sorted(NOTE_SHAPES))
def test_only_a_function_that_promises_a_string_hands_back_a_note(tmp_path, shape):
    """A note is quotable as a raised message because a caller raises it; that is what the promise
    of a string states, and it is the one promise allowed to widen the raised side of a table."""
    handed = returned_texts(written(tmp_path, NOTE_SHAPES[shape]))
    assert handed.notes == (NOTE,), f"a text returned by a {shape} must be read as a note"
    assert handed.recorded == () and handed.unattributed == ()


@pytest.mark.parametrize("shape", sorted(UNPLACED_SHAPES))
def test_a_text_no_rule_claims_stays_unattributed_instead_of_passing_as_a_note(tmp_path, shape):
    """Defaulting an unfamiliar shape to a note is what hides a row an operator cannot act on."""
    source, texts = UNPLACED_SHAPES[shape]
    handed = returned_texts(written(tmp_path, source))
    assert set(handed.unattributed) == texts, f"{shape} must leave its texts unattributed"
    assert handed.notes == () and handed.recorded == ()


def test_a_raised_message_is_never_also_handed_back(tmp_path):
    """The two sides of a guide are exclusive, so a raise inside a contract check stays raised even
    though the function around it promises the caller a list of failures."""
    module = written(tmp_path, """
        def check(rows) -> list[str]:
            failures = []
            if rows is None:
                raise ValueError("step records must be a list")
            failures.append("step count below the floor")
            return failures
    """)
    handed = returned_texts(module)
    assert raised_texts(module) == ["step records must be a list"]
    assert handed.recorded == (FLOOR,)
    assert "step records must be a list" not in handed.notes + handed.unattributed


def test_a_message_built_around_a_measurement_is_read_piece_by_piece(tmp_path):
    """A table can only quote the fixed pieces of such a message, so each piece has to be found."""
    handed = returned_texts(written(tmp_path, """
        def check(rows, floor) -> list[str]:
            return [f"step count {len(rows)} below the floor {floor}"]
    """))
    assert "step count " in handed.recorded and " below the floor " in handed.recorded


def test_a_nested_helper_is_classified_by_its_own_promise(tmp_path):
    """A note-building helper defined inside a contract check must not inherit the contract's
    promise, or every text it returns would be read as a collected failure."""
    handed = returned_texts(written(tmp_path, """
        def check(rows) -> list[str]:
            def detail(row) -> str:
                return "no output"
            return [detail(row) for row in rows]
    """))
    assert handed.notes == (NOTE,)
    assert handed.recorded == () and handed.unattributed == ()


def test_the_notes_both_guides_quote_are_still_read_as_notes():
    """Both troubleshooting tables quote these texts as raised messages, each one returned by a
    helper that promises a string; reading them differently would unbind every row that quotes one."""
    handed = returned_texts("verify/delivery/patch_eval.py")
    assert {"<no log output>", "default pod", ", no output"} <= set(handed.notes)
    assert handed.recorded == () and handed.unattributed == ()


def test_a_returned_payload_key_is_not_read_as_a_note():
    """The gap this classifier closes: the keys of a measurement payload used to land among the
    notes, so a troubleshooting row could quote a data key and still pass as a readable message."""
    handed = returned_texts("verify/training/rl/rl_performance_contract.py")
    assert "sequence_length_quantiles" in handed.unattributed
    assert "sequence_length_quantiles" not in handed.notes
