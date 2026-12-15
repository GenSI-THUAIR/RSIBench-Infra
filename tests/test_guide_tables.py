"""Offline checks that the classifier both route guides are bound through places a text correctly.

Each guide holds its failure tables against the modules behind them, and the whole binding rests on
one judgement: whether a module raises a text, collects it into a scored failure list, or hands it
back as a note for a caller to raise. A classifier that quietly treats an unfamiliar shape as a note
would let a row pass for a text no operator can ever read - the defect those tables exist to catch -
so every shape a module can hand a text back in is held against the bucket it belongs to here, on
synthetic modules and on the real ones the guides name.

The phases a guide tabulates are read off the calls that open them, which is a reading of the same
kind: a label a route builds out of the branch it is running has to be rendered rather than matched,
and a budget has to be kept as something a table could state, so a deadline moved in the code shows
up as a row that no longer describes the run. A label the opening function takes as a parameter is
reported as one that module cannot name, because the receipt carries whatever a caller passed, and
the calls reaching such a helper are what a guide is then held at. A guide that names a phase in a
sentence instead of tabulating it is read the same way, so the phases of several modules are grouped
by label - any route may be the one opening what such a sentence names - and only what the prose
calls a phase is read out of a section. The flag that frees a phase from the deadline above it is
read as the literal it is passed, since a value decided at run time would be read as both.

What one phase sits inside is read the same way, by walking the calls an entry point makes: a route
opens a phase around a call and the next one two functions deeper, so the chain a label hangs from
is held against that walk rather than against the nesting of any one body. The refusals of that
reading are held here as well, since each is a chain no row could state - a phase reached under two
different chains, one opened outside a `with` statement, one named by a caller - and so are the two
spellings a row states its own nesting in.

What a row writes beside its quote is read too, because the piece it quotes goes on matching
whatever the rest of the text becomes. A row spelling the whole message out there is held to the
shape of the statement that builds it, so a guide may stand a placeholder or a concrete value where
the module interpolates one but not reword the text around it, and a row marking a piece of some
other text is held only to the module still writing that piece. Which of the two a token is comes
from the sentence, and the refusals of both are held here as well. The files a guide names are read
on both sides too: a fix is held to the name its route still writes, while a sentence is held only
where the name it gives is placed in a run's own tree, because prose also quotes the checkout, the
image and the task a submission was packed from.

The keys a fix names are read off the whole module rather than off any one statement, because what
such a sentence claims is that the module still works in terms of the word - as a literal, as a
field it reads, as a parameter it takes - and a module refusing a family of keys by their shared
prefix spells every member. Both the reach of that reading and its limits are held here: what is
read out of a fix is the bare lower-case word, the quotes beside it being each some other reading's,
and a family is opened only by a literal that is nothing but a prefix, since a prefix cut out of a
longer literal would let any key answer for every key sharing its first word.

A table that covers a module completely is read the other way round as well, so the raised side is
read per `raise` statement rather than per literal: what a row has to cover is a rejection, and the
exception each one builds is what separates a failure an operator reads from an invariant about the
call the module was handed. Both properties of that reading are held here too - no statement may
drop a text, and a message assembled around a measurement stays coverable by one of its pieces. What
such a statement spells is the text its message carries rather than every literal written under it:
a literal a further call under the exception consumes is that call's input - the key a value is read
back under, a word of the command line a launcher hands the process it starts - and a statement
whose whole argument is a call spells no message of its own at all, so both are held here as well.

A third direction reads the suite instead of the module, because neither of the two says a failure
is still reached: the cases of a suite are credited with the failures the sentences they hold name,
under the name pytest runs each case as. Both halves of that are held here on synthetic suites -
which sentence a case holds, since a pattern spends part of itself on shape, an assertion about a
caught message spends none, and a tool entered as a command hands a caller nothing to catch at all,
so the case holds its sentence against the output of that command instead, and which name carries
it, since a row of a table that declares ids is citable and a row numbered by position is not -
along with the three readings that crediting leaves:
a failure no case reaches, one reached only from a numbered row, and a sentence short enough to name
two failures at once.

That crediting reads one module at a time, so the modules those readings are called on, and the
suites each call is handed, are read off the calls themselves and held here as well: a module
spelled outright, bound to a constant of the suite, or carried by the table driving a case, a
reading handed the cases of a second suite beside its own, an argument spelled by the name the
crediting reading declares it under rather than by position, and the shapes refused rather than
passed over - a name in either position that nothing spells, cases this reading cannot follow, and
the rejections of a module handed over through arguments nothing binds to a parameter at all -
since a reading that stopped early would report the modules it did reach as the whole of what the
suites hold, while a call handed what a table attributes instead holds no module to report. What
reading them together says is which sentence names the refusals of two modules at once, so that
either reading credits a case that may have driven the other: it is held here on two tools worded
alike, on a joiner some other tool carries inside a sentence of its own, on the sentence no shared
suite reaches, which costs nothing, and on this checkout, where the one pair sharing a sentence is
kept apart by the suites each of its tools is read from.

A tool that hands a reviewer a report rather than raising is read the same way, with the row it
files standing where a rejection would be: the name it files a verdict under and the sentence it
renders beside it are what a case reads back, so only the failing status is a finding anyone owes a
case, and a name several branches file needs each branch told apart by the sentence a case holds it
to. The shapes of both sides are held here too - a name spelled outright, one rendered out of the
quantity a loop carries, one no reading can follow - because a verdict read under no name is one no
case and no row of a guide could cite either.
"""
from __future__ import annotations

import inspect
from pathlib import Path, PurePosixPath
from textwrap import dedent

import pytest

from scripts.release.check_repo_health import Repo
from tests.guide_tables import (
    Case,
    Exercised,
    Guide,
    Note,
    ROOT,
    abstract_methods,
    artifact_names,
    budget_figures,
    calls_to,
    command_entry_points,
    commands_run,
    coverage,
    declared_hooks,
    definitions,
    dispatched_names,
    driven,
    exercised,
    filed,
    filings,
    groups,
    held_across,
    held_refusals,
    hook_entry_points,
    imported_names,
    named_cases,
    names_artifact,
    names_run_artifact,
    nesting,
    opened_phases,
    path_segments,
    phases,
    published_file_names,
    raised_texts,
    reachable_rejections,
    reached,
    receipt,
    rejections,
    reports,
    returned_texts,
    self_calls,
    shapes,
    shared_drivers,
    stem,
    unexplained,
    unregistered,
    verdicts,
    word_spellings,
)

FLOOR = "step count below the floor"
NOTE = "no output"
# Two probes of one watched service, as the real liveness check writes them: the per-pod state
# probe, whose message a table quotes as `probe failed:`, and the namespace probe of every rank at
# once, whose own transport failure spells the same words behind a prefix of its own. One exit
# verdict is raised from both branches, in the one wording an operator reads either way.
TWO_PROBES = """
    def check_launches(pod, rank, marker, tail):
        try:
            probe(pod)
        except OSError as exc:
            raise ProbeError(f"infer rank-{rank} ({pod}) probe failed: {exc}") from exc
        if marker not in ("RUNNING", "0"):
            raise ExitedError(f"infer rank-{rank} ({pod}) service_failed rc={marker}: {tail}")

    def check_ray_launches(count, rows):
        try:
            rows = status(count)
        except OSError as exc:
            raise ProbeError(f"Ray status probe failed: {exc}") from exc
        for row in rows:
            raise ExitedError(
                f"Ray rank-{row['rank']} ({row['host']}) "
                f"service_failed rc={row['rc']}: {row['tail']}")
"""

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
    assert handed.note_texts() == (NOTE,), f"a text returned by a {shape} must be read as a note"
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
    assert "step records must be a list" not in handed.note_texts() + handed.unattributed


def test_a_message_built_around_a_measurement_is_read_piece_by_piece(tmp_path):
    """A table can only quote the fixed pieces of such a message, so each piece has to be found."""
    handed = returned_texts(written(tmp_path, """
        def check(rows, floor) -> list[str]:
            return [f"step count {len(rows)} below the floor {floor}"]
    """))
    assert "step count " in handed.recorded and " below the floor " in handed.recorded


def test_each_raise_is_recorded_with_the_exception_it_builds(tmp_path):
    """A module that watches something rejects two kinds of thing, and only one of them is a
    failure of what it watched; the exception is the only place that difference is written down."""
    found = rejections(written(tmp_path, """
        class ProbeError(RuntimeError):
            pass

        def watch(pods, rank, grace):
            if grace <= 0:
                raise ValueError("grace must be positive")
            try:
                probe(pods[rank])
            except OSError as exc:
                raise ProbeError(f"rank-{rank} probe failed: {exc}") from exc
            except ProbeError:
                raise
    """))

    assert {(rejection.exception, rejection.texts) for rejection in found} == {
        ("ValueError", ("grace must be positive",)),
        ("ProbeError", ("rank-", " probe failed: ")),
        (None, ()),  # The re-raise builds nothing: its text was built where it was constructed.
    }


def test_a_quoted_piece_of_a_message_covers_the_rejection_that_builds_it(tmp_path):
    """A table quotes the fixed part of a message built around a rank, so a rejection is covered
    by any one of its pieces - and stays uncovered by a quote belonging to another rejection."""
    found = rejections(written(tmp_path, """
        def watch(rank, marker) -> None:
            if marker != "RUNNING":
                raise ProbeError(f"rank-{rank} status unconfirmed: {marker}")
    """))

    assert len(found) == 1
    assert found[0].quoted_by("status unconfirmed:")
    assert not found[0].quoted_by("probe failed:")


def test_a_raise_that_does_not_name_its_exception_still_contributes_its_text(tmp_path):
    """Every row quoting a raised message is bound through `raised_texts`, so no shape may drop a
    text: a rejection built from a looked-up class names no exception, and its message is read."""
    module = written(tmp_path, """
        ERRORS = {"probe": RuntimeError}

        def watch(pod):
            raise ERRORS["probe"]("probe could not be delivered")
    """)

    # The key of the lookup is a literal of the same statement, which is how a message built around
    # `row['rank']` reads too: a quote has to match one piece, not the whole statement.
    assert raised_texts(module) == ["probe could not be delivered", "probe"]
    assert [rejection.exception for rejection in rejections(module)] == [None]
    assert rejections(module)[0].quoted_by("probe could not be delivered")


def test_a_literal_a_call_under_the_message_consumes_is_not_text_the_message_carries(tmp_path):
    """What a call takes as an argument is that call's input - the field a value is read back under,
    the stand-in a lookup substitutes for a missing one - and an operator never sees it. The text
    the call is made *on* is read, because that is text it weaves into what it hands back: the
    separator between the parts of a joined message reaches the operator in the message."""
    found = rejections(written(tmp_path, """
        def publish(record) -> None:
            if not record.get("reproduced"):
                raise ValueError(f"reproduction mismatch: {record.get('tail', '<none>')}")
            if record["failures"]:
                raise ValueError("; ".join(sorted(record["failures"])))
    """))

    assert [rejection.texts for rejection in found] == [("reproduction mismatch: ",), ("; ",)]


def test_a_raise_whose_whole_argument_is_a_call_spells_no_message_of_its_own(tmp_path):
    """A launcher hands the exit status of the command it started back as its own, and the words of
    that command line are arguments of the call it started it with, not a message. Reading one of
    them as the sentence of a refusal would leave a statement nobody can name in every reading it
    reaches: no case can hold a word of a command line, and no row of a guide can quote one."""
    found = rejections(written(tmp_path, """
        def launch(binary, forwarded) -> None:
            raise SystemExit(subprocess.call([binary, "run", *forwarded]))
    """))

    assert [(rejection.exception, rejection.texts) for rejection in found] == [("SystemExit", ())]
    assert driven(found, ()).undriven() == ()
    assert coverage([], found).unnamed == ()


def test_a_nested_helper_is_classified_by_its_own_promise(tmp_path):
    """A note-building helper defined inside a contract check must not inherit the contract's
    promise, or every text it returns would be read as a collected failure."""
    handed = returned_texts(written(tmp_path, """
        def check(rows) -> list[str]:
            def detail(row) -> str:
                return "no output"
            return [detail(row) for row in rows]
    """))
    assert handed.note_texts() == (NOTE,)
    assert handed.recorded == () and handed.unattributed == ()


def test_the_notes_both_guides_quote_are_still_read_as_notes():
    """Both troubleshooting tables quote these texts as raised messages, each one returned by a
    helper that promises a string; reading them differently would unbind every row that quotes one."""
    handed = returned_texts("verify/delivery/patch_eval.py")
    assert {"<no log output>", "default pod", ", no output"} <= set(handed.note_texts())
    assert handed.recorded == () and handed.unattributed == ()


def test_the_pieces_of_one_note_stay_grouped_by_the_statement_that_builds_them():
    """What a row of a guide stands for is a note, not a piece of one, so the piece an exit code is
    reported through and the words after it belong to the same note: a row quoting only `rc=` is
    then a second row for the failure the longer row explains rather than a note row of its own."""
    assert Note(("rc=", ", no output")) in returned_texts("verify/delivery/patch_eval.py").notes


def test_a_rejection_is_credited_to_the_row_that_names_it_most_specifically(tmp_path):
    """The hole bare containment leaves: `probe failed:` is a piece of `Ray status probe failed:`,
    so a table read that way credits the shorter row with a transport failure of the other branch
    as well, and the row written for that branch could be deleted without any check noticing."""
    found = coverage(["probe failed:", "Ray status probe failed:", "service_failed rc="],
                     rejections(written(tmp_path, TWO_PROBES)))

    assert found.named == {
        "probe failed:": (") probe failed: ",),
        "Ray status probe failed:": ("Ray status probe failed: ",),
        # One failure raised from two branches, spelled one way: one row, one fix, one text.
        "service_failed rc=": (") service_failed rc=",),
    }
    assert found.unnamed == () and found.conflated() == {} and found.shadowed() == ()
    # Each quote is a stem of the message it was credited with: the row covering two branches is
    # the only one standing for the single text they share, so none of them names a piece built
    # for a rejection documented by another row.
    assert found.ambiguous() == {}


def test_a_row_left_standing_for_two_spellings_is_reported_as_conflated(tmp_path):
    """Delete the row written for the namespace probe and its rejection falls back to the shorter
    row, which is then credited with two differently worded messages - the signal that a rejection
    is being explained by a fix written for another branch."""
    found = coverage(["probe failed:", "service_failed rc="],
                     rejections(written(tmp_path, TWO_PROBES)))

    assert found.conflated() == {
        "probe failed:": (") probe failed: ", "Ray status probe failed: "),
    }
    assert found.unnamed == ()


def test_a_shared_module_is_read_only_through_the_rejections_one_route_reaches(tmp_path):
    """The same two probes read per route rather than per module, which is how a guide documenting
    only the per-pod probe keeps a table of two rows: its `probe failed:` row is credited with one
    spelling, instead of standing in for the transport failure of a probe its route never starts
    and being reported as conflated for a branch documented in the other route's guide."""
    found = coverage(["probe failed:", "service_failed rc="],
                     reachable_rejections(written(tmp_path, TWO_PROBES), ["check_launches"]))

    assert found.named == {
        "probe failed:": (") probe failed: ",),
        "service_failed rc=": (") service_failed rc=",),
    }
    assert found.unnamed == () and found.conflated() == {} and found.shadowed() == ()
    assert found.ambiguous() == {}


def test_a_row_quoting_a_piece_every_branch_builds_is_reported_as_ambiguous(tmp_path):
    """What specificity alone cannot catch: cut the `probe failed:` quote down to the rank label
    and the row is still the most specific claimant of the probe failure, because the longer rows
    take the other two - so it is neither conflated nor shadowed, and the text it quotes is still
    in the module. An operator holding either of those other messages reads the rank label in it
    and is sent to a fix written for the probe, which is why the quote is read against the texts of
    the rejections the row does not stand for."""
    found = coverage(["rank-", "service_failed rc="],
                     reachable_rejections(written(tmp_path, TWO_PROBES), ["check_launches"]))

    assert found.conflated() == {} and found.shadowed() == () and found.unnamed == ()
    assert found.ambiguous() == {"rank-": ("infer rank-",)}


def test_a_row_covering_two_branches_over_a_joiner_is_reported_as_ambiguous(tmp_path):
    """The same reading where the degenerate quote wins more than one rejection: a row quoting the
    joiner between the rank and the pod is credited with both exited branches, which spell it the
    same way, so conflation stays silent too. The piece is reported because the probe failure
    documented by its own row builds it as well."""
    found = coverage(["probe failed:", "Ray status probe failed:", "("],
                     rejections(written(tmp_path, TWO_PROBES)))

    assert found.named["("] == (" (",) and found.conflated() == {}
    assert found.ambiguous() == {"(": (" (",)}


def test_a_route_reaches_the_helpers_its_entry_points_call_and_no_others(tmp_path):
    """What a route can produce is what the names it imports reach: the tail reader one probe
    delegates to is read on that route, while the branch beside it stays the other route's."""
    module = written(tmp_path, """
        def tail_or_note(tail):
            if tail is None:
                raise ProbeError("log tail unavailable")
            return tail

        def check_launches(pod, tail):
            raise ExitedError(f"({pod}) service_failed rc=1: {tail_or_note(tail)}")

        def check_ray_launches(rows):
            raise ProbeError("Ray status missing")
    """)

    assert {rejection.texts for rejection in reachable_rejections(module, ["check_launches"])} == {
        ("log tail unavailable",),
        ("(", ") service_failed rc=1: "),
    }


def test_only_the_names_a_verifier_imports_absolutely_are_read_as_entry_points(tmp_path):
    """A route enters a shared module through the names its verifier imports from the repository
    path a guide row names. A module imported whole hands over no entry point, and a relative
    import does not say which module it reached, so neither one scopes a table's coverage."""
    importer = written(tmp_path, """
        from verify.grading.service_liveness import check_launches, run_with_service_watch
        from verify.grading import service_liveness
        from ..verify.grading.service_liveness import check_ray_launches
    """)

    assert imported_names(importer, "verify/grading/service_liveness.py") == {
        "check_launches", "run_with_service_watch",
    }


def test_a_module_a_job_starts_as_a_command_is_entered_through_its_own_guard(tmp_path):
    """A trusted driver is started rather than imported, so the name its `__main__` guard calls is
    what a route reaches it through. A helper defined beside it that nothing starts is not an entry
    point, and neither is a name the guard calls that this module does not define."""
    module = written(tmp_path, """
        def run(config):
            raise ValueError("replay cannot be scored")

        def unused(config):
            raise ValueError("nothing starts this")

        if __name__ == "__main__":
            run(parse_args())
    """)

    assert command_entry_points(module) == {"run"}
    assert {rejection.texts for rejection in
            reachable_rejections(module, command_entry_points(module))} == {
        ("replay cannot be scored",),
    }


# One class a harness holds and runs, as the verifier of a route is, beside the base class it
# extends. The harness awaits the base's own entry point, which dispatches to the hook it declares
# and calls on `self`; that hook reaches the rest of the class the same way and the loader beside it
# by name. Three methods are reached by nothing: one left behind by whatever used to call it, one a
# second class declares under the name the first reaches on `self`, and one declaring the name of a
# step of the base's own, which the base dispatches to on itself and declares no hook for.
A_HOSTED_CLASS = """
    def load_config(raw):
        if not raw:
            raise ValueError("verifier-config.json declares no experiment")
        return raw

    class Verifier:
        async def _verify_impl(self):
            config = load_config(self.raw)
            await self._collect(config)
            return self.rewards

        async def _collect(self, config):
            if not config.get("artifact"):
                raise FileNotFoundError("Missing artifact: driver.log")
            return await self.environment.read(config)

        def _retired(self):
            raise RuntimeError("nothing starts this branch any more")

        def _grade(self, rewards):
            raise RuntimeError("a subclass grades nothing")

    class Plan:
        def _collect(self, config):
            raise RuntimeError("a plan collects nothing")
"""
# The base class it extends, which is what the harness actually enters. It declares two hooks - one
# a subclass has to answer and one it answers itself, which the class above leaves to it - and
# reaches both through a step of its own that it declares no hook for.
A_BASE_CLASS = """
    SUBCLASS_HOOKS = ("_verify_impl", "_finalize")

    class Graded:
        @abstractmethod
        async def _verify_impl(self):
            'Run the domain evaluation and hand back its rewards.'

        async def verify(self):
            return await self._grade()

        async def _grade(self):
            outcome = await self._verify_impl()
            return self._finalize(outcome)

        def _finalize(self, outcome):
            return outcome
"""


def based(tmp_path: Path, source: str) -> str:
    """Write the synthetic base class a hosted class extends, which a route enters it through."""
    module = tmp_path / "base.py"
    module.write_text(dedent(source).lstrip())
    return str(module)


def test_a_class_a_harness_runs_is_entered_at_the_hooks_its_base_declares(tmp_path):
    """Such a class is never called by name: the harness holds an instance of the class a contract
    names and awaits the base class's own entry point, so the hooks that base declares are where a
    route enters the subclass. A method the base declares no hook for is not one of them - not the
    one nothing calls, and not the one named after a step the base dispatches to on itself - and
    neither is a hook this class leaves to its base to answer."""
    base = based(tmp_path, A_BASE_CLASS)
    module = written(tmp_path, A_HOSTED_CLASS)

    assert declared_hooks(base) == ("_verify_impl", "_finalize")
    assert set(definitions(module)) == {
        "load_config", "Verifier._verify_impl", "Verifier._collect", "Verifier._retired",
        "Verifier._grade", "Plan._collect",
    }
    assert hook_entry_points(base, module, "Verifier") == {"Verifier._verify_impl"}


def test_a_step_the_base_runs_on_itself_is_not_a_hook_a_subclass_is_entered_at(tmp_path):
    """The calls a base makes on `self` reach its own steps as well as its hooks, and nothing in a
    call says which of the two a name is. Read off those calls, a subclass declaring a method under
    the name of such a step would be entered there, and the failures that method builds would be
    credited to a route that never reaches it; read off the declaration, they are not."""
    base = based(tmp_path, A_BASE_CLASS)
    module = written(tmp_path, A_HOSTED_CLASS)

    assert self_calls(base) == {"_grade", "_verify_impl", "_finalize"}
    assert "_grade" not in declared_hooks(base)
    assert "Verifier._grade" not in reached(module, hook_entry_points(base, module, "Verifier"))


def test_a_route_reaches_the_methods_the_hook_it_enters_at_calls_on_self(tmp_path):
    """The work of such a class is in its methods, so a reading that stopped at the module level
    would report every failure it builds as one nothing reaches. What is reported instead is the
    method nothing reaches - the one left behind by whatever used to call it, the one a second
    class declares under the name the first reaches on `self`, which belongs to that class alone,
    and the one named after a step of the base's own."""
    module = written(tmp_path, A_HOSTED_CLASS)
    entry_points = hook_entry_points(based(tmp_path, A_BASE_CLASS), module, "Verifier")

    assert set(reached(module, entry_points)) == {
        "Verifier._verify_impl", "Verifier._collect", "load_config",
    }
    assert {rejection.texts for rejection in reachable_rejections(module, entry_points)} == {
        ("verifier-config.json declares no experiment",),
        ("Missing artifact: driver.log",),
    }


@pytest.mark.parametrize("declaration", [
    "",
    'SUBCLASS_HOOKS = ("_verify_impl",)\n        SUBCLASS_HOOKS = ("_verify_impl",)',
])
def test_a_base_class_declaring_its_hooks_other_than_once_is_refused(tmp_path, declaration):
    """A base that declares nothing leaves no reading of where a route enters its subclasses, and
    one that declares twice leaves two, so neither may be read past into an empty entry point set:
    that would report every failure of the subclass as one nothing reaches and still pass."""
    base = based(tmp_path, f"""
        {declaration}

        class Graded:
            async def verify(self):
                return await self._verify_impl()

            async def _verify_impl(self):
                raise NotImplementedError
    """)

    with pytest.raises(AssertionError, match="exactly one declaration of its hooks"):
        declared_hooks(base)


def test_a_hook_declaration_that_is_not_a_tuple_of_names_is_refused(tmp_path):
    """A declaration assembled at run time does not say which names it holds, and a reading that
    passed over one would under-report what a route reaches while still passing."""
    base = based(tmp_path, """
        SUBCLASS_HOOKS = tuple(["_verify_impl"])

        class Graded:
            async def verify(self):
                return await self._verify_impl()
    """)

    with pytest.raises(AssertionError, match="must bind SUBCLASS_HOOKS to a tuple literal"):
        declared_hooks(base)


def test_a_hook_entry_built_rather_than_named_is_refused(tmp_path):
    """One entry of a readable tuple may still be assembled, and the name it ends up holding is no
    more in the source than the whole declaration was."""
    base = based(tmp_path, """
        PREFIX = "_verify"

        SUBCLASS_HOOKS = (PREFIX + "_impl",)

        class Graded:
            async def verify(self):
                return await self._verify_impl()
    """)

    with pytest.raises(AssertionError, match="built rather than named"):
        declared_hooks(base)


def test_a_declared_hook_no_class_of_the_base_declares_is_refused(tmp_path):
    """A hook a subclass answers is one the base declares for it, abstract or with a default of its
    own. A name no class of the base declares is a renamed or misspelled hook, and reading past it
    would leave the declaration naming an entry point no subclass is ever entered at."""
    base = based(tmp_path, """
        SUBCLASS_HOOKS = ("_verify_impl", "_finalise")

        class Graded:
            async def verify(self):
                return await self._verify_impl()

            async def _verify_impl(self):
                raise NotImplementedError

            def _finalize(self, outcome):
                return outcome
    """)

    with pytest.raises(AssertionError, match="no class of that module declares such a method"):
        declared_hooks(base)


def test_a_declared_hook_the_base_never_dispatches_to_is_refused(tmp_path):
    """A name the base declares but never calls on `self` reaches nothing: whatever the subclass
    puts there is not run by the base, so a route does not enter the subclass at it."""
    base = based(tmp_path, """
        SUBCLASS_HOOKS = ("_verify_impl", "_finalize")

        class Graded:
            async def verify(self):
                return await self._verify_impl()

            async def _verify_impl(self):
                raise NotImplementedError

            def _finalize(self, outcome):
                return outcome
    """)

    with pytest.raises(AssertionError, match=r"never calls it on `self`"):
        declared_hooks(base)


def test_the_hooks_a_subclass_must_answer_are_read_off_the_decorator_that_says_so(tmp_path):
    """An abstract method is a hook by construction - a subclass cannot be instantiated without
    answering it - so a declaration that left one out would be read as a route entering nowhere.
    What the base answers itself is not one, however it is reached, which is why the declaration
    says more than the decorator does and both directions are held."""
    base = based(tmp_path, A_BASE_CLASS)

    assert abstract_methods(base, "Graded") == {"_verify_impl"}
    assert abstract_methods(base, "Graded") <= set(declared_hooks(base))


def test_a_method_reached_through_an_instance_a_caller_holds_is_left_unread(tmp_path):
    """A call through anything but `self` states the name alone - `plan.candidate()` does not say
    which class declares `candidate` - so it is resolved against the module-level functions, as it
    always was. Under-reporting what a route reaches is the direction this reading fails in: a
    rejection such a method builds is reported as one nothing reaches rather than credited to a
    route that cannot be shown to reach it."""
    module = written(tmp_path, """
        class Plan:
            def candidate(self, profile):
                raise ValueError("no candidate launch environment for this profile")

        def plan_for(raw, profile):
            return Plan().candidate(profile)
    """)

    assert set(reached(module, ["plan_for"])) == {"plan_for"}
    assert reachable_rejections(module, ["plan_for"]) == []


def test_a_helper_selected_out_of_a_table_is_read_as_one_the_module_reaches(tmp_path):
    """A module may dispatch through a table instead of calling a name, and a call-graph walk
    cannot see that: read through the command alone, the objective selected by kind would be
    reported as a refusal no caller can reach and its row as stale."""
    module = written(tmp_path, """
        def ce_loss(response):
            raise ValueError("non-finite cross_entropy weighted sum")

        def is_loss(response):
            raise ValueError("non-finite IS masked sum")

        TRUSTED = {"sft": ce_loss, "opd": is_loss}

        def run(config):
            return TRUSTED[config["kind"]](forward(config))

        if __name__ == "__main__":
            run(read_config())
    """)

    assert reachable_rejections(module, command_entry_points(module)) == []
    assert dispatched_names(module, "TRUSTED") == {"ce_loss", "is_loss"}


@pytest.mark.parametrize("entry", ["lambda response: is_loss(response)", "partial(is_loss, 0.1)"])
def test_a_table_entry_built_rather_than_named_is_refused(tmp_path, entry):
    """A reading that passed over an entry it cannot name would under-report what a route reaches
    and still pass, which is the one failure a binding read in both directions must not have."""
    module = written(tmp_path, f"""
        def is_loss(response):
            raise ValueError("non-finite IS masked sum")

        TRUSTED = {{"opd": {entry}}}
    """)

    with pytest.raises(AssertionError, match="hides what it selects"):
        dispatched_names(module, "TRUSTED")


@pytest.mark.parametrize("table", ["TRUSTED = dict(opd=is_loss)",
                                   "TRUSTED = {}; TRUSTED = {'opd': is_loss}"])
def test_a_dispatch_table_that_is_not_one_literal_is_refused(tmp_path, table):
    """The entries of a table built by a call, or of one rebound a second time, are not in the
    source either, so the helpers it selects cannot be read off it."""
    module = written(tmp_path, f"""
        def is_loss(response):
            raise ValueError("non-finite IS masked sum")

        {table}
    """)

    with pytest.raises(AssertionError, match="exactly one dict literal"):
        dispatched_names(module, "TRUSTED")


def test_a_row_a_more_specific_row_already_covers_is_reported_as_stale(tmp_path):
    """A row no rejection is credited to states a second fix for a failure another row explains."""
    module = written(tmp_path, TWO_PROBES)
    found = coverage(["probe failed:", "Ray status probe failed:", "status probe failed:"],
                     rejections(module))

    assert found.shadowed() == ("status probe failed:",)
    assert unexplained(module, found) == ("status probe failed:",)


def test_a_row_quoting_a_note_the_module_returns_is_not_read_as_stale(tmp_path):
    """A table quotes the notes a module hands a caller to raise beside its own rejections, and no
    rejection is ever credited with one; reading those rows as stale would unbind every one."""
    module = written(tmp_path, """
        def log_note(text) -> str:
            return text.strip() or "<no log output>"

        def check(pod, tail):
            raise ProbeError(f"rank-0 ({pod}) probe failed: {log_note(tail)}")
    """)
    found = coverage(["probe failed:", "<no log output>"], rejections(module))

    assert found.shadowed() == ("<no log output>",)
    assert unexplained(module, found) == ()


def test_a_second_row_quoting_a_piece_of_one_note_is_reported_as_stale(tmp_path):
    """The hole bare containment leaves on the note side. An exit code and the words after it are
    one note, so the row quoting the longer piece is the row an operator reads it by; a second row
    quoting only `rc=` explains the same silent command over again, and one of the two fixes is
    stale. Exempting every row that sits inside some piece of a note would also exempt a row
    shortened from the message of a rejection until it landed in one, which is the row this check
    exists to report."""
    module = written(tmp_path, """
        def exec_detail(result) -> str:
            detail = (result.stderr or result.stdout or "").strip()
            return detail or f"rc={result.return_code}, no output"

        def check(pod, result):
            raise ProbeError(f"rank-0 ({pod}) probe failed: {exec_detail(result)}")
    """)
    found = coverage(["probe failed:", ", no output", "rc="], rejections(module))

    assert found.shadowed() == (", no output", "rc=")
    assert unexplained(module, found) == ("rc=",)


def test_a_row_quoting_the_joiner_of_a_note_is_reported_as_stale(tmp_path):
    """The same reading against the pieces an f-string leaves behind: the bracket a note closes
    with is a text of the module, so bare containment passes a row quoting nothing else. The row
    standing for that note is the one naming its stem, and it stays exempt without quoting the
    whole piece - a note carries a cause after the colon, which no row can quote."""
    module = written(tmp_path, """
        def failure_log_tail(tag) -> str:
            try:
                return read(tag)
            except Exception as exc:
                return f"<log tail unavailable: {type(exc).__name__}: {exc}>"
    """)
    found = coverage(["<log tail unavailable", ">"], rejections(module))

    assert found.shadowed() == ("<log tail unavailable", ">")
    assert unexplained(module, found) == (">",)


def test_a_rejection_with_no_stem_of_its_own_is_named_by_nobody(tmp_path):
    """A message assembled out of joiners has nothing a row could quote, so it is reported as
    uncovered rather than silently skipped; a re-raise is not, because its text was built where
    the exception was constructed and whatever quotes it there covers it."""
    found = coverage(["frozen length coverage unmet:"], rejections(written(tmp_path, """
        def check(failures, measured):
            if failures:
                raise ValueError("; ".join(failures))
            try:
                return measured()
            except ValueError:
                raise
    """)))

    assert [rejection.texts for rejection in found.unnamed] == [("; ",)]
    assert found.named == {"frozen length coverage unmet:": ()}


def test_a_returned_payload_key_is_not_read_as_a_note():
    """The gap this classifier closes: the keys of a measurement payload used to land among the
    notes, so a troubleshooting row could quote a data key and still pass as a readable message."""
    handed = returned_texts("verify/training/rl/rl_performance_contract.py")
    assert "sequence_length_quantiles" in handed.unattributed
    assert "sequence_length_quantiles" not in handed.note_texts()


def test_a_record_rewritten_when_it_ends_is_read_as_one_receipt(tmp_path):
    """What a receipt carries is not the keys of any one record: a record rewritten at the end of
    the work carries the fields of whichever way it ended. Every statement that writes it therefore
    belongs to the same reading, and the status it only declares stays apart from the ones it ends
    on - the first describes an unfinished run, which is not a verdict a guide may publish."""
    found = receipt(written(tmp_path, """
        def watch(path, budget):
            record = {"schema": "phase/1", "phase": "gate", "budget_sec": budget, "status": "RUNNING"}
            try:
                yield
                record["status"] = "COMPLETED"
            except BaseException as exc:
                record.update(status="FAILED", error=str(exc))
                raise
            finally:
                record.update(elapsed_sec=1.0)
    """), "phase/1")

    assert set(found.fields()) == {"schema", "phase", "budget_sec", "status", "error", "elapsed_sec"}
    assert found.declared["status"] == ("RUNNING",)
    assert set(found.updated["status"]) == {"COMPLETED", "FAILED"}
    assert found.literals("status") == frozenset({"RUNNING", "COMPLETED", "FAILED"})
    assert found.only_declared("status") == frozenset({"RUNNING"})
    assert found.updated_to("status") == frozenset({"COMPLETED", "FAILED"})
    # A key no statement writes answers either half emptily, rather than raising on the lookup.
    assert found.only_declared("deadline_at_unix") == found.updated_to("deadline_at_unix") == frozenset()


def test_a_record_written_once_states_its_whole_verdict_in_the_literal(tmp_path):
    """The two halves say which statement wrote a value, not which stage of the work it describes:
    a receipt written once and never rewritten has no updated half at all, so a caller reading the
    first half as `the run is unfinished` would have to establish that the record is rewritten. The
    halves are kept separable here so such a caller can assert that before relying on it."""
    found = receipt(written(tmp_path, """
        def report(path, exc):
            record = {"schema": "infrastructure-error/1", "status": "INFRA_ERROR"}
            return record
    """), "infrastructure-error/1")

    assert found.only_declared("status") == frozenset({"INFRA_ERROR"})
    assert found.updated_to("status") == frozenset()
    assert found.literals("status") == frozenset({"INFRA_ERROR"})


def test_a_status_both_written_and_updated_to_belongs_to_the_updated_half(tmp_path):
    """A record that opens on the status it can also end on is one the first half cannot describe
    as unfinished: pooling it into both halves would publish a terminal status as the shape of a
    running trial, and leaving it out of the updated half would hide one a guide owes a row for."""
    found = receipt(written(tmp_path, """
        def watch(path):
            record = {"schema": "phase/1", "status": "COMPLETED"}
            record.update(status="COMPLETED")
            return record
    """), "phase/1")

    assert found.only_declared("status") == frozenset()
    assert found.updated_to("status") == frozenset({"COMPLETED"})
    assert found.literals("status") == frozenset({"COMPLETED"})


def test_a_second_receipt_of_the_same_module_keeps_its_own_fields(tmp_path):
    """A module writing two receipts commonly binds both to the same name, so the statements that
    finish one are read inside the scope that builds it: pooled by name, the fields of either would
    satisfy the field table of the other and a row could stand for a key nothing writes."""
    module = written(tmp_path, """
        def watch(path):
            record = {"schema": "phase/1", "status": "RUNNING"}
            record.update(status="COMPLETED", elapsed_sec=1.0)
            return record

        def report(path, exc):
            record = {"schema": "infrastructure-error/1", "status": "INFRA_ERROR"}
            record.update(responsibility="undetermined")
            return record
    """)

    assert set(receipt(module, "phase/1").fields()) == {"schema", "status", "elapsed_sec"}
    assert set(receipt(module, "infrastructure-error/1").fields()) == {"schema", "status", "responsibility"}


@pytest.mark.parametrize("hidden", ["record.update(**extra)", "record.update(extra)"])
def test_keys_a_record_is_written_with_out_of_sight_are_refused(tmp_path, hidden):
    """A reading that skipped a splat would under-report the fields a guide owes rows for and still
    pass, which is the one failure a binding read in both directions must not have."""
    module = written(tmp_path, f"""
        def watch(path, extra):
            record = {{"schema": "phase/1", "status": "RUNNING"}}
            {hidden}
            return record
    """)

    with pytest.raises(AssertionError, match="hides the keys it writes"):
        receipt(module, "phase/1")


def test_a_field_table_is_identified_by_the_schema_its_own_rows_state(tmp_path):
    """A guide section can describe several receipts, and the fields of one must not answer for
    another, so each table is keyed by the schema it states rather than by its position. A row
    naming two fields that only ever appear together states both of them."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Trusted evaluation\n\n## Receipts\n\n"
        "| Step | Source | Effect |\n| --- | --- |\n| 1 | `verifier.timeout_sec` | The default |\n\n"
        "| Field | Value |\n| --- | --- |\n"
        "| `schema` | `phase/1` |\n"
        "| `status` | `COMPLETED`, or `FAILED` |\n"
        "| `error_type` and `error` | The exception class and text |\n\n"
        "| Field | Value |\n| --- | --- |\n"
        "| `schema` | `infrastructure-error/1` |\n"
        "| `status` | `INFRA_ERROR` |\n\n"
        "## Elsewhere\n\n| Field | Value |\n| --- | --- |\n| `schema` | `reward/1` |\n")
    tables = Guide(str(guide)).field_tables("Receipts")

    assert set(tables) == {"phase/1", "infrastructure-error/1"}
    assert set(tables["phase/1"].fields()) == {"schema", "status", "error_type", "error"}
    assert tables["phase/1"].stated["status"] == ("COMPLETED", "FAILED")
    assert set(tables["infrastructure-error/1"].fields()) == {"schema", "status"}


def test_a_field_table_that_states_no_schema_is_refused(tmp_path):
    """Keying the tables on something else - their order in the section - would let a receipt lose
    its table to an edit that only moved it."""
    guide = tmp_path / "guide.md"
    guide.write_text("# Trusted evaluation\n\n## Receipts\n\n"
                     "| Field | Value |\n| --- | --- |\n| `status` | `COMPLETED` |\n")

    with pytest.raises(AssertionError, match="must state the one schema it describes"):
        Guide(str(guide)).field_tables("Receipts")


def test_a_phase_is_read_off_the_call_that_opens_it(tmp_path):
    """A route opens one phase per branch, so a label is rendered from the call rather than matched
    as a literal, and a budget is kept as the tokens a guide can state: a number of seconds, the
    field a call reads one off whichever local block it reads it through, or nothing at all for a
    phase that inherits the deadline it is nested in."""
    module = written(tmp_path, """
        async def run(profile, config, paths):
            async with phase(paths.verifier_dir / "phases", "verifier", config.timeout_sec):
                async with phase(paths.verifier_dir / "phases", f"{profile.name}-environment"):
                    await start()
                async with phase(paths.verifier_dir / "phases", f"{profile.name}-readiness",
                                 profile.readiness_timeout_sec):
                    await ready()
                async with phase(paths.verifier_dir / "phases", f"{profile.name}-teardown", 180,
                                 cleanup=True):
                    await stop()
    """)

    opened = phases(module)

    assert {found.label: found.budget for found in opened} == {
        "verifier": frozenset({"timeout_sec"}),
        "<profile>-environment": frozenset(),
        "<profile>-readiness": frozenset({"readiness_timeout_sec"}),
        "<profile>-teardown": frozenset({180}),
    }
    # `ast.unparse` renders a quoted path segment with single quotes.
    assert {found.directory for found in opened} == {"paths.verifier_dir / 'phases'"}


@pytest.mark.parametrize("hidden", ['phase(paths, "driver", seconds=profile.driver_timeout_sec)',
                                    'phase(paths, "driver", **budget)'])
def test_a_phase_budget_handed_over_by_keyword_is_refused(tmp_path, hidden):
    """A reading that missed a budget would report an unbounded phase, which would let a table
    claiming a deadline pass as current while the call site set another one."""
    module = written(tmp_path, f"""
        async def run(profile, paths, budget):
            async with {hidden}:
                await drive()
    """)

    with pytest.raises(AssertionError, match="hides the deadline it sets"):
        phases(module)


def test_a_phase_budget_no_table_could_name_is_refused(tmp_path):
    """A budget selected out of a mapping is not a token a guide could document, and reading past
    it would hold the table against a deadline nothing states."""
    module = written(tmp_path, """
        async def run(paths, budgets):
            async with phase(paths, "driver", budgets["driver"]):
                await drive()
    """)

    with pytest.raises(AssertionError, match="no table could name"):
        phases(module)


def test_a_phase_label_its_caller_passes_is_read_as_one_the_module_cannot_name(tmp_path):
    """A helper opening a phase under the tag it is handed writes whatever its caller named, so the
    reading reports the function that opens it instead of inventing a label, while the phases the
    module does name are read exactly as before."""
    module = written(tmp_path, """
        async def run_trusted(paths, name, timeout_sec):
            async with phase(paths / "phases", name, timeout_sec + 180):
                await drive()

        async def run(paths, config):
            async with phase(paths / "phases", "verifier", config.timeout_sec):
                await grade()
    """)

    opened = {found.label: found for found in phases(module)}

    assert set(opened) == {None, "verifier"}
    assert opened[None].opener == "run_trusted"
    assert opened[None].budget == frozenset({"timeout_sec", 180})
    assert opened["verifier"].opener == "run"


def test_a_phase_label_that_is_neither_text_nor_a_parameter_is_refused(tmp_path):
    """A label read off a name the scope does not take is one neither this reading nor a caller can
    be held to, and skipping it would let a guide stop documenting the phase unnoticed."""
    module = written(tmp_path, """
        TAG = "driver"

        async def run(paths):
            async with phase(paths / "phases", TAG, 600):
                await drive()
    """)

    with pytest.raises(AssertionError, match="built from no text"):
        phases(module)


def test_a_call_is_found_whether_it_is_made_bare_or_through_a_holder(tmp_path):
    """Whoever names such a phase reaches the helper through `self`, so a reading that only saw
    bare calls would report an unopened phase as one no table owes a row."""
    module = written(tmp_path, """
        async def run(self, other):
            await self.run_trusted(["true"], "audio-benchmark", 60)
            await run_trusted([], "", 0)
            await other.helper.run_trusted([], "", 0)
            await self.something_else()
    """)

    assert calls_to(module, "run_trusted") == (2, 3, 4)
    assert calls_to(module, "never_called") == ()


def test_the_phases_of_several_modules_are_grouped_by_the_label_each_one_opens(tmp_path):
    """A guide the whole verification tree shares names a phase of whichever route opens it, and one
    label is opened by more than one of them, so the reading groups by label across modules. A phase
    whose label its caller passes is left out: no reading of the module defining it can say what a
    receipt of that phase carries."""
    funnel = tmp_path / "funnel.py"
    funnel.write_text(dedent("""
        async def verify(self, paths, timeout):
            async with phase(paths / "phases", "verifier", timeout):
                await self.run()
    """).lstrip())
    route = written(tmp_path, """
        async def run(self, paths, name):
            async with phase(paths / "phases", "verifier"):
                await self.collect()
            async with phase(paths / "phases", "serve-teardown", 180, cleanup=True):
                await self.stop()
            async with phase(paths / "phases", name, 60):
                await self.trusted()
    """)

    opened = opened_phases([str(funnel), route])

    assert sorted(opened) == ["serve-teardown", "verifier"]
    assert len(opened["verifier"]) == 2 and not any(found.cleanup for found in opened["verifier"])
    assert [found.cleanup for found in opened["serve-teardown"]] == [True]


def test_a_cleanup_flag_built_from_no_literal_is_refused(tmp_path):
    """A cleanup phase is the one phase whose budget is the whole of what it has, so a flag decided
    at run time would be read as a fresh budget on a path that inherits a deadline already spent."""
    module = written(tmp_path, """
        async def run(paths, teardown_only):
            async with phase(paths / "phases", "serve-teardown", 180, cleanup=teardown_only):
                await stop()
    """)

    with pytest.raises(AssertionError, match="cleanup flag built from no literal"):
        phases(module)


def test_a_phase_the_prose_calls_one_is_read_out_of_its_own_section(tmp_path):
    """A guide names a phase in a sentence as well as in a table, and that sentence is the only place
    the label appears, so it is read back out - but only where the prose calls it a phase, because
    every other quoted token of such a section names a field, a status, or a file."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Trusted evaluation\n\n## Receipts\n\n"
        "The whole run is wrapped in one `verifier` phase, and a branch collects inside a\n"
        "`<profile>-artifact` phase of its own. The record lands in `phases/<id>.json`, and its\n"
        "`status` is `TIMED_OUT` once the deadline has passed.\n\n"
        "## Elsewhere\n\nA `serve-teardown` phase runs after it.\n")

    assert Guide(str(guide)).phase_names("Receipts") == frozenset({"verifier", "<profile>-artifact"})


def test_a_section_that_names_no_phase_is_refused(tmp_path):
    """A reading over an empty set passes whatever the section says, so a section that stopped naming
    a phase would retire the binding instead of turning it red."""
    guide = tmp_path / "guide.md"
    guide.write_text("# Trusted evaluation\n\n## Receipts\n\nThe `status` field holds the verdict.\n")

    with pytest.raises(AssertionError, match="names no phase"):
        Guide(str(guide)).phase_names("Receipts")


def test_a_phase_table_is_read_by_the_header_it_states(tmp_path):
    """A section documents more than one table, so the phases are read out of the one naming them
    and a budget is read as tokens: a count of seconds from the prose, a field from the quote."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Train\n\n## Launch\n\n"
        "| Path | Contents |\n| --- | --- |\n| `<work>/sources.json` | The provenance record |\n\n"
        "| Phase | Budget | What happens |\n| --- | --- | --- |\n"
        "| `<profile>-environment` | the enclosing verifier phase | The job is started |\n"
        "| `<profile>-network-preflight` | `network_preflight.timeout_sec` | Only when declared |\n"
        "| `<profile>-teardown` | 180 seconds | Logs are collected |\n")

    assert Guide(str(guide)).phase_rows("Launch") == {
        "<profile>-environment": frozenset(),
        "<profile>-network-preflight": frozenset({"timeout_sec"}),
        "<profile>-teardown": frozenset({180}),
    }


def test_a_phase_given_two_rows_of_its_own_is_refused(tmp_path):
    """One of the two rows would answer for the phase, leaving the other free to go stale unread."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Train\n\n## Launch\n\n| Phase | Budget | What happens |\n| --- | --- | --- |\n"
        "| `<profile>-driver` | `driver_timeout_sec` | The driver runs |\n"
        "| `<profile>-driver` | 600 seconds | The driver runs |\n")

    with pytest.raises(AssertionError, match="two rows of its own"):
        Guide(str(guide)).phase_rows("Launch")


def test_a_phase_is_placed_under_the_phases_open_where_its_work_is_handed_over(tmp_path):
    """A phase is rarely opened where the one enclosing it is: a route opens a phase around a call
    and the next one two functions deeper, and carries a readiness watch into it as a name handed
    over out of the scope that defines it. The chain is therefore walked from the entry point rather
    than read off the `async with` nesting of any one body, and a cleanup phase roots a chain of its
    own because it takes no deadline from the phase it sits inside."""
    module = written(tmp_path, """
        async def verify(self, paths, config):
            async with phase(paths / "phases", "verifier", config.timeout_sec):
                await self.drive(paths, config)

        async def drive(self, paths, config):
            async with phase(paths / "phases", "serve-start", config.start_timeout_sec):
                await self.launch(paths)
            try:
                await self.collect()
            finally:
                async with phase(paths / "phases", "serve-teardown", 180, cleanup=True):
                    await self.stop()

        async def launch(self, paths):
            async def readiness():
                async with phase(paths / "phases", "serve-readiness", 300):
                    await poll()
            await watch(readiness)
    """)

    found = nesting(module, "verify")

    assert found.parents() == {"verifier": None, "serve-start": "verifier",
                               "serve-readiness": "serve-start", "serve-teardown": None}
    assert found.enclosing["serve-readiness"] == ("verifier", "serve-start")
    # The work the readiness phase bounds is read under the whole chain, which is what says the 300
    # seconds of that phase are only what is left of the start phase and of the trial-wide one.
    assert found.handed["poll"] == frozenset({("verifier", "serve-start", "serve-readiness")})


def test_a_branch_handed_over_as_a_lambda_is_read_where_it_is_written(tmp_path):
    """A lambda has no name to be handed over by, so the call it wraps belongs to the statement
    around it: reading it anywhere else would place the phases it reaches under the wrong chain."""
    module = written(tmp_path, """
        async def verify(paths, config):
            async with phase(paths / "phases", "verifier", config.timeout_sec):
                await watch(lambda: collect(paths))
    """)

    assert nesting(module, "verify").handed["collect"] == frozenset({("verifier",)})


def test_a_phase_reached_under_two_chains_of_phases_is_refused(tmp_path):
    """A helper entered from inside one phase and again from outside it opens a phase whose deadline
    depends on who called it, so no row of a table could state what bounds it."""
    module = written(tmp_path, """
        async def verify(paths, config):
            async with phase(paths / "phases", "verifier", config.timeout_sec):
                await stage(paths)
            await stage(paths)

        async def stage(paths):
            async with phase(paths / "phases", "driver", 600):
                await drive()
    """)

    with pytest.raises(AssertionError, match="depend on who called it"):
        nesting(module, "verify")


def test_a_phase_opened_outside_a_with_statement_is_refused(tmp_path):
    """A phase bound to a name first has no body under the call that opens it, so the work it really
    bounds - and therefore everything nested in it - is beyond what this reading can place."""
    module = written(tmp_path, """
        async def verify(paths, config):
            opened = phase(paths / "phases", "verifier", config.timeout_sec)
            async with opened:
                await drive()
    """)

    with pytest.raises(AssertionError, match="no body to place under it"):
        nesting(module, "verify")


def test_a_chain_through_a_name_two_functions_share_is_refused(tmp_path):
    """Two definitions of one name leave a call reaching either, and placing a phase under the wrong
    one of them would state a deadline the run never had."""
    module = written(tmp_path, """
        async def drive(paths):
            async with phase(paths / "phases", "driver", 600):
                await run()

        async def verify(paths):
            async def drive(paths):
                await run()
            await drive(paths)
    """)

    with pytest.raises(AssertionError, match="defines drive twice"):
        nesting(module, "verify")


def test_a_chain_under_a_label_the_module_cannot_name_is_refused(tmp_path):
    """The phase a helper opens under the tag it is handed is reported to a guide as a row its call
    sites owe, so reporting a chain for it here would state the nesting of a phase this reading
    cannot even name."""
    module = written(tmp_path, """
        async def run_trusted(paths, name, timeout_sec):
            async with phase(paths / "phases", name, timeout_sec):
                await drive()
    """)

    with pytest.raises(AssertionError, match="label its caller names"):
        nesting(module, "run_trusted")


def test_a_phase_opened_with_the_cleanup_flag_set_false_still_inherits_its_deadline(tmp_path):
    """Only a cleanup phase roots a chain of its own, so the flag is read as the value it is passed:
    read as present-or-absent, this phase would be reported as bounded by nothing above it and the
    600 seconds of its row as time it is really given."""
    module = written(tmp_path, """
        async def verify(paths, config):
            async with phase(paths / "phases", "verifier", config.timeout_sec):
                async with phase(paths / "phases", "clean-artifact", 600, cleanup=False):
                    await collect()
    """)

    assert nesting(module, "verify").parents() == {"verifier": None, "clean-artifact": "verifier"}
    assert not any(found.cleanup for found in phases(module))


def test_a_phase_table_is_read_for_the_phase_each_row_is_nested_in(tmp_path):
    """A row states what bounds its phase either as the deadline it inherits or as the phase it sits
    in - the same relation, in whichever column the row puts it - and a row naming neither documents
    a phase nested in nothing, which is what a cleanup phase is."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Train\n\n## Launch\n\n| Phase | Budget | What happens |\n| --- | --- | --- |\n"
        "| `<profile>-environment` | the enclosing verifier phase | The job is started |\n"
        "| `<profile>-driver` | `driver_timeout_sec` | Nested in the `verifier` phase: it runs |\n"
        "| `<profile>-artifact` | 600 seconds | Nested in `<profile>-driver`: the file is pulled |\n"
        "| `<profile>-teardown` | 180 seconds | Logs are collected. This is a cleanup phase |\n")

    assert Guide(str(guide)).phase_nesting("Launch") == {
        "<profile>-environment": "verifier",
        "<profile>-driver": "verifier",
        "<profile>-artifact": "<profile>-driver",
        "<profile>-teardown": None,
    }


def test_a_row_stating_two_enclosing_phases_is_refused(tmp_path):
    """An operator reading that row could not tell which of the two deadlines bounds the phase."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Train\n\n## Launch\n\n| Phase | Budget | What happens |\n| --- | --- | --- |\n"
        "| `<profile>-artifact` | 600 seconds | Nested in `<profile>-driver`: the file is pulled, "
        "nested in the `verifier` phase |\n")

    with pytest.raises(AssertionError, match="two enclosing phases"):
        Guide(str(guide)).phase_nesting("Launch")


def test_a_text_a_module_interpolates_is_read_as_the_pieces_around_its_gaps(tmp_path):
    """A guide spelling a message out in full claims something about the whole text rather than
    about any one literal of it, so the statement is read as a shape: what the module spells, and
    where it leaves a value. A text the module collects is read the same way as one it raises,
    because a guide spells either out and which of the two it is has a reading of its own."""
    module = written(tmp_path, """
        def report(index, seconds, limit):
            label = f"timed_steps[{index}]"
            return [f"{label}: elapsed_sec={seconds} exceeds {limit}"]
    """)

    assert sorted(shape.fixed() for shape in shapes(module)) == [
        (": elapsed_sec=", " exceeds "),
        ("timed_steps[", "]"),
    ]
    whole = next(shape for shape in shapes(module) if "elapsed_sec=" in "".join(shape.fixed()))
    assert whole.spells("<label>: elapsed_sec=<seconds> exceeds <limit>")
    assert whole.spells("timed_steps[3]: elapsed_sec=2400 exceeds 1800")


def test_a_spelling_that_differs_from_the_text_the_module_spells_is_refused(tmp_path):
    """A gap is where a value goes, so a guide may put a placeholder there or the concrete value an
    operator will be holding; the text around it is the module's and may not be reworded, and a
    spelling that drops part of it is a line an operator would grep for in vain."""
    module = written(tmp_path, """
        def probe(pod, detail):
            raise RuntimeError(f"Ray isolation failed on {pod}: {detail}")
    """)

    shape, = shapes(module)
    assert shape.spells("Ray isolation failed on <pod>: <detail>")
    assert shape.spells("Ray isolation failed on worker-0: connection reset")
    assert not shape.spells("Ray isolation failed for <pod>: <detail>")
    assert not shape.spells("Ray isolation failed on <pod>")


def test_only_a_token_longer_than_the_message_it_contains_is_read_as_a_spelling(tmp_path):
    """Every other token of a fix names a field, a path, or a constant, about which this reading
    says nothing, and a token repeating the row's own quote adds no claim to hold."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Troubleshooting\n\n| Message | Raised by | Cause and fix |\n"
        "| --- | --- | --- |\n"
        "| `failed on` | `probe.py` | `Ray isolation <operation> failed on <pod>`: the probe ran "
        "but left no `HARBOR_RAY_ISOLATION=` on stdout, so `failed on` is all the log carries |\n")

    assert Guide(str(guide)).spelled_messages("Troubleshooting") == [
        ("failed on", "probe.py", "Ray isolation <operation> failed on <pod>")]


def test_a_piece_the_sentence_marks_is_read_and_a_token_beside_it_is_not(tmp_path):
    """A marked piece is held only to being written at all, which is what an operator greps for, so
    it has to be marked as one: reading every token of a fix that way would hold the name of a
    receipt the row sends an operator to against the literals of the module instead."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Troubleshooting\n\n| Message | Raised by | Cause and fix |\n"
        "| --- | --- | --- |\n"
        "| `probe failed:` | `probe.py` | The probe left no `HARBOR_RAY_STATUS=` line on stdout, "
        "and a tail a rank's own actor returned arrives prefixed `Ray rank-`. Read "
        "`status.json` beside the trial |\n")

    assert Guide(str(guide)).marked_pieces("Troubleshooting") == [
        ("probe failed:", "probe.py", "HARBOR_RAY_STATUS="),
        ("probe failed:", "probe.py", "Ray rank-"),
    ]


def test_a_name_a_module_writes_is_read_as_the_segments_around_its_gaps(tmp_path):
    """A run names an artifact partly in code and partly from the trial it is scoring, and assembles
    the path a directory at a time, so the names are read segment by segment: a directory joined on
    one line stands beside a file an f-string spells, and what the run fills in is a gap a guide may
    write a placeholder or the concrete value into."""
    module = written(tmp_path, """
        def collect(self, rank, tag):
            self.download(f"/workspace/deploy/rank-{rank}.log", self.verifier_dir / "phases")
            return self.verifier_dir / "curve-assets" / f"{tag}-driver.log"
    """)
    names = artifact_names([module])

    assert names.unwritten("/workspace/deploy/rank-<n>.log") == ()
    assert names.unwritten("/workspace/deploy/rank-0.log") == ()
    assert names.unwritten("<trial>/verifier/curve-assets/") == ("verifier",)
    assert names.names("phases") and names.names("curve-assets")
    assert not names.names("rank-<n>.rc"), "a module writing no such name must not answer for one"
    assert not names.names("rank-<n>.log.gz"), "a name is the whole segment, not a prefix of one"


def test_a_name_one_module_tags_and_another_completes_is_read_as_both_halves(tmp_path):
    """A driver decides the tag its log is named after and the helper that ships the log appends the
    extension, so a guide naming that file names a composition of two modules and reading only the
    first would report a documented artifact as missing. What may be appended is an extension: text
    a helper interpolates into a message would otherwise compose a name out of its own tail."""
    module = written(tmp_path, """
        def tail_log(logs_dir, tag):
            return f"{logs_dir}/{tag}.log"

        def driver(kind, branch):
            return launch(tag=f"{kind}-{branch}-driver", note=f"{kind}-trial")
    """)
    names = artifact_names([module])

    assert names.appended == frozenset({".log"})
    assert names.unwritten("<trial>/<branch>/<kind>-<branch>-driver.log") == ()
    assert not names.names("<kind>-<branch>-driver.rc"), \
        "nothing here appends that extension, so the composed name is one no run writes"
    assert not names.names("<kind>-trial-driver"), \
        "only an extension may be appended; a name is otherwise the one a module spells"


def test_a_bare_word_a_module_spells_is_no_stem_for_an_extension_to_complete(tmp_path):
    """What a module spells is mostly not a path: the keys of the records it writes, the labels a
    status takes, the words of a message. Reading any of those as a stem would answer for a file of
    that word's name under every extension some helper appends - a guide naming `sources.json` would
    be answered by a record key - so a stem has to be a name the module assembled, through a gap the
    run fills in or the separator a tag is joined with. A bare word still answers for the segment it
    is written as, because a directory of a run is named by exactly such a word."""
    module = written(tmp_path, """
        def publish(self, tag, keys):
            self.write(self.verifier_dir / "sources", {"status": keys})
            self.write(self.verifier_dir / "curve-preflight", keys)
            return f"{tag}.json"
    """)
    names = artifact_names([module])

    assert names.appended == frozenset({".json"})
    assert names.names("sources") and names.names("status"), \
        "a word a module spells names the directory it is written as"
    assert not names.names("sources.json") and not names.names("status.json"), \
        "a record key dressed in an extension is a file this module was never read to write"
    assert names.names("curve-preflight.json"), \
        "a tag joined out of parts is specific enough that spelling it answers for the name"


def test_a_segment_that_spells_no_name_of_its_own_answers_for_nothing(tmp_path):
    """A text the module leaves entirely to the run names no file: were it read as a segment, its
    separators alone would match whatever an operator was sent to read, and every documented name
    would pass without a module writing any of it."""
    module = written(tmp_path, """
        def label(kind, branch, rank):
            return f"{kind}-{branch}", f"{rank}", f"{kind}/{branch}"
    """)
    names = artifact_names([module])

    assert names.written == frozenset()
    assert names.unwritten("gate-result.json") == ("gate-result.json",)
    assert names.unwritten("<trial>/verifier/") == ("verifier",)


def test_only_a_value_the_run_fills_in_stands_in_the_gap_of_a_name(tmp_path):
    """A gap holds a rank or an attempt, which a guide writes as a placeholder or as the number an
    operator is holding. Letting any text stand there would let one gap-led name answer for every
    file of a run: the name a driver is tagged with would match a receipt it never writes."""
    module = written(tmp_path, """
        def paths(rank):
            return f"serve-rank-{rank}.tail.log"
    """)
    names = artifact_names([module])

    assert names.names("serve-rank-<n>.tail.log") and names.names("serve-rank-0.tail.log")
    assert not names.names("serve-rank-head.tail.log"), \
        "a gap stands for a value the run fills in, not for a word a guide invents"
    assert not names.names("serve-rank-<n>.log"), "the text around a gap is the module's own"
    assert not names.names("serve-rank-") and not names.names(".tail.log"), \
        "the text beside a gap is part of one name, not a name the module writes by itself"


def test_a_fix_is_read_for_the_files_it_names_and_not_for_what_is_quoted_beside_them(tmp_path):
    """A fix quotes fields, flags and messages next to the artifact it sends an operator to, and
    each of those has a reading of its own, so what is read here is stated: a path inside the job or
    the trial, a directory, or a file carrying an extension a run leaves behind. A path of the
    repository is left out as well - it is in the checkout for anyone to open, and the repository's
    own link check already holds it."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Troubleshooting\n\n| Message | Raised by | Cause and fix |\n"
        "| --- | --- | --- |\n"
        "| `gate replay failed` | `gate.py` | The replayed gate reports no `gate.kind`, so read "
        "`<trial>/verifier/curve-assets/curve-preflight.log` and the `/logs/verifier` directory it "
        "was written beside. The baseline itself is pinned in `assets/modal-images.json` |\n")

    assert Guide(str(guide)).named_artifacts("Troubleshooting") == [
        ("gate replay failed", "gate.py", "<trial>/verifier/curve-assets/curve-preflight.log"),
        ("gate replay failed", "gate.py", "/logs/verifier"),
    ]
    assert path_segments("<trial>/verifier/curve-assets/curve-preflight.log") == (
        "verifier", "curve-assets", "curve-preflight.log"), \
        "a segment the run names after a trial or a branch is no claim a module could answer"
    assert not names_artifact("step/hour"), "a rate is not a path, however it is written"


def test_a_sentence_is_read_for_the_artifacts_it_places_in_a_run_tree(tmp_path):
    """A guide names files in its sections as well as in its tables, and there a rename leaves
    nothing behind to go stale, so those names are read too - more narrowly, because a sentence
    quotes far more than a fix does: a file of a kind a run leaves, or a directory, named where the
    run puts it, which is absolutely, through a segment only the run fills in, or - for a file -
    alone, under the name its receipt carries. The run root the harness creates, the engine tree of
    an image, the task a candidate packed from and a directory of the repository are all named by
    sentences like these and written by none of them."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Reading a trial\n\n"
        "Harbor writes every trial under `jobs/`, and the engine the job serves is built from\n"
        "`/skyrl-workspace/SkyRL` inside the image. A scored trial collects its receipts in\n"
        "`<trial>/verifier/phases/`, the score lands in `reward.json` beside them, and the work the\n"
        "candidate packed from `solution/solve.sh` is kept as `/logs/submission/submit_oci.tar.gz`.\n"
        "The frozen inputs stay in `tasks/<task>/runtimes/`, and the `status` field of a record says\n"
        "how its phase ended.\n")

    assert Guide(str(guide)).prose_artifacts() == (
        "<trial>/verifier/phases/", "reward.json", "/logs/submission/submit_oci.tar.gz")
    assert names_artifact("jobs/") and not names_run_artifact("jobs/"), \
        "a bare directory is the run root or a directory of the checkout, which no run writes"
    assert not names_run_artifact("verifier/phases/"), \
        "a relative path of two segments is a tree the guide describes, not a place in a run"
    assert not names_run_artifact("tasks/<task>/runtimes/"), \
        "a directory of the repository stays out even with a placeholder for the task inside it"


def test_a_file_the_checkout_publishes_is_not_read_as_one_a_run_leaves(tmp_path):
    """A page quotes a file this repository ships with no path around it exactly as it quotes a
    receipt - the launcher a task ships, the evidence an audit freezes - so the allowance that
    reads a name standing alone is cut back by the index: asking a route for a writer of a file the
    checkout publishes would report a sentence that is right. What stays read is the name nothing
    in the tree is filed under, which is what a receipt of a run is, the contracts the compiler
    generates among them, since those stay untracked by design.

    The index is matched by name alone, so the cut-back also reaches a record the harness leaves
    whose name some asset of the tree carries: `config.json` names both what a job was started
    from and the model configuration each evidence directory freezes, and a sentence quoting the
    first is then held by nothing. That is the side this reading fails on deliberately - it is
    where the name was before any of this was read - and it is why the one name a page may credit
    to the harness is held by `tests/test_prose_artifacts.py` instead."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Review\n\n## What to attach\n\n"
        "Attach the job directory whole: the `config.json` it was started from, its `result.json`,\n"
        "the per-trial `lock.json`, and the `launch.sh` the task ships.\n")

    assert Guide(str(guide)).prose_artifacts() == ("result.json", "lock.json")
    assert {"config.json", "launch.sh"} <= published_file_names(), \
        "this reading is only cut back where the checkout really publishes a file of that name"
    assert not names_run_artifact("config.json") and names_artifact("config.json"), \
        "a name the checkout publishes is a file of the tree, whatever a fix may quote it for"
    assert names_run_artifact("result.json"), \
        "a name nothing in the tree is filed under is still read as the receipt it names"
    assert "verifier-config.json" not in published_file_names() \
        and names_run_artifact("verifier-config.json"), \
        "a contract the compiler generates is untracked, so a page naming one names what a build left"
    assert [name for name in Repo.from_git(ROOT).tracked
            if PurePosixPath(name).name == "config.json"], \
        "the cut-back on `config.json` rests on the asset of the tree that happens to carry the name"


def test_a_name_a_guide_only_quotes_is_not_read_as_one_its_sentences_give(tmp_path):
    """A guide carries text it is not speaking in its own voice - a command to run, a record to read,
    the instruction a candidate is handed - and every row of a table is already answered for by the
    reading of its own columns, so the sentences are what is left. Reading a name out of either would
    hold a guide to a file it was only showing someone, or hold one row through two readings."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Reading a trial\n\n"
        "The score lands in `reward.json`. The task hands the candidate this much:\n\n"
        "```markdown\nRecord what you patched in `legacy-metadata.json`.\n```\n\n"
        "| Message | Raised by | Cause and fix |\n| --- | --- | --- |\n"
        "| `gate replay failed` | `gate.py` | Read `stale-gate-result.json` |\n")

    assert Guide(str(guide)).prose_artifacts() == ("reward.json",)


def test_a_key_a_module_works_in_terms_of_is_read_wherever_the_module_spells_it(tmp_path):
    """A fix names the key an operator has to look at, and a module works in terms of a key in more
    than one way: it subscripts a block with the literal, reads it off a contract as an attribute,
    takes it as a parameter, hands it on at a keyword. Each of those is the module still spelling
    the word, which is all such a sentence claims, so each is read - and a word belonging to no
    module of the route is not spelled by the one being read however the sentence puts it."""
    module = written(tmp_path, """
        def attest(contract, readiness_timeout_sec):
            granted = contract.gpus_per_node
            return poll(contract["launch_env"], budget=readiness_timeout_sec, nodes=granted)
    """)
    spelled = word_spellings(module)

    assert spelled.spells("launch_env"), "a key a module subscripts a block with is one it spells"
    assert spelled.spells("gpus_per_node"), "so is a field it reads off a contract"
    assert spelled.spells("readiness_timeout_sec") and spelled.spells("nodes"), \
        "so are the parameter it takes a value under and the keyword it hands one on at"
    assert spelled.spells("granted") and spelled.spells("attest"), \
        "a name the module binds is read as well, which under-reports rather than invents a key"
    assert not spelled.spells("driver_timeout_sec"), \
        "a key this module never writes must not be answered for by the words around it"


def test_a_module_refusing_a_family_of_keys_answers_for_every_member(tmp_path):
    """Some refusals are about a prefix rather than a key: the training compiler rejects every
    resource override at once against the literal `override_`, and a guide naming two members of
    that family names exactly what the module spells. Only a literal that is nothing but such a
    prefix opens a family - a prefix cut out of a longer literal would let any key answer for every
    key sharing its first word, which is how this reading could pass without reading anything."""
    module = written(tmp_path, """
        def compile(environment, summary):
            if any(key.startswith("override_") for key in environment):
                raise ValueError("hardware overrides are forbidden")
            return summary["steps_per_hour"]
    """)
    spelled = word_spellings(module)

    assert spelled.families == frozenset({"override_"})
    assert spelled.spells("override_gpus") and spelled.spells("override_cpus"), \
        "a member of the family the module refuses whole is a key it names"
    assert spelled.spells("steps_per_hour"), "a key written out in full is spelled as itself"
    assert not spelled.spells("steps_per_minute"), \
        "a prefix inside a longer literal opens no family, or every key would answer for the rest"


def test_a_word_cut_out_of_a_longer_literal_is_not_read_as_a_key_the_module_spells(tmp_path):
    """A module writes far more words than it works in terms of: the sentence of a refusal, the path
    of a file, the line it hands a shell. Crediting a word cut out of any of those would let the
    module's own prose answer for a key nothing of it reads - a row could name the word `failed` and
    pass - so what is read of a literal is the whole of it."""
    module = written(tmp_path, """
        async def extract(environment, contract, remote):
            result = await environment.exec(f"tar -xzf {remote}/sources.tar.gz")
            if result.return_code != 0:
                raise RuntimeError(f"extraction failed: {result.stderr}")
            return contract["launch_env"]
    """)
    spelled = word_spellings(module)

    assert spelled.spells("launch_env"), "a literal that is nothing but a key is one it spells"
    assert not spelled.spells("extraction") and not spelled.spells("failed"), \
        "a word of a sentence the module renders is not a key the module works in terms of"
    assert not spelled.spells("tar") and not spelled.spells("sources"), \
        "neither is a word of a command line, which `commands_run` holds as the program it is"


def test_the_program_a_line_runs_is_read_where_a_shell_would_begin_a_command(tmp_path):
    """A fix may explain a failure by the stream a program wrote, and what holds such a sentence is
    that the run executes that program. Which word of a line names it is a question about the line:
    the first of it, and the first after each operator that ends the command before it, while an
    argument, a flag, a variable being assigned and a name the line interpolates name no program."""
    module = written(tmp_path, """
        async def extract(environment, remote, python):
            await environment.exec(
                f"tar -xzf {remote}/sources.tar.gz -C {remote} "
                f"&& cd {remote} && sha256sum -c sources.sha256",
                timeout_sec=30,
            )
            await environment.exec(f"set -e\\nindex=/tmp/state\\nsudo -n rm -f $index\\n")
            await environment.exec(f"{python} -m verify.probe")
            print(f"ls -l {remote}")
    """)

    assert commands_run(module) == frozenset({"tar", "cd", "sha256sum", "set", "sudo"})


def test_a_line_a_branch_assembles_under_a_name_is_read_as_the_line_it_runs(tmp_path):
    """A branch builds its line beside the call and hands it over under a name, so reading only the
    argument spelled at the call would miss the program every such branch runs. A vector is read as
    its first element, for the same reason; a word a conditional introduces is read as no program,
    which under-reports rather than crediting whatever follows a shell keyword."""
    module = written(tmp_path, """
        def poll(environment, subprocess, remote, rank):
            command = f"bash -lc 'rm -f {remote}/state'"
            if rank:
                environment.exec(command, timeout_sec=30)
            subprocess.run(["ffprobe", "-show_streams", remote], check=True)
            environment.exec(f"if test -f {remote}.rc; then cat {remote}.rc; fi")
    """)
    run = commands_run(module)

    assert "bash" in run, "the line a branch bound beside the call is the line that call runs"
    assert "ffprobe" in run, "an argument vector names its program as the first of its elements"
    assert not run & {"if", "then", "fi"}, \
        "a word a line spends on its own control flow runs nothing and answers for no program"
    assert "test" not in run and "cat" not in run, \
        "nor is a command a conditional introduces read, since no operator ended the one before it"


def test_a_fix_is_read_for_the_keys_it_names_and_not_for_what_is_quoted_beside_them(tmp_path):
    """A fix quotes a key next to a field path, a constant, a record, a file and a piece of its own
    message, and each of those is held by a reading of its own: resolving them here would hold a
    receipt name or an environment variable to the words one module happens to spell. What is read
    is stated - a bare lower-case word, undotted and unsuffixed - which is how this repository
    spells the keys of a contract and the values they take and nothing else."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Troubleshooting\n\n| Message | Raised by | Cause and fix |\n"
        "| --- | --- | --- |\n"
        "| `gate replay failed` | `gate.py` | The replay declares `training_kind` other than "
        "`sft`, or `scoring.gate_policy.version` names a protocol `rl_gate.TRUSTED_LOSS` has no "
        "entry for. Read `gate-result.json`, the `curve-gate/1` record beside it, and the lines "
        "prefixed `Rank-0` |\n")

    assert Guide(str(guide)).named_keys("Troubleshooting") == [
        ("gate replay failed", "gate.py", "training_kind"),
        ("gate replay failed", "gate.py", "sft"),
    ]


def test_a_budget_is_read_for_the_figures_the_module_arrives_at_it_with(tmp_path):
    """A route sizes a poll budget from the workload a contract declares, so the number a table can
    be held to is not the local the call passes but the floor and the headroom around it: both are
    followed through the names the module binds, while the workload itself fixes no figure. A field
    a call reads a budget off states none either, which is what lets such a row explain nothing."""
    module = written(tmp_path, """
        HEADROOM_SEC = 1800

        async def run(self, config, raw_cfg, paths):
            declared = [int(raw_cfg.get(key, {}).get("bench_timeout_sec", 0)) for key in KEYS]
            bench_budget = max([*declared, 5400])
            poll_budget = bench_budget + HEADROOM_SEC
            async with phase(paths / "phases", "clean-driver", poll_budget):
                await drive()
            async with phase(paths / "phases", "serve-readiness", config.health_timeout_sec):
                await ready()
    """)

    assert budget_figures(module) == {
        "clean-driver": frozenset({5400, 1800}),
        "serve-readiness": frozenset(),
    }


def test_a_budget_a_module_computes_in_a_function_of_its_own_is_read_through_what_it_returns(tmp_path):
    """A budget raised from what a platform estimates a transfer at is computed where the estimate
    is available, so the figures bounding it - the floor, the multiplier, the ceiling - are read
    through the returns of that function and through the calls that combine numbers inside it. The
    estimate is not one of them: a call the module does not define decides a number of its own, and
    reading into it would hold a table to a figure no source of this route states."""
    module = written(tmp_path, """
        FLOOR_SEC = 600
        CEILING_SEC = 7200
        MULTIPLIER = 3

        async def _artifact_budget(environment, raw_cfg):
            if raw_cfg.get("mode") != "video-only":
                return FLOOR_SEC
            estimated = await environment.completed_files_budget(_evidence(raw_cfg))
            return max(FLOOR_SEC, min(CEILING_SEC, math.ceil(estimated * MULTIPLIER)))

        async def run(self, raw_cfg, paths):
            artifact_budget = await _artifact_budget(self.environment, raw_cfg)
            async with phase(paths / "phases", "clean-artifact", artifact_budget):
                await collect()
    """)

    assert budget_figures(module) == {"clean-artifact": frozenset({600, 7200, 3})}


def test_a_figure_bound_inside_another_function_is_not_read_as_one_a_budget_reaches(tmp_path):
    """Two functions commonly bind the same name, so a figure is read where the scope opening the
    phase or the module binds it: a walk that took either binding would explain a deadline with a
    number the call site never reaches."""
    module = written(tmp_path, """
        async def collect(paths):
            headroom = 900
            async with phase(paths / "phases", "artifact", headroom):
                await download()

        async def run(paths):
            headroom = 180
            async with phase(paths / "phases", "teardown", headroom, cleanup=True):
                await stop()
    """)

    assert budget_figures(module) == {"artifact": frozenset({900}), "teardown": frozenset({180})}


def test_the_figures_of_two_calls_opening_one_label_are_read_together(tmp_path):
    """A route that relaunches a service opens a second phase under the same label, and a run
    reaching either is bounded by the figures of both, so one row states them together. A phase
    opened under a label its caller passes is left out for the reason it is left out of the labels:
    no reading of this module can say what the receipt carries."""
    module = written(tmp_path, """
        async def run_trusted(paths, name, timeout_sec):
            async with phase(paths / "phases", name, timeout_sec + 180):
                await drive()

        async def run(paths):
            async with phase(paths / "phases", "serve-readiness", 60):
                await ready()
            async with phase(paths / "phases", "serve-readiness", 90):
                await relaunch()
    """)

    assert budget_figures(module) == {"serve-readiness": frozenset({60, 90})}


def test_a_phase_table_is_read_for_the_figures_each_row_states(tmp_path):
    """A row states its budget in one column and explains it in the next, so both are read: which
    column a floor or a ceiling reads better in is not something a reading should decide. A figure
    glued into a name is part of that name - a rank of a log, the width of a format - and a quoted
    token that is nothing but digits is a budget written as a quote rather than as a count."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Phases\n\n| Phase | Budget | What happens |\n| --- | --- | --- |\n"
        "| `clean-driver` | `poll_budget` | The largest declared budget, never below 5400 seconds, "
        "plus 1800 seconds of polling headroom |\n"
        "| `clean-artifact` | `600` | Rank-0 logs are downloaded under FP8 |\n"
        "| `serve-readiness` | `health_timeout_sec` | The host polls the health endpoint |\n")

    assert Guide(str(guide)).phase_figures("Phases") == {
        "clean-driver": frozenset({5400, 1800}),
        "clean-artifact": frozenset({600}),
        "serve-readiness": frozenset(),
    }


def test_a_phase_given_two_rows_is_refused_by_the_figures_reading_too(tmp_path):
    """One of the two rows would answer for the phase while the other explained a deadline nothing
    enforces, which is why the budget reading refuses it as well."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Phases\n\n| Phase | Budget | What happens |\n| --- | --- | --- |\n"
        "| `clean-artifact` | 600 seconds | Artifacts are downloaded |\n"
        "| `clean-artifact` | 7200 seconds | Artifacts are downloaded |\n")

    with pytest.raises(AssertionError, match="two rows of its own"):
        Guide(str(guide)).phase_figures("Phases")


def test_a_failure_table_with_no_column_for_the_fix_is_refused(tmp_path):
    """Both readings above are of what a row explains, so a table with nowhere to explain anything
    is reported rather than read as a table with nothing to say."""
    guide = tmp_path / "guide.md"
    guide.write_text(
        "# Run\n\n## Troubleshooting\n\n| Message | Raised by |\n| --- | --- |\n"
        "| `probe failed:` | `probe.py` |\n")

    with pytest.raises(AssertionError, match="the module behind it"):
        Guide(str(guide)).spelled_messages("Troubleshooting")


# One module watching a run, rejecting two things an operator is sent a fix for. Each message is
# built around a measurement, so what a case can hold it to is a piece, and the two pieces are
# worded differently on purpose: a sentence covering both would name neither.
A_WATCHED_RUN = """
    def watch(pods, grace, rank):
        if grace <= 0:
            raise ValueError(f"grace must be positive, not {grace} seconds")
        if rank >= len(pods):
            raise ValueError(f"rank-{rank} is outside the topology of {len(pods)} pods")
"""
GRACE = "grace must be positive, not "
TOPOLOGY = " is outside the topology of "


def suite(tmp_path: Path, source: str) -> str:
    """Write one synthetic test module and return the path the reading of its cases reads it by."""
    module = tmp_path / "test_subject.py"
    module.write_text(dedent(source).lstrip())
    return str(module)


def test_a_case_holds_the_sentence_it_matches_on_under_the_name_it_runs_as(tmp_path):
    """The name is what a row of a guide, a reviewer, or the next person to rework the module can
    cite, so it is read off the case rather than inferred from what the case happens to assert."""
    found = named_cases(suite(tmp_path, """
        def test_a_grace_of_zero_is_refused():
            with pytest.raises(ValueError, match="grace must be positive"):
                watch([], 0, 0)
    """))
    assert found == (Case(texts=("grace must be positive",),
                          name="test_a_grace_of_zero_is_refused"),)


def test_each_row_of_a_table_that_declares_ids_is_named_by_the_defect_it_plants(tmp_path):
    """A table of defects is how a suite drives several refusals from one body, and the ids are
    what make each row citable; the sentence is read out of the column the case matches on."""
    found = named_cases(suite(tmp_path, """
        DEFECTS = (
            ("grace-not-positive", 0, "grace must be positive"),
            ("rank-outside-the-topology", 9, "is outside the topology"),
        )


        @pytest.mark.parametrize(
            "grace,message",
            [(grace, message) for _, grace, message in DEFECTS],
            ids=[name for name, _, _ in DEFECTS],
        )
        def test_a_malformed_call_is_refused(grace, message):
            with pytest.raises(ValueError, match=message):
                watch([], grace, 0)
    """))
    assert {case.name: case.texts for case in found} == {
        "test_a_malformed_call_is_refused[grace-not-positive]": ("grace must be positive",),
        "test_a_malformed_call_is_refused[rank-outside-the-topology]":
            ("is outside the topology",),
    }


def test_a_row_of_a_table_that_declares_no_ids_carries_its_sentence_under_no_name(tmp_path):
    """pytest numbers such a row by position, so a reference to it is a reference to whatever
    currently sits at that index - which is no name at all, and reported as none."""
    found = named_cases(suite(tmp_path, """
        @pytest.mark.parametrize("grace,message", [
            (0, "grace must be positive"),
            (9, "is outside the topology"),
        ])
        def test_a_malformed_call_is_refused(grace, message):
            with pytest.raises(ValueError, match=message):
                watch([], grace, 0)
    """))
    assert found == (Case(texts=("grace must be positive", "is outside the topology"), name=None),)


def test_a_table_assembled_some_other_way_leaves_its_rows_unread(tmp_path):
    """A table built by a call cannot be resolved to rows, and is read as no rows rather than as an
    empty table: the refusals it drives are then reported as undriven, which is the safe direction."""
    found = named_cases(suite(tmp_path, """
        DEFECTS = {"grace-not-positive": (0, "grace must be positive")}


        @pytest.mark.parametrize("grace,message", list(DEFECTS.values()))
        def test_a_malformed_call_is_refused(grace, message):
            with pytest.raises(ValueError, match=message):
                watch([], grace, 0)
    """))
    assert found == ()


def test_a_sentence_asserted_about_a_caught_message_is_read_as_one_its_case_holds(tmp_path):
    """A case that also asserts what the failure left behind catches the exception first and
    compares its message afterwards, so both ways of holding a sentence are read."""
    found = named_cases(suite(tmp_path, """
        def test_an_exited_driver_is_refused(tmp_path):
            with pytest.raises(RuntimeError) as caught:
                drive(tmp_path)
            assert "training driver exited (rc=1)" in str(caught.value)
            assert not (tmp_path / "compiled").exists()
    """))
    assert found == (Case(texts=("training driver exited (rc=1)",),
                          name="test_an_exited_driver_is_refused"),)


def test_a_case_of_the_other_dialect_holds_the_pattern_it_hands_over_by_position(tmp_path):
    """Part of this suite is written against `unittest`, where the same expectation takes its
    pattern as a second argument instead of at a keyword. A reading that knew only the keyword
    would report every refusal those modules drive as reached by nobody."""
    found = named_cases(suite(tmp_path, """
        class WatchTest(unittest.TestCase):
            def test_a_grace_of_zero_is_refused(self):
                with self.assertRaisesRegex(ValueError, "grace must be positive"):
                    watch([], 0, 0)
    """))
    assert found == (Case(texts=("grace must be positive",),
                          name="test_a_grace_of_zero_is_refused"),)


def test_a_sentence_asserted_about_an_exception_a_case_bound_is_read_as_one_it_holds(tmp_path):
    """The same dialect's way of holding a sentence when the expectation carries no pattern: the
    case binds the exception the context manager caught and asserts about its message afterwards."""
    found = named_cases(suite(tmp_path, """
        class WatchTest(unittest.TestCase):
            def test_a_rank_outside_the_topology_is_refused(self):
                with self.assertRaises(ValueError) as raised:
                    watch([], 1, 9)
                self.assertIn("is outside the topology", str(raised.exception))
    """))
    assert found == (Case(texts=("is outside the topology",),
                          name="test_a_rank_outside_the_topology_is_refused"),)


def test_a_sentence_asserted_about_anything_but_a_caught_refusal_is_left_unread(tmp_path):
    """`.value` is an attribute of all sorts of things a case measures, so the reading is scoped to
    the names an expectation bound: a case comparing a recorded reading with a sentence would
    otherwise be credited with driving whichever refusal spells that sentence."""
    assert named_cases(suite(tmp_path, """
        class WatchTest(unittest.TestCase):
            def test_a_record_carries_the_measurement_it_was_built_from(self):
                record = measure()
                self.assertEqual(record.value, "grace must be positive")
    """)) == ()


def test_a_sentence_a_case_states_a_message_must_not_carry_is_read_as_held_by_nobody(tmp_path):
    """Such a case asserts the absence of the sentence, so crediting it would report the refusal it
    names as driven by a case that passes precisely while nothing reaches it.

    Both dialects state the absence, and both are read the same way: one names a method the reading
    leaves out of the assertions it follows, the other writes a bare negated comparison, and the
    sentence stands in neither. Reading only the first would credit a suite for whichever refusal it
    says a message does not carry - which is the refusal of some *other* branch of the same module,
    the one a case asserting the absence is usually written to tell apart from the one it drove.
    """
    assert named_cases(suite(tmp_path, """
        class WatchTest(unittest.TestCase):
            def test_a_grace_of_zero_is_refused_for_the_window_alone(self):
                with self.assertRaises(ValueError) as raised:
                    watch([], 0, 0)
                self.assertNotIn("is outside the topology", str(raised.exception))


        def test_a_grace_of_zero_is_refused_before_the_topology_is_read():
            with pytest.raises(ValueError) as refusal:
                watch([], 0, 0)
            assert "is outside the topology" not in str(refusal.value)
    """)) == ()


def test_a_sentence_a_case_holds_against_the_output_of_a_command_is_read_as_one_it_holds(tmp_path):
    """A tool entered as a command reports its refusals on the output of that command rather than as
    an exception its caller catches: a launcher hands its own refusal to the command-line framework,
    which prints it and exits the process, and a tool driven as a child writes it on the error stream
    of that child. The case is still what holds the sentence and still what has a name, so it is read
    through whatever the harness of the suite hands the stream back on - an attribute of a completed
    process, that process out of a mapping a helper returns, or a call of the suite that flattens a
    framed panel to one line before the comparison."""
    found = named_cases(suite(tmp_path, """
        def test_a_capture_that_does_not_reproduce_is_refused(tmp_path):
            result = recost(tmp_path, captures=[UNREPRODUCED])
            assert "reproduction mismatch" in result["process"].stderr
            assert result["document"] is None


        class LaunchTest(unittest.TestCase):
            def test_two_models_without_an_agent_are_refused(self):
                result = launch("--model", "one", "--model", "two")
                self.assertEqual(result.code, 2)
                self.assertIn("one non-empty model", rejection(result.stderr))

            def test_a_task_outside_the_dataset_is_refused(self):
                self.assertIn("names tasks outside this dataset", build(["absent"]).stdout)
    """))
    assert {case.name: case.texts for case in found} == {
        "test_a_capture_that_does_not_reproduce_is_refused": ("reproduction mismatch",),
        "test_two_models_without_an_agent_are_refused": ("one non-empty model",),
        "test_a_task_outside_the_dataset_is_refused": ("names tasks outside this dataset",),
    }


def test_a_sentence_a_case_states_the_output_of_a_command_must_not_carry_is_held_by_nobody(tmp_path):
    """The same reading as for a caught message, for the same reason: such a case passes precisely
    while the refusal it names reaches nobody, so crediting it would report that refusal as driven by
    a case that is red only when it is reached."""
    assert named_cases(suite(tmp_path, """
        class LaunchTest(unittest.TestCase):
            def test_a_named_agent_takes_a_model_without_deriving_a_config(self):
                result = launch("--agent", "oracle", "--model", "one")
                self.assertNotIn("exactly one configured agent", result.stderr)
                assert "one non-empty model" not in result.stdout
    """)) == ()


def test_a_refusal_a_case_catches_through_a_helper_is_held_under_the_name_of_the_case(tmp_path):
    """A suite driving many refusals through one call catches them in a helper and hands back the
    exception, or its message, for each case to assert about - and is free to catch in one helper
    and shape the message in another. The case is still what a row cites and what anyone reworking
    the module runs, so the sentence is held under its name either way."""
    found = named_cases(suite(tmp_path, """
        class WatchTest(unittest.TestCase):
            def refused(self, grace, rank):
                with self.assertRaises(ValueError) as raised:
                    watch([], grace, rank)
                return raised.exception

            def rejected(self, grace, rank):
                return str(self.refused(grace, rank))

            def test_a_grace_of_zero_is_refused(self):
                error = self.refused(0, 0)
                self.assertIn("grace must be positive", str(error))

            def test_a_rank_outside_the_topology_is_refused(self):
                self.assertIn("is outside the topology", self.rejected(1, 9))
    """))
    assert {case.name: case.texts for case in found} == {
        "test_a_grace_of_zero_is_refused": ("grace must be positive",),
        "test_a_rank_outside_the_topology_is_refused": ("is outside the topology",),
    }


def test_a_helper_handing_back_anything_else_credits_its_caller_with_no_sentence(tmp_path):
    """Only a helper that catches a refusal reads this way. One that hands back what the call under
    test returned is measured by its caller, not driven by it, so a sentence asserted about that
    result says nothing about which refusal was reached."""
    assert named_cases(suite(tmp_path, """
        class WatchTest(unittest.TestCase):
            def watched(self, grace, rank):
                return watch([], grace, rank)

            def test_a_watched_run_reports_the_window_it_was_given(self):
                self.assertIn("grace must be positive", self.watched(1, 0))
    """)) == ()


def test_a_pattern_is_read_as_its_longest_run_of_text_and_an_escape_is_text(tmp_path):
    """What a pattern spends on shape is matched by position or repetition rather than carried by
    the message, so a run of literal text ends there; an escaped metacharacter is text again,
    which is how a case matching a message that interpolates an exit code spells the brackets."""
    found = named_cases(suite(tmp_path, r"""
        def test_an_unusable_measurement_is_refused():
            with pytest.raises(ValueError, match=r"driver published .* \(rc=1\) for the step"):
                price("")
    """))
    assert found == (Case(texts=(" (rc=1) for the step",),
                          name="test_an_unusable_measurement_is_refused"),)


def test_a_case_whose_pattern_spells_no_run_of_its_own_holds_no_sentence(tmp_path):
    """Crediting such a case with the refusal it sits beside would report a failure as driven by a
    case that asserted nothing about which one it was."""
    assert named_cases(suite(tmp_path, r"""
        def test_a_malformed_call_is_refused():
            with pytest.raises(ValueError, match=r".*"):
                watch([], 0, 0)
    """)) == ()


def test_a_sentence_held_in_a_helper_of_a_suite_is_carried_under_no_name(tmp_path):
    """A helper is not a case anyone can run or cite, so a refusal driven only from one is reported
    as driven by nothing nameable rather than as driven."""
    found = named_cases(suite(tmp_path, """
        def refuses_a_grace_of_zero():
            with pytest.raises(ValueError, match="grace must be positive"):
                watch([], 0, 0)


        def test_a_grace_of_zero_is_refused():
            refuses_a_grace_of_zero()
    """))
    assert found == (Case(texts=("grace must be positive",), name=None),)


def test_a_refusal_no_case_names_is_reported_as_undriven(tmp_path):
    """The guide readings hold a row to a statement that still builds its message; what they cannot
    say is that anything still reaches it, which is the gap a case named after it closes."""
    found = driven(rejections(written(tmp_path, A_WATCHED_RUN)), named_cases(suite(tmp_path, """
        def test_a_grace_of_zero_is_refused():
            with pytest.raises(ValueError, match="grace must be positive"):
                watch([], 0, 0)
    """)))
    assert [stem(built) for built in found.undriven()] == [TOPOLOGY]
    assert found.drivers(next(built for built in found.read if stem(built) == GRACE)) == (
        "test_a_grace_of_zero_is_refused",)
    assert found.positional() == () and found.unspecific() == {}


def test_a_case_holding_only_the_punctuation_of_a_message_names_nothing(tmp_path):
    """Either side spelling no name at all names nothing, so a case matching the separator in front
    of a measurement is not credited with every refusal punctuated the same way."""
    found = driven(rejections(written(tmp_path, A_WATCHED_RUN)), named_cases(suite(tmp_path, """
        def test_a_malformed_call_is_refused():
            with pytest.raises(ValueError, match=", "):
                watch([], 0, 0)
    """)))
    assert sorted(stem(built) for built in found.undriven()) == sorted((GRACE, TOPOLOGY))
    assert found.positional() == () and found.unspecific() == {}


def test_a_refusal_driven_only_from_a_numbered_row_is_reported_as_citable_by_nobody(tmp_path):
    """Such a refusal is reached, so reporting it as undriven would be wrong; what it has no case
    for is being cited, which is what a row of a guide and a review of the module both need."""
    found = driven(rejections(written(tmp_path, A_WATCHED_RUN)), named_cases(suite(tmp_path, """
        @pytest.mark.parametrize("grace,rank,message", [
            (0, 0, "grace must be positive"),
            (1, 9, "is outside the topology"),
        ])
        def test_a_malformed_call_is_refused(grace, rank, message):
            with pytest.raises(ValueError, match=message):
                watch([], grace, rank)
    """)))
    assert found.undriven() == ()
    assert sorted(stem(built) for built in found.positional()) == sorted((GRACE, TOPOLOGY))


def test_a_sentence_short_enough_for_two_refusals_names_neither(tmp_path):
    """Such a case was credited by containment alone, so it goes on passing while the refusal it
    was written for is reworded into the other one it fits."""
    found = driven(rejections(written(tmp_path, """
        def watch(pods, grace):
            if grace <= 0:
                raise ValueError(f"grace must be positive, not {grace} seconds")
            if not pods:
                raise ValueError("grace must be positive for a run with no pods yet")
    """)), named_cases(suite(tmp_path, """
        def test_a_grace_of_zero_is_refused():
            with pytest.raises(ValueError, match="grace must be positive"):
                watch([], 0)
    """)))
    assert found.undriven() == () and found.positional() == ()
    assert found.unspecific() == {
        "test_a_grace_of_zero_is_refused: grace must be positive":
            (GRACE, "grace must be positive for a run with no pods yet"),
    }


def test_a_re_raise_that_spells_no_text_is_left_out_of_the_reading(tmp_path):
    """It carries a message built elsewhere, so no case of this suite could name it here - the same
    reason coverage leaves it to the module the message came from."""
    found = driven(rejections(written(tmp_path, """
        def watch(pods, grace):
            if grace <= 0:
                raise ValueError(f"grace must be positive, not {grace} seconds")
            try:
                probe(pods)
            except OSError:
                raise
    """)), named_cases(suite(tmp_path, """
        def test_a_grace_of_zero_is_refused():
            with pytest.raises(ValueError, match="grace must be positive"):
                watch([], 0)
    """)))
    assert [stem(built) for built in found.read] == [GRACE]
    assert found.undriven() == () and found.positional() == () and found.unspecific() == {}


def test_a_pattern_built_by_escaping_a_text_is_read_as_the_text_it_escapes(tmp_path):
    """Such a pattern spends nothing on shape - every character of the argument is one the message
    must carry - so a case holding a whole rendered sentence is read through the escape instead of
    being cut at the parentheses the sentence itself carries."""
    found = named_cases(suite(tmp_path, """
        def test_an_unusable_measurement_is_refused():
            with pytest.raises(ValueError, match=re.escape("driver published nothing (rc=1)")):
                price("")
    """))
    assert found == (Case(texts=("driver published nothing (rc=1)",),
                          name="test_an_unusable_measurement_is_refused"),)


def test_a_row_whose_sentence_its_case_escapes_is_read_as_the_text_it_carries(tmp_path):
    """A table of whole rendered sentences leaves the escaping to the case, so the column is
    resolved through the escape too and each row is read as text rather than as a pattern."""
    found = named_cases(suite(tmp_path, """
        @pytest.mark.parametrize(
            ("grace", "message"),
            [(0, "grace must be positive, not 0 seconds (nothing was watched)"),
             (-1, "grace must be positive, not -1 seconds (nothing was watched)")],
            ids=["a_grace_of_zero", "a_grace_below_zero"],
        )
        def test_a_malformed_call_is_refused(grace, message):
            with pytest.raises(ValueError, match=re.escape(message)):
                watch([], grace, 0)
    """))
    assert {case.name: case.texts for case in found} == {
        "test_a_malformed_call_is_refused[a_grace_of_zero]":
            ("grace must be positive, not 0 seconds (nothing was watched)",),
        "test_a_malformed_call_is_refused[a_grace_below_zero]":
            ("grace must be positive, not -1 seconds (nothing was watched)",),
    }


def test_a_re_raise_that_spells_only_punctuation_is_left_out_of_the_reading(tmp_path):
    """A statement re-raising a caught failure under the task it came from builds the separator and
    nothing else, so there is no sentence for any case to name; what it prefixes stays held by
    whichever case names the refusal it wraps."""
    found = driven(rejections(written(tmp_path, """
        def watch(pods, grace, task):
            if grace <= 0:
                raise ValueError(f"grace must be positive, not {grace} seconds")
            try:
                probe(pods)
            except OSError as error:
                raise type(error)(f"{task}: {error}") from error
    """)), named_cases(suite(tmp_path, """
        def test_a_grace_of_zero_is_refused():
            with pytest.raises(ValueError, match="grace must be positive"):
                watch([], 0, "a-task")
    """)))
    assert [stem(built) for built in found.read] == [GRACE]
    assert found.undriven() == () and found.positional() == () and found.unspecific() == {}


# The names the crediting reading declares its two arguments under, read off that reading rather
# than copied beside it: the ledger below binds a call by these names, and a copy is what would be
# left describing a parameter nobody renamed it along with.
CREDITING_ARGUMENTS = tuple(inspect.signature(driven).parameters)[:2]
# How a suite may hand that reading the rejections of a module through a shape nothing can bind to a
# parameter: supplied by a sequence or a mapping the call unpacks, left out altogether, spelled in
# both positions at once, or named as a parameter the reading does not declare. Each shape names the
# module plainly, so a ledger passing over them would drop a tool of this checkout from the modules
# it reports while every reading of it stayed green.
UNBOUND_CREDITS = {
    "unpacked_from_a_sequence": "driven(*[rejections(WATCHER), named_cases(SUITE)])",
    "unpacked_from_a_mapping":
        "driven(**{{{over!r}: rejections(WATCHER), {credited!r}: named_cases(SUITE)}})",
    "handed_no_cases_at_all": "driven(rejections(WATCHER))",
    "spelled_in_both_positions_at_once": "driven(rejections(WATCHER), {over}=rejections(WATCHER))",
    "named_as_a_parameter_the_reading_does_not_declare":
        "driven(rejections(WATCHER), named_cases(SUITE), beside=named_cases(SUITE))",
}
# How the suites of the two guides call the same reading over what a table attributes instead of
# over the rejections of a module: in the position those rejections would stand in, and - were the
# pair ever unpacked - out of a sequence. Neither holds a module this ledger reports on.
LEFT_ALONE_CREDITS = {
    "standing_where_the_rejections_of_a_module_would": "driven(attributed_rows.read, "
                                                       "driving_cases(module))",
    "unpacked_from_a_sequence_of_their_own": "driven(*attributed_rows(module))",
}


def test_a_suite_says_which_module_it_holds_by_the_call_it_makes(tmp_path):
    """What a suite holds is read off the reading it calls rather than off a list kept beside these
    readings, because a list is what goes stale: a suite added, renamed, or pointed at a second tool
    would leave the list describing a checkout that no longer exists, and nothing would say so."""
    module = written(tmp_path, A_WATCHED_RUN)
    # The suite names its own path, as a suite holding a tool of this checkout does, so the path it
    # is read by is the one its source has to spell.
    cases = str(tmp_path / "test_subject.py")

    assert held_refusals(suite(tmp_path, f'''
        def test_every_refusal_of_the_watcher_is_driven():
            found = driven(rejections("{module}"), named_cases("{cases}"))
            assert found.undriven() == ()
    ''')) == {module: (cases,)}


def test_a_module_a_suite_binds_to_a_constant_is_resolved_through_the_binding(tmp_path):
    """A suite spells the module and its own path once at the top and uses them from every case it
    holds them in, which is the shape most of this checkout's suites are written in."""
    module = written(tmp_path, A_WATCHED_RUN)
    cases = str(tmp_path / "test_subject.py")

    assert held_refusals(suite(tmp_path, f'''
        WATCHER = "{module}"
        SUITE = "{cases}"


        def test_every_refusal_of_the_watcher_is_driven():
            found = driven(rejections(WATCHER), named_cases(SUITE))
            assert found.undriven() == ()


        def test_no_refusal_of_the_watcher_is_driven_by_a_numbered_row():
            assert driven(rejections(WATCHER), named_cases(SUITE)).positional() == ()
    ''')) == {module: (cases,)}


def test_a_suite_holding_several_modules_is_read_off_the_table_driving_its_case(tmp_path):
    """One body holding a tool at a time is how a suite covering a family of them is written, and the
    module is then a parameter - so the rows are what name the modules, and each is read."""
    data = written(tmp_path, A_WATCHED_RUN)
    model = tmp_path / "second.py"
    model.write_text(dedent(A_WATCHED_RUN).lstrip())
    cases = str(tmp_path / "test_subject.py")

    assert held_refusals(suite(tmp_path, f'''
        DATA = "{data}"
        MODEL = "{model}"
        SUITE = "{cases}"


        @pytest.mark.parametrize("module", [DATA, MODEL], ids=["the_data_tool", "the_model_tool"])
        def test_every_refusal_of_a_volume_tool_is_driven(module):
            assert driven(rejections(module), named_cases(SUITE)).undriven() == ()
    ''')) == {data: (cases,), str(model): (cases,)}


def test_a_reading_handed_the_cases_of_a_second_suite_credits_both_of_them(tmp_path):
    """A tool refusing at its entry point before it reads anything is driven from the suite of the
    command rather than from its own, so the cases a reading is given are part of what it holds: a
    sentence written in that suite is one this module may be credited with."""
    module = written(tmp_path, A_WATCHED_RUN)
    cases = str(tmp_path / "test_subject.py")
    entered = str(tmp_path / "test_command.py")

    assert held_refusals(suite(tmp_path, f'''
        WATCHER = "{module}"
        SUITE = "{cases}"
        COMMAND_SUITE = "{entered}"


        def test_every_refusal_of_the_watcher_is_driven():
            found = driven(rejections(WATCHER),
                           [*named_cases(SUITE), *named_cases(COMMAND_SUITE)])
            assert found.undriven() == ()
    ''')) == {module: (cases, entered)}


def test_a_module_built_by_a_call_is_left_out_of_what_a_suite_holds(tmp_path):
    """The cases above hold these readings to a module written into a tree of their own, which is no
    module of this checkout and nothing any tool of it could share a sentence with."""
    assert held_refusals(suite(tmp_path, '''
        def test_a_refusal_no_case_names_is_reported_as_undriven(tmp_path):
            found = driven(rejections(written(tmp_path, A_WATCHED_RUN)),
                           named_cases(suite(tmp_path, A_CASE)))
            assert found.undriven() == ()
    ''')) == {}


def test_a_module_a_reading_is_held_over_that_nothing_spells_is_refused(tmp_path):
    """A module named by something this reading cannot resolve is a tool of the checkout it would
    otherwise stop at, and a reading that stopped would report the modules it did reach as the whole
    of what the suites hold - the one answer that must not be arrived at quietly."""
    cases = str(tmp_path / "test_subject.py")

    with pytest.raises(ValueError, match="spells no module this reading can resolve"):
        held_refusals(suite(tmp_path, f'''
            SUITE = "{cases}"


            def test_every_refusal_of_a_volume_tool_is_driven(module):
                assert driven(rejections(module), named_cases(SUITE)).undriven() == ()
        '''))


def test_a_suite_a_reading_is_credited_to_that_nothing_spells_is_refused_as_well(tmp_path):
    """Both arguments of such a reading name a module of this checkout, and a suite nothing spells
    leaves the sentences it was going to supply out of the weighing just as quietly - so the same
    refusal covers it, and says which name it could not resolve rather than which position held it.
    """
    module = written(tmp_path, A_WATCHED_RUN)

    with pytest.raises(ValueError, match="names SUITE, which spells no module"):
        held_refusals(suite(tmp_path, f'''
            WATCHER = "{module}"


            def test_every_refusal_of_the_watcher_is_driven():
                assert driven(rejections(WATCHER), named_cases(SUITE)).undriven() == ()
        '''))


def test_a_reading_credited_to_cases_this_reading_cannot_follow_is_refused(tmp_path):
    """Which suites a reading is handed decides which sentences could stand in for one another, so a
    call whose cases come from somewhere unresolvable is refused rather than read as a module held
    against nothing: the sentences it credits would be weighed against no other tool at all."""
    module = written(tmp_path, A_WATCHED_RUN)

    with pytest.raises(ValueError, match="credited to cases this reading cannot follow"):
        held_refusals(suite(tmp_path, f'''
            WATCHER = "{module}"


            def test_every_refusal_of_the_watcher_is_driven():
                assert driven(rejections(WATCHER), collected_cases()).undriven() == ()
        '''))


def test_a_reading_spelling_its_arguments_by_keyword_is_read_through_their_names(tmp_path):
    """Position is how the suites of this checkout write the call today rather than what the call
    says: a suite reworded into keywords, in whichever order reads better, holds the same module,
    and a ledger reading position alone would let that rewording take the module out of it with
    every other reading still green. The names are the crediting reading's own, read off its
    signature here as the ledger reads them, so renaming a parameter cannot desync the two."""
    module = written(tmp_path, A_WATCHED_RUN)
    cases = str(tmp_path / "test_subject.py")
    over, credited = CREDITING_ARGUMENTS

    assert held_refusals(suite(tmp_path, f'''
        def test_every_refusal_of_the_watcher_is_driven():
            found = driven({credited}=named_cases("{cases}"), {over}=rejections("{module}"))
            assert found.undriven() == ()
    ''')) == {module: (cases,)}


def test_a_reading_spelling_one_of_them_by_keyword_is_read_through_the_binding_too(tmp_path):
    """Naming the second argument while the first stands where it always has is the rewording a
    suite arrives at first, and it has to be read as the same claim about the same module."""
    module = written(tmp_path, A_WATCHED_RUN)
    cases = str(tmp_path / "test_subject.py")
    _, credited = CREDITING_ARGUMENTS

    assert held_refusals(suite(tmp_path, f'''
        WATCHER = "{module}"
        SUITE = "{cases}"


        def test_every_refusal_of_the_watcher_is_driven():
            assert driven(rejections(WATCHER), {credited}=named_cases(SUITE)).undriven() == ()
    ''')) == {module: (cases,)}


@pytest.mark.parametrize("shape", sorted(UNBOUND_CREDITS))
def test_a_reading_held_over_a_module_through_arguments_nothing_binds_is_refused(tmp_path, shape):
    """A call handing the rejections of a module through a shape this binding cannot follow is read
    that far and no further, and the module in it is one of this checkout: passing over the call
    would report the modules this ledger did reach as the whole of what the suites hold, which is
    the one answer it must not arrive at quietly. The shapes are refused rather than guessed at
    because each of them states something this reading would have to invent - which argument a
    sequence or a mapping supplies, which of two spellings of one argument the call runs with."""
    module = written(tmp_path, A_WATCHED_RUN)
    cases = str(tmp_path / "test_subject.py")
    over, credited = CREDITING_ARGUMENTS
    call = UNBOUND_CREDITS[shape].format(over=over, credited=credited)

    with pytest.raises(ValueError, match="through arguments this reading cannot bind"):
        held_refusals(suite(tmp_path, f'''
            WATCHER = "{module}"
            SUITE = "{cases}"


            def test_every_refusal_of_the_watcher_is_driven():
                assert {call}.undriven() == ()
        '''))


@pytest.mark.parametrize("shape", sorted(LEFT_ALONE_CREDITS))
def test_a_crediting_call_holding_no_module_of_this_checkout_is_left_alone(tmp_path, shape):
    """The readings of the two guides credit the rows of a table rather than the rejections of a
    module, so a call handed those rows holds no module that could drop out of this ledger - and
    that holds however the rows reach it, whether they stand in the position the rejections of a
    module would or come out of a sequence this binding cannot follow. Refusing either shape on its
    own account would report the guides of this checkout as a fault in the suites reading them."""
    assert held_refusals(suite(tmp_path, f'''
        def test_every_failure_the_guide_documents_is_driven(module):
            found = {LEFT_ALONE_CREDITS[shape]}
            assert found.undriven() == ()
    ''')) == {}


def test_the_suites_holding_one_module_are_collected_across_the_whole_group(tmp_path):
    """A module read by a suite of its own and by the suite of some other tool that calls it is
    credited from both, and the sentences of both are what any other module it is read beside has to
    be told apart from."""
    module = written(tmp_path, A_WATCHED_RUN)
    first = str(tmp_path / "test_subject.py")
    second = tmp_path / "test_second.py"
    second.write_text(dedent(f'''
        def test_every_refusal_of_the_watcher_is_driven_from_here_too():
            assert driven(rejections("{module}"), named_cases("{second}")).undriven() == ()
    ''').lstrip())

    held = held_across([suite(tmp_path, f'''
        def test_every_refusal_of_the_watcher_is_driven():
            assert driven(rejections("{module}"), named_cases("{first}")).undriven() == ()
    '''), str(second)])

    assert held == {module: (first, str(second))}


def test_a_sentence_naming_the_refusals_of_two_modules_one_suite_holds_is_reported(tmp_path):
    """Two tools written from the same report refuse the same thing in the same words, and then the
    sentence a case holds says nothing about which of them spoke: the reading of either module
    credits it, so the tool nobody drove reads as covered by the case that drove the other."""
    watcher = written(tmp_path, A_WATCHED_RUN)
    entered = tmp_path / "command.py"
    entered.write_text(dedent("""
        def main(pods, rank):
            if rank >= len(pods):
                raise SystemExit(f"rank-{rank} is outside the topology of {len(pods)} pods")
    """).lstrip())
    cases = suite(tmp_path, """
        def test_a_rank_outside_the_topology_is_refused():
            with pytest.raises(ValueError, match="is outside the topology"):
                watch([], 1, 9)
    """)

    assert shared_drivers({watcher: (cases,), str(entered): (cases,)}) == {
        f"{cases}:test_a_rank_outside_the_topology_is_refused: is outside the topology":
            tuple(sorted((watcher, str(entered)))),
    }


def test_a_sentence_naming_a_refusal_no_shared_suite_reads_is_left_alone(tmp_path):
    """Crediting is handed the cases of named suites, so two tools sharing a sentence cost nothing
    while each is read from its own: a case of one suite is never weighed against the other module,
    and reporting the pair anyway would ask for a rewording that buys no case anything."""
    watcher = written(tmp_path, A_WATCHED_RUN)
    entered = tmp_path / "command.py"
    entered.write_text(dedent("""
        def main(pods, rank):
            if rank >= len(pods):
                raise SystemExit(f"rank-{rank} is outside the topology of {len(pods)} pods")
    """).lstrip())
    cases = suite(tmp_path, """
        def test_a_rank_outside_the_topology_is_refused():
            with pytest.raises(ValueError, match="is outside the topology"):
                watch([], 1, 9)
    """)
    command = tmp_path / "test_command.py"
    command.write_text(dedent("""
        def test_a_rank_outside_the_topology_is_refused_by_the_command():
            with pytest.raises(SystemExit, match="is outside the topology"):
                main([], 9)
    """).lstrip())

    assert shared_drivers({watcher: (cases,), str(entered): (str(command),)}) == {}


def test_a_stem_a_longer_sentence_of_another_tool_carries_is_reported(tmp_path):
    """A message interpolating a value at both ends leaves a joiner for a stem, and a joiner is what
    some other tool spells in the middle of a sentence of its own - so a case shortened to it names
    both tools even though neither was worded after the other."""
    admitted = written(tmp_path, """
        def admit(label, expected, observed):
            if observed != expected:
                raise ValueError(f"{label}: expected {expected}, observed {observed}")
    """)
    packed = tmp_path / "bundle.py"
    packed.write_text(dedent("""
        def pack(label, digest):
            if digest != frozen(label):
                raise ValueError(f"{label}: manifest digest differs from the task: expected "
                                 f"{frozen(label)}")
    """).lstrip())
    cases = suite(tmp_path, """
        def test_a_mismatched_observation_is_refused():
            with pytest.raises(ValueError, match=": expected "):
                admit("baseline", "PASS", "FAIL")
    """)

    assert shared_drivers({admitted: (cases,), str(packed): (cases,)}) == {
        f"{cases}:test_a_mismatched_observation_is_refused: : expected ":
            tuple(sorted((admitted, str(packed)))),
    }


def test_a_refusal_that_spells_no_name_is_no_sentence_for_two_tools_to_share(tmp_path):
    """Such a statement is credited to no case by the crediting reading either, so holding two tools
    apart by it would report a pair nothing could ever have been credited across."""
    watcher = written(tmp_path, """
        def watch(pods, grace, task):
            if grace <= 0:
                raise ValueError(f"{task}: {grace}")
    """)
    entered = tmp_path / "command.py"
    entered.write_text(dedent("""
        def main(task, rank):
            if rank < 0:
                raise SystemExit(f"{task}: {rank}")
    """).lstrip())
    cases = suite(tmp_path, """
        def test_a_grace_of_zero_is_refused():
            with pytest.raises(ValueError, match=": "):
                watch([], 0, "a-task")
    """)

    assert shared_drivers({watcher: (cases,), str(entered): (cases,)}) == {}


def test_no_sentence_this_checkout_holds_names_the_refusals_of_two_tools_at_once():
    """The modules read here are the ones the suites of this checkout call these readings on, and
    the suites are the ones each call is handed, so what this reports grows with the checkout rather
    than with a list anybody remembers to extend. A pair reported here is answered one of two ways:
    the sentence is tightened until it says which tool spoke, or one of the tools is reworded.

    What keeps the pair below off this reading is the second half of the judgement rather than the
    wording, and that is the half a change could take away: pointing either reading at the suite of
    the command both tools are entered through would credit each of them with the other's case."""
    held = held_across(sorted(name for name in Repo.from_git(ROOT).tracked
                              if name.startswith("tests/")
                              and PurePosixPath(name).name.startswith("test_")))

    assert shared_drivers(held) == {}
    assert {"scripts/analysis/audit_sol.py", "scripts/release/export_source.py"} <= set(held), \
        "the modules this holds are read off the calls the suites make, so a tool held by one is here"
    assert shared_drivers({module: ("tests/test_audit_sol.py",) for module in
                           ("scripts/analysis/audit_sol.py",
                            "scripts/analysis/summarize_results.py")}), \
        "two tools of this checkout refuse an unusable run path in the same words, and what keeps " \
        "either credit honest is that no suite is read for both"


# One tool that reviews a recorded result and files a verdict per check instead of raising. The
# reviewer reads the report, so a failing row and the sentence beside it are the whole of what
# reaches them, and the same name is also filed at the two statuses that ask for nothing. Both
# failures are worded around a measurement, as a real audit's are, so what a case can hold one of
# them to is a piece.
A_FILED_REPORT = """
    def audit(recorded, floor):
        checks = []
        if "steps" not in recorded:
            checks.append(_check("step_count", SKIPPED, "no step count recorded with this result"))
        elif recorded["steps"] < floor:
            checks.append(_check("step_count", FAILED,
                                 f"recorded {recorded['steps']} steps below the floor {floor}"))
        else:
            checks.append(_check("step_count", OK, "step count is above the floor"))
        if recorded.get("unit") != "tokens/s":
            checks.append(_check("baseline_unit", FAILED,
                                 f"run unit {recorded.get('unit')!r} vs contract 'tokens/s'"))
        return checks
"""
# One check filed as a failure by two branches, which is what a case naming the check alone cannot
# tell apart: either the gate was never recorded, or what was recorded does not reproduce.
A_GATE_REPORT = """
    def audit(gate, recorded):
        checks = []
        if gate is None:
            checks.append(_check("correctness_gate", FAILED, "no gate recorded with this result"))
        elif gate["passed"] != recorded:
            checks.append(_check("correctness_gate", FAILED,
                                 f"recomputed {gate['passed']} vs recorded {recorded}"))
        else:
            checks.append(_check("correctness_gate", OK, "the recorded verdict reproduces"))
        return checks
"""
NO_GATE = "no gate recorded with this result"
CONTRADICTED = " vs recorded "


def test_a_filed_failure_no_case_reads_back_off_the_report_is_reported_as_undriven(tmp_path):
    """A report-writing tool refuses by filing a row, so the row is what a case has to drive; the
    name it is filed under is what a guide tabulates and a reviewer greps the report for."""
    found = filed(verdicts(written(tmp_path, A_FILED_REPORT)), filings(suite(tmp_path, """
        def test_a_run_short_of_the_floor_is_reported():
            record = audit({"steps": 1, "unit": "tokens/s"}, 2)
            assert "step_count" in failures(record)
            assert details(record)["step_count"] == "recorded 1 steps below the floor 2"
    """)))
    assert [verdict.name for verdict in found.undriven()] == ["baseline_unit"]
    assert found.drivers(next(verdict for verdict in found.read
                              if verdict.name == "step_count")) == (
        "test_a_run_short_of_the_floor_is_reported",)
    assert found.positional() == () and found.undistinguished() == ()


def test_a_check_the_tool_only_ever_reports_is_not_a_failure_a_case_owes(tmp_path):
    """A guide sends a reviewer to a finding, and a check that only ever passes or skips produces
    none, so holding the suite to it would ask for a case driving a row nobody can be shown."""
    found = verdicts(written(tmp_path, """
        def audit(recorded, reference):
            checks = []
            if reference is None:
                checks.append(_check("sol_evidence_sha256", SKIPPED,
                                     "no published preset for this hardware"))
            else:
                checks.append(_check("sol_evidence_sha256", OK, "evidence matches its digest"))
            if recorded.get("unit") != "tokens/s":
                checks.append(_check("baseline_unit", FAILED,
                                     "run unit differs from the task contract"))
            return checks
    """))
    assert sorted({verdict.name for verdict in found}) == ["baseline_unit", "sol_evidence_sha256"]
    assert [verdict.name for verdict in found if verdict.fails()] == ["baseline_unit"]
    assert filed(found, ()).read == tuple(verdict for verdict in found if verdict.fails())


def test_a_failure_read_back_only_from_a_shared_helper_is_citable_by_nobody(tmp_path):
    """Such a failure is reached, so reporting it as undriven would be wrong; what it has no case
    for is being cited, which is what a row of a guide and a review of the module both need."""
    found = filed(verdicts(written(tmp_path, A_FILED_REPORT)), filings(suite(tmp_path, """
        def reported(record):
            assert "step_count" in failures(record)
            assert "baseline_unit" in failures(record)

        def test_a_broken_receipt_is_reported():
            reported(audit({"steps": 1}, 2))
    """)))
    assert found.undriven() == ()
    assert sorted(verdict.name for verdict in found.positional()) == [
        "baseline_unit", "step_count"]


def test_a_name_two_branches_file_is_told_apart_by_nothing_the_name_alone_asserts(tmp_path):
    """The name says a reviewer will see the row at all, not which of the branches wrote it, so a
    case asserting only that the check failed goes on passing while the branch it was written for
    is reworded into something no reviewer could act on."""
    found = filed(verdicts(written(tmp_path, A_GATE_REPORT)), filings(suite(tmp_path, """
        def test_a_contradicted_gate_verdict_is_reported():
            assert "correctness_gate" in failures(audit({"passed": False}, 1))
    """)))
    assert found.undriven() == () and found.positional() == ()
    assert sorted(stem(verdict) for verdict in found.undistinguished()) == sorted(
        (CONTRADICTED, NO_GATE))


def test_a_sentence_naming_one_branch_leaves_only_the_sibling_it_does_not_name(tmp_path):
    """Holding the detail of a row to a whole rendered sentence is what says which branch filed it,
    and it says nothing about the branches of that name whose sentence it does not carry."""
    found = filed(verdicts(written(tmp_path, A_GATE_REPORT)), filings(suite(tmp_path, """
        def test_a_contradicted_gate_verdict_is_reported():
            record = audit({"passed": False}, 1)
            assert "correctness_gate" in failures(record)
            assert details(record)["correctness_gate"] == "recomputed False vs recorded 1"
    """)))
    assert [stem(verdict) for verdict in found.undistinguished()] == [NO_GATE]


def test_a_name_rendered_out_of_a_loop_is_read_through_the_values_it_carries(tmp_path):
    """One statement reconciling each recomputed quantity files one verdict per value the loop
    carries, and a reviewer meets each of them as a row of its own, so each is owed a case."""
    found = filed(verdicts(written(tmp_path, """
        def audit(recorded):
            checks = []
            for quantity in ("speedup", "reward"):
                if quantity not in recorded:
                    checks.append(_check(f"{quantity}_recomputed", FAILED,
                                         f"{quantity} is not recorded with this result"))
            return checks
    """)), filings(suite(tmp_path, """
        def test_a_receipt_that_priced_no_speedup_is_reported():
            assert "speedup_recomputed" in failures(audit({"reward": 1.0}))
    """)))
    assert sorted(verdict.name for verdict in found.read) == [
        "reward_recomputed", "speedup_recomputed"]
    assert [verdict.name for verdict in found.undriven()] == ["reward_recomputed"]


def test_a_verdict_filed_under_a_name_no_reading_follows_is_reported_as_undriven(tmp_path):
    """Crediting it to whatever a looser reading guessed would exempt the one shape of name a case
    and a row of a guide cannot be held to either, which is the opposite of what is wanted."""
    found = filed(verdicts(written(tmp_path, """
        def audit(recorded, quantities):
            checks = []
            for quantity in quantities:
                if quantity not in recorded:
                    checks.append(_check(quantity, FAILED, f"{quantity} is not recorded"))
            return checks
    """)), filings(suite(tmp_path, """
        def test_a_receipt_that_priced_no_speedup_is_reported():
            assert "speedup" in failures(audit({}, ["speedup"]))
    """)))
    assert [verdict.name for verdict in found.read] == [None]
    assert found.undriven() == found.read


def test_a_sentence_bound_beside_two_rows_is_read_as_the_sentence_of_each(tmp_path):
    """Two quantities neither of which can be recomputed from the same unusable document are filed
    under one sentence, built once; a statement spelling no text of its own could be held nowhere."""
    found = verdicts(written(tmp_path, """
        def audit(document):
            checks = []
            if not isinstance(document, dict):
                unverifiable = "gate result is not a JSON object; the gate is unverifiable"
                checks.append(_check("correctness_gate", FAILED, unverifiable))
                checks.append(_check("gate_failure_count", FAILED, unverifiable))
            return checks
    """))
    assert [(verdict.name, stem(verdict)) for verdict in found] == [
        ("correctness_gate", "gate result is not a JSON object; the gate is unverifiable"),
        ("gate_failure_count", "gate result is not a JSON object; the gate is unverifiable")]


def test_the_whole_list_a_case_compares_is_read_through_the_sort_it_wraps_it_in(tmp_path):
    """A case stating every row one result failed asserts the set rather than the order they were
    filed in, so the wrapper it sorts them with is read off before the report under it."""
    found = filed(verdicts(written(tmp_path, A_FILED_REPORT)), filings(suite(tmp_path, """
        def test_a_receipt_broken_both_ways_is_reported():
            assert sorted(failures(audit({"steps": 1}, 2))) == ["baseline_unit", "step_count"]
    """)))
    assert found.undriven() == () and found.positional() == ()
    assert [found.drivers(verdict) for verdict in found.read] == [
        ("test_a_receipt_broken_both_ways_is_reported",)] * 2


def test_a_status_a_case_holds_to_anything_but_the_failing_one_drives_nothing(tmp_path):
    """A case asserting that a check passed, or that a name is absent from the failures, states the
    opposite claim: it reaches the branch that asks for nothing, which no reviewer is sent to."""
    found = filed(verdicts(written(tmp_path, A_FILED_REPORT)), filings(suite(tmp_path, """
        def test_a_sound_receipt_reports_no_finding():
            record = audit({"steps": 3, "unit": "tokens/s"}, 2)
            assert statuses(record)["step_count"] == OK
            assert "baseline_unit" not in failures(record)
    """)))
    assert sorted(verdict.name for verdict in found.undriven()) == [
        "baseline_unit", "step_count"]


# One tool that hands a reviewer a report per group instead of raising: each check appends its
# findings to a list, assembled out of a path and a fragment of the defect, and an operator runs one
# group at a time by the name the table registers it under. One group splits its work across a
# helper of its own, as a real check of every task does, so what a case drives is the group.
A_GROUPED_REPORT = """
    def check_links(repo):
        problems = []
        for name, target in repo["links"]:
            if target not in repo["tracked"]:
                problems.append(f"{name}: link target is not tracked by Git: {target}")
        return problems

    def check_mounts(repo):
        problems = []
        for task in repo["tasks"]:
            if not task["mount"].startswith("/mnt/"):
                problems.append(f"{task['id']}: mount outside the public root: {task['mount']}")
        return problems

    def check_task(repo, task):
        return [] if task["id"] in repo["tracked"] else [f"{task['id']}: contract is not tracked"]

    def check_tasks(repo):
        return [problem for task in repo["tasks"] for problem in check_task(repo, task)]

    CHECKS = {"links": check_links, "mounts": check_mounts, "tasks": check_tasks}
"""
# One check written beside those groups and left out of the table. It runs nowhere - no checklist
# and no workflow selects it - while the cases driving it pass and every reading of what the
# checkout references goes on seeing it named.
AN_UNREGISTERED_CHECK = """
    def check_canary(repo):
        return [] if repo["canary"] else ["the canary is gone from every document"]
"""
# What a case may assert to state that a group reported something. The sentences of such a tool are
# assembled out of pieces, so a case holds whichever of them the defect it planted reaches: the
# whole sentence, a count of the rows, a fragment of one, or the report through a sort it wraps it
# in. Each of these drives the `links` group and says nothing about the other two.
DRIVING_ASSERTIONS = {
    "a whole sentence among the problems": 'assert "README.md: link target is not tracked by Git:'
                                           ' notes.md" in check_links(repo())',
    "a report compared against a non-empty list": 'assert check_links(repo()) == ["README.md: link'
                                                  ' target is not tracked by Git: notes.md"]',
    "a sorted report compared against a non-empty list":
        'assert sorted(check_links(repo())) == ["README.md: link target is not tracked by Git:'
        ' notes.md"]',
    "a length compared against a positive count": "assert len(check_links(repo())) == 1",
    "a length compared against zero from above": "assert len(check_links(repo())) > 0",
    "a count the comparison leaves at least one": "assert 1 <= len(check_links(repo()))",
    "a fragment of a row read back by index": 'assert "notes.md" in check_links(repo())[0]',
    "a fragment matched over the report": 'assert any("notes.md" in problem'
                                          ' for problem in check_links(repo()))',
}
# What states no finding, however often the report is mentioned. The acceptance half of such a suite
# is its larger half, and a claim a table decides both ways holds for rows that plant nothing.
QUIET_ASSERTIONS = {
    "the acceptance half of the suite": "assert check_links(repo()) == []",
    "a report asserted to be empty by count": "assert len(check_links(repo())) == 0",
    "a sentence asserted to be absent": 'assert "notes.md" not in check_links(repo())',
    "a claim that holds over an empty report": 'assert all("notes.md" in problem'
                                              ' for problem in check_links(repo()))',
    "a finding a table decides both ways": "assert bool(check_links(repo())) is reported",
    "a report compared against a list a table decides": "assert check_links(repo()) == expected",
}


def exercising(tmp_path: Path, cases: str, tool: str = A_GROUPED_REPORT) -> Exercised:
    """Read back which case of one synthetic suite drives each group the synthetic tool registers."""
    registered = groups(written(tmp_path, tool), "CHECKS")
    return exercised(registered, reports(suite(tmp_path, cases),
                                         [group.check for group in registered]))


def driving(found: Exercised) -> dict[str, tuple[str, ...]]:
    """Return the named cases driving each group, by the name the table registers it under."""
    return {group.name: found.drivers(group) for group in found.read}


@pytest.mark.parametrize("shape", sorted(DRIVING_ASSERTIONS))
def test_every_assertion_that_states_a_report_carries_a_problem_drives_its_group(tmp_path, shape):
    """A tool that reports in groups builds each sentence out of pieces no case is held to one by
    one, so what a case states is that the group found something; every shape of that is read."""
    found = exercising(tmp_path, f"def test_a_broken_link_is_reported():\n"
                                 f"    {DRIVING_ASSERTIONS[shape]}\n")

    assert driving(found) == {"links": ("test_a_broken_link_is_reported",),
                              "mounts": (), "tasks": ()}, f"{shape} must drive the group"


@pytest.mark.parametrize("shape", sorted(QUIET_ASSERTIONS))
def test_an_assertion_that_states_no_finding_drives_no_group(tmp_path, shape):
    """Crediting any call to a check would hand every group the case proving the checkout is clean,
    which is the one case such a suite is certain to have and the one that drives nothing."""
    found = exercising(tmp_path, f"def test_a_clean_repository_reports_nothing(reported, expected):\n"
                                 f"    {QUIET_ASSERTIONS[shape]}\n")

    assert [group.name for group in found.undriven()] == ["links", "mounts", "tasks"], shape


def test_a_group_no_case_drives_to_report_a_problem_is_reported_as_undriven(tmp_path):
    """Running every group against the repository itself proves the checkout is clean, which is all
    a clean checkout can say; a group that would no longer report its defect passes that too."""
    found = exercising(tmp_path, """
        def test_a_broken_link_is_reported():
            assert "notes.md" in check_links(repo())[0]

        def test_a_sound_repository_reports_nothing():
            assert check_mounts(repo()) == [] and check_tasks(repo()) == []
    """)

    assert [group.name for group in found.undriven()] == ["mounts", "tasks"]
    assert found.positional() == ()


def test_a_group_driven_only_from_a_shared_helper_is_citable_by_nobody(tmp_path):
    """Such a group is reached, so reporting it as undriven would be wrong; what it has no case for
    is being cited, which is what a row of a guide and a review of the tool both need."""
    found = exercising(tmp_path, """
        def reported(repo):
            assert len(check_mounts(repo)) == 1

        def test_a_mount_outside_the_public_root_is_reported():
            reported(repo())
    """)

    assert [group.name for group in found.positional()] == ["mounts"]
    assert [group.name for group in found.undriven()] == ["links", "tasks"]


def test_a_group_a_case_drives_through_a_helper_of_the_suite_is_credited_to_the_case(tmp_path):
    """A suite plants its defect through a helper that hands back what the group reported on the
    checkout it built; the assertion is the case's own, so the name a row can cite is the case."""
    found = exercising(tmp_path, """
        def task_problems(tmp_path):
            return check_tasks(repo(tmp_path))

        def test_a_contract_that_is_not_tracked_is_reported(tmp_path):
            assert len(task_problems(tmp_path)) == 1
    """)

    assert driving(found)["tasks"] == ("test_a_contract_that_is_not_tracked_is_reported",)


def test_a_group_a_case_drives_through_a_method_of_its_own_class_is_credited_to_the_case(tmp_path):
    """A suite written as a class reaches such a helper on `self`, and only the methods its own
    class declares answer to that - a second class may declare the same name and hand back
    something else entirely. Resolved that way, the name a row can cite is the case, the same as
    for a suite written as functions."""
    found = exercising(tmp_path, """
        class TestOtherTool:
            def problems(self, tmp_path):
                return check_links(repo(tmp_path))

        class TestTasks:
            def problems(self, tmp_path):
                return check_tasks(repo(tmp_path))

            def test_a_contract_that_is_not_tracked_is_reported(self, tmp_path):
                assert len(self.problems(tmp_path)) == 1
    """)

    assert driving(found)["tasks"] == ("test_a_contract_that_is_not_tracked_is_reported",)
    assert [group.name for group in found.undriven()] == ["links", "mounts"]


def test_a_report_bound_to_a_name_is_followed_through_the_binding(tmp_path):
    """A case that reads a report twice binds it once, which is how most of them are written."""
    found = exercising(tmp_path, """
        def test_a_broken_link_is_reported():
            problems = check_links(repo())
            assert len(problems) == 1 and "notes.md" in problems[0]
    """)

    assert driving(found)["links"] == ("test_a_broken_link_is_reported",)


def test_a_report_an_assertion_only_prints_beside_its_claim_states_no_finding(tmp_path):
    """Reading a report wherever a case mentions it would credit the group with the diagnostic a
    clean run prints when it fails, which states nothing about what that group found."""
    found = exercising(tmp_path, """
        def test_a_sound_repository_reports_nothing():
            problems = check_links(repo())
            assert problems == [], problems[0]
    """)

    assert [group.name for group in found.undriven()] == ["links", "mounts", "tasks"]


def test_a_check_only_a_registered_group_calls_is_not_reported_as_unregistered(tmp_path):
    """A group splits its work across helpers - one check per task, called by the group that runs
    them all - and every one of those runs whenever the group it belongs to does."""
    module = written(tmp_path, A_GROUPED_REPORT)

    assert [(group.name, group.check) for group in groups(module, "CHECKS")] == [
        ("links", "check_links"), ("mounts", "check_mounts"), ("tasks", "check_tasks")]
    assert unregistered(module, "CHECKS") == ()


def test_a_check_the_table_neither_selects_nor_reaches_is_reported_as_unregistered(tmp_path):
    """This is the gap that passes every other reading: the check parses, the cases driving it pass,
    the callable is referenced - and no run of the tool, in any checklist, ever calls it."""
    module = written(tmp_path, A_GROUPED_REPORT + AN_UNREGISTERED_CHECK)

    assert unregistered(module, "CHECKS") == ("check_canary",)


@pytest.mark.parametrize("table", ['{KEY: check_links}', '{**EXTRA, "links": check_links}'])
def test_a_group_keyed_by_something_other_than_a_written_name_is_refused(tmp_path, table):
    """An operator selects a group by name, so a key only the run knows is a group nobody can run,
    and a reading that passed over one would hold the suite to fewer groups than the tool has."""
    module = written(tmp_path, f"""
        def check_links(repo):
            return ["README.md: link target is not tracked by Git: notes.md"]

        CHECKS = {table}
    """)

    with pytest.raises(AssertionError, match="keyed by something other than a written name"):
        groups(module, "CHECKS")


def test_a_group_selecting_a_check_the_module_does_not_define_is_refused(tmp_path):
    """Read past, such an entry would bind a group to a check this reading cannot follow to any
    problem, so every case driving it would go uncredited and the group be reported as undriven."""
    module = written(tmp_path, """
        CHECKS = {"links": other.check_links}
    """)

    with pytest.raises(AssertionError, match="which this module does not define"):
        groups(module, "CHECKS")
